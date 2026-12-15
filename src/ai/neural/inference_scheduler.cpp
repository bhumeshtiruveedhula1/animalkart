//
//  AnimalKart - OpenVINO Neural AI Subsystem
//
//  This program is free software; you can redistribute it and/or
//  modify it under the terms of the GNU General Public License
//  as published by the Free Software Foundation; either version 3
//  of the License, or (at your option) any later version.
//
//  This program is distributed in the hope that it will be useful,
//  but WITHOUT ANY WARRANTY; without even the implied warranty of
//  MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
//  GNU General Public License for more details.
//
//  You should have received a copy of the GNU General Public License
//  along with this program; if not, write to the Free Software
//  Foundation, Inc., 59 Temple Place - Suite 330, Boston, MA  02111-1307, USA.

#include "ai/neural/inference_scheduler.hpp"

#include "ai/neural/battle_policy.hpp"
#include "ai/neural/inference_backend.hpp"
#include "ai/neural/neural_ai_profiler.hpp"
#include "ai/neural/racing_policy.hpp"
#include "ai/neural/soccer_policy.hpp"
#include "utils/time.hpp"

#include <algorithm>

namespace AnimalKart
{
namespace NeuralAI
{

InferenceScheduler::InferenceScheduler()
    : m_backend(nullptr),
      m_racing_policy(nullptr),
      m_soccer_policy(nullptr),
      m_battle_policy(nullptr),
      m_profiler(nullptr),
      m_batch_inference(true),
      m_max_batch_size(32),
      m_max_pending_batches(1),
      m_decision_interval_ms(50),
      m_running(false),
      m_stop_requested(false),
      m_active_generation(1),
      m_queued_batches_estimate(0)
{
}

InferenceScheduler::~InferenceScheduler()
{
    stop();
}

void InferenceScheduler::configure(InferenceBackend* backend,
                                   const RacingPolicy* racing_policy,
                                   const SoccerPolicy* soccer_policy,
                                   const BattlePolicy* battle_policy,
                                   NeuralAIProfiler* profiler,
                                   bool batch_inference,
                                   int max_batch_size,
                                   int max_pending_batches,
                                   int decision_interval_ms)
{
    stop();
    m_backend             = backend;
    m_racing_policy       = racing_policy;
    m_soccer_policy       = soccer_policy;
    m_battle_policy       = battle_policy;
    m_profiler            = profiler;
    m_batch_inference     = batch_inference;
    m_max_batch_size      = std::max(1, std::min(64, max_batch_size));
    m_max_pending_batches = std::max(1, max_pending_batches);
    m_decision_interval_ms = std::max(10, decision_interval_ms);

    m_input_buffer.resize(static_cast<size_t>(m_max_batch_size) * AK_NUM_FEATURES, 0.0f);
    m_nav_buffer.resize(static_cast<size_t>(m_max_batch_size) * AK_NUM_NAV_CLASSES, 0.0f);
    m_speed_buffer.resize(static_cast<size_t>(m_max_batch_size), 1.0f);
}

void InferenceScheduler::start()
{
    if (m_running.load())
        return;
    m_stop_requested.store(false);
    m_running.store(true);
    m_worker_thread = std::thread(&InferenceScheduler::workerLoop, this);
}

void InferenceScheduler::stop()
{
    if (!m_running.load())
        return;
    m_stop_requested.store(true);
    {
        std::lock_guard<std::mutex> lock(m_pending_mutex);
        m_pending_cv.notify_all();
    }
    if (m_worker_thread.joinable())
        m_worker_thread.join();
    m_running.store(false);
}

void InferenceScheduler::onRaceReset(uint64_t new_generation)
{
    m_active_generation.store(new_generation);
    {
        std::lock_guard<std::mutex> lock(m_pending_mutex);
        m_pending_snapshots.clear();
        m_queued_batches_estimate = 0;
    }
    {
        std::lock_guard<std::mutex> lock(m_results_mutex);
        m_latest_predictions.clear();
        m_last_submit_ms.clear();
    }
}

void InferenceScheduler::onKartEliminated(uint32_t kart_id)
{
    {
        std::lock_guard<std::mutex> lock(m_pending_mutex);
        for (auto it = m_pending_snapshots.begin(); it != m_pending_snapshots.end();)
        {
            if (it->first.kart_id == kart_id)
                it = m_pending_snapshots.erase(it);
            else
                ++it;
        }
    }
    {
        std::lock_guard<std::mutex> lock(m_results_mutex);
        for (auto it = m_latest_predictions.begin(); it != m_latest_predictions.end();)
        {
            if (it->first.kart_id == kart_id)
                it = m_latest_predictions.erase(it);
            else
                ++it;
        }
    }
}

void InferenceScheduler::submitSnapshot(const OpponentSnapshot& snapshot)
{
    if (!m_running.load() || !m_backend || !m_backend->isAvailable())
        return;
    if (snapshot.race_generation != m_active_generation.load())
        return;

    const PendingKey key{snapshot.policy_id, snapshot.kart_id};
    const uint64_t now_ms = StkTime::getMonoTimeMs();

    // Rate-limit submission frequency to decision_frequency_hz (default 20 Hz / 50 ms)
    {
        std::lock_guard<std::mutex> rlock(m_results_mutex);
        auto it = m_last_submit_ms.find(key);
        if (it != m_last_submit_ms.end() &&
            now_ms < it->second + static_cast<uint64_t>(m_decision_interval_ms))
        {
            return;
        }
        m_last_submit_ms[key] = now_ms;
    }

    {
        std::lock_guard<std::mutex> plock(m_pending_mutex);
        // Bounded work queue with latest-state replacement per (policy_id, kart_id):
        // newer snapshots replace stale queued snapshots in place.
        m_pending_snapshots[key] = snapshot;
        if (m_queued_batches_estimate < m_max_pending_batches)
            m_queued_batches_estimate = 1;
        m_pending_cv.notify_one();
    }
}

bool InferenceScheduler::getLatestPrediction(PolicyId policy_id,
                                             uint32_t kart_id,
                                             PolicyPrediction* out_prediction)
{
    if (!out_prediction)
        return false;
    const PendingKey key{policy_id, kart_id};
    std::lock_guard<std::mutex> lock(m_results_mutex);
    auto it = m_latest_predictions.find(key);
    if (it == m_latest_predictions.end())
        return false;
    if (it->second.race_generation != m_active_generation.load())
        return false;
    *out_prediction = it->second;
    return true;
}

void InferenceScheduler::normalizeForPolicy(PolicyId pid,
                                            const std::array<float, AK_NUM_FEATURES>& raw,
                                            float* dst) const
{
    switch (pid)
    {
        case PolicyId::RACING:
            if (m_racing_policy) { m_racing_policy->normalizeFeatures(raw, dst); return; }
            break;
        case PolicyId::SOCCER:
            if (m_soccer_policy) { m_soccer_policy->normalizeFeatures(raw, dst); return; }
            break;
        case PolicyId::BATTLE:
            if (m_battle_policy) { m_battle_policy->normalizeFeatures(raw, dst); return; }
            break;
        default:
            break;
    }
    for (int i = 0; i < AK_NUM_FEATURES; ++i)
        dst[i] = raw[i];
}

void InferenceScheduler::decodeForPolicy(PolicyId pid,
                                         const OpponentSnapshot& snap,
                                         const float* logits,
                                         float spd,
                                         PolicyPrediction* out_pred) const
{
    switch (pid)
    {
        case PolicyId::RACING:
            RacingPolicy::decodePrediction(snap, logits, spd, out_pred);
            break;
        case PolicyId::SOCCER:
            SoccerPolicy::decodePrediction(snap, logits, spd, out_pred);
            break;
        case PolicyId::BATTLE:
            BattlePolicy::decodePrediction(snap, logits, spd, out_pred);
            break;
        default:
            break;
    }
}

bool InferenceScheduler::inferSynchronous(const OpponentSnapshot& snapshot,
                                          PolicyPrediction* out_prediction)
{
    if (!out_prediction || !m_backend || !m_backend->isAvailable())
        return false;
    if (!m_backend->isPolicyLoaded(snapshot.policy_id))
        return false;

    std::lock_guard<std::mutex> lock(m_sync_infer_mutex);
    normalizeForPolicy(snapshot.policy_id, snapshot.features, m_input_buffer.data());

    double infer_ms = 0.0;
    if (!m_backend->inferBatch(snapshot.policy_id, 1, m_input_buffer.data(),
                               m_nav_buffer.data(), m_speed_buffer.data(), &infer_ms))
    {
        if (m_profiler)
            m_profiler->recordInferenceFailure();
        return false;
    }

    const uint64_t now_ms = StkTime::getMonoTimeMs();
    *out_prediction = PolicyPrediction();
    out_prediction->kart_id               = snapshot.kart_id;
    out_prediction->race_generation       = snapshot.race_generation;
    out_prediction->simulation_tick       = snapshot.simulation_tick;
    out_prediction->submit_timestamp_ms   = snapshot.timestamp_ms;
    out_prediction->complete_timestamp_ms = now_ms;
    out_prediction->policy_id             = snapshot.policy_id;
    out_prediction->schema_version        = snapshot.schema_version;
    out_prediction->inference_latency_ms  = static_cast<float>(infer_ms);
    out_prediction->queue_delay_ms        = 0.0f;

    decodeForPolicy(snapshot.policy_id, snapshot,
                    m_nav_buffer.data(), m_speed_buffer[0], out_prediction);

    if (m_profiler)
        m_profiler->recordInferenceBatch(1, infer_ms, 0.0);
    return out_prediction->has_valid_prediction;
}

void InferenceScheduler::executeBatchGroup(PolicyId policy_id,
                                           const std::vector<OpponentSnapshot>& items,
                                           std::vector<float>& in_buf,
                                           std::vector<float>& nav_buf,
                                           std::vector<float>& spd_buf)
{
    if (items.empty() || !m_backend || !m_backend->isPolicyLoaded(policy_id))
        return;

    const int n = std::min(static_cast<int>(items.size()), m_max_batch_size);
    const uint64_t dequeue_ms = StkTime::getMonoTimeMs();

    auto runSubBatch = [&](int start_idx, int count)
    {
        for (int i = 0; i < count; ++i)
        {
            normalizeForPolicy(policy_id,
                               items[start_idx + i].features,
                               &in_buf[static_cast<size_t>(i) * AK_NUM_FEATURES]);
        }

        double infer_ms = 0.0;
        const bool ok = m_backend->inferBatch(
            policy_id, count, in_buf.data(), nav_buf.data(), spd_buf.data(), &infer_ms);

        if (!ok)
        {
            if (m_profiler)
                m_profiler->recordInferenceFailure();
            return;
        }

        const uint64_t complete_ms = StkTime::getMonoTimeMs();
        const uint64_t active_gen = m_active_generation.load();
        double total_queue_ms = 0.0;

        {
            std::lock_guard<std::mutex> rlock(m_results_mutex);
            for (int i = 0; i < count; ++i)
            {
                const OpponentSnapshot& snap = items[start_idx + i];
                if (snap.race_generation != active_gen)
                    continue;

                const double q_delay = dequeue_ms >= snap.timestamp_ms
                    ? static_cast<double>(dequeue_ms - snap.timestamp_ms)
                    : 0.0;
                total_queue_ms += q_delay;

                PolicyPrediction pred;
                pred.kart_id               = snap.kart_id;
                pred.race_generation       = snap.race_generation;
                pred.simulation_tick       = snap.simulation_tick;
                pred.submit_timestamp_ms   = snap.timestamp_ms;
                pred.complete_timestamp_ms = complete_ms;
                pred.policy_id             = policy_id;
                pred.schema_version        = snap.schema_version;
                pred.inference_latency_ms  = static_cast<float>(infer_ms);
                pred.queue_delay_ms        = static_cast<float>(q_delay);

                decodeForPolicy(policy_id, snap,
                                &nav_buf[static_cast<size_t>(i) * AK_NUM_NAV_CLASSES],
                                spd_buf[i], &pred);

                m_latest_predictions[PendingKey{policy_id, snap.kart_id}] = pred;
            }
        }

        if (m_profiler)
            m_profiler->recordInferenceBatch(count, infer_ms, total_queue_ms / count);
    };

    if (m_batch_inference)
    {
        runSubBatch(0, n);
    }
    else
    {
        for (int i = 0; i < n; ++i)
            runSubBatch(i, 1);
    }
}

void InferenceScheduler::workerLoop()
{
    std::vector<float> worker_in(static_cast<size_t>(m_max_batch_size) * AK_NUM_FEATURES, 0.0f);
    std::vector<float> worker_nav(static_cast<size_t>(m_max_batch_size) * AK_NUM_NAV_CLASSES, 0.0f);
    std::vector<float> worker_spd(static_cast<size_t>(m_max_batch_size), 1.0f);

    std::vector<OpponentSnapshot> groups[static_cast<int>(PolicyId::COUNT)];

    while (!m_stop_requested.load())
    {
        for (int g = 0; g < static_cast<int>(PolicyId::COUNT); ++g)
            groups[g].clear();

        {
            std::unique_lock<std::mutex> lock(m_pending_mutex);
            m_pending_cv.wait(lock, [this]() {
                return m_stop_requested.load() || !m_pending_snapshots.empty();
            });
            if (m_stop_requested.load())
                break;

            for (const auto& kv : m_pending_snapshots)
            {
                const int pidx = static_cast<int>(kv.second.policy_id);
                if (pidx >= 0 && pidx < static_cast<int>(PolicyId::COUNT))
                    groups[pidx].push_back(kv.second);
            }
            m_pending_snapshots.clear();
            m_queued_batches_estimate = 0;
        }

        const uint64_t active_gen = m_active_generation.load();
        for (int g = 0; g < static_cast<int>(PolicyId::COUNT); ++g)
        {
            if (groups[g].empty())
                continue;
            // Discard stale generation snapshots prior to inference
            groups[g].erase(
                std::remove_if(groups[g].begin(), groups[g].end(),
                    [active_gen](const OpponentSnapshot& s) {
                        return s.race_generation != active_gen;
                    }),
                groups[g].end());
            if (!groups[g].empty())
                executeBatchGroup(static_cast<PolicyId>(g), groups[g],
                                  worker_in, worker_nav, worker_spd);
        }
    }
}

} // namespace NeuralAI
} // namespace AnimalKart
