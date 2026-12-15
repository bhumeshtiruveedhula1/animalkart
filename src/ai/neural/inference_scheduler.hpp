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

#ifndef HEADER_ANIMALKART_INFERENCE_SCHEDULER_HPP
#define HEADER_ANIMALKART_INFERENCE_SCHEDULER_HPP

#include "ai/neural/neural_types.hpp"

#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <map>
#include <mutex>
#include <thread>
#include <vector>

namespace AnimalKart
{
namespace NeuralAI
{

class BattlePolicy;
class InferenceBackend;
class NeuralAIProfiler;
class RacingPolicy;
class SoccerPolicy;

class InferenceScheduler
{
private:
    struct PendingKey
    {
        PolicyId policy_id;
        uint32_t kart_id;

        bool operator<(const PendingKey& o) const
        {
            if (policy_id != o.policy_id)
                return static_cast<int>(policy_id) < static_cast<int>(o.policy_id);
            return kart_id < o.kart_id;
        }
    };

    InferenceBackend* m_backend;
    const RacingPolicy* m_racing_policy;
    const SoccerPolicy* m_soccer_policy;
    const BattlePolicy* m_battle_policy;
    NeuralAIProfiler*   m_profiler;

    bool m_batch_inference;
    int  m_max_batch_size;
    int  m_max_pending_batches;
    int  m_decision_interval_ms;

    std::atomic<bool>     m_running;
    std::atomic<bool>     m_stop_requested;
    std::atomic<uint64_t> m_active_generation;

    std::mutex                        m_pending_mutex;
    std::condition_variable           m_pending_cv;
    std::map<PendingKey, OpponentSnapshot> m_pending_snapshots;
    int                               m_queued_batches_estimate;

    std::mutex                        m_results_mutex;
    std::map<PendingKey, PolicyPrediction> m_latest_predictions;
    std::map<PendingKey, uint64_t>    m_last_submit_ms;

    // Reusable buffers accessed exclusively by the worker thread (or synchronous path lock)
    std::mutex         m_sync_infer_mutex;
    std::vector<float> m_input_buffer;
    std::vector<float> m_nav_buffer;
    std::vector<float> m_speed_buffer;

    std::thread m_worker_thread;

    void workerLoop();
    void executeBatchGroup(PolicyId policy_id,
                           const std::vector<OpponentSnapshot>& items,
                           std::vector<float>& in_buf,
                           std::vector<float>& nav_buf,
                           std::vector<float>& spd_buf);
    void normalizeForPolicy(PolicyId pid,
                            const std::array<float, AK_NUM_FEATURES>& raw,
                            float* dst) const;
    void decodeForPolicy(PolicyId pid,
                         const OpponentSnapshot& snap,
                         const float* logits,
                         float spd,
                         PolicyPrediction* out_pred) const;

public:
    InferenceScheduler();
    ~InferenceScheduler();

    void configure(InferenceBackend* backend,
                   const RacingPolicy* racing_policy,
                   const SoccerPolicy* soccer_policy,
                   const BattlePolicy* battle_policy,
                   NeuralAIProfiler* profiler,
                   bool batch_inference,
                   int max_batch_size,
                   int max_pending_batches,
                   int decision_interval_ms);

    void start();
    void stop();

    void onRaceReset(uint64_t new_generation);
    void onKartEliminated(uint32_t kart_id);

    // Nonblocking submission with latest-state replacement & decision interval throttling
    void submitSnapshot(const OpponentSnapshot& snapshot);

    // Synchronous execution path for NEURAL_SYNCHRONOUS comparison mode
    bool inferSynchronous(const OpponentSnapshot& snapshot,
                          PolicyPrediction* out_prediction);

    // Lock-minimal lookup of the latest completed prediction for (policy_id, kart_id)
    bool getLatestPrediction(PolicyId policy_id,
                             uint32_t kart_id,
                             PolicyPrediction* out_prediction);

    uint64_t getActiveGeneration() const { return m_active_generation.load(); }
};

} // namespace NeuralAI
} // namespace AnimalKart

#endif
