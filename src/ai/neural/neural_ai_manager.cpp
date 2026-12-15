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

#include "ai/neural/neural_ai_manager.hpp"

#include "utils/log.hpp"
#include "utils/time.hpp"

#include <sstream>

namespace AnimalKart
{
namespace NeuralAI
{

std::unique_ptr<NeuralAIManager> NeuralAIManager::s_instance;

NeuralAIManager::NeuralAIManager()
    : m_initialized(false),
      m_race_generation(1)
{
}

NeuralAIManager::~NeuralAIManager()
{
    shutdown();
}

void NeuralAIManager::create()
{
    if (!s_instance)
    {
        s_instance.reset(new NeuralAIManager());
        s_instance->initialize();
    }
}

void NeuralAIManager::destroy()
{
    if (s_instance)
    {
        s_instance->shutdown();
        s_instance.reset();
    }
}

bool NeuralAIManager::initialize()
{
    if (m_initialized)
        return true;

    m_config.resetDefaults();
    m_config.loadFromFile(m_config.config_file_path);
    m_config.applyCommandLineOverrides();

    m_validator.setMaxPredictionAgeMs(m_config.maximum_prediction_age_ms);
    m_telemetry.initialize(m_config.telemetry_enabled, m_config.telemetry_output_dir);
    m_profiler.initialize(m_config.profiling_enabled, m_config.profiler_output_dir);

    const bool wants_neural =
        m_config.enabled &&
        (m_config.execution_mode == ExecutionMode::SHADOW ||
         m_config.execution_mode == ExecutionMode::NEURAL_SYNCHRONOUS ||
         m_config.execution_mode == ExecutionMode::HYBRID_ASYNCHRONOUS);

    if (wants_neural)
    {
        if (m_backend.initialize(m_config.device,
                                 m_config.fallback_device,
                                 m_config.getPrecisionString(),
                                 m_config.inference_threads,
                                 m_config.model_cache_dir))
        {
            m_racing_policy.load(m_config.racing_model_xml, &m_backend);
            m_soccer_policy.load(m_config.soccer_model_xml, &m_backend);
            m_battle_policy.load(m_config.battle_model_xml, &m_backend);
        }
        else
        {
            Log::info("NeuralAIManager",
                      "OpenVINO backend unavailable; runtime will use classical AI fallback.");
        }
    }

    m_scheduler.configure(
        &m_backend,
        &m_racing_policy,
        &m_soccer_policy,
        &m_battle_policy,
        &m_profiler,
        m_config.batch_inference,
        m_config.max_batch_size,
        m_config.maximum_pending_batches,
        m_config.getDecisionIntervalMs());

    if (wants_neural && m_backend.isAvailable() &&
        (m_racing_policy.isLoaded() || m_soccer_policy.isLoaded() || m_battle_policy.isLoaded()) &&
        (m_config.execution_mode == ExecutionMode::HYBRID_ASYNCHRONOUS ||
         m_config.execution_mode == ExecutionMode::SHADOW))
    {
        m_scheduler.start();
    }

    Log::info("NeuralAIManager",
              "Initialized (enabled=%s, configured_mode=%s, backend_available=%s, "
              "racing=%s, soccer=%s, battle=%s, telemetry=%s, profiler=%s).",
              m_config.enabled ? "true" : "false",
              executionModeToString(m_config.execution_mode),
              m_backend.isAvailable() ? "true" : "false",
              m_racing_policy.isLoaded() ? m_racing_policy.getSelectedDevice().c_str() : "fallback",
              m_soccer_policy.isLoaded() ? m_soccer_policy.getSelectedDevice().c_str() : "fallback",
              m_battle_policy.isLoaded() ? m_battle_policy.getSelectedDevice().c_str() : "fallback",
              m_config.telemetry_enabled ? "on" : "off",
              m_config.profiling_enabled ? "on" : "off");

    m_initialized = true;
    return true;
}

void NeuralAIManager::shutdown()
{
    if (!m_initialized)
        return;

    onRaceEnd();
    m_scheduler.stop();
    m_telemetry.shutdown();
    m_racing_policy.unload();
    m_soccer_policy.unload();
    m_battle_policy.unload();
    m_backend.shutdown();
    m_initialized = false;
}

void NeuralAIManager::onRaceStart(const std::string& track_id,
                                  const std::string& mode_name,
                                  int difficulty)
{
    const uint64_t next_gen = m_race_generation.fetch_add(1) + 1;
    m_current_track_id = track_id;
    m_current_mode_name = mode_name;

    std::ostringstream oss;
    oss << "gen" << next_gen << "_" << track_id << "_" << mode_name << "_d" << difficulty;
    m_current_race_id = oss.str();

    m_scheduler.onRaceReset(next_gen);
    m_telemetry.onRaceStart(m_current_race_id);
    m_profiler.resetRace(m_current_race_id);
}

void NeuralAIManager::onRaceEnd()
{
    m_telemetry.onRaceEnd();
    if (m_profiler.isEnabled())
    {
        std::string dev = m_racing_policy.isLoaded()
            ? m_racing_policy.getSelectedDevice()
            : (m_backend.isAvailable() ? m_config.device : "classical");
        m_profiler.exportReports(executionModeToString(m_config.execution_mode), dev);
    }
}

void NeuralAIManager::onKartEliminated(uint32_t kart_id)
{
    m_scheduler.onKartEliminated(kart_id);
}

bool NeuralAIManager::isNeuralRuntimeReadyForPolicy(PolicyId pid) const
{
    if (!m_initialized || !m_config.enabled || !m_backend.isAvailable())
        return false;
    switch (pid)
    {
        case PolicyId::RACING: return m_racing_policy.isLoaded();
        case PolicyId::SOCCER: return m_soccer_policy.isLoaded();
        case PolicyId::BATTLE: return m_battle_policy.isLoaded();
        default:               return false;
    }
}

ExecutionMode NeuralAIManager::getEffectiveMode(PolicyId pid) const
{
    if (!m_config.enabled ||
        m_config.execution_mode == ExecutionMode::CLASSICAL)
        return ExecutionMode::CLASSICAL;

    if (m_config.execution_mode == ExecutionMode::CLASSICAL_SCHEDULED)
        return ExecutionMode::CLASSICAL_SCHEDULED;

    if (!isNeuralRuntimeReadyForPolicy(pid))
        return ExecutionMode::CLASSICAL;

    return m_config.execution_mode;
}

bool NeuralAIManager::evaluateDecision(const OpponentSnapshot& snapshot,
                                       ValidatedDecision* out_decision,
                                       PolicyPrediction* out_raw_prediction)
{
    if (!out_decision)
        return false;
    *out_decision = ValidatedDecision();

    const ExecutionMode eff = getEffectiveMode(snapshot.policy_id);
    if (eff == ExecutionMode::CLASSICAL || eff == ExecutionMode::CLASSICAL_SCHEDULED)
    {
        out_decision->fallback_reason = FallbackReason::DISABLED_OR_CLASSICAL_MODE;
        return false;
    }

    const uint64_t now_ms = StkTime::getMonoTimeMs();
    PolicyPrediction pred;
    bool have_pred = false;

    if (eff == ExecutionMode::NEURAL_SYNCHRONOUS)
    {
        have_pred = m_scheduler.inferSynchronous(snapshot, &pred);
    }
    else
    {
        // HYBRID_ASYNCHRONOUS or SHADOW: nonblocking submit + fetch latest completed prediction
        m_scheduler.submitSnapshot(snapshot);
        have_pred = m_scheduler.getLatestPrediction(snapshot.policy_id, snapshot.kart_id, &pred);
    }

    if (out_raw_prediction)
        *out_raw_prediction = pred;

    if (!have_pred)
    {
        out_decision->fallback_reason = FallbackReason::MODEL_NOT_LOADED;
        if (m_backend.isAvailable() && m_backend.isPolicyLoaded(snapshot.policy_id))
            out_decision->fallback_reason = FallbackReason::INFERENCE_FAILED;
        m_profiler.recordDecision(false, 0.0);
        return false;
    }

    *out_decision = m_validator.validate(
        snapshot, pred, m_race_generation.load(), now_ms);

    // Record true validation metrics regardless of whether SHADOW applies them
    m_profiler.recordDecision(out_decision->accepted, out_decision->prediction_age_ms);

    // In SHADOW mode, predictions are generated and validated for instrumentation,
    // but intentionally not applied to opponent controls.
    if (eff == ExecutionMode::SHADOW)
        return false;

    return out_decision->accepted;
}

} // namespace NeuralAI
} // namespace AnimalKart
