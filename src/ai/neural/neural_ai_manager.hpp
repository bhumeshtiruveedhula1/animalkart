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

#ifndef HEADER_ANIMALKART_NEURAL_AI_MANAGER_HPP
#define HEADER_ANIMALKART_NEURAL_AI_MANAGER_HPP

#include "ai/neural/battle_policy.hpp"
#include "ai/neural/decision_validator.hpp"
#include "ai/neural/inference_scheduler.hpp"
#include "ai/neural/neural_ai_config.hpp"
#include "ai/neural/neural_ai_profiler.hpp"
#include "ai/neural/neural_types.hpp"
#include "ai/neural/openvino_backend.hpp"
#include "ai/neural/racing_policy.hpp"
#include "ai/neural/soccer_policy.hpp"
#include "ai/neural/telemetry_recorder.hpp"

#include <atomic>
#include <cstdint>
#include <memory>
#include <string>

namespace AnimalKart
{
namespace NeuralAI
{

class NeuralAIManager
{
private:
    static std::unique_ptr<NeuralAIManager> s_instance;

    NeuralAIConfig        m_config;
    DynamicOpenVINOBackend m_backend;
    RacingPolicy          m_racing_policy;
    SoccerPolicy          m_soccer_policy;
    BattlePolicy          m_battle_policy;
    InferenceScheduler    m_scheduler;
    DecisionValidator     m_validator;
    TelemetryRecorder     m_telemetry;
    NeuralAIProfiler      m_profiler;

    bool                  m_initialized;
    std::atomic<uint64_t> m_race_generation;
    std::string           m_current_race_id;
    std::string           m_current_track_id;
    std::string           m_current_mode_name;

    NeuralAIManager();

public:
    ~NeuralAIManager();

    static void create();
    static void destroy();
    static NeuralAIManager* get() { return s_instance.get(); }

    bool initialize();
    void shutdown();

    void onRaceStart(const std::string& track_id,
                     const std::string& mode_name,
                     int difficulty);
    void onRaceEnd();
    void onKartEliminated(uint32_t kart_id);

    // Evaluates current decision according to ExecutionMode without silently claiming
    // neural execution when backend or policy model is unavailable.
    bool evaluateDecision(const OpponentSnapshot& snapshot,
                          ValidatedDecision* out_decision,
                          PolicyPrediction* out_raw_prediction = nullptr);

    bool isNeuralRuntimeReadyForPolicy(PolicyId pid) const;
    ExecutionMode getConfiguredMode() const { return m_config.execution_mode; }
    ExecutionMode getEffectiveMode(PolicyId pid) const;

    uint64_t           getRaceGeneration() const { return m_race_generation.load(); }
    const std::string& getCurrentRaceId() const  { return m_current_race_id; }
    const std::string& getCurrentTrackId() const { return m_current_track_id; }
    const std::string& getCurrentModeName() const { return m_current_mode_name; }
    const NeuralAIConfig& getConfig() const      { return m_config; }

    TelemetryRecorder& getTelemetry() { return m_telemetry; }
    NeuralAIProfiler&  getProfiler()  { return m_profiler; }
};

} // namespace NeuralAI
} // namespace AnimalKart

#endif
