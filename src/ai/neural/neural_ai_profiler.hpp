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

#ifndef HEADER_ANIMALKART_NEURAL_AI_PROFILER_HPP
#define HEADER_ANIMALKART_NEURAL_AI_PROFILER_HPP

#include "ai/neural/neural_types.hpp"

#include <atomic>
#include <cstdint>
#include <mutex>
#include <string>
#include <vector>

namespace AnimalKart
{
namespace NeuralAI
{

struct FrameProfilerSample
{
    uint64_t frame_index;
    double   total_frame_ms;
    double   main_thread_ai_ms;
    double   classical_planning_ms;
    double   feature_extraction_ms;
    double   physics_ms;
    double   rendering_ms;
    double   last_inference_latency_ms;
    double   last_queue_delay_ms;
    double   last_completion_ms;
    double   avg_prediction_age_ms;
    int      active_opponent_count;
    int      last_batch_size;
    uint64_t fallback_events;
    uint64_t inference_failures;
};

class NeuralAIProfiler
{
private:
    std::atomic<bool> m_enabled;
    std::string       m_output_dir;
    std::string       m_session_tag;

    mutable std::mutex             m_mutex;
    std::vector<FrameProfilerSample> m_samples;

    // Frame accumulators (main thread / synchronized at frame end)
    uint64_t m_frame_counter;
    double   m_cur_ai_update_ms;
    double   m_cur_classical_ms;
    double   m_cur_extraction_ms;
    double   m_cur_physics_ms;
    double   m_cur_render_ms;
    double   m_cur_pred_age_sum_ms;
    int      m_cur_pred_age_count;
    int      m_cur_active_opponents;

    // Worker / decision accumulators guarded by m_mutex
    double   m_last_infer_latency_ms;
    double   m_last_queue_delay_ms;
    double   m_last_completion_ms;
    int      m_last_batch_size;
    uint64_t m_total_decisions;
    uint64_t m_total_fallbacks;
    uint64_t m_total_infer_failures;
    uint64_t m_total_infer_batches;
    std::vector<double> m_infer_latencies_ms;

public:
    NeuralAIProfiler();

    void initialize(bool enabled, const std::string& output_dir);
    void resetRace(const std::string& session_tag);

    void beginFrame();
    void addAIUpdateTimeMs(double ms);
    void addClassicalPlanningTimeMs(double ms);
    void addFeatureExtractionTimeMs(double ms);
    void addPhysicsTimeMs(double ms);
    void addRenderingTimeMs(double ms);
    void recordDecision(bool accepted, double prediction_age_ms);
    void recordInferenceBatch(int batch_size, double infer_ms, double queue_delay_ms);
    void recordInferenceFailure();
    void endFrame(double total_frame_ms);

    bool exportReports(const std::string& execution_mode_str,
                       const std::string& device_str) const;

    bool isEnabled() const { return m_enabled.load(); }
};

} // namespace NeuralAI
} // namespace AnimalKart

#endif
