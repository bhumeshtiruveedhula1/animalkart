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

#include "ai/neural/neural_ai_profiler.hpp"

#include "io/file_manager.hpp"
#include "utils/file_utils.hpp"
#include "utils/log.hpp"

#include <algorithm>
#include <cstdio>
#include <iomanip>
#include <numeric>
#include <sstream>

namespace AnimalKart
{
namespace NeuralAI
{

namespace
{
double computePercentile(std::vector<double> vals, double pct)
{
    if (vals.empty())
        return 0.0;
    std::sort(vals.begin(), vals.end());
    double idx = pct * static_cast<double>(vals.size() - 1);
    size_t lo = static_cast<size_t>(idx);
    size_t hi = std::min(vals.size() - 1, lo + 1);
    double frac = idx - static_cast<double>(lo);
    return vals[lo] * (1.0 - frac) + vals[hi] * frac;
}
} // anonymous namespace

NeuralAIProfiler::NeuralAIProfiler()
    : m_enabled(false),
      m_frame_counter(0),
      m_cur_ai_update_ms(0.0),
      m_cur_classical_ms(0.0),
      m_cur_extraction_ms(0.0),
      m_cur_physics_ms(0.0),
      m_cur_render_ms(0.0),
      m_cur_pred_age_sum_ms(0.0),
      m_cur_pred_age_count(0),
      m_cur_active_opponents(0),
      m_last_infer_latency_ms(0.0),
      m_last_queue_delay_ms(0.0),
      m_last_completion_ms(0.0),
      m_last_batch_size(0),
      m_total_decisions(0),
      m_total_fallbacks(0),
      m_total_infer_failures(0),
      m_total_infer_batches(0)
{
}

void NeuralAIProfiler::initialize(bool enabled, const std::string& output_dir)
{
    std::lock_guard<std::mutex> lock(m_mutex);
    m_enabled.store(enabled);
    m_output_dir = output_dir;
    if (enabled && file_manager && !m_output_dir.empty())
        file_manager->checkAndCreateDirectoryP(m_output_dir);
    m_samples.reserve(16384);
}

void NeuralAIProfiler::resetRace(const std::string& session_tag)
{
    std::lock_guard<std::mutex> lock(m_mutex);
    m_session_tag = session_tag;
    for (char& ch : m_session_tag)
    {
        if (ch == '/' || ch == '\\' || ch == ':' || ch == ' ')
            ch = '_';
    }
    m_samples.clear();
    m_infer_latencies_ms.clear();
    m_frame_counter = 0;
    m_cur_ai_update_ms = 0.0;
    m_cur_classical_ms = 0.0;
    m_cur_extraction_ms = 0.0;
    m_cur_physics_ms = 0.0;
    m_cur_render_ms = 0.0;
    m_cur_pred_age_sum_ms = 0.0;
    m_cur_pred_age_count = 0;
    m_cur_active_opponents = 0;
    m_last_infer_latency_ms = 0.0;
    m_last_queue_delay_ms = 0.0;
    m_last_completion_ms = 0.0;
    m_last_batch_size = 0;
    m_total_decisions = 0;
    m_total_fallbacks = 0;
    m_total_infer_failures = 0;
    m_total_infer_batches = 0;
}

void NeuralAIProfiler::beginFrame()
{
    if (!m_enabled.load())
        return;
    std::lock_guard<std::mutex> lock(m_mutex);
    m_cur_ai_update_ms = 0.0;
    m_cur_classical_ms = 0.0;
    m_cur_extraction_ms = 0.0;
    m_cur_physics_ms = 0.0;
    m_cur_render_ms = 0.0;
    m_cur_pred_age_sum_ms = 0.0;
    m_cur_pred_age_count = 0;
    m_cur_active_opponents = 0;
}

void NeuralAIProfiler::addAIUpdateTimeMs(double ms)
{
    if (!m_enabled.load()) return;
    std::lock_guard<std::mutex> lock(m_mutex);
    m_cur_ai_update_ms += ms;
}

void NeuralAIProfiler::addClassicalPlanningTimeMs(double ms)
{
    if (!m_enabled.load()) return;
    std::lock_guard<std::mutex> lock(m_mutex);
    m_cur_classical_ms += ms;
}

void NeuralAIProfiler::addFeatureExtractionTimeMs(double ms)
{
    if (!m_enabled.load()) return;
    std::lock_guard<std::mutex> lock(m_mutex);
    m_cur_extraction_ms += ms;
}

void NeuralAIProfiler::addPhysicsTimeMs(double ms)
{
    if (!m_enabled.load()) return;
    std::lock_guard<std::mutex> lock(m_mutex);
    m_cur_physics_ms += ms;
}

void NeuralAIProfiler::addRenderingTimeMs(double ms)
{
    if (!m_enabled.load()) return;
    std::lock_guard<std::mutex> lock(m_mutex);
    m_cur_render_ms += ms;
}

void NeuralAIProfiler::recordDecision(bool accepted, double prediction_age_ms)
{
    if (!m_enabled.load()) return;
    std::lock_guard<std::mutex> lock(m_mutex);
    ++m_cur_active_opponents;
    ++m_total_decisions;
    if (!accepted)
        ++m_total_fallbacks;
    if (prediction_age_ms > 0.0)
    {
        m_cur_pred_age_sum_ms += prediction_age_ms;
        ++m_cur_pred_age_count;
    }
}

void NeuralAIProfiler::recordInferenceBatch(int batch_size, double infer_ms, double queue_delay_ms)
{
    if (!m_enabled.load()) return;
    std::lock_guard<std::mutex> lock(m_mutex);
    m_last_batch_size       = batch_size;
    m_last_infer_latency_ms = infer_ms;
    m_last_queue_delay_ms   = queue_delay_ms;
    m_last_completion_ms    = infer_ms + queue_delay_ms;
    ++m_total_infer_batches;
    if (m_infer_latencies_ms.size() < 65536)
        m_infer_latencies_ms.push_back(infer_ms);
}

void NeuralAIProfiler::recordInferenceFailure()
{
    if (!m_enabled.load()) return;
    std::lock_guard<std::mutex> lock(m_mutex);
    ++m_total_infer_failures;
}

void NeuralAIProfiler::endFrame(double total_frame_ms)
{
    if (!m_enabled.load())
        return;
    std::lock_guard<std::mutex> lock(m_mutex);
    if (m_samples.size() >= 100000)
        return;

    FrameProfilerSample s;
    s.frame_index               = ++m_frame_counter;
    s.total_frame_ms            = total_frame_ms;
    s.main_thread_ai_ms         = m_cur_ai_update_ms;
    s.classical_planning_ms     = m_cur_classical_ms;
    s.feature_extraction_ms     = m_cur_extraction_ms;
    s.physics_ms                = m_cur_physics_ms;
    s.rendering_ms              = m_cur_render_ms;
    s.last_inference_latency_ms = m_last_infer_latency_ms;
    s.last_queue_delay_ms       = m_last_queue_delay_ms;
    s.last_completion_ms        = m_last_completion_ms;
    s.avg_prediction_age_ms     = m_cur_pred_age_count > 0
        ? (m_cur_pred_age_sum_ms / m_cur_pred_age_count) : 0.0;
    s.active_opponent_count     = m_cur_active_opponents;
    s.last_batch_size           = m_last_batch_size;
    s.fallback_events           = m_total_fallbacks;
    s.inference_failures        = m_total_infer_failures;
    m_samples.push_back(s);
}

bool NeuralAIProfiler::exportReports(const std::string& execution_mode_str,
                                     const std::string& device_str) const
{
    if (!m_enabled.load() || m_output_dir.empty())
        return false;

    std::vector<FrameProfilerSample> samples_copy;
    std::vector<double> infer_copy;
    uint64_t total_dec = 0, total_fb = 0, total_fail = 0;
    std::string tag;

    {
        std::lock_guard<std::mutex> lock(m_mutex);
        if (m_samples.empty())
            return false;
        samples_copy = m_samples;
        infer_copy = m_infer_latencies_ms;
        total_dec = m_total_decisions;
        total_fb = m_total_fallbacks;
        total_fail = m_total_infer_failures;
        tag = m_session_tag.empty() ? "session" : m_session_tag;
    }

    const std::string csv_path  = m_output_dir + "/profile_" + tag + ".csv";
    const std::string json_path = m_output_dir + "/summary_" + tag + ".json";

    FILE* fp_csv = FileUtils::fopenU8Path(csv_path, "wb");
    if (fp_csv)
    {
        std::ostringstream hdr;
        hdr << "frame_index,total_frame_ms,ai_update_ms,main_thread_ai_ms,classical_planning_ms,"
            << "feature_extraction_ms,inference_queue_delay_ms,openvino_inference_latency_ms,"
            << "inference_completion_ms,physics_ms,rendering_ms,active_opponents,"
            << "batch_size,prediction_age_ms,fallback_count,inference_failures\n";
        const std::string h = hdr.str();
        std::fwrite(h.data(), 1, h.size(), fp_csv);

        std::ostringstream row;
        row << std::fixed << std::setprecision(4);
        for (const FrameProfilerSample& s : samples_copy)
        {
            row << s.frame_index << ","
                << s.total_frame_ms << ","
                << s.main_thread_ai_ms << ","
                << s.main_thread_ai_ms << ","
                << s.classical_planning_ms << ","
                << s.feature_extraction_ms << ","
                << s.last_queue_delay_ms << ","
                << s.last_inference_latency_ms << ","
                << s.last_completion_ms << ","
                << s.physics_ms << ","
                << s.rendering_ms << ","
                << s.active_opponent_count << ","
                << s.last_batch_size << ","
                << s.avg_prediction_age_ms << ","
                << s.fallback_events << ","
                << s.inference_failures << "\n";
        }
        const std::string rstr = row.str();
        std::fwrite(rstr.data(), 1, rstr.size(), fp_csv);
        std::fclose(fp_csv);
    }

    std::vector<double> fts;
    fts.reserve(samples_copy.size());
    double ai_sum = 0.0;
    for (const auto& s : samples_copy)
    {
        if (s.total_frame_ms > 0.0)
            fts.push_back(s.total_frame_ms);
        ai_sum += s.main_thread_ai_ms;
    }

    double avg_ft = fts.empty() ? 0.0
        : std::accumulate(fts.begin(), fts.end(), 0.0) / static_cast<double>(fts.size());
    double avg_fps = avg_ft > 0.0 ? 1000.0 / avg_ft : 0.0;
    double p50_ft = computePercentile(fts, 0.50);
    double p95_ft = computePercentile(fts, 0.95);
    double p99_ft = computePercentile(fts, 0.99);
    double one_pct_low_fps = p99_ft > 0.0 ? 1000.0 / p99_ft : 0.0;

    double avg_inf = infer_copy.empty() ? 0.0
        : std::accumulate(infer_copy.begin(), infer_copy.end(), 0.0) / static_cast<double>(infer_copy.size());
    double p95_inf = computePercentile(infer_copy, 0.95);
    double avg_ai = ai_sum / static_cast<double>(samples_copy.size());
    double fb_pct = total_dec > 0
        ? (100.0 * static_cast<double>(total_fb) / static_cast<double>(total_dec))
        : 0.0;

    FILE* fp_json = FileUtils::fopenU8Path(json_path, "wb");
    if (fp_json)
    {
        std::ostringstream j;
        j << std::fixed << std::setprecision(4)
          << "{\n"
          << "  \"execution_mode\": \"" << execution_mode_str << "\",\n"
          << "  \"device\": \"" << device_str << "\",\n"
          << "  \"frame_count\": " << samples_copy.size() << ",\n"
          << "  \"avg_fps\": " << avg_fps << ",\n"
          << "  \"avg_frame_time_ms\": " << avg_ft << ",\n"
          << "  \"p50_frame_time_ms\": " << p50_ft << ",\n"
          << "  \"p95_frame_time_ms\": " << p95_ft << ",\n"
          << "  \"p99_frame_time_ms\": " << p99_ft << ",\n"
          << "  \"one_percent_low_fps\": " << one_pct_low_fps << ",\n"
          << "  \"avg_inference_latency_ms\": " << avg_inf << ",\n"
          << "  \"p95_inference_latency_ms\": " << p95_inf << ",\n"
          << "  \"avg_main_thread_ai_cost_ms\": " << avg_ai << ",\n"
          << "  \"total_decisions\": " << total_dec << ",\n"
          << "  \"fallback_count\": " << total_fb << ",\n"
          << "  \"fallback_percentage\": " << fb_pct << ",\n"
          << "  \"inference_failure_count\": " << total_fail << "\n"
          << "}\n";
        const std::string js = j.str();
        std::fwrite(js.data(), 1, js.size(), fp_json);
        std::fclose(fp_json);
    }

    Log::info("NeuralProfiler", "Exported profile CSV (%s) and JSON summary (%s).",
              csv_path.c_str(), json_path.c_str());
    return true;
}

} // namespace NeuralAI
} // namespace AnimalKart
