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

#include "ai/neural/telemetry_recorder.hpp"

#include "io/file_manager.hpp"
#include "utils/file_utils.hpp"
#include "utils/log.hpp"

#include <chrono>
#include <cmath>
#include <iomanip>
#include <sstream>

namespace AnimalKart
{
namespace NeuralAI
{

namespace
{
std::string escapeJsonStr(const std::string& s)
{
    std::string out;
    out.reserve(s.size() + 8);
    for (char c : s)
    {
        switch (c)
        {
            case '"':  out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            default:   out.push_back(c); break;
        }
    }
    return out;
}

std::string serializeRecordJsonLine(const TelemetryRecord& r)
{
    std::ostringstream oss;
    oss << std::fixed << std::setprecision(6);
    oss << "{"
        << "\"race_id\":\"" << escapeJsonStr(r.race_id) << "\","
        << "\"race_generation\":" << r.race_generation << ","
        << "\"simulation_tick\":" << r.simulation_tick << ","
        << "\"kart_id\":" << r.kart_id << ","
        << "\"track_id\":\"" << escapeJsonStr(r.track_id) << "\","
        << "\"gameplay_mode\":\"" << escapeJsonStr(r.gameplay_mode) << "\","
        << "\"policy\":\"" << escapeJsonStr(r.policy_name) << "\","
        << "\"difficulty\":" << r.difficulty << ","
        << "\"schema_version\":" << r.schema_version << ","
        << "\"features\":[";
    for (int i = 0; i < AK_NUM_FEATURES; ++i)
    {
        if (i > 0) oss << ",";
        oss << (std::isfinite(r.features[i]) ? r.features[i] : 0.0f);
    }
    oss << "],\"candidates\":[";
    for (int c = 0; c < AK_NUM_CANDIDATES; ++c)
    {
        if (c > 0) oss << ",";
        const auto& cd = r.candidates[c];
        oss << "["
            << (std::isfinite(cd.local_x) ? cd.local_x : 0.0f) << ","
            << (std::isfinite(cd.local_z) ? cd.local_z : 0.0f) << ","
            << (std::isfinite(cd.cost_feature) ? cd.cost_feature : 1.0f) << ","
            << (cd.valid ? 1.0f : 0.0f)
            << "]";
    }
    oss << "],\"candidate_validity\":[";
    for (int c = 0; c < AK_NUM_CANDIDATES; ++c)
    {
        if (c > 0) oss << ",";
        oss << r.candidate_validity[c];
    }
    oss << "],"
        << "\"expert_nav_label\":" << r.expert_nav_label << ","
        << "\"expert_speed_target\":" << (std::isfinite(r.expert_speed_target) ? r.expert_speed_target : 1.0f) << ","
        << "\"expert_speed_valid\":" << (r.expert_speed_valid ? "true" : "false") << ","
        << "\"training_label_valid\":" << (r.training_label_valid ? "true" : "false")
        << "}\n";
    return oss.str();
}
} // anonymous namespace

TelemetryRecorder::TelemetryRecorder()
    : m_fp(nullptr),
      m_enabled(false),
      m_running(false),
      m_stop_requested(false),
      m_records_written(0),
      m_records_dropped(0)
{
}

TelemetryRecorder::~TelemetryRecorder()
{
    shutdown();
}

void TelemetryRecorder::initialize(bool enabled, const std::string& output_dir)
{
    shutdown();
    m_enabled.store(enabled);
    m_output_dir = output_dir;
    m_records_written.store(0);
    m_records_dropped.store(0);

    if (!enabled)
        return;

    if (file_manager && !m_output_dir.empty())
        file_manager->checkAndCreateDirectoryP(m_output_dir);

    m_stop_requested.store(false);
    m_running.store(true);
    m_writer_thread = std::thread(&TelemetryRecorder::writerLoop, this);
    Log::info("NeuralTelemetry", "Telemetry recorder enabled (output: %s).",
              m_output_dir.c_str());
}

void TelemetryRecorder::shutdown()
{
    if (m_running.load())
    {
        m_stop_requested.store(true);
        {
            std::lock_guard<std::mutex> lock(m_queue_mutex);
            m_queue_cv.notify_all();
        }
        if (m_writer_thread.joinable())
            m_writer_thread.join();
        m_running.store(false);
    }
    closeRaceFile();
    m_enabled.store(false);
}

void TelemetryRecorder::openRaceFile(const std::string& race_id)
{
    closeRaceFile();
    if (!m_enabled.load() || m_output_dir.empty())
        return;
    std::string safe_id = race_id;
    for (char& ch : safe_id)
    {
        if (ch == '/' || ch == '\\' || ch == ':' || ch == ' ')
            ch = '_';
    }
    m_current_file_path = m_output_dir + "/telemetry_" + safe_id + ".jsonl";
    m_fp = FileUtils::fopenU8Path(m_current_file_path, "wb");
    if (!m_fp)
    {
        Log::warn("NeuralTelemetry", "Unable to open telemetry output file: %s",
                  m_current_file_path.c_str());
    }
}

void TelemetryRecorder::closeRaceFile()
{
    if (m_fp)
    {
        std::fflush(m_fp);
        std::fclose(m_fp);
        m_fp = nullptr;
    }
    m_current_file_path.clear();
}

void TelemetryRecorder::onRaceStart(const std::string& race_id)
{
    if (!m_enabled.load())
        return;
    std::lock_guard<std::mutex> lock(m_queue_mutex);
    openRaceFile(race_id);
}

void TelemetryRecorder::onRaceEnd()
{
    if (!m_enabled.load())
        return;
    // Drain queue synchronously on race end transition so file is complete
    std::vector<TelemetryRecord> remaining;
    {
        std::lock_guard<std::mutex> lock(m_queue_mutex);
        while (!m_queue.empty())
        {
            remaining.push_back(m_queue.front());
            m_queue.pop_front();
        }
        flushBatch(remaining);
        closeRaceFile();
    }
}

void TelemetryRecorder::enqueueRecord(const TelemetryRecord& rec)
{
    if (!m_enabled.load() || !m_running.load())
        return;

    std::lock_guard<std::mutex> lock(m_queue_mutex);
    if (m_queue.size() >= MAX_BUFFERED_RECORDS)
    {
        m_records_dropped.fetch_add(1);
        return;
    }
    m_queue.push_back(rec);
    if (m_queue.size() >= 32)
        m_queue_cv.notify_one();
}

void TelemetryRecorder::flushBatch(std::vector<TelemetryRecord>& batch)
{
    if (!m_fp || batch.empty())
        return;
    std::string chunk;
    chunk.reserve(batch.size() * 768);
    for (const TelemetryRecord& r : batch)
        chunk += serializeRecordJsonLine(r);
    if (!chunk.empty())
    {
        std::fwrite(chunk.data(), 1, chunk.size(), m_fp);
        m_records_written.fetch_add(batch.size());
    }
}

void TelemetryRecorder::writerLoop()
{
    std::vector<TelemetryRecord> batch;
    batch.reserve(128);

    while (!m_stop_requested.load())
    {
        batch.clear();
        {
            std::unique_lock<std::mutex> lock(m_queue_mutex);
            m_queue_cv.wait_for(lock, std::chrono::milliseconds(200), [this]() {
                return m_stop_requested.load() || m_queue.size() >= 32;
            });
            while (!m_queue.empty() && batch.size() < 256)
            {
                batch.push_back(m_queue.front());
                m_queue.pop_front();
            }
            flushBatch(batch);
        }
    }

    // Final drain before exit
    batch.clear();
    std::lock_guard<std::mutex> lock(m_queue_mutex);
    while (!m_queue.empty())
    {
        batch.push_back(m_queue.front());
        m_queue.pop_front();
    }
    flushBatch(batch);
}

} // namespace NeuralAI
} // namespace AnimalKart
