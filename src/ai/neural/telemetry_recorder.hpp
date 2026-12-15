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

#ifndef HEADER_ANIMALKART_TELEMETRY_RECORDER_HPP
#define HEADER_ANIMALKART_TELEMETRY_RECORDER_HPP

#include "ai/neural/neural_types.hpp"

#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <deque>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

namespace AnimalKart
{
namespace NeuralAI
{

class TelemetryRecorder
{
private:
    static constexpr size_t MAX_BUFFERED_RECORDS = 8192;

    std::string m_output_dir;
    std::string m_current_file_path;
    FILE*       m_fp;

    std::atomic<bool>     m_enabled;
    std::atomic<bool>     m_running;
    std::atomic<bool>     m_stop_requested;
    std::atomic<uint64_t> m_records_written;
    std::atomic<uint64_t> m_records_dropped;

    std::mutex                  m_queue_mutex;
    std::condition_variable     m_queue_cv;
    std::deque<TelemetryRecord> m_queue;
    std::thread                 m_writer_thread;

    void writerLoop();
    void flushBatch(std::vector<TelemetryRecord>& batch);
    void openRaceFile(const std::string& race_id);
    void closeRaceFile();

public:
    TelemetryRecorder();
    ~TelemetryRecorder();

    void initialize(bool enabled, const std::string& output_dir);
    void shutdown();

    void onRaceStart(const std::string& race_id);
    void onRaceEnd();

    // Nonblocking buffered enqueue; safe to call from main simulation thread.
    void enqueueRecord(const TelemetryRecord& rec);

    bool     isEnabled() const       { return m_enabled.load(); }
    uint64_t getRecordsWritten() const { return m_records_written.load(); }
    uint64_t getRecordsDropped() const { return m_records_dropped.load(); }
};

} // namespace NeuralAI
} // namespace AnimalKart

#endif
