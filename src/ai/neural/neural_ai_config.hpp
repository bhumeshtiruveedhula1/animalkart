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

#ifndef HEADER_ANIMALKART_NEURAL_AI_CONFIG_HPP
#define HEADER_ANIMALKART_NEURAL_AI_CONFIG_HPP

#include "ai/neural/neural_types.hpp"

#include <map>
#include <string>
#include <vector>

namespace AnimalKart
{
namespace NeuralAI
{

// Minimal recursive-descent JSON value used locally for config & model metadata
// so no external JSON third-party dependency is needed.
struct SimpleJsonValue
{
    enum Type { J_NULL, J_BOOL, J_NUMBER, J_STRING, J_ARRAY, J_OBJECT };

    Type type;
    bool bool_val;
    double number_val;
    std::string string_val;
    std::vector<SimpleJsonValue> array_val;
    std::map<std::string, SimpleJsonValue> object_val;

    SimpleJsonValue() : type(J_NULL), bool_val(false), number_val(0.0) {}

    bool hasKey(const std::string& k) const;
    const SimpleJsonValue* get(const std::string& k) const;
    bool getBool(const std::string& k, bool def) const;
    int getInt(const std::string& k, int def) const;
    double getDouble(const std::string& k, double def) const;
    std::string getString(const std::string& k, const std::string& def) const;
};

bool parseJsonString(const std::string& text, SimpleJsonValue* out_root, std::string* out_error);
bool parseJsonFile(const std::string& path, SimpleJsonValue* out_root, std::string* out_error);

class NeuralAIConfig
{
public:
    bool          enabled;
    ExecutionMode execution_mode;
    std::string   device;
    std::string   fallback_device;
    int           decision_frequency_hz;
    int           maximum_prediction_age_ms;
    int           maximum_pending_batches;
    bool          batch_inference;
    PrecisionMode precision;
    int           inference_threads;
    bool          telemetry_enabled;
    bool          profiling_enabled;
    bool          classical_fallback;

    int           scheduled_classical_interval_ticks;
    int           max_batch_size;
    std::string   model_cache_dir;
    std::string   telemetry_output_dir;
    std::string   profiler_output_dir;
    std::string   config_file_path;
    std::string   schema_file_path;
    std::string   racing_model_xml;
    std::string   soccer_model_xml;
    std::string   battle_model_xml;

    NeuralAIConfig();
    void resetDefaults();
    bool loadFromFile(const std::string& json_path);
    void applyCommandLineOverrides();

    int getDecisionIntervalMs() const;
    std::string getPrecisionString() const;
    static ExecutionMode parseExecutionMode(const std::string& mode_str);
    static PrecisionMode parsePrecisionMode(const std::string& prec_str);
};

} // namespace NeuralAI
} // namespace AnimalKart

#endif
