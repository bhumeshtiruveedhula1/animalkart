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

#include "ai/neural/neural_ai_config.hpp"

#include "io/file_manager.hpp"
#include "utils/command_line.hpp"
#include "utils/file_utils.hpp"
#include "utils/log.hpp"

#include <algorithm>
#include <cctype>
#include <cstdio>
#include <cstdlib>
#include <sstream>

namespace AnimalKart
{
namespace NeuralAI
{

namespace
{
class JsonParser
{
private:
    const std::string& m_s;
    size_t m_pos;
    std::string m_err;

    void skipWs()
    {
        while (m_pos < m_s.size() && std::isspace(static_cast<unsigned char>(m_s[m_pos])))
            ++m_pos;
    }

    bool fail(const std::string& msg)
    {
        if (m_err.empty())
        {
            std::ostringstream oss;
            oss << msg << " at offset " << m_pos;
            m_err = oss.str();
        }
        return false;
    }

    bool parseStringRaw(std::string* out)
    {
        if (m_pos >= m_s.size() || m_s[m_pos] != '"')
            return fail("Expected '\"'");
        ++m_pos;
        out->clear();
        while (m_pos < m_s.size())
        {
            char c = m_s[m_pos++];
            if (c == '"')
                return true;
            if (c == '\\')
            {
                if (m_pos >= m_s.size())
                    return fail("Unterminated escape");
                char e = m_s[m_pos++];
                switch (e)
                {
                    case '"':  out->push_back('"'); break;
                    case '\\': out->push_back('\\'); break;
                    case '/':  out->push_back('/'); break;
                    case 'b':  out->push_back('\b'); break;
                    case 'f':  out->push_back('\f'); break;
                    case 'n':  out->push_back('\n'); break;
                    case 'r':  out->push_back('\r'); break;
                    case 't':  out->push_back('\t'); break;
                    case 'u':
                        if (m_pos + 4 > m_s.size())
                            return fail("Invalid unicode escape");
                        m_pos += 4;
                        out->push_back('?');
                        break;
                    default:
                        return fail("Unsupported escape character");
                }
            }
            else
            {
                out->push_back(c);
            }
        }
        return fail("Unterminated string");
    }

    bool parseNumber(SimpleJsonValue* out)
    {
        size_t start = m_pos;
        if (m_s[m_pos] == '-') ++m_pos;
        if (m_pos >= m_s.size() || !std::isdigit(static_cast<unsigned char>(m_s[m_pos])))
            return fail("Invalid number");
        while (m_pos < m_s.size() && std::isdigit(static_cast<unsigned char>(m_s[m_pos])))
            ++m_pos;
        if (m_pos < m_s.size() && m_s[m_pos] == '.')
        {
            ++m_pos;
            if (m_pos >= m_s.size() || !std::isdigit(static_cast<unsigned char>(m_s[m_pos])))
                return fail("Invalid fraction");
            while (m_pos < m_s.size() && std::isdigit(static_cast<unsigned char>(m_s[m_pos])))
                ++m_pos;
        }
        if (m_pos < m_s.size() && (m_s[m_pos] == 'e' || m_s[m_pos] == 'E'))
        {
            ++m_pos;
            if (m_pos < m_s.size() && (m_s[m_pos] == '+' || m_s[m_pos] == '-'))
                ++m_pos;
            if (m_pos >= m_s.size() || !std::isdigit(static_cast<unsigned char>(m_s[m_pos])))
                return fail("Invalid exponent");
            while (m_pos < m_s.size() && std::isdigit(static_cast<unsigned char>(m_s[m_pos])))
                ++m_pos;
        }
        std::string sub = m_s.substr(start, m_pos - start);
        char* endptr = nullptr;
        double v = std::strtod(sub.c_str(), &endptr);
        if (endptr == sub.c_str())
            return fail("Failed parsing number");
        out->type = SimpleJsonValue::J_NUMBER;
        out->number_val = v;
        return true;
    }

    bool parseArray(SimpleJsonValue* out)
    {
        ++m_pos; // '['
        out->type = SimpleJsonValue::J_ARRAY;
        out->array_val.clear();
        skipWs();
        if (m_pos < m_s.size() && m_s[m_pos] == ']')
        {
            ++m_pos;
            return true;
        }
        while (true)
        {
            SimpleJsonValue elem;
            if (!parseValue(&elem))
                return false;
            out->array_val.push_back(elem);
            skipWs();
            if (m_pos >= m_s.size())
                return fail("Unexpected EOF in array");
            if (m_s[m_pos] == ']')
            {
                ++m_pos;
                return true;
            }
            if (m_s[m_pos] != ',')
                return fail("Expected ',' or ']'");
            ++m_pos;
        }
    }

    bool parseObject(SimpleJsonValue* out)
    {
        ++m_pos; // '{'
        out->type = SimpleJsonValue::J_OBJECT;
        out->object_val.clear();
        skipWs();
        if (m_pos < m_s.size() && m_s[m_pos] == '}')
        {
            ++m_pos;
            return true;
        }
        while (true)
        {
            skipWs();
            std::string key;
            if (!parseStringRaw(&key))
                return false;
            skipWs();
            if (m_pos >= m_s.size() || m_s[m_pos] != ':')
                return fail("Expected ':'");
            ++m_pos;
            SimpleJsonValue val;
            if (!parseValue(&val))
                return false;
            out->object_val[key] = val;
            skipWs();
            if (m_pos >= m_s.size())
                return fail("Unexpected EOF in object");
            if (m_s[m_pos] == '}')
            {
                ++m_pos;
                return true;
            }
            if (m_s[m_pos] != ',')
                return fail("Expected ',' or '}'");
            ++m_pos;
        }
    }

public:
    explicit JsonParser(const std::string& s) : m_s(s), m_pos(0) {}

    bool parseValue(SimpleJsonValue* out)
    {
        skipWs();
        if (m_pos >= m_s.size())
            return fail("Unexpected EOF");
        char c = m_s[m_pos];
        if (c == '{') return parseObject(out);
        if (c == '[') return parseArray(out);
        if (c == '"')
        {
            out->type = SimpleJsonValue::J_STRING;
            return parseStringRaw(&out->string_val);
        }
        if (c == 't' && m_s.compare(m_pos, 4, "true") == 0)
        {
            out->type = SimpleJsonValue::J_BOOL;
            out->bool_val = true;
            m_pos += 4;
            return true;
        }
        if (c == 'f' && m_s.compare(m_pos, 5, "false") == 0)
        {
            out->type = SimpleJsonValue::J_BOOL;
            out->bool_val = false;
            m_pos += 5;
            return true;
        }
        if (c == 'n' && m_s.compare(m_pos, 4, "null") == 0)
        {
            out->type = SimpleJsonValue::J_NULL;
            m_pos += 4;
            return true;
        }
        if (c == '-' || std::isdigit(static_cast<unsigned char>(c)))
            return parseNumber(out);
        return fail("Unexpected token");
    }

    const std::string& error() const { return m_err; }
};

std::string toLowerCopy(std::string s)
{
    std::transform(s.begin(), s.end(), s.begin(),
                   [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    return s;
}
} // anonymous namespace

bool SimpleJsonValue::hasKey(const std::string& k) const
{
    return type == J_OBJECT && object_val.find(k) != object_val.end();
}

const SimpleJsonValue* SimpleJsonValue::get(const std::string& k) const
{
    if (type != J_OBJECT)
        return nullptr;
    auto it = object_val.find(k);
    return it == object_val.end() ? nullptr : &it->second;
}

bool SimpleJsonValue::getBool(const std::string& k, bool def) const
{
    const SimpleJsonValue* v = get(k);
    if (v && v->type == J_BOOL)
        return v->bool_val;
    return def;
}

int SimpleJsonValue::getInt(const std::string& k, int def) const
{
    const SimpleJsonValue* v = get(k);
    if (v && v->type == J_NUMBER)
        return static_cast<int>(v->number_val);
    return def;
}

double SimpleJsonValue::getDouble(const std::string& k, double def) const
{
    const SimpleJsonValue* v = get(k);
    if (v && v->type == J_NUMBER)
        return v->number_val;
    return def;
}

std::string SimpleJsonValue::getString(const std::string& k, const std::string& def) const
{
    const SimpleJsonValue* v = get(k);
    if (v && v->type == J_STRING)
        return v->string_val;
    return def;
}

bool parseJsonString(const std::string& text, SimpleJsonValue* out_root, std::string* out_error)
{
    JsonParser p(text);
    bool ok = p.parseValue(out_root);
    if (!ok && out_error)
        *out_error = p.error();
    return ok;
}

bool parseJsonFile(const std::string& path, SimpleJsonValue* out_root, std::string* out_error)
{
    FILE* fp = FileUtils::fopenU8Path(path, "rb");
    if (!fp)
    {
        if (out_error)
            *out_error = "Unable to open file: " + path;
        return false;
    }
    std::string content;
    char buf[4096];
    while (size_t n = std::fread(buf, 1, sizeof(buf), fp))
        content.append(buf, n);
    std::fclose(fp);
    return parseJsonString(content, out_root, out_error);
}

NeuralAIConfig::NeuralAIConfig()
{
    resetDefaults();
}

void NeuralAIConfig::resetDefaults()
{
    enabled = true;
    execution_mode = ExecutionMode::HYBRID_ASYNCHRONOUS;
    device = "CPU";
    fallback_device = "CPU";
    decision_frequency_hz = 20;
    maximum_prediction_age_ms = 100;
    maximum_pending_batches = 1;
    batch_inference = true;
    precision = PrecisionMode::FP32;
    inference_threads = 0; // 0 = OpenVINO runtime default
    telemetry_enabled = false;
    profiling_enabled = false;
    classical_fallback = true;

    scheduled_classical_interval_ticks = 4;
    max_batch_size = 32;
    model_cache_dir = "";
    telemetry_output_dir = "";
    profiler_output_dir = "";

    if (file_manager)
    {
        config_file_path  = file_manager->getAsset("ai/config.json");
        schema_file_path  = file_manager->getAsset("ai/feature_schema.json");
        racing_model_xml  = file_manager->getAsset("ai/models/racing_policy.xml");
        soccer_model_xml  = file_manager->getAsset("ai/models/soccer_policy.xml");
        battle_model_xml  = file_manager->getAsset("ai/models/battle_policy.xml");
        telemetry_output_dir = file_manager->getUserConfigFile("neural_telemetry");
        profiler_output_dir  = file_manager->getUserConfigFile("neural_profiles");
        model_cache_dir      = file_manager->getUserConfigFile("openvino_cache");
    }
}

ExecutionMode NeuralAIConfig::parseExecutionMode(const std::string& mode_str)
{
    std::string m = toLowerCopy(mode_str);
    if (m == "classical")            return ExecutionMode::CLASSICAL;
    if (m == "classical_scheduled")  return ExecutionMode::CLASSICAL_SCHEDULED;
    if (m == "shadow")               return ExecutionMode::SHADOW;
    if (m == "neural_synchronous" || m == "neural_sync")
        return ExecutionMode::NEURAL_SYNCHRONOUS;
    if (m == "hybrid_async" || m == "hybrid_asynchronous")
        return ExecutionMode::HYBRID_ASYNCHRONOUS;
    return ExecutionMode::CLASSICAL;
}

PrecisionMode NeuralAIConfig::parsePrecisionMode(const std::string& prec_str)
{
    std::string p = toLowerCopy(prec_str);
    if (p == "fp16") return PrecisionMode::FP16;
    if (p == "int8") return PrecisionMode::INT8;
    return PrecisionMode::FP32;
}

bool NeuralAIConfig::loadFromFile(const std::string& json_path)
{
    if (json_path.empty() || !file_manager || !file_manager->fileExists(json_path))
    {
        Log::info("NeuralAIConfig",
                  "Config file not found (%s); using built-in defaults.",
                  json_path.empty() ? "<empty>" : json_path.c_str());
        return false;
    }

    SimpleJsonValue root;
    std::string err;
    if (!parseJsonFile(json_path, &root, &err) || root.type != SimpleJsonValue::J_OBJECT)
    {
        Log::warn("NeuralAIConfig", "Failed parsing %s (%s); reverting to classical fallback.",
                  json_path.c_str(), err.c_str());
        enabled = false;
        execution_mode = ExecutionMode::CLASSICAL;
        return false;
    }

    enabled = root.getBool("enabled", enabled);
    if (root.hasKey("execution_mode"))
        execution_mode = parseExecutionMode(root.getString("execution_mode", "hybrid_async"));
    device = root.getString("device", device);
    fallback_device = root.getString("fallback_device", fallback_device);

    int freq = root.getInt("decision_frequency_hz", decision_frequency_hz);
    decision_frequency_hz = std::max(5, std::min(60, freq));

    int max_age = root.getInt("maximum_prediction_age_ms", maximum_prediction_age_ms);
    maximum_prediction_age_ms = std::max(20, std::min(1000, max_age));

    int max_pending = root.getInt("maximum_pending_batches", maximum_pending_batches);
    maximum_pending_batches = std::max(1, std::min(4, max_pending));

    batch_inference = root.getBool("batch_inference", batch_inference);
    if (root.hasKey("precision"))
        precision = parsePrecisionMode(root.getString("precision", "FP32"));

    inference_threads = std::max(0, root.getInt("inference_threads", inference_threads));
    telemetry_enabled = root.getBool("telemetry_enabled", telemetry_enabled);
    profiling_enabled = root.getBool("profiling_enabled", profiling_enabled);
    classical_fallback = root.getBool("classical_fallback", classical_fallback);

    scheduled_classical_interval_ticks = std::max(
        1, root.getInt("scheduled_classical_interval_ticks", scheduled_classical_interval_ticks));
    max_batch_size = std::max(1, std::min(64, root.getInt("max_batch_size", max_batch_size)));

    if (root.hasKey("model_cache_dir") && !root.getString("model_cache_dir", "").empty())
        model_cache_dir = root.getString("model_cache_dir", model_cache_dir);
    if (root.hasKey("telemetry_output_dir") && !root.getString("telemetry_output_dir", "").empty())
        telemetry_output_dir = root.getString("telemetry_output_dir", telemetry_output_dir);
    if (root.hasKey("profiler_output_dir") && !root.getString("profiler_output_dir", "").empty())
        profiler_output_dir = root.getString("profiler_output_dir", profiler_output_dir);

    config_file_path = json_path;
    return true;
}

void NeuralAIConfig::applyCommandLineOverrides()
{
    std::string s;
    if (CommandLine::has("--neural-ai-config", &s))
        loadFromFile(s);

    if (CommandLine::has("--neural-ai-mode", &s))
    {
        execution_mode = parseExecutionMode(s);
        if (execution_mode == ExecutionMode::CLASSICAL)
            enabled = false;
        else
            enabled = true;
    }

    if (CommandLine::has("--neural-ai-device", &s))
        device = s;

    int hz = 0;
    if (CommandLine::has("--neural-ai-hz", &hz))
        decision_frequency_hz = std::max(5, std::min(60, hz));

    if (CommandLine::has("--neural-ai-telemetry"))
        telemetry_enabled = true;

    if (CommandLine::has("--neural-ai-profile"))
        profiling_enabled = true;
}

int NeuralAIConfig::getDecisionIntervalMs() const
{
    int hz = std::max(1, decision_frequency_hz);
    return 1000 / hz;
}

std::string NeuralAIConfig::getPrecisionString() const
{
    switch (precision)
    {
        case PrecisionMode::FP16: return "FP16";
        case PrecisionMode::INT8: return "INT8";
        default:                  return "FP32";
    }
}

} // namespace NeuralAI
} // namespace AnimalKart
