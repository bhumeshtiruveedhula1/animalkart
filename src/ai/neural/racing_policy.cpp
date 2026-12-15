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

#include "ai/neural/racing_policy.hpp"

#include "ai/neural/feature_schema.hpp"
#include "ai/neural/inference_backend.hpp"
#include "ai/neural/neural_ai_config.hpp"
#include "io/file_manager.hpp"
#include "utils/log.hpp"

#include <algorithm>
#include <cmath>
#include <limits>

namespace AnimalKart
{
namespace NeuralAI
{

namespace PolicyUtil
{

static std::string deriveMetadataPath(const std::string& model_xml_path)
{
    const size_t dot = model_xml_path.rfind('.');
    if (dot == std::string::npos)
        return model_xml_path + "_metadata.json";
    return model_xml_path.substr(0, dot) + "_metadata.json";
}

bool loadModelMetadata(const std::string& model_xml_path,
                       const std::string& expected_model_id,
                       ModelMetadata* out_meta)
{
    if (!out_meta)
        return false;
    *out_meta = ModelMetadata();
    out_meta->model_id = expected_model_id;

    const std::string meta_path = deriveMetadataPath(model_xml_path);
    if (!file_manager || !file_manager->fileExists(meta_path))
    {
        Log::info("NeuralPolicy", "Model metadata not found (%s).", meta_path.c_str());
        return false;
    }

    SimpleJsonValue root;
    std::string err;
    if (!parseJsonFile(meta_path, &root, &err) || root.type != SimpleJsonValue::J_OBJECT)
    {
        Log::warn("NeuralPolicy", "Failed parsing metadata %s: %s",
                  meta_path.c_str(), err.c_str());
        return false;
    }

    out_meta->model_id               = root.getString("model_id", expected_model_id);
    out_meta->model_version          = root.getString("model_version", "1.0");
    out_meta->feature_schema_version = root.getInt("feature_schema_version", 0);
    out_meta->input_tensor_name      = root.getString("input_tensor_name", "features");
    out_meta->nav_output_tensor_name = root.getString("nav_output_tensor_name", "nav_logits");
    out_meta->speed_output_tensor_name = root.getString("speed_output_tensor_name", "speed_pred");
    out_meta->input_feature_dim      = root.getInt("input_feature_dim", AK_NUM_FEATURES);
    out_meta->nav_output_dim         = root.getInt("nav_output_dim", AK_NUM_NAV_CLASSES);
    out_meta->speed_output_dim       = root.getInt("speed_output_dim", 1);
    out_meta->checksum_sha256        = root.getString("checksum_sha256", "");
    out_meta->precision              = root.getString("precision", "FP32");

    if (out_meta->feature_schema_version != AK_FEATURE_SCHEMA_VERSION ||
        out_meta->input_feature_dim != AK_NUM_FEATURES ||
        out_meta->nav_output_dim != AK_NUM_NAV_CLASSES)
    {
        Log::warn("NeuralPolicy",
                  "Schema/tensor mismatch in %s (schema=%d expected=%d, feat=%d, nav=%d).",
                  meta_path.c_str(),
                  out_meta->feature_schema_version,
                  AK_FEATURE_SCHEMA_VERSION,
                  out_meta->input_feature_dim,
                  out_meta->nav_output_dim);
        return false;
    }

    const SimpleJsonValue* mean_arr = root.get("feature_mean");
    const SimpleJsonValue* std_arr  = root.get("feature_std");
    if (mean_arr && std_arr &&
        mean_arr->type == SimpleJsonValue::J_ARRAY &&
        std_arr->type == SimpleJsonValue::J_ARRAY &&
        mean_arr->array_val.size() == AK_NUM_FEATURES &&
        std_arr->array_val.size() == AK_NUM_FEATURES)
    {
        bool finite_ok = true;
        for (int i = 0; i < AK_NUM_FEATURES; ++i)
        {
            float m = static_cast<float>(mean_arr->array_val[i].number_val);
            float s = static_cast<float>(std_arr->array_val[i].number_val);
            if (!std::isfinite(m) || !std::isfinite(s) || std::fabs(s) < 1e-6f)
            {
                finite_ok = false;
                break;
            }
            out_meta->feature_mean[i] = m;
            out_meta->feature_std[i]  = s;
        }
        out_meta->has_normalization = finite_ok;
    }

    out_meta->valid = true;
    return true;
}

void applyMaskedSoftmaxPrediction(const OpponentSnapshot& snap,
                                  const float* nav_logits,
                                  float speed_pred,
                                  PolicyPrediction* out_pred)
{
    if (!out_pred || !nav_logits)
        return;

    for (int i = 0; i < AK_NUM_NAV_CLASSES; ++i)
        out_pred->nav_logits[i] = nav_logits[i];

    // Check finite outputs first
    for (int i = 0; i < AK_NUM_NAV_CLASSES; ++i)
    {
        if (!std::isfinite(nav_logits[i]))
        {
            out_pred->has_valid_prediction = false;
            out_pred->selected_class = AK_CLASSICAL_FALLBACK_CLASS;
            return;
        }
    }

    // Mask out invalid navigation candidates before computing probabilities & argmax
    float masked[AK_NUM_NAV_CLASSES];
    float max_logit = -std::numeric_limits<float>::max();
    for (int i = 0; i < AK_NUM_CANDIDATES; ++i)
    {
        const bool ok = snap.candidates[i].valid && snap.candidate_mask[i] > 0.5f;
        masked[i] = ok ? nav_logits[i] : -1e9f;
        if (ok && masked[i] > max_logit)
            max_logit = masked[i];
    }
    masked[AK_CLASSICAL_FALLBACK_CLASS] = nav_logits[AK_CLASSICAL_FALLBACK_CLASS];
    if (masked[AK_CLASSICAL_FALLBACK_CLASS] > max_logit)
        max_logit = masked[AK_CLASSICAL_FALLBACK_CLASS];

    float sum_exp = 0.0f;
    float probs[AK_NUM_NAV_CLASSES];
    for (int i = 0; i < AK_NUM_NAV_CLASSES; ++i)
    {
        probs[i] = (masked[i] <= -1e8f) ? 0.0f : std::exp(masked[i] - max_logit);
        sum_exp += probs[i];
    }

    int best_cls = AK_CLASSICAL_FALLBACK_CLASS;
    float best_p = -1.0f;
    for (int i = 0; i < AK_NUM_NAV_CLASSES; ++i)
    {
        float p = (sum_exp > 0.0f) ? (probs[i] / sum_exp) : 0.0f;
        if (i < AK_NUM_CANDIDATES && (!snap.candidates[i].valid || snap.candidate_mask[i] <= 0.5f))
            continue;
        if (p > best_p)
        {
            best_p = p;
            best_cls = i;
        }
    }

    out_pred->selected_class = best_cls;
    out_pred->selected_confidence = std::max(0.0f, std::min(1.0f, best_p));
    out_pred->normalized_target_speed = std::isfinite(speed_pred)
        ? std::max(0.25f, std::min(1.25f, speed_pred))
        : 1.0f;
    out_pred->has_valid_prediction = true;
}

} // namespace PolicyUtil

RacingPolicy::RacingPolicy()
    : m_model_loaded(false)
{
}

bool RacingPolicy::load(const std::string& model_xml_path, InferenceBackend* backend)
{
    unload();
    if (!backend || !backend->isAvailable() || model_xml_path.empty() ||
        !file_manager || !file_manager->fileExists(model_xml_path))
    {
        return false;
    }

    ModelMetadata meta;
    if (!PolicyUtil::loadModelMetadata(model_xml_path, "racing_policy", &meta))
        return false;

    std::string selected_dev;
    if (!backend->loadPolicyModel(PolicyId::RACING, model_xml_path, meta, &selected_dev))
    {
        Log::warn("RacingPolicy", "OpenVINO compilation failed: %s",
                  backend->getLastError().c_str());
        return false;
    }

    m_metadata = meta;
    m_model_xml_path = model_xml_path;
    m_selected_device = selected_dev;
    m_model_loaded = true;
    Log::info("RacingPolicy", "Compiled %s on device %s (precision=%s).",
              model_xml_path.c_str(), selected_dev.c_str(), m_metadata.precision.c_str());
    return true;
}

void RacingPolicy::unload()
{
    m_model_loaded = false;
    m_selected_device.clear();
}

void RacingPolicy::normalizeFeatures(const std::array<float, AK_NUM_FEATURES>& raw,
                                     float* out_normalized) const
{
    if (!out_normalized)
        return;
    for (int i = 0; i < AK_NUM_FEATURES; ++i)
    {
        float v = raw[i];
        if (!std::isfinite(v))
            v = 0.0f;
        if (m_metadata.has_normalization)
            v = (v - m_metadata.feature_mean[i]) / m_metadata.feature_std[i];
        out_normalized[i] = FeatureSchema::clampFloat(v, -10.0f, 10.0f);
    }
}

void RacingPolicy::decodePrediction(const OpponentSnapshot& snap,
                                    const float* nav_logits,
                                    float speed_pred,
                                    PolicyPrediction* out_pred)
{
    PolicyUtil::applyMaskedSoftmaxPrediction(snap, nav_logits, speed_pred, out_pred);
}

} // namespace NeuralAI
} // namespace AnimalKart
