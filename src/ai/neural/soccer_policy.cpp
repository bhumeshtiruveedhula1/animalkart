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

#include "ai/neural/soccer_policy.hpp"

#include "ai/neural/feature_schema.hpp"
#include "ai/neural/inference_backend.hpp"
#include "io/file_manager.hpp"
#include "utils/log.hpp"

#include <cmath>

namespace AnimalKart
{
namespace NeuralAI
{

namespace PolicyUtil
{
bool loadModelMetadata(const std::string& model_xml_path,
                       const std::string& expected_model_id,
                       ModelMetadata* out_meta);
void applyMaskedSoftmaxPrediction(const OpponentSnapshot& snap,
                                  const float* nav_logits,
                                  float speed_pred,
                                  PolicyPrediction* out_pred);
}

SoccerPolicy::SoccerPolicy()
    : m_model_loaded(false)
{
}

bool SoccerPolicy::load(const std::string& model_xml_path, InferenceBackend* backend)
{
    unload();
    if (!backend || !backend->isAvailable() || model_xml_path.empty() ||
        !file_manager || !file_manager->fileExists(model_xml_path))
    {
        return false;
    }

    ModelMetadata meta;
    if (!PolicyUtil::loadModelMetadata(model_xml_path, "soccer_policy", &meta))
        return false;

    std::string selected_dev;
    if (!backend->loadPolicyModel(PolicyId::SOCCER, model_xml_path, meta, &selected_dev))
    {
        Log::warn("SoccerPolicy", "OpenVINO compilation failed: %s",
                  backend->getLastError().c_str());
        return false;
    }

    m_metadata = meta;
    m_model_xml_path = model_xml_path;
    m_selected_device = selected_dev;
    m_model_loaded = true;
    Log::info("SoccerPolicy", "Compiled %s on device %s (precision=%s).",
              model_xml_path.c_str(), selected_dev.c_str(), m_metadata.precision.c_str());
    return true;
}

void SoccerPolicy::unload()
{
    m_model_loaded = false;
    m_selected_device.clear();
}

void SoccerPolicy::normalizeFeatures(const std::array<float, AK_NUM_FEATURES>& raw,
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

void SoccerPolicy::decodePrediction(const OpponentSnapshot& snap,
                                    const float* nav_logits,
                                    float speed_pred,
                                    PolicyPrediction* out_pred)
{
    PolicyUtil::applyMaskedSoftmaxPrediction(snap, nav_logits, speed_pred, out_pred);
}

} // namespace NeuralAI
} // namespace AnimalKart
