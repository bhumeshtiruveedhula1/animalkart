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

#ifndef HEADER_ANIMALKART_INFERENCE_BACKEND_HPP
#define HEADER_ANIMALKART_INFERENCE_BACKEND_HPP

#include "ai/neural/neural_types.hpp"

#include <string>
#include <vector>

namespace AnimalKart
{
namespace NeuralAI
{

class InferenceBackend
{
public:
    virtual ~InferenceBackend() {}

    virtual bool initialize(const std::string& preferred_device,
                            const std::string& fallback_device,
                            const std::string& precision_hint,
                            int inference_threads,
                            const std::string& cache_dir) = 0;

    virtual void shutdown() = 0;

    virtual bool isAvailable() const = 0;

    virtual std::vector<std::string> getAvailableDevices() const = 0;

    virtual bool loadPolicyModel(PolicyId policy_id,
                                 const std::string& model_xml_path,
                                 const ModelMetadata& metadata,
                                 std::string* out_selected_device) = 0;

    virtual bool isPolicyLoaded(PolicyId policy_id) const = 0;

    virtual std::string getPolicyDevice(PolicyId policy_id) const = 0;

    // Batched synchronous inference call (executed inside InferenceScheduler worker thread
    // for async mode, or directly in NEURAL_SYNCHRONOUS mode).
    // input_features: contiguous row-major [batch_size * AK_NUM_FEATURES].
    // out_nav_logits: contiguous row-major [batch_size * AK_NUM_NAV_CLASSES].
    // out_speed_preds: contiguous [batch_size].
    virtual bool inferBatch(PolicyId policy_id,
                            int batch_size,
                            const float* input_features,
                            float* out_nav_logits,
                            float* out_speed_preds,
                            double* out_inference_ms) = 0;

    virtual std::string getLastError() const = 0;
};

} // namespace NeuralAI
} // namespace AnimalKart

#endif
