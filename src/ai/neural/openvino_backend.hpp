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

#ifndef HEADER_ANIMALKART_OPENVINO_BACKEND_HPP
#define HEADER_ANIMALKART_OPENVINO_BACKEND_HPP

#include "ai/neural/inference_backend.hpp"
#include "ai/neural/neural_types.hpp"

#include <cstdint>
#include <mutex>
#include <string>
#include <vector>

// ---------------------------------------------------------------------------
// Versioned C ABI across animalkart_openvino.dll <-> animalkart.exe boundary.
// Passing strictly C types prevents CRT heap / ABI mismatch issues and lets the
// main executable fall back to classical AI cleanly when OpenVINO DLLs are
// absent at process startup.
// ---------------------------------------------------------------------------
#ifdef _WIN32
#  ifdef AK_OV_EXPORTS
#    define AK_OV_EXPORT __declspec(dllexport)
#  else
#    define AK_OV_EXPORT __declspec(dllimport)
#  endif
#  define AK_OV_CALL __cdecl
#else
#  define AK_OV_EXPORT __attribute__((visibility("default")))
#  define AK_OV_CALL
#endif

#define AK_OV_ABI_VERSION 1u

extern "C"
{

typedef struct AKOvHandleOpaque AKOvHandleOpaque;

typedef struct AKOvModelSpec
{
    int         policy_id;
    const char* model_xml_path;
    const char* input_name;
    const char* nav_output_name;
    const char* speed_output_name;
    int         feature_dim;
    int         nav_classes;
} AKOvModelSpec;

typedef struct AKOvApiTable
{
    uint32_t abi_version;

    AKOvHandleOpaque* (AK_OV_CALL *create_context)(
        const char* preferred_device,
        const char* fallback_device,
        const char* precision_hint,
        int inference_threads,
        const char* cache_dir,
        char* err_buf,
        int err_buf_len);

    void (AK_OV_CALL *destroy_context)(AKOvHandleOpaque* ctx);

    int (AK_OV_CALL *get_available_devices)(
        AKOvHandleOpaque* ctx,
        char* out_csv_buf,
        int out_csv_buf_len);

    int (AK_OV_CALL *compile_policy)(
        AKOvHandleOpaque* ctx,
        const AKOvModelSpec* spec,
        char* out_device_buf,
        int out_device_buf_len,
        char* err_buf,
        int err_buf_len);

    int (AK_OV_CALL *is_policy_ready)(AKOvHandleOpaque* ctx, int policy_id);

    int (AK_OV_CALL *infer_batch)(
        AKOvHandleOpaque* ctx,
        int policy_id,
        int batch_size,
        const float* input_features,
        float* out_nav_logits,
        float* out_speed_preds,
        double* out_inference_ms,
        char* err_buf,
        int err_buf_len);
} AKOvApiTable;

typedef int (AK_OV_CALL *PFN_ak_ov_get_api)(uint32_t expected_abi_version,
                                              AKOvApiTable* out_table);

#ifdef ENABLE_OPENVINO_AI
AK_OV_EXPORT int AK_OV_CALL ak_ov_get_api(uint32_t expected_abi_version,
                                          AKOvApiTable* out_table);
#endif

} // extern "C"

namespace AnimalKart
{
namespace NeuralAI
{

class DynamicOpenVINOBackend : public InferenceBackend
{
private:
    void*             m_dll_handle;
    AKOvApiTable      m_api;
    AKOvHandleOpaque* m_ctx;
    bool              m_available;
    mutable std::mutex m_mutex;
    std::string       m_last_error;
    std::string       m_policy_devices[static_cast<int>(PolicyId::COUNT)];
    std::vector<std::string> m_devices;

    bool loadBackendLibrary();
    void unloadBackendLibrary();

public:
    DynamicOpenVINOBackend();
    virtual ~DynamicOpenVINOBackend();

    virtual bool initialize(const std::string& preferred_device,
                            const std::string& fallback_device,
                            const std::string& precision_hint,
                            int inference_threads,
                            const std::string& cache_dir) override;

    virtual void shutdown() override;

    virtual bool isAvailable() const override { return m_available; }

    virtual std::vector<std::string> getAvailableDevices() const override;

    virtual bool loadPolicyModel(PolicyId policy_id,
                                 const std::string& model_xml_path,
                                 const ModelMetadata& metadata,
                                 std::string* out_selected_device) override;

    virtual bool isPolicyLoaded(PolicyId policy_id) const override;

    virtual std::string getPolicyDevice(PolicyId policy_id) const override;

    virtual bool inferBatch(PolicyId policy_id,
                            int batch_size,
                            const float* input_features,
                            float* out_nav_logits,
                            float* out_speed_preds,
                            double* out_inference_ms) override;

    virtual std::string getLastError() const override;
};

} // namespace NeuralAI
} // namespace AnimalKart

#endif
