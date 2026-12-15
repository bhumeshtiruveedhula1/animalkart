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

#include "ai/neural/openvino_backend.hpp"

#include "utils/log.hpp"

#include <cstring>
#include <mutex>
#include <sstream>

#ifdef _WIN32
#  ifndef WIN32_LEAN_AND_MEAN
#    define WIN32_LEAN_AND_MEAN
#  endif
#  include <windows.h>
#else
#  include <dlfcn.h>
#endif

namespace AnimalKart
{
namespace NeuralAI
{

DynamicOpenVINOBackend::DynamicOpenVINOBackend()
    : m_dll_handle(nullptr),
      m_ctx(nullptr),
      m_available(false)
{
    std::memset(&m_api, 0, sizeof(m_api));
}

DynamicOpenVINOBackend::~DynamicOpenVINOBackend()
{
    shutdown();
}

bool DynamicOpenVINOBackend::loadBackendLibrary()
{
    if (m_dll_handle)
        return true;

#ifdef _WIN32
    wchar_t exe_path[MAX_PATH] = {0};
    std::wstring exe_dir;
    if (GetModuleFileNameW(nullptr, exe_path, MAX_PATH) > 0)
    {
        std::wstring full(exe_path);
        size_t pos = full.find_last_of(L"\\/");
        if (pos != std::wstring::npos)
            exe_dir = full.substr(0, pos + 1);
    }

    // Add <exe_dir>\openvino and <exe_dir> as safe DLL lookup directories if present
    if (!exe_dir.empty())
    {
        std::wstring ov_sub = exe_dir + L"openvino";
        SetDllDirectoryW(ov_sub.c_str());
    }

    const std::wstring candidates[] = {
        exe_dir + L"animalkart_openvino.dll",
        exe_dir + L"openvino\\animalkart_openvino.dll",
        L"animalkart_openvino.dll"
    };

    HMODULE mod = nullptr;
    for (const auto& cand : candidates)
    {
        mod = LoadLibraryExW(cand.c_str(), nullptr, LOAD_WITH_ALTERED_SEARCH_PATH);
        if (!mod)
            mod = LoadLibraryW(cand.c_str());
        if (mod)
            break;
    }
    SetDllDirectoryW(nullptr);

    if (!mod)
    {
        DWORD err = GetLastError();
        std::ostringstream oss;
        oss << "animalkart_openvino.dll or its OpenVINO runtime DLLs could not be loaded (Win32 error "
            << err << "). Classical AI fallback will be used.";
        m_last_error = oss.str();
        return false;
    }

    PFN_ak_ov_get_api get_api =
        reinterpret_cast<PFN_ak_ov_get_api>(GetProcAddress(mod, "ak_ov_get_api"));
    if (!get_api)
    {
        FreeLibrary(mod);
        m_last_error = "Missing ak_ov_get_api entry point in animalkart_openvino.dll.";
        return false;
    }

    AKOvApiTable table;
    if (!get_api(AK_OV_ABI_VERSION, &table) || table.abi_version != AK_OV_ABI_VERSION)
    {
        FreeLibrary(mod);
        m_last_error = "OpenVINO backend DLL ABI version mismatch.";
        return false;
    }

    m_dll_handle = reinterpret_cast<void*>(mod);
    m_api = table;
    return true;
#else
    const char* candidates[] = {
        "./libanimalkart_openvino.so",
        "libanimalkart_openvino.so",
        "./libanimalkart_openvino.dylib"
    };
    void* mod = nullptr;
    for (const char* cand : candidates)
    {
        mod = dlopen(cand, RTLD_NOW | RTLD_LOCAL);
        if (mod)
            break;
    }
    if (!mod)
    {
        const char* dlerr = dlerror();
        m_last_error = dlerr ? dlerr : "Failed to load animalkart_openvino shared library.";
        return false;
    }
    PFN_ak_ov_get_api get_api =
        reinterpret_cast<PFN_ak_ov_get_api>(dlsym(mod, "ak_ov_get_api"));
    if (!get_api)
    {
        dlclose(mod);
        m_last_error = "Missing ak_ov_get_api symbol.";
        return false;
    }
    AKOvApiTable table;
    if (!get_api(AK_OV_ABI_VERSION, &table) || table.abi_version != AK_OV_ABI_VERSION)
    {
        dlclose(mod);
        m_last_error = "OpenVINO backend ABI mismatch.";
        return false;
    }
    m_dll_handle = mod;
    m_api = table;
    return true;
#endif
}

void DynamicOpenVINOBackend::unloadBackendLibrary()
{
    if (m_ctx && m_api.destroy_context)
    {
        m_api.destroy_context(m_ctx);
        m_ctx = nullptr;
    }
    if (m_dll_handle)
    {
#ifdef _WIN32
        FreeLibrary(reinterpret_cast<HMODULE>(m_dll_handle));
#else
        dlclose(m_dll_handle);
#endif
        m_dll_handle = nullptr;
    }
    std::memset(&m_api, 0, sizeof(m_api));
    m_available = false;
    m_devices.clear();
    for (int i = 0; i < static_cast<int>(PolicyId::COUNT); ++i)
        m_policy_devices[i].clear();
}

bool DynamicOpenVINOBackend::initialize(const std::string& preferred_device,
                                        const std::string& fallback_device,
                                        const std::string& precision_hint,
                                        int inference_threads,
                                        const std::string& cache_dir)
{
    std::lock_guard<std::mutex> lock(m_mutex);
    unloadBackendLibrary();

    if (!loadBackendLibrary())
    {
        Log::info("OpenVINOBackend", "%s", m_last_error.c_str());
        return false;
    }

    char err_buf[512] = {0};
    m_ctx = m_api.create_context(
        preferred_device.c_str(),
        fallback_device.c_str(),
        precision_hint.c_str(),
        inference_threads,
        cache_dir.c_str(),
        err_buf,
        sizeof(err_buf));

    if (!m_ctx)
    {
        m_last_error = err_buf[0] ? err_buf : "Failed creating OpenVINO runtime context.";
        Log::warn("OpenVINOBackend", "%s", m_last_error.c_str());
        unloadBackendLibrary();
        return false;
    }

    char dev_buf[512] = {0};
    if (m_api.get_available_devices && m_api.get_available_devices(m_ctx, dev_buf, sizeof(dev_buf)))
    {
        std::istringstream iss(dev_buf);
        std::string item;
        while (std::getline(iss, item, ','))
        {
            if (!item.empty())
                m_devices.push_back(item);
        }
    }

    m_available = true;
    Log::info("OpenVINOBackend",
              "Loaded OpenVINO backend DLL successfully. Available devices: %s",
              dev_buf[0] ? dev_buf : "none");
    return true;
}

void DynamicOpenVINOBackend::shutdown()
{
    std::lock_guard<std::mutex> lock(m_mutex);
    unloadBackendLibrary();
}

std::vector<std::string> DynamicOpenVINOBackend::getAvailableDevices() const
{
    std::lock_guard<std::mutex> lock(m_mutex);
    return m_devices;
}

bool DynamicOpenVINOBackend::loadPolicyModel(PolicyId policy_id,
                                             const std::string& model_xml_path,
                                             const ModelMetadata& metadata,
                                             std::string* out_selected_device)
{
    std::lock_guard<std::mutex> lock(m_mutex);
    if (!m_available || !m_ctx || !m_api.compile_policy)
    {
        m_last_error = "OpenVINO backend not initialized.";
        return false;
    }
    const int idx = static_cast<int>(policy_id);
    if (idx < 0 || idx >= static_cast<int>(PolicyId::COUNT))
    {
        m_last_error = "Invalid policy ID.";
        return false;
    }

    AKOvModelSpec spec;
    spec.policy_id         = idx;
    spec.model_xml_path    = model_xml_path.c_str();
    spec.input_name        = metadata.input_tensor_name.c_str();
    spec.nav_output_name   = metadata.nav_output_tensor_name.c_str();
    spec.speed_output_name = metadata.speed_output_tensor_name.c_str();
    spec.feature_dim       = AK_NUM_FEATURES;
    spec.nav_classes       = AK_NUM_NAV_CLASSES;

    char dev_buf[128] = {0};
    char err_buf[512] = {0};
    if (!m_api.compile_policy(m_ctx, &spec, dev_buf, sizeof(dev_buf), err_buf, sizeof(err_buf)))
    {
        m_last_error = err_buf[0] ? err_buf : "Failed compiling OpenVINO model.";
        m_policy_devices[idx].clear();
        return false;
    }

    m_policy_devices[idx] = dev_buf;
    if (out_selected_device)
        *out_selected_device = dev_buf;
    return true;
}

bool DynamicOpenVINOBackend::isPolicyLoaded(PolicyId policy_id) const
{
    std::lock_guard<std::mutex> lock(m_mutex);
    if (!m_available || !m_ctx || !m_api.is_policy_ready)
        return false;
    return m_api.is_policy_ready(m_ctx, static_cast<int>(policy_id)) != 0;
}

std::string DynamicOpenVINOBackend::getPolicyDevice(PolicyId policy_id) const
{
    std::lock_guard<std::mutex> lock(m_mutex);
    const int idx = static_cast<int>(policy_id);
    if (idx < 0 || idx >= static_cast<int>(PolicyId::COUNT))
        return "";
    return m_policy_devices[idx];
}

bool DynamicOpenVINOBackend::inferBatch(PolicyId policy_id,
                                        int batch_size,
                                        const float* input_features,
                                        float* out_nav_logits,
                                        float* out_speed_preds,
                                        double* out_inference_ms)
{
    AKOvHandleOpaque* ctx_local = nullptr;
    decltype(m_api.infer_batch) infer_fn = nullptr;
    {
        std::lock_guard<std::mutex> lock(m_mutex);
        if (!m_available || !m_ctx || !m_api.infer_batch)
        {
            m_last_error = "OpenVINO backend unavailable for inference.";
            return false;
        }
        ctx_local = m_ctx;
        infer_fn = m_api.infer_batch;
    }

    char err_buf[512] = {0};
    const int ok = infer_fn(
        ctx_local,
        static_cast<int>(policy_id),
        batch_size,
        input_features,
        out_nav_logits,
        out_speed_preds,
        out_inference_ms,
        err_buf,
        sizeof(err_buf));

    if (!ok)
    {
        std::lock_guard<std::mutex> lock(m_mutex);
        m_last_error = err_buf[0] ? err_buf : "OpenVINO batch inference failed.";
        return false;
    }
    return true;
}

std::string DynamicOpenVINOBackend::getLastError() const
{
    std::lock_guard<std::mutex> lock(m_mutex);
    return m_last_error;
}

} // namespace NeuralAI
} // namespace AnimalKart
