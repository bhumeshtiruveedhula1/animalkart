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

#include <openvino/openvino.hpp>

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

namespace
{

void copyErr(char* dst, int dst_len, const std::string& msg)
{
    if (!dst || dst_len <= 0)
        return;
    std::strncpy(dst, msg.c_str(), static_cast<size_t>(dst_len - 1));
    dst[dst_len - 1] = '\0';
}

struct CompiledPolicySlot
{
    bool loaded;
    ov::CompiledModel compiled_model;
    ov::InferRequest infer_request;
    ov::Tensor input_tensor;
    int input_port_idx;
    int nav_output_port_idx;
    int speed_output_port_idx;
    int expected_feature_dim;
    int expected_nav_classes;
    std::string selected_device;
    std::string input_name;
    std::string nav_output_name;
    std::string speed_output_name;
    int cached_batch_capacity;
    std::mutex slot_mutex;

    CompiledPolicySlot()
        : loaded(false),
          input_port_idx(0),
          nav_output_port_idx(0),
          speed_output_port_idx(-1),
          expected_feature_dim(AnimalKart::NeuralAI::AK_NUM_FEATURES),
          expected_nav_classes(AnimalKart::NeuralAI::AK_NUM_NAV_CLASSES),
          cached_batch_capacity(0)
    {
    }
};

struct OpenVINOContextImpl
{
    ov::Core core;
    std::string preferred_device;
    std::string fallback_device;
    std::string precision_hint;
    int inference_threads;
    std::string cache_dir;
    std::array<CompiledPolicySlot, static_cast<size_t>(AnimalKart::NeuralAI::PolicyId::COUNT)> slots;

    OpenVINOContextImpl() : inference_threads(0) {}
};

static std::string resolveTargetDevice(ov::Core& core,
                                       const std::string& requested,
                                       const std::string& fallback)
{
    const std::vector<std::string> avail = core.get_available_devices();
    auto hasPrefix = [&avail](const std::string& dev) -> std::string {
        if (dev == "AUTO" || dev == "MULTI")
            return dev;
        for (const std::string& a : avail)
        {
            if (a == dev)
                return a;
        }
        // Prefix match e.g. "GPU" -> "GPU.0"
        for (const std::string& a : avail)
        {
            if (a.compare(0, dev.size(), dev) == 0)
                return a;
        }
        return "";
    };

    std::string resolved = hasPrefix(requested);
    if (!resolved.empty())
        return resolved;
    resolved = hasPrefix(fallback);
    if (!resolved.empty())
        return resolved;
    return "CPU";
}

static ov::AnyMap buildCompileProperties(const std::string& target_device,
                                          const std::string& precision_hint,
                                          int inference_threads)
{
    ov::AnyMap props;
    props.emplace(ov::hint::performance_mode(ov::hint::PerformanceMode::LATENCY));

    if (precision_hint == "FP16")
        props.emplace(ov::hint::inference_precision(ov::element::f16));
    else if (precision_hint == "FP32")
        props.emplace(ov::hint::inference_precision(ov::element::f32));

    if (target_device.compare(0, 3, "CPU") == 0 && inference_threads > 0)
        props.emplace(ov::inference_num_threads(inference_threads));

    return props;
}

static AKOvHandleOpaque* AK_OV_CALL ov_create_context(
    const char* preferred_device,
    const char* fallback_device,
    const char* precision_hint,
    int inference_threads,
    const char* cache_dir,
    char* err_buf,
    int err_buf_len)
{
    try
    {
        std::unique_ptr<OpenVINOContextImpl> ctx(new OpenVINOContextImpl());
        ctx->preferred_device = preferred_device ? preferred_device : "CPU";
        ctx->fallback_device  = fallback_device ? fallback_device : "CPU";
        ctx->precision_hint   = precision_hint ? precision_hint : "FP32";
        ctx->inference_threads = inference_threads;
        ctx->cache_dir        = cache_dir ? cache_dir : "";

        if (!ctx->cache_dir.empty())
        {
            try
            {
                ctx->core.set_property(ov::cache_dir(ctx->cache_dir));
            }
            catch (const std::exception&)
            {
                // Ignore cache_dir failures if directory cannot be used
            }
        }
        return reinterpret_cast<AKOvHandleOpaque*>(ctx.release());
    }
    catch (const std::exception& e)
    {
        copyErr(err_buf, err_buf_len, e.what());
        return nullptr;
    }
    catch (...)
    {
        copyErr(err_buf, err_buf_len, "Unknown exception creating OpenVINO ov::Core.");
        return nullptr;
    }
}

static void AK_OV_CALL ov_destroy_context(AKOvHandleOpaque* raw_ctx)
{
    if (!raw_ctx)
        return;
    OpenVINOContextImpl* ctx = reinterpret_cast<OpenVINOContextImpl*>(raw_ctx);
    delete ctx;
}

static int AK_OV_CALL ov_get_available_devices(
    AKOvHandleOpaque* raw_ctx,
    char* out_csv_buf,
    int out_csv_buf_len)
{
    if (!raw_ctx || !out_csv_buf || out_csv_buf_len <= 0)
        return 0;
    try
    {
        OpenVINOContextImpl* ctx = reinterpret_cast<OpenVINOContextImpl*>(raw_ctx);
        const std::vector<std::string> devs = ctx->core.get_available_devices();
        std::string csv;
        for (size_t i = 0; i < devs.size(); ++i)
        {
            if (i > 0) csv += ",";
            csv += devs[i];
        }
        copyErr(out_csv_buf, out_csv_buf_len, csv);
        return 1;
    }
    catch (...)
    {
        copyErr(out_csv_buf, out_csv_buf_len, "");
        return 0;
    }
}

static int AK_OV_CALL ov_compile_policy(
    AKOvHandleOpaque* raw_ctx,
    const AKOvModelSpec* spec,
    char* out_device_buf,
    int out_device_buf_len,
    char* err_buf,
    int err_buf_len)
{
    if (!raw_ctx || !spec || !spec->model_xml_path)
    {
        copyErr(err_buf, err_buf_len, "Invalid arguments to ov_compile_policy.");
        return 0;
    }
    OpenVINOContextImpl* ctx = reinterpret_cast<OpenVINOContextImpl*>(raw_ctx);
    if (spec->policy_id < 0 || spec->policy_id >= static_cast<int>(ctx->slots.size()))
    {
        copyErr(err_buf, err_buf_len, "Policy ID out of range.");
        return 0;
    }

    CompiledPolicySlot& slot = ctx->slots[spec->policy_id];
    std::lock_guard<std::mutex> lock(slot.slot_mutex);
    slot.loaded = false;

    try
    {
        std::shared_ptr<ov::Model> model = ctx->core.read_model(spec->model_xml_path);
        if (!model || model->inputs().empty() || model->outputs().empty())
        {
            copyErr(err_buf, err_buf_len, "Loaded OpenVINO model has missing inputs/outputs.");
            return 0;
        }

        // Validate static feature dimension [-1, 48] or [N, 48]
        const ov::PartialShape in_pshape = model->input(0).get_partial_shape();
        if (in_pshape.rank().is_static() && in_pshape.rank().get_length() == 2)
        {
            if (in_pshape[1].is_static() && in_pshape[1].get_length() != spec->feature_dim)
            {
                copyErr(err_buf, err_buf_len, "Model input feature dimension mismatch.");
                return 0;
            }
        }
        else
        {
            copyErr(err_buf, err_buf_len, "Model input tensor must have rank 2 [N, 48].");
            return 0;
        }

        // Support dynamic batch size [-1, feature_dim]
        ov::PartialShape dyn_shape{ov::Dimension::dynamic(), ov::Dimension(spec->feature_dim)};
        model->reshape({{model->input(0).get_any_name(), dyn_shape}});

        int nav_idx = 0;
        int spd_idx = -1;
        const auto& outputs = model->outputs();
        for (size_t i = 0; i < outputs.size(); ++i)
        {
            const std::string any_name = outputs[i].get_any_name();
            const ov::PartialShape out_ps = outputs[i].get_partial_shape();
            if (spec->nav_output_name && any_name == spec->nav_output_name)
                nav_idx = static_cast<int>(i);
            else if (spec->speed_output_name && any_name == spec->speed_output_name)
                spd_idx = static_cast<int>(i);
            else if (out_ps.rank().is_static() && out_ps.rank().get_length() == 2 &&
                     out_ps[1].is_static())
            {
                if (out_ps[1].get_length() == spec->nav_classes)
                    nav_idx = static_cast<int>(i);
                else if (out_ps[1].get_length() == 1)
                    spd_idx = static_cast<int>(i);
            }
        }

        std::string target_dev = resolveTargetDevice(
            ctx->core, ctx->preferred_device, ctx->fallback_device);
        ov::CompiledModel compiled;
        try
        {
            ov::AnyMap props = buildCompileProperties(
                target_dev, ctx->precision_hint, ctx->inference_threads);
            compiled = ctx->core.compile_model(model, target_dev, props);
        }
        catch (const std::exception& first_err)
        {
            if (target_dev != ctx->fallback_device)
            {
                std::string fb = resolveTargetDevice(ctx->core, ctx->fallback_device, "CPU");
                ov::AnyMap fb_props = buildCompileProperties(
                    fb, ctx->precision_hint, ctx->inference_threads);
                compiled = ctx->core.compile_model(model, fb, fb_props);
                target_dev = fb;
            }
            else
            {
                throw first_err;
            }
        }

        slot.compiled_model = compiled;
        slot.infer_request = slot.compiled_model.create_infer_request();
        slot.input_port_idx = 0;
        slot.nav_output_port_idx = nav_idx;
        slot.speed_output_port_idx = spd_idx;
        slot.expected_feature_dim = spec->feature_dim;
        slot.expected_nav_classes = spec->nav_classes;
        slot.selected_device = target_dev;
        slot.cached_batch_capacity = 0;
        slot.loaded = true;

        copyErr(out_device_buf, out_device_buf_len, target_dev);
        return 1;
    }
    catch (const std::exception& e)
    {
        copyErr(err_buf, err_buf_len, e.what());
        return 0;
    }
    catch (...)
    {
        copyErr(err_buf, err_buf_len, "Unknown error compiling OpenVINO policy model.");
        return 0;
    }
}

static int AK_OV_CALL ov_is_policy_ready(AKOvHandleOpaque* raw_ctx, int policy_id)
{
    if (!raw_ctx)
        return 0;
    OpenVINOContextImpl* ctx = reinterpret_cast<OpenVINOContextImpl*>(raw_ctx);
    if (policy_id < 0 || policy_id >= static_cast<int>(ctx->slots.size()))
        return 0;
    return ctx->slots[policy_id].loaded ? 1 : 0;
}

static int AK_OV_CALL ov_infer_batch(
    AKOvHandleOpaque* raw_ctx,
    int policy_id,
    int batch_size,
    const float* input_features,
    float* out_nav_logits,
    float* out_speed_preds,
    double* out_inference_ms,
    char* err_buf,
    int err_buf_len)
{
    if (!raw_ctx || batch_size <= 0 || !input_features || !out_nav_logits)
    {
        copyErr(err_buf, err_buf_len, "Invalid arguments to ov_infer_batch.");
        return 0;
    }
    OpenVINOContextImpl* ctx = reinterpret_cast<OpenVINOContextImpl*>(raw_ctx);
    if (policy_id < 0 || policy_id >= static_cast<int>(ctx->slots.size()))
    {
        copyErr(err_buf, err_buf_len, "Policy ID out of range.");
        return 0;
    }

    CompiledPolicySlot& slot = ctx->slots[policy_id];
    std::lock_guard<std::mutex> lock(slot.slot_mutex);
    if (!slot.loaded)
    {
        copyErr(err_buf, err_buf_len, "Policy model is not compiled.");
        return 0;
    }

    try
    {
        const ov::Shape req_shape{
            static_cast<size_t>(batch_size),
            static_cast<size_t>(slot.expected_feature_dim)};
        if (!slot.input_tensor || slot.input_tensor.get_shape() != req_shape)
        {
            slot.input_tensor = ov::Tensor(ov::element::f32, req_shape);
            slot.infer_request.set_input_tensor(slot.input_port_idx, slot.input_tensor);
        }

        float* dst = slot.input_tensor.data<float>();
        std::memcpy(dst, input_features,
                    static_cast<size_t>(batch_size) *
                    static_cast<size_t>(slot.expected_feature_dim) * sizeof(float));

        const auto t0 = std::chrono::steady_clock::now();
        slot.infer_request.start_async();
        slot.infer_request.wait();
        const auto t1 = std::chrono::steady_clock::now();

        if (out_inference_ms)
        {
            *out_inference_ms =
                std::chrono::duration<double, std::milli>(t1 - t0).count();
        }

        const ov::Tensor nav_out =
            slot.infer_request.get_output_tensor(slot.nav_output_port_idx);
        const ov::Shape nav_shape = nav_out.get_shape();
        if (nav_shape.size() != 2 ||
            static_cast<int>(nav_shape[0]) != batch_size ||
            static_cast<int>(nav_shape[1]) != slot.expected_nav_classes ||
            nav_out.get_element_type() != ov::element::f32)
        {
            copyErr(err_buf, err_buf_len, "Unexpected navigation output tensor shape/type.");
            return 0;
        }
        const float* nav_src = nav_out.data<const float>();
        std::memcpy(out_nav_logits, nav_src,
                    static_cast<size_t>(batch_size) *
                    static_cast<size_t>(slot.expected_nav_classes) * sizeof(float));

        if (out_speed_preds)
        {
            if (slot.speed_output_port_idx >= 0)
            {
                const ov::Tensor spd_out =
                    slot.infer_request.get_output_tensor(slot.speed_output_port_idx);
                const ov::Shape spd_shape = spd_out.get_shape();
                if (spd_out.get_element_type() == ov::element::f32 &&
                    !spd_shape.empty() &&
                    static_cast<int>(spd_shape[0]) == batch_size)
                {
                    const float* spd_src = spd_out.data<const float>();
                    std::memcpy(out_speed_preds, spd_src,
                                static_cast<size_t>(batch_size) * sizeof(float));
                }
                else
                {
                    for (int i = 0; i < batch_size; ++i)
                        out_speed_preds[i] = 1.0f;
                }
            }
            else
            {
                for (int i = 0; i < batch_size; ++i)
                    out_speed_preds[i] = 1.0f;
            }
        }

        return 1;
    }
    catch (const std::exception& e)
    {
        copyErr(err_buf, err_buf_len, e.what());
        return 0;
    }
    catch (...)
    {
        copyErr(err_buf, err_buf_len, "Unknown error during OpenVINO inference.");
        return 0;
    }
}

} // anonymous namespace

extern "C" AK_OV_EXPORT int AK_OV_CALL ak_ov_get_api(uint32_t expected_abi_version,
                                                     AKOvApiTable* out_table)
{
    if (expected_abi_version != AK_OV_ABI_VERSION || !out_table)
        return 0;

    std::memset(out_table, 0, sizeof(AKOvApiTable));
    out_table->abi_version           = AK_OV_ABI_VERSION;
    out_table->create_context        = &ov_create_context;
    out_table->destroy_context       = &ov_destroy_context;
    out_table->get_available_devices = &ov_get_available_devices;
    out_table->compile_policy        = &ov_compile_policy;
    out_table->is_policy_ready       = &ov_is_policy_ready;
    out_table->infer_batch           = &ov_infer_batch;
    return 1;
}
