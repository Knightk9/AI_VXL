#include "fr_module/ort_utils.hpp"

#include <algorithm>
#include <chrono>
#include <exception>
#include <filesystem>

namespace fs = std::filesystem;

namespace fr {

double now_seconds() {
    using clock = std::chrono::steady_clock;
    return std::chrono::duration<double>(clock::now().time_since_epoch()).count();
}

float bbox_iou(const std::array<float, 4>& a, const std::array<float, 4>& b) {
    float x1 = std::max(a[0], b[0]);
    float y1 = std::max(a[1], b[1]);
    float x2 = std::min(a[2], b[2]);
    float y2 = std::min(a[3], b[3]);
    float inter = std::max(0.0f, x2 - x1) * std::max(0.0f, y2 - y1);
    float area_a = std::max(0.0f, a[2] - a[0]) * std::max(0.0f, a[3] - a[1]);
    float area_b = std::max(0.0f, b[2] - b[0]) * std::max(0.0f, b[3] - b[1]);
    return inter / (area_a + area_b - inter + 1e-6f);
}

Ort::SessionOptions make_session_options(const PipelineConfig& cfg,
                                         int intra_threads,
                                         std::string& ep_used) {
    Ort::SessionOptions opts;
    opts.SetIntraOpNumThreads(std::max(1, intra_threads));
    opts.SetInterOpNumThreads(1);
    opts.SetExecutionMode(ExecutionMode::ORT_SEQUENTIAL);
    opts.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);
    opts.EnableCpuMemArena();
    opts.EnableMemPattern();

    auto avail = Ort::GetAvailableProviders();
    bool has_trt = cfg.enable_tensorrt &&
                   (std::find(avail.begin(), avail.end(), "TensorrtExecutionProvider") != avail.end());
    bool has_cuda = cfg.enable_cuda &&
                    (std::find(avail.begin(), avail.end(), "CUDAExecutionProvider") != avail.end());

    bool trt_ok = false;
    bool cuda_ok = false;

    if (has_trt) {
        try {
            if (!cfg.trt_cache_dir.empty()) {
                fs::create_directories(cfg.trt_cache_dir);
            }
            OrtTensorRTProviderOptions trt_opts{};
            trt_opts.device_id = 0;
            trt_opts.trt_max_partition_iterations = 1000;
            trt_opts.trt_min_subgraph_size = 1;
            trt_opts.trt_max_workspace_size =
                static_cast<size_t>(std::max(64, cfg.trt_max_workspace_mb)) * 1024ULL * 1024ULL;
            trt_opts.trt_fp16_enable = cfg.enable_trt_fp16 ? 1 : 0;
            trt_opts.trt_engine_cache_enable = !cfg.trt_cache_dir.empty() ? 1 : 0;
            trt_opts.trt_engine_cache_path =
                cfg.trt_cache_dir.empty() ? nullptr : cfg.trt_cache_dir.c_str();
            trt_opts.trt_force_sequential_engine_build = 1;
            opts.AppendExecutionProvider_TensorRT(trt_opts);
            trt_ok = true;
        } catch (const std::exception&) {
            trt_ok = false;
        }
    }

    if (has_cuda) {
        try {
            OrtCUDAProviderOptions cuda_opts{};
            cuda_opts.device_id = 0;
            // Heuristic search avoids slow exhaustive tuning on first Jetson run;
            // arena_extend_strategy=1 (kSameAsRequested) avoids doubling 8GB unified RAM spikes.
            cuda_opts.cudnn_conv_algo_search = OrtCudnnConvAlgoSearchHeuristic;
            cuda_opts.arena_extend_strategy = 1;
            cuda_opts.do_copy_in_default_stream = 1;
            opts.AppendExecutionProvider_CUDA(cuda_opts);
            cuda_ok = true;
        } catch (const std::exception&) {
            cuda_ok = false;
        }
    }

    if (trt_ok && cuda_ok) {
        ep_used = cfg.enable_trt_fp16 ? "TensorRT(FP16)+CUDA" : "TensorRT(FP32)+CUDA";
    } else if (trt_ok) {
        ep_used = cfg.enable_trt_fp16 ? "TensorRT(FP16)" : "TensorRT(FP32)";
    } else if (cuda_ok) {
        ep_used = "CUDAExecutionProvider";
    } else {
        ep_used = "CPUExecutionProvider";
    }
    return opts;
}

std::string resolve_scrfd_path(const PipelineConfig& cfg, const std::string& custom) {
    if (!custom.empty()) return custom;
    return (fs::path(cfg.weights_dir) / "scrfd_2.5g_bnkps.onnx").string();
}

std::string resolve_edgeface_path(const PipelineConfig& cfg, const std::string& custom) {
    if (!custom.empty()) return custom;
    fs::path ft = fs::path(cfg.weights_dir) / "edgeface_finetuned.onnx";
    if (fs::exists(ft)) return ft.string();
    return (fs::path(cfg.weights_dir) / "edgeface_xs_gamma_06.onnx").string();
}

std::pair<std::string, bool> resolve_fas_path(const PipelineConfig& cfg, const std::string& custom_ckpt) {
    if (!custom_ckpt.empty()) {
        if (cfg.fas_backend == "repghostfas") {
            return {custom_ckpt, false};
        }
        if (cfg.fas_backend == "auto") {
            std::string lower = custom_ckpt;
            std::transform(lower.begin(), lower.end(), lower.begin(),
                           [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
            bool is_mfn = (lower.find("minifas") != std::string::npos);
            return {custom_ckpt, is_mfn};
        }
        return {custom_ckpt, true};
    }
    if (cfg.fas_backend == "repghostfas") {
        return {(fs::path(cfg.weights_dir) / "repghostfas_finetuned.onnx").string(), false};
    }
    if (cfg.fas_backend == "auto") {
        fs::path mfn = fs::path(cfg.weights_dir) / "MiniFASNetV2.onnx";
        if (fs::exists(mfn)) return {mfn.string(), true};
        return {(fs::path(cfg.weights_dir) / "repghostfas_finetuned.onnx").string(), false};
    }
    return {(fs::path(cfg.weights_dir) / "MiniFASNetV2.onnx").string(), true};
}

}  // namespace fr
