#include "fr_module/antispoof.hpp"

#include <algorithm>
#include <cmath>
#include <filesystem>
#include <iostream>
#include <stdexcept>

#include <opencv2/imgproc.hpp>

#include "fr_module/ort_utils.hpp"

#if defined(__GNUC__) || defined(__clang__)
#define FR_RESTRICT __restrict__
#else
#define FR_RESTRICT
#endif

namespace fs = std::filesystem;

namespace fr {

namespace {

inline void pack_bgr_raw(const cv::Mat& src,
                         int h,
                         int w,
                         float* FR_RESTRICT c0,
                         float* FR_RESTRICT c1,
                         float* FR_RESTRICT c2) {
    const int P = h * w;
    if (src.isContinuous()) {
        const uint8_t* FR_RESTRICT p = src.ptr<uint8_t>(0);
        for (int idx = 0; idx < P; ++idx) {
            const int s = idx * 3;
            c0[idx] = static_cast<float>(p[s + 0]);
            c1[idx] = static_cast<float>(p[s + 1]);
            c2[idx] = static_cast<float>(p[s + 2]);
        }
    } else {
        for (int y = 0; y < h; ++y) {
            const uint8_t* FR_RESTRICT p = src.ptr<uint8_t>(y);
            const int row = y * w;
            for (int x = 0; x < w; ++x) {
                const int idx = row + x;
                c0[idx] = static_cast<float>(p[x * 3 + 0]);
                c1[idx] = static_cast<float>(p[x * 3 + 1]);
                c2[idx] = static_cast<float>(p[x * 3 + 2]);
            }
        }
    }
}

inline void pack_rgb_norm255(const cv::Mat& src,
                             int h,
                             int w,
                             float* FR_RESTRICT cr,
                             float* FR_RESTRICT cg,
                             float* FR_RESTRICT cb) {
    constexpr float inv255 = 1.0f / 255.0f;
    const int P = h * w;
    if (src.isContinuous()) {
        const uint8_t* FR_RESTRICT p = src.ptr<uint8_t>(0);
        for (int idx = 0; idx < P; ++idx) {
            const int s = idx * 3;
            cb[idx] = static_cast<float>(p[s + 0]) * inv255;
            cg[idx] = static_cast<float>(p[s + 1]) * inv255;
            cr[idx] = static_cast<float>(p[s + 2]) * inv255;
        }
    } else {
        for (int y = 0; y < h; ++y) {
            const uint8_t* FR_RESTRICT p = src.ptr<uint8_t>(y);
            const int row = y * w;
            for (int x = 0; x < w; ++x) {
                const int idx = row + x;
                cb[idx] = static_cast<float>(p[x * 3 + 0]) * inv255;
                cg[idx] = static_cast<float>(p[x * 3 + 1]) * inv255;
                cr[idx] = static_cast<float>(p[x * 3 + 2]) * inv255;
            }
        }
    }
}

}  // namespace

AntiSpoofEngine::AntiSpoofEngine(Ort::Env& env,
                                 const PipelineConfig& cfg,
                                 const std::string& onnx_path,
                                 bool is_minifasnet)
    : cfg_(cfg),
      is_minifasnet_(is_minifasnet),
      mem_info_(Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault)) {
    if (!fs::exists(onnx_path)) {
        throw std::runtime_error("Anti-Spoofing ONNX file not found: " + onnx_path);
    }
    std::string ep;
    auto opts = make_session_options(cfg, cfg.worker_threads, ep);
    session_ = std::make_unique<Ort::Session>(env, onnx_path.c_str(), opts);

    Ort::AllocatorWithDefaultOptions alloc;
    input_name_ = session_->GetInputNameAllocated(0, alloc).get();
    output_name_ = session_->GetOutputNameAllocated(0, alloc).get();

    auto type_info = session_->GetInputTypeInfo(0);
    auto tensor_info = type_info.GetTensorTypeAndShapeInfo();
    auto shape = tensor_info.GetShape();
    in_chans_ = (shape.size() > 1 && shape[1] > 0) ? static_cast<int>(shape[1]) : 3;
    in_h_ = (shape.size() > 2 && shape[2] > 0) ? static_cast<int>(shape[2]) : (is_minifasnet_ ? 80 : 112);
    in_w_ = (shape.size() > 3 && shape[3] > 0) ? static_cast<int>(shape[3]) : (is_minifasnet_ ? 80 : 112);
    input_buf_.resize(static_cast<size_t>(in_chans_) * in_h_ * in_w_);

    std::cout << "[FAS] Loaded " << (is_minifasnet_ ? "MiniFASNet" : "RepGhostFAS")
              << " '" << fs::path(onnx_path).filename().string() << "' ("
              << in_chans_ << "x" << in_w_ << "x" << in_h_ << ") on " << ep
              << " (threads=" << cfg.worker_threads << ")\n";
}

std::pair<bool, float> AntiSpoofEngine::check_liveness(const cv::Mat& frame_bgr,
                                                       const std::array<float, 4>& bbox) {
    const int P = in_h_ * in_w_;
    crop_with_scale(frame_bgr, bbox, in_h_, in_w_, crop_buf_);
    if (is_minifasnet_) {
        pack_bgr_raw(crop_buf_, in_h_, in_w_,
                     input_buf_.data(), input_buf_.data() + P, input_buf_.data() + 2 * P);
    } else {
        pack_rgb_norm255(crop_buf_, in_h_, in_w_,
                         input_buf_.data(), input_buf_.data() + P, input_buf_.data() + 2 * P);
        if (in_chans_ == 6) {
            cv::Mat nat = crop_native_patch(frame_bgr, bbox, in_h_, in_w_, border_buf_);
            pack_rgb_norm255(nat, in_h_, in_w_,
                             input_buf_.data() + 3 * P,
                             input_buf_.data() + 4 * P,
                             input_buf_.data() + 5 * P);
        }
    }

    const int64_t shape[4] = {1, in_chans_, in_h_, in_w_};
    Ort::Value in_tensor = Ort::Value::CreateTensor<float>(
        mem_info_, input_buf_.data(), input_buf_.size(), shape, 4);
    const char* in_names[1] = {input_name_.c_str()};
    const char* out_names[1] = {output_name_.c_str()};
    auto outs = session_->Run(Ort::RunOptions{nullptr}, in_names, &in_tensor, 1, out_names, 1);

    auto info = outs[0].GetTensorTypeAndShapeInfo();
    size_t n_cls = info.GetElementCount();
    const float* logits = outs[0].GetTensorData<float>();

    float max_l = logits[0];
    size_t argmax = 0;
    for (size_t i = 1; i < n_cls; ++i) {
        if (logits[i] > max_l) {
            max_l = logits[i];
            argmax = i;
        }
    }
    float sum_exp = 0.0f;
    float exp_1 = 0.0f;
    for (size_t i = 0; i < n_cls; ++i) {
        float e = std::exp(logits[i] - max_l);
        sum_exp += e;
        if (i == 1) exp_1 = e;
    }
    float real_prob = exp_1 / sum_exp;
    bool is_real = is_minifasnet_
        ? (argmax == 1 && real_prob >= cfg_.liveness_thresh)
        : (real_prob >= cfg_.liveness_thresh);
    float rounded = std::round(real_prob * 1000.0f) / 1000.0f;
    return {is_real, rounded};
}

void AntiSpoofEngine::crop_with_scale(const cv::Mat& frame_bgr,
                                      const std::array<float, 4>& bbox,
                                      int out_h,
                                      int out_w,
                                      cv::Mat& out_patch) const {
    const int src_h = frame_bgr.rows;
    const int src_w = frame_bgr.cols;
    if (src_h <= 0 || src_w <= 0) {
        out_patch = cv::Mat::zeros(out_h, out_w, CV_8UC3);
        return;
    }

    float bw = std::max(1.0f, bbox[2] - bbox[0]);
    float bh = std::max(1.0f, bbox[3] - bbox[1]);
    float scale = std::min({static_cast<float>(src_h - 1) / bh,
                            static_cast<float>(src_w - 1) / bw,
                            cfg_.fas_crop_scale});
    float nw = bw * scale;
    float nh = bh * scale;
    float cx = bbox[0] + 0.5f * bw;
    float cy = bbox[1] + 0.5f * bh;

    int nx1 = std::max(0, static_cast<int>(cx - 0.5f * nw));
    int ny1 = std::max(0, static_cast<int>(cy - 0.5f * nh));
    int nx2 = std::min(src_w - 1, static_cast<int>(cx + 0.5f * nw));
    int ny2 = std::min(src_h - 1, static_cast<int>(cy + 0.5f * nh));

    int cw = nx2 - nx1 + 1;
    int ch = ny2 - ny1 + 1;
    if (cw <= 0 || ch <= 0) {
        out_patch = cv::Mat::zeros(out_h, out_w, CV_8UC3);
        return;
    }

    cv::Mat crop = frame_bgr(cv::Rect(nx1, ny1, cw, ch));
    int interp = (crop.rows > out_h || crop.cols > out_w) ? cv::INTER_AREA : cv::INTER_LINEAR;
    cv::resize(crop, out_patch, cv::Size(out_w, out_h), 0.0, 0.0, interp);
}

cv::Mat AntiSpoofEngine::crop_native_patch(const cv::Mat& frame_bgr,
                                           const std::array<float, 4>& bbox,
                                           int out_h,
                                           int out_w,
                                           cv::Mat& scratch_border) {
    if (frame_bgr.empty()) return cv::Mat::zeros(out_h, out_w, CV_8UC3);
    int src_h = frame_bgr.rows;
    int src_w = frame_bgr.cols;
    float cx = 0.5f * (bbox[0] + bbox[2]);
    float cy = 0.5f * (bbox[1] + bbox[3]);

    const cv::Mat* src_ptr = &frame_bgr;
    if (src_h < out_h || src_w < out_w) {
        int pad_y = std::max(0, out_h - src_h);
        int pad_x = std::max(0, out_w - src_w);
        int top = pad_y / 2;
        int bottom = pad_y - top;
        int left = pad_x / 2;
        int right = pad_x - left;
        cv::copyMakeBorder(frame_bgr, scratch_border, top, bottom, left, right, cv::BORDER_REFLECT_101);
        cx += static_cast<float>(left);
        cy += static_cast<float>(top);
        src_h = scratch_border.rows;
        src_w = scratch_border.cols;
        src_ptr = &scratch_border;
    }
    int px1 = std::max(0, std::min(src_w - out_w, static_cast<int>(std::lround(cx - 0.5f * out_w))));
    int py1 = std::max(0, std::min(src_h - out_h, static_cast<int>(std::lround(cy - 0.5f * out_h))));
    return (*src_ptr)(cv::Rect(px1, py1, out_w, out_h));
}

}  // namespace fr
