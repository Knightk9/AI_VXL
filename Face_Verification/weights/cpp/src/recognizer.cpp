#include "fr_module/recognizer.hpp"

#include <algorithm>
#include <cmath>
#include <filesystem>
#include <iostream>
#include <stdexcept>

#include "fr_module/ort_utils.hpp"

#if defined(__GNUC__) || defined(__clang__)
#define FR_RESTRICT __restrict__
#else
#define FR_RESTRICT
#endif

namespace fs = std::filesystem;

namespace fr {

EdgeFaceONNX::EdgeFaceONNX(Ort::Env& env, const PipelineConfig& cfg, const std::string& onnx_path)
    : cfg_(cfg),
      mem_info_(Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault)) {
    if (!fs::exists(onnx_path)) {
        throw std::runtime_error("EdgeFace ONNX file not found: " + onnx_path);
    }
    std::string ep;
    auto opts = make_session_options(cfg, cfg.worker_threads, ep);
    session_ = std::make_unique<Ort::Session>(env, onnx_path.c_str(), opts);

    Ort::AllocatorWithDefaultOptions alloc;
    input_name_ = session_->GetInputNameAllocated(0, alloc).get();
    output_name_ = session_->GetOutputNameAllocated(0, alloc).get();
    input_buf_.resize(3 * 112 * 112);
    roi_clahe_ = cv::createCLAHE(2.0, cv::Size(4, 4));

    std::cout << "[EdgeFace] Loaded '" << fs::path(onnx_path).filename().string()
              << "' on " << ep << " (threads=" << cfg.worker_threads << ")\n";
}

cv::Mat EdgeFaceONNX::enhance_aligned_roi(const cv::Mat& aligned_112) const {
    cv::Mat lab;
    cv::cvtColor(aligned_112, lab, cv::COLOR_BGR2Lab);
    std::vector<cv::Mat> ch;
    cv::split(lab, ch);
    double mean_l = cv::mean(ch[0])[0];
    if (mean_l < 80.0) {
        cv::Mat l2;
        roi_clahe_->apply(ch[0], l2);
        double gamma = std::max(0.55, std::min(0.95, mean_l / 95.0));
        uint8_t lut[256];
        for (int i = 0; i < 256; ++i) {
            lut[i] = static_cast<uint8_t>(std::clamp(std::lround(std::pow(i / 255.0, gamma) * 255.0), 0L, 255L));
        }
        cv::Mat lut_mat(1, 256, CV_8U, lut);
        cv::LUT(l2, lut_mat, ch[0]);
        cv::merge(ch, lab);
        cv::Mat out;
        cv::cvtColor(lab, out, cv::COLOR_Lab2BGR);
        return out;
    }
    return aligned_112;
}

std::vector<float> EdgeFaceONNX::extract_embedding(const cv::Mat& aligned_bgr_112) {
    const cv::Mat img = cfg_.enable_roi_enhance ? enhance_aligned_roi(aligned_bgr_112) : aligned_bgr_112;
    auto e1 = extract_single_raw(img);
    if (!cfg_.enable_flip_tta) {
        return e1;
    }
    cv::Mat flipped;
    cv::flip(img, flipped, 1);
    auto e2 = extract_single_raw(flipped);
    double sq = 0.0;
    for (size_t i = 0; i < e1.size(); ++i) {
        e1[i] += e2[i];
        sq += static_cast<double>(e1[i]) * e1[i];
    }
    float inv_norm = 1.0f / std::max(1e-8f, static_cast<float>(std::sqrt(sq)));
    for (float& v : e1) v *= inv_norm;
    return e1;
}

std::vector<std::vector<float>> EdgeFaceONNX::build_enrollment_templates(const cv::Mat& aligned_bgr_112) {
    std::vector<std::vector<float>> tpls;
    tpls.push_back(extract_embedding(aligned_bgr_112));
    if (cfg_.enable_synth_mask_template) {
        cv::Mat masked = aligned_bgr_112.clone();
        const std::vector<cv::Point> pts = {
            {56, 62}, {96, 67}, {92, 102}, {56, 111}, {20, 102}, {16, 67}};
        cv::fillPoly(masked, std::vector<std::vector<cv::Point>>{pts}, cv::Scalar(180, 160, 130));
        tpls.push_back(extract_embedding(masked));
    }
    return tpls;
}

float EdgeFaceONNX::compute_template_similarity(const std::vector<float>& emb,
                                                const std::vector<std::vector<float>>& refs) {
    const size_t n = emb.size();
    const float* FR_RESTRICT e = emb.data();
    float best = -1.0f;
    for (const auto& r : refs) {
        if (r.size() != n) continue;
        const float* FR_RESTRICT rp = r.data();
        float dot = 0.0f;
        for (size_t i = 0; i < n; ++i) {
            dot += e[i] * rp[i];
        }
        best = std::max(best, dot);
    }
    return best;
}

std::vector<float> EdgeFaceONNX::extract_single_raw(const cv::Mat& aligned_bgr_112) {
    cv::Mat src = aligned_bgr_112;
    if (src.rows != 112 || src.cols != 112) {
        cv::resize(src, src, cv::Size(112, 112), 0.0, 0.0, cv::INTER_LINEAR);
    }
    constexpr int H = 112, W = 112, P = H * W;
    float* FR_RESTRICT ch_r = input_buf_.data();
    float* FR_RESTRICT ch_g = ch_r + P;
    float* FR_RESTRICT ch_b = ch_g + P;
    constexpr float inv1275 = 1.0f / 127.5f;

    if (src.isContinuous()) {
        const uint8_t* FR_RESTRICT p = src.ptr<uint8_t>(0);
        for (int idx = 0; idx < P; ++idx) {
            const int s = idx * 3;
            ch_b[idx] = static_cast<float>(p[s + 0]) * inv1275 - 1.0f;
            ch_g[idx] = static_cast<float>(p[s + 1]) * inv1275 - 1.0f;
            ch_r[idx] = static_cast<float>(p[s + 2]) * inv1275 - 1.0f;
        }
    } else {
        for (int y = 0; y < H; ++y) {
            const uint8_t* FR_RESTRICT p = src.ptr<uint8_t>(y);
            const int row = y * W;
            for (int x = 0; x < W; ++x) {
                const int idx = row + x;
                ch_b[idx] = static_cast<float>(p[x * 3 + 0]) * inv1275 - 1.0f;
                ch_g[idx] = static_cast<float>(p[x * 3 + 1]) * inv1275 - 1.0f;
                ch_r[idx] = static_cast<float>(p[x * 3 + 2]) * inv1275 - 1.0f;
            }
        }
    }

    const int64_t shape[4] = {1, 3, H, W};
    Ort::Value in_tensor = Ort::Value::CreateTensor<float>(
        mem_info_, input_buf_.data(), input_buf_.size(), shape, 4);
    const char* in_names[1] = {input_name_.c_str()};
    const char* out_names[1] = {output_name_.c_str()};
    auto outs = session_->Run(Ort::RunOptions{nullptr}, in_names, &in_tensor, 1, out_names, 1);

    auto info = outs[0].GetTensorTypeAndShapeInfo();
    size_t dim = info.GetElementCount();
    const float* out_ptr = outs[0].GetTensorData<float>();
    std::vector<float> emb(out_ptr, out_ptr + dim);
    double sq = 0.0;
    for (float v : emb) sq += static_cast<double>(v) * v;
    float inv_norm = 1.0f / std::max(1e-8f, static_cast<float>(std::sqrt(sq)));
    for (float& v : emb) v *= inv_norm;
    return emb;
}

}  // namespace fr
