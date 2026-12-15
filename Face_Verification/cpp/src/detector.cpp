#include "fr_module/detector.hpp"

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

SCRFDDetector::SCRFDDetector(Ort::Env& env, const PipelineConfig& cfg, const std::string& onnx_path)
    : cfg_(cfg),
      mem_info_(Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault)) {
    if (!fs::exists(onnx_path)) {
        throw std::runtime_error("SCRFD ONNX file not found: " + onnx_path);
    }
    std::string ep;
    auto opts = make_session_options(cfg, cfg.det_threads, ep);
    session_ = std::make_unique<Ort::Session>(env, onnx_path.c_str(), opts);

    Ort::AllocatorWithDefaultOptions alloc;
    input_name_ = session_->GetInputNameAllocated(0, alloc).get();
    size_t n_out = session_->GetOutputCount();
    output_names_str_.reserve(n_out);
    output_names_.reserve(n_out);
    for (size_t i = 0; i < n_out; ++i) {
        output_names_str_.push_back(session_->GetOutputNameAllocated(i, alloc).get());
    }
    for (const auto& s : output_names_str_) {
        output_names_.push_back(s.c_str());
    }

    clahe_ = cv::createCLAHE(2.2, cv::Size(8, 8));
    lut_3ch_.create(1, 256, CV_8UC3);
    candidates_.reserve(64);
    areas_.reserve(64);
    suppressed_.reserve(64);

    for (int i = 0; i < 256; ++i) {
        float v = std::pow(static_cast<float>(i) / 255.0f, 0.60f) * 255.0f;
        gamma_lut_[i] = static_cast<uint8_t>(std::clamp(std::lround(v), 0L, 255L));
    }

    std::cout << "[SCRFD] Loaded '" << onnx_path << "' on " << ep
              << " (threads=" << cfg.det_threads
              << ", dynamic_pad=" << (cfg.enable_dynamic_pad ? "on" : "off") << ")\n";
}

bool SCRFDDetector::is_valid_face(const FaceDetection& det, int min_face_size) {
    float x1 = det.bbox[0], y1 = det.bbox[1], x2 = det.bbox[2], y2 = det.bbox[3];
    float bw = x2 - x1;
    float bh = y2 - y1;
    if (bw < static_cast<float>(min_face_size) || bh < static_cast<float>(min_face_size)) {
        return false;
    }
    float aspect = bw / std::max(bh, 1.0f);
    if (aspect < 0.40f || aspect > 2.0f) {
        return false;
    }
    float mx1 = x1 - 0.25f * bw;
    float my1 = y1 - 0.25f * bh;
    float mx2 = x2 + 0.25f * bw;
    float my2 = y2 + 0.25f * bh;
    for (const auto& p : det.landmarks) {
        if (p.x < mx1 || p.x > mx2 || p.y < my1 || p.y > my2) {
            return false;
        }
    }
    float ey = 0.5f * (det.landmarks[0].y + det.landmarks[1].y);
    float my = 0.5f * (det.landmarks[3].y + det.landmarks[4].y);
    float ny = det.landmarks[2].y;
    if (my <= ey + 0.08f * bh) {
        return false;
    }
    if (ny < ey - 0.15f * bh || ny > my + 0.15f * bh) {
        return false;
    }
    float dx = det.landmarks[1].x - det.landmarks[0].x;
    float dy = det.landmarks[1].y - det.landmarks[0].y;
    if (std::sqrt(dx * dx + dy * dy) < 0.10f * bw) {
        return false;
    }
    return true;
}

std::vector<FaceDetection> SCRFDDetector::detect(const cv::Mat& frame_bgr, float min_score) {
    auto results = run_raw_detect(frame_bgr, min_score);
    if (!cfg_.enable_lowlight_fallback || frame_bgr.empty()) {
        return results;
    }

    float max_score = 0.0f;
    for (const auto& d : results) {
        max_score = std::max(max_score, d.score);
    }
    if (max_score < cfg_.track_high_thresh) {
        cv::resize(frame_bgr, small_, cv::Size(160, 90), 0.0, 0.0, cv::INTER_AREA);
        cv::cvtColor(small_, lab_, cv::COLOR_BGR2Lab);
        int hist[256] = {0};
        double sum_l = 0.0;
        const int total = lab_.rows * lab_.cols;
        for (int r = 0; r < lab_.rows; ++r) {
            const uint8_t* ptr = lab_.ptr<uint8_t>(r);
            for (int c = 0; c < lab_.cols; ++c) {
                uint8_t l_val = ptr[c * 3];
                hist[l_val]++;
                sum_l += l_val;
            }
        }
        double mean_l = sum_l / std::max(1, total);
        auto hist_quantile = [&](double q) -> double {
            double target = q * (total - 1);
            int acc = 0;
            for (int b = 0; b < 256; ++b) {
                acc += hist[b];
                if (acc - 1 >= target) return static_cast<double>(b);
            }
            return 255.0;
        };
        double p05_l = hist_quantile(0.05);
        double p20_l = hist_quantile(0.20);
        double p95_l = hist_quantile(0.95);

        cv::Mat enhanced;
        bool do_enh = false;
        if (mean_l < 95.0) {
            enhanced = enhance_lowlight_bgr(frame_bgr);
            do_enh = true;
        } else if ((p95_l - p20_l) > 140.0 || (p05_l > 30.0 && (p95_l - p05_l) < 200.0)) {
            enhanced = enhance_haze_bgr(frame_bgr);
            do_enh = true;
        }
        if (do_enh) {
            auto enh_results = run_raw_detect(enhanced, min_score);
            if (!enh_results.empty()) {
                std::vector<FaceDetection> merged = std::move(results);
                merged.insert(merged.end(), enh_results.begin(), enh_results.end());
                std::sort(merged.begin(), merged.end(),
                          [](const FaceDetection& a, const FaceDetection& b) {
                              return a.score > b.score;
                          });
                std::vector<FaceDetection> kept;
                kept.reserve(merged.size());
                for (const auto& cand : merged) {
                    bool overlap = false;
                    for (const auto& k : kept) {
                        if (bbox_iou(cand.bbox, k.bbox) >= 0.45f) {
                            overlap = true;
                            break;
                        }
                    }
                    if (!overlap) kept.push_back(cand);
                }
                return kept;
            }
        }
    }
    return results;
}

cv::Mat SCRFDDetector::enhance_lowlight_bgr(const cv::Mat& frame_bgr) {
    cv::cvtColor(frame_bgr, lab_, cv::COLOR_BGR2Lab);
    std::vector<cv::Mat> ch;
    cv::split(lab_, ch);
    cv::Mat l2;
    clahe_->apply(ch[0], l2);
    cv::Mat lut_mat(1, 256, CV_8U, gamma_lut_.data());
    cv::LUT(l2, lut_mat, ch[0]);
    cv::merge(ch, lab_);
    cv::Mat out;
    cv::cvtColor(lab_, out, cv::COLOR_Lab2BGR);
    return out;
}

cv::Mat SCRFDDetector::enhance_haze_bgr(const cv::Mat& frame_bgr) {
    // O(N) quantile stats on already-resized small_ buffer + 256-entry 3-channel cv::LUT
    cv::resize(frame_bgr, small_, cv::Size(160, 90), 0.0, 0.0, cv::INTER_AREA);
    int hist[3][256] = {{0}};
    const int total = small_.rows * small_.cols;
    for (int r = 0; r < small_.rows; ++r) {
        const uint8_t* ptr = small_.ptr<uint8_t>(r);
        for (int c = 0; c < small_.cols; ++c) {
            hist[0][ptr[c * 3 + 0]]++;
            hist[1][ptr[c * 3 + 1]]++;
            hist[2][ptr[c * 3 + 2]]++;
        }
    }
    float lo[3], scale[3];
    for (int k = 0; k < 3; ++k) {
        auto q = [&](double p) -> float {
            double t = p * (total - 1);
            int acc = 0;
            for (int b = 0; b < 256; ++b) {
                acc += hist[k][b];
                if (acc - 1 >= t) return static_cast<float>(b);
            }
            return 255.0f;
        };
        lo[k] = q(0.02);
        float hi = q(0.98);
        scale[k] = 255.0f / std::max(1.0f, hi - lo[k]);
    }

    uint8_t* lut_ptr = lut_3ch_.ptr<uint8_t>(0);
    for (int b = 0; b < 256; ++b) {
        for (int k = 0; k < 3; ++k) {
            float v = (static_cast<float>(b) - lo[k]) * scale[k];
            lut_ptr[b * 3 + k] = static_cast<uint8_t>(std::clamp(v, 0.0f, 255.0f));
        }
    }
    cv::LUT(frame_bgr, lut_3ch_, enh_stretched_);

    cv::cvtColor(enh_stretched_, lab_, cv::COLOR_BGR2Lab);
    std::vector<cv::Mat> ch;
    cv::split(lab_, ch);
    cv::Mat l2;
    clahe_->apply(ch[0], l2);
    ch[0] = l2;
    cv::merge(ch, lab_);
    cv::Mat out;
    cv::cvtColor(lab_, out, cv::COLOR_Lab2BGR);
    return out;
}

const SCRFDDetector::AnchorGrid& SCRFDDetector::get_anchors(int fh, int fw, int stride) {
    uint64_t key = (static_cast<uint64_t>(fh) << 32) |
                   (static_cast<uint64_t>(fw) << 16) |
                   static_cast<uint64_t>(stride);
    auto it = anchor_cache_.find(key);
    if (it != anchor_cache_.end()) {
        return it->second;
    }
    AnchorGrid grid;
    grid.feat_h = fh;
    grid.feat_w = fw;
    grid.stride = stride;
    grid.centers.resize(static_cast<size_t>(fh) * fw * 2);
    size_t idx = 0;
    for (int y = 0; y < fh; ++y) {
        float cy = static_cast<float>(y * stride);
        for (int x = 0; x < fw; ++x) {
            float cx = static_cast<float>(x * stride);
            grid.centers[idx++] = {cx, cy};
            grid.centers[idx++] = {cx, cy};
        }
    }
    auto [ins_it, _] = anchor_cache_.emplace(key, std::move(grid));
    return ins_it->second;
}

std::vector<FaceDetection> SCRFDDetector::run_raw_detect(const cv::Mat& frame_bgr, float min_score) {
    if (frame_bgr.empty()) return {};

    const float im_ratio = static_cast<float>(frame_bgr.rows) / static_cast<float>(frame_bgr.cols);
    const float model_ratio = static_cast<float>(cfg_.det_size_h) / static_cast<float>(cfg_.det_size_w);
    int new_w = 0, new_h = 0;
    if (im_ratio > model_ratio) {
        new_h = cfg_.det_size_h;
        new_w = std::max(1, static_cast<int>(new_h / im_ratio));
    } else {
        new_w = cfg_.det_size_w;
        new_h = std::max(1, static_cast<int>(new_w * im_ratio));
    }
    const float det_scale = static_cast<float>(new_h) / static_cast<float>(frame_bgr.rows);

    int canvas_w = cfg_.det_size_w;
    int canvas_h = cfg_.det_size_h;
    if (cfg_.enable_dynamic_pad) {
        canvas_w = ((new_w + 31) / 32) * 32;
        canvas_h = ((new_h + 31) / 32) * 32;
    }

    if (canvas_.rows != canvas_h || canvas_.cols != canvas_w || last_new_w_ != new_w || last_new_h_ != new_h) {
        canvas_.create(canvas_h, canvas_w, CV_8UC3);
        canvas_.setTo(cv::Scalar(0, 0, 0));
        last_new_w_ = new_w;
        last_new_h_ = new_h;
        input_buf_.resize(static_cast<size_t>(3) * canvas_h * canvas_w);
    }

    cv::Mat roi = canvas_(cv::Rect(0, 0, new_w, new_h));
    cv::resize(frame_bgr, roi, cv::Size(new_w, new_h), 0.0, 0.0, cv::INTER_LINEAR);

    // Zero-allocation contiguous SIMD-friendly BGR->RGB planar normalization
    const int plane_size = canvas_h * canvas_w;
    float* FR_RESTRICT ch_r = input_buf_.data();
    float* FR_RESTRICT ch_g = ch_r + plane_size;
    float* FR_RESTRICT ch_b = ch_g + plane_size;
    constexpr float inv_std = 1.0f / 128.0f;
    if (canvas_.isContinuous()) {
        const uint8_t* FR_RESTRICT src = canvas_.ptr<uint8_t>(0);
        for (int p = 0; p < plane_size; ++p) {
            const int s = p * 3;
            ch_b[p] = (static_cast<float>(src[s + 0]) - 127.5f) * inv_std;
            ch_g[p] = (static_cast<float>(src[s + 1]) - 127.5f) * inv_std;
            ch_r[p] = (static_cast<float>(src[s + 2]) - 127.5f) * inv_std;
        }
    } else {
        for (int y = 0; y < canvas_h; ++y) {
            const uint8_t* FR_RESTRICT src = canvas_.ptr<uint8_t>(y);
            const int row_off = y * canvas_w;
            for (int x = 0; x < canvas_w; ++x) {
                const int p = row_off + x;
                ch_b[p] = (static_cast<float>(src[x * 3 + 0]) - 127.5f) * inv_std;
                ch_g[p] = (static_cast<float>(src[x * 3 + 1]) - 127.5f) * inv_std;
                ch_r[p] = (static_cast<float>(src[x * 3 + 2]) - 127.5f) * inv_std;
            }
        }
    }

    const int64_t shape[4] = {1, 3, canvas_h, canvas_w};
    Ort::Value in_tensor = Ort::Value::CreateTensor<float>(
        mem_info_, input_buf_.data(), input_buf_.size(), shape, 4);
    const char* in_names[1] = {input_name_.c_str()};
    auto outs = session_->Run(Ort::RunOptions{nullptr}, in_names, &in_tensor, 1,
                              output_names_.data(), output_names_.size());

    constexpr int kStrides[3] = {8, 16, 32};
    constexpr int kFmc = 3;
    candidates_.clear();

    const float inv_scale = 1.0f / det_scale;
    for (int s_idx = 0; s_idx < kFmc; ++s_idx) {
        const int stride = kStrides[s_idx];
        const int fh = canvas_h / stride;
        const int fw = canvas_w / stride;
        const AnchorGrid& grid = get_anchors(fh, fw, stride);

        const float* FR_RESTRICT scores = outs[s_idx].GetTensorData<float>();
        const float* FR_RESTRICT bbox_preds = outs[s_idx + kFmc].GetTensorData<float>();
        const float* FR_RESTRICT kps_preds = outs[s_idx + kFmc * 2].GetTensorData<float>();

        const size_t n_anchors = grid.centers.size();
        const float stride_scaled = static_cast<float>(stride) * inv_scale;

        for (size_t a = 0; a < n_anchors; ++a) {
            const float sc = scores[a];
            if (sc < min_score) continue;

            const float cx = grid.centers[a][0] * inv_scale;
            const float cy = grid.centers[a][1] * inv_scale;
            const float* bp = bbox_preds + a * 4;
            const float* kp = kps_preds + a * 10;

            FaceDetection det;
            det.score = sc;
            det.bbox[0] = cx - bp[0] * stride_scaled;
            det.bbox[1] = cy - bp[1] * stride_scaled;
            det.bbox[2] = cx + bp[2] * stride_scaled;
            det.bbox[3] = cy + bp[3] * stride_scaled;
            for (int k = 0; k < 5; ++k) {
                det.landmarks[k].x = cx + kp[k * 2 + 0] * stride_scaled;
                det.landmarks[k].y = cy + kp[k * 2 + 1] * stride_scaled;
            }
            candidates_.push_back(det);
        }
    }

    if (candidates_.empty()) return {};

    std::sort(candidates_.begin(), candidates_.end(),
              [](const FaceDetection& a, const FaceDetection& b) {
                  return a.score > b.score;
              });

    const size_t n = candidates_.size();
    areas_.resize(n);
    for (size_t i = 0; i < n; ++i) {
        areas_[i] = (candidates_[i].bbox[2] - candidates_[i].bbox[0] + 1.0f) *
                    (candidates_[i].bbox[3] - candidates_[i].bbox[1] + 1.0f);
    }
    suppressed_.assign(n, 0);
    std::vector<FaceDetection> results;
    results.reserve(8);
    constexpr float kNmsThresh = 0.40f;

    for (size_t i = 0; i < n; ++i) {
        if (suppressed_[i]) continue;
        const auto& ci = candidates_[i];
        if (!cfg_.enable_face_sanity_filter || is_valid_face(ci, cfg_.min_face_size)) {
            results.push_back(ci);
        }
        for (size_t j = i + 1; j < n; ++j) {
            if (suppressed_[j]) continue;
            float xx1 = std::max(ci.bbox[0], candidates_[j].bbox[0]);
            float yy1 = std::max(ci.bbox[1], candidates_[j].bbox[1]);
            float xx2 = std::min(ci.bbox[2], candidates_[j].bbox[2]);
            float yy2 = std::min(ci.bbox[3], candidates_[j].bbox[3]);
            float w = std::max(0.0f, xx2 - xx1 + 1.0f);
            float h = std::max(0.0f, yy2 - yy1 + 1.0f);
            float inter = w * h;
            float ovr = inter / (areas_[i] + areas_[j] - inter);
            if (ovr > kNmsThresh) suppressed_[j] = 1;
        }
    }
    return results;
}

}  // namespace fr
