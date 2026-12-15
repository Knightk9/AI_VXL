#pragma once

#include <array>
#include <cstdint>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

#include <opencv2/core.hpp>
#include <opencv2/imgproc.hpp>
#include <onnxruntime_cxx_api.h>

#include "fr_module/types.hpp"

namespace fr {

class SCRFDDetector {
public:
    SCRFDDetector(Ort::Env& env, const PipelineConfig& cfg, const std::string& onnx_path);

    static bool is_valid_face(const FaceDetection& det, int min_face_size);

    std::vector<FaceDetection> detect(const cv::Mat& frame_bgr, float min_score);

private:
    struct AnchorGrid {
        int feat_w = 0;
        int feat_h = 0;
        int stride = 0;
        std::vector<std::array<float, 2>> centers;
    };

    cv::Mat enhance_lowlight_bgr(const cv::Mat& frame_bgr);
    cv::Mat enhance_haze_bgr(const cv::Mat& frame_bgr);
    const AnchorGrid& get_anchors(int fh, int fw, int stride);
    std::vector<FaceDetection> run_raw_detect(const cv::Mat& frame_bgr, float min_score);

    PipelineConfig cfg_;
    Ort::MemoryInfo mem_info_;
    std::unique_ptr<Ort::Session> session_;
    std::string input_name_;
    std::vector<std::string> output_names_str_;
    std::vector<const char*> output_names_;

    cv::Ptr<cv::CLAHE> clahe_;
    cv::Mat canvas_;
    cv::Mat small_;
    cv::Mat lab_;
    cv::Mat enh_stretched_;
    cv::Mat lut_3ch_;
    int last_new_w_ = -1;
    int last_new_h_ = -1;

    std::vector<float> input_buf_;
    std::vector<FaceDetection> candidates_;
    std::vector<float> areas_;
    std::vector<uint8_t> suppressed_;
    std::unordered_map<uint64_t, AnchorGrid> anchor_cache_;
    std::array<uint8_t, 256> gamma_lut_{};
};

}  // namespace fr

