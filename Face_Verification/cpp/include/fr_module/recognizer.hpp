#pragma once

#include <memory>
#include <string>
#include <vector>

#include <opencv2/core.hpp>
#include <opencv2/imgproc.hpp>
#include <onnxruntime_cxx_api.h>

#include "fr_module/types.hpp"

namespace fr {

class EdgeFaceONNX {
public:
    EdgeFaceONNX(Ort::Env& env, const PipelineConfig& cfg, const std::string& onnx_path);

    cv::Mat enhance_aligned_roi(const cv::Mat& aligned_112) const;

    std::vector<float> extract_embedding(const cv::Mat& aligned_bgr_112);
    std::vector<std::vector<float>> build_enrollment_templates(const cv::Mat& aligned_bgr_112);

    static float compute_template_similarity(const std::vector<float>& emb,
                                             const std::vector<std::vector<float>>& refs);

private:
    std::vector<float> extract_single_raw(const cv::Mat& aligned_bgr_112);

    PipelineConfig cfg_;
    Ort::MemoryInfo mem_info_;
    std::unique_ptr<Ort::Session> session_;
    std::string input_name_;
    std::string output_name_;
    std::vector<float> input_buf_;
    cv::Ptr<cv::CLAHE> roi_clahe_;
};

}  // namespace fr

