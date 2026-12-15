#pragma once

#include <array>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include <opencv2/core.hpp>
#include <onnxruntime_cxx_api.h>

#include "fr_module/types.hpp"

namespace fr {

class AntiSpoofEngine {
public:
    AntiSpoofEngine(Ort::Env& env,
                    const PipelineConfig& cfg,
                    const std::string& onnx_path,
                    bool is_minifasnet);

    std::pair<bool, float> check_liveness(const cv::Mat& frame_bgr, const std::array<float, 4>& bbox);

    int in_chans() const { return in_chans_; }
    bool is_minifasnet() const { return is_minifasnet_; }

private:
    void crop_with_scale(const cv::Mat& frame_bgr,
                         const std::array<float, 4>& bbox,
                         int out_h,
                         int out_w,
                         cv::Mat& out_patch) const;

    static cv::Mat crop_native_patch(const cv::Mat& frame_bgr,
                                     const std::array<float, 4>& bbox,
                                     int out_h,
                                     int out_w,
                                     cv::Mat& scratch_border);

    PipelineConfig cfg_;
    bool is_minifasnet_;
    Ort::MemoryInfo mem_info_;
    std::unique_ptr<Ort::Session> session_;
    std::string input_name_;
    std::string output_name_;
    int in_chans_ = 3;
    int in_h_ = 80;
    int in_w_ = 80;
    std::vector<float> input_buf_;
    cv::Mat crop_buf_;
    cv::Mat border_buf_;
};

}  // namespace fr

