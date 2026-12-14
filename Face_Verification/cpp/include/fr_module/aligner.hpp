#pragma once

#include <array>

#include <opencv2/core.hpp>

namespace fr {

class FivePointAligner {
public:
    explicit FivePointAligner(int output_size = 112);

    cv::Mat align(const cv::Mat& frame_bgr, const std::array<cv::Point2f, 5>& landmarks) const;

private:
    int output_size_;
    std::array<cv::Point2f, 5> dst_pts_{};
    cv::Mat dst_mat_;
};

}  // namespace fr

