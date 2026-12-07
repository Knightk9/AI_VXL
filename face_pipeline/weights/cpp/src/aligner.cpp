#include "fr_module/aligner.hpp"

#include <opencv2/calib3d.hpp>
#include <opencv2/imgproc.hpp>

namespace fr {

namespace {

constexpr float kArcFaceDst5Pts[5][2] = {
    {38.2946f, 51.6963f},
    {73.5318f, 51.5014f},
    {56.0252f, 71.7366f},
    {41.5493f, 92.3655f},
    {70.7299f, 92.2041f},
};

}  // namespace

FivePointAligner::FivePointAligner(int output_size) : output_size_(output_size) {
    const float scale = static_cast<float>(output_size) / 112.0f;
    for (int i = 0; i < 5; ++i) {
        dst_pts_[i] = cv::Point2f(kArcFaceDst5Pts[i][0] * scale, kArcFaceDst5Pts[i][1] * scale);
    }
    dst_mat_ = cv::Mat(5, 1, CV_32FC2, dst_pts_.data());
}

cv::Mat FivePointAligner::align(const cv::Mat& frame_bgr,
                                const std::array<cv::Point2f, 5>& landmarks) const {
    // Non-owning stack view over caller landmarks (zero heap allocation)
    cv::Mat src_mat(5, 1, CV_32FC2, const_cast<cv::Point2f*>(landmarks.data()));
    cv::Mat M = cv::estimateAffinePartial2D(src_mat, dst_mat_, cv::noArray(), cv::LMEDS);
    if (M.empty()) {
        cv::Point2f s3[3] = {landmarks[0], landmarks[1], landmarks[2]};
        cv::Point2f d3[3] = {dst_pts_[0], dst_pts_[1], dst_pts_[2]};
        M = cv::getAffineTransform(s3, d3);
    }
    cv::Mat aligned;
    cv::warpAffine(frame_bgr, aligned, M, cv::Size(output_size_, output_size_),
                   cv::INTER_LINEAR, cv::BORDER_CONSTANT, cv::Scalar(0, 0, 0));
    return aligned;
}

}  // namespace fr
