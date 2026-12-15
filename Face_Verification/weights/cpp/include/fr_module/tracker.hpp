#pragma once

#include <array>
#include <utility>
#include <vector>

#include <opencv2/core.hpp>

#include "fr_module/types.hpp"

namespace fr {

class KalmanBoxFilter {
public:
    explicit KalmanBoxFilter(const std::array<float, 4>& bbox);

    std::array<float, 4> predict();
    std::array<float, 4> update(const std::array<float, 4>& bbox);

private:
    static std::array<float, 4> to_z(const std::array<float, 4>& b);
    static std::array<float, 4> from_z(const std::array<float, 4>& z);
    static void invert_4x4(const float A[4][4], float inv[4][4]);

    std::array<float, 7> x_{};
    float P_[7][7]{};
};

std::vector<int> solve_hungarian(const std::vector<std::vector<float>>& cost);

struct FaceTrack {
    inline static int next_id = 1;

    int track_id = 0;
    KalmanBoxFilter kf;
    std::array<float, 4> bbox{};
    std::array<float, 4> raw_bbox{};
    float score = 0.0f;
    std::array<cv::Point2f, 5> landmarks{};
    bool tracked = true;
    int frame_id = 0;
    int time_since_update = 0;
    int hits = 1;

    FaceTrack(const FaceDetection& det, int fid);

    void predict();
    void update(const FaceDetection& det, int fid);
};

class ByteTracker {
public:
    explicit ByteTracker(const PipelineConfig& cfg);

    std::vector<FaceTrack> update(const std::vector<FaceDetection>& detections);

    const std::vector<FaceTrack>& internal_tracked() const { return tracked_; }
    const std::vector<FaceTrack>& internal_lost() const { return lost_; }

private:
    void match(const std::vector<FaceTrack>& tracks,
               const std::vector<FaceDetection>& dets,
               float iou_thresh,
               bool allow_dist_fallback,
               std::vector<std::pair<int, int>>& matches,
               std::vector<int>& u_trk,
               std::vector<int>& u_det) const;

    PipelineConfig cfg_;
    int frame_id_ = 0;
    std::vector<FaceTrack> tracked_;
    std::vector<FaceTrack> lost_;
};

}  // namespace fr

