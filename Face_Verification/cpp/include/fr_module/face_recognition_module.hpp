#pragma once

#include <array>
#include <mutex>
#include <optional>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include <opencv2/core.hpp>
#include <onnxruntime_cxx_api.h>

#include "fr_module/aligner.hpp"
#include "fr_module/antispoof.hpp"
#include "fr_module/detector.hpp"
#include "fr_module/recognizer.hpp"
#include "fr_module/types.hpp"
#include "fr_module/user_db.hpp"

namespace fr {

class FaceRecognitionModule {
public:
    explicit FaceRecognitionModule(const PipelineConfig& cfg,
                                   const std::string& scrfd_onnx = "",
                                   const std::string& edgeface_onnx = "",
                                   const std::string& fas_onnx = "");

    // Primary module API: accepts a variable-size image + person ID detected in that image.
    // Outputs NO_FACE, VERIFYING, SPOOF_WARNING, UNREGISTERED, or RECOGNIZED (+ identity & auth_level).
    AuthResult verify(const cv::Mat& image_bgr, int person_id);

    // Overload for callers (such as live ByteTrack pipelines) that already extracted face landmarks/bbox.
    AuthResult verify_detected(const cv::Mat& image_bgr, int person_id, const FaceDetection& face);

    std::vector<FaceDetection> detect_faces(const cv::Mat& image_bgr, float min_score);
    cv::Mat align_face(const cv::Mat& image_bgr, const std::array<cv::Point2f, 5>& landmarks) const;

    EnrollResult register_user(const std::string& identity, int auth_level, const cv::Mat& image_bgr);
    void clear_users();
    bool remove_user(const std::string& identity);
    std::vector<std::pair<std::string, int>> list_users() const;

    void reset_person(int person_id);
    void prune_persons(const std::unordered_set<int>& active_ids);

    const PipelineConfig& config() const { return cfg_; }

private:
    struct PersonLivenessState {
        std::optional<float> liveness_ema;
        std::optional<bool> is_real;
        int real_streak = 0;
        int fake_streak = 0;
    };

    AuthResult evaluate_face(const cv::Mat& image_bgr, int person_id, const FaceDetection& face);

    PipelineConfig cfg_;
    Ort::Env env_;
    SCRFDDetector detector_;
    FivePointAligner aligner_;
    EdgeFaceONNX recognizer_;
    AntiSpoofEngine antispoof_;
    UserDatabase db_;

    std::unordered_map<int, PersonLivenessState> person_states_;

    mutable std::mutex det_mtx_;
    mutable std::mutex verify_mtx_;
    mutable std::mutex state_mtx_;
};

}  // namespace fr

