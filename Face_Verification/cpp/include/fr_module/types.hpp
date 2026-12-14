#pragma once

#include <array>
#include <cstddef>
#include <string>
#include <vector>

#include <opencv2/core.hpp>

namespace fr {

struct PipelineConfig {
    int camera_id = 0;
    int frame_width = 1280;
    int frame_height = 720;
    int target_fps = 30;

    // SCRFD configuration
    int det_size_w = 640;
    int det_size_h = 640;
    bool enable_dynamic_pad = true;

    // ByteTrack thresholds
    float track_high_thresh = 0.50f;
    float track_low_thresh = 0.25f;
    float new_track_thresh = 0.50f;
    float match_iou_thresh = 0.20f;
    float center_dist_thresh_mult = 1.25f;
    int max_frames_lost = 30;
    int min_track_hits = 2;

    // SCRFD face geometry sanity filter
    int min_face_size = 24;
    bool enable_face_sanity_filter = true;

    // EdgeFace recognition configuration
    int aligned_size = 112;
    float similarity_thresh = 0.48f;
    int max_templates_per_user = 5;

    // Anti-Spoofing configuration
    std::string fas_backend = "minifasnet";  // auto | minifasnet | repghostfas
    float liveness_thresh = 0.50f;           // 0.50 for MiniFASNetV2, 0.695 for RepGhostFAS
    float fas_crop_scale = 2.7f;
    float liveness_ema_alpha = 0.45f;
    float liveness_hysteresis = 0.10f;
    int liveness_min_real_streak = 2;

    // Zero-training / inference enhancement flags
    bool enable_lowlight_fallback = true;
    bool enable_roi_enhance = false;
    bool enable_flip_tta = false;
    bool enable_synth_mask_template = false;

    // Asynchronous Slow-Task scheduling
    double reverify_interval_sec = 0.25;
    size_t queue_maxsize = 4;

    // Thread partitioning
    int det_threads = 4;
    int worker_threads = 2;

    // Jetson Orin Nano hardware acceleration & capture options
    bool enable_tensorrt = true;
    bool enable_trt_fp16 = true;
    int trt_max_workspace_mb = 256;
    std::string trt_cache_dir = "./weights/trt_cache";
    bool enable_cuda = true;
    std::string gst_pipeline;
    bool headless = false;

    std::string weights_dir = "./weights";
    std::string db_path = "./weights/enrolled_users_cpp.bin";
};

struct FaceDetection {
    std::array<float, 4> bbox{};  // [x1, y1, x2, y2]
    float score = 0.0f;
    std::array<cv::Point2f, 5> landmarks{};
};

enum class AuthStatus {
    NO_FACE = 0,
    VERIFYING = 1,
    SPOOF_WARNING = 2,
    UNREGISTERED = 3,
    RECOGNIZED = 4
};

inline const char* to_string(AuthStatus status) {
    switch (status) {
        case AuthStatus::NO_FACE:       return "NO_FACE";
        case AuthStatus::VERIFYING:     return "VERIFYING";
        case AuthStatus::SPOOF_WARNING: return "SPOOF_WARNING";
        case AuthStatus::UNREGISTERED:  return "UNREGISTERED";
        case AuthStatus::RECOGNIZED:    return "RECOGNIZED";
    }
    return "UNKNOWN";
}

struct AuthResult {
    AuthStatus status = AuthStatus::NO_FACE;
    int person_id = -1;
    std::string identity;
    int auth_level = 0;
    float similarity = 0.0f;
    float liveness_score = 0.0f;
    bool has_face = false;
    FaceDetection detection{};
    cv::Mat aligned_face;
};

struct EnrollResult {
    bool success = false;
    std::string message;
    std::string identity;
    int auth_level = 0;
    int template_count = 0;
    float liveness_score = 0.0f;
};

struct UserRecord {
    std::string identity;
    int auth_level = 1;
    std::vector<std::vector<float>> templates;
};

}  // namespace fr

