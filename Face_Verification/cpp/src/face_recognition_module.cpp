#include "fr_module/face_recognition_module.hpp"

#include <cmath>
#include <filesystem>
#include <iostream>
#include <sstream>

#include <opencv2/imgcodecs.hpp>

#include "fr_module/ort_utils.hpp"

namespace fs = std::filesystem;

namespace fr {

namespace {

std::pair<std::string, bool> resolve_fas_helper(const PipelineConfig& cfg, const std::string& fas_onnx) {
    return resolve_fas_path(cfg, fas_onnx);
}

}  // namespace

FaceRecognitionModule::FaceRecognitionModule(const PipelineConfig& cfg,
                                             const std::string& scrfd_onnx,
                                             const std::string& edgeface_onnx,
                                             const std::string& fas_onnx)
    : cfg_(cfg),
      env_(ORT_LOGGING_LEVEL_WARNING, "FaceRecognitionModule"),
      detector_(env_, cfg_, resolve_scrfd_path(cfg_, scrfd_onnx)),
      aligner_(cfg_.aligned_size),
      recognizer_(env_, cfg_, resolve_edgeface_path(cfg_, edgeface_onnx)),
      antispoof_(env_,
                 cfg_,
                 resolve_fas_helper(cfg_, fas_onnx).first,
                 resolve_fas_helper(cfg_, fas_onnx).second) {
    cv::setNumThreads(2);
    db_.load(cfg_.db_path);
}

std::vector<FaceDetection> FaceRecognitionModule::detect_faces(const cv::Mat& image_bgr, float min_score) {
    std::lock_guard<std::mutex> lk(det_mtx_);
    return detector_.detect(image_bgr, min_score);
}

cv::Mat FaceRecognitionModule::align_face(const cv::Mat& image_bgr,
                                          const std::array<cv::Point2f, 5>& landmarks) const {
    return aligner_.align(image_bgr, landmarks);
}

AuthResult FaceRecognitionModule::verify(const cv::Mat& image_bgr, int person_id) {
    if (image_bgr.empty()) {
        AuthResult r;
        r.person_id = person_id;
        r.status = AuthStatus::NO_FACE;
        return r;
    }

    std::vector<FaceDetection> dets;
    {
        std::lock_guard<std::mutex> lk(det_mtx_);
        dets = detector_.detect(image_bgr, cfg_.track_high_thresh);
    }

    if (dets.empty()) {
        AuthResult r;
        r.person_id = person_id;
        r.status = AuthStatus::NO_FACE;
        return r;
    }

    // Select largest detected face in the frame
    const FaceDetection* best_det = &dets[0];
    float best_area = -1.0f;
    for (const auto& d : dets) {
        float area = std::max(0.0f, d.bbox[2] - d.bbox[0]) * std::max(0.0f, d.bbox[3] - d.bbox[1]);
        if (area > best_area) {
            best_area = area;
            best_det = &d;
        }
    }

    return evaluate_face(image_bgr, person_id, *best_det);
}

AuthResult FaceRecognitionModule::verify_detected(const cv::Mat& image_bgr,
                                                  int person_id,
                                                  const FaceDetection& face) {
    if (image_bgr.empty()) {
        AuthResult r;
        r.person_id = person_id;
        r.status = AuthStatus::NO_FACE;
        return r;
    }
    return evaluate_face(image_bgr, person_id, face);
}

AuthResult FaceRecognitionModule::evaluate_face(const cv::Mat& image_bgr,
                                                int person_id,
                                                const FaceDetection& face) {
    AuthResult res;
    res.person_id = person_id;
    res.has_face = true;
    res.detection = face;

    float raw_live = 0.0f;
    bool raw_is_real = false;
    {
        std::lock_guard<std::mutex> lk(verify_mtx_);
        auto [r, s] = antispoof_.check_liveness(image_bgr, face.bbox);
        raw_is_real = r;
        raw_live = s;
    }

    // Per-person_id temporal EMA & hysteresis state update
    PersonLivenessState state;
    {
        std::lock_guard<std::mutex> lk(state_mtx_);
        state = person_states_[person_id];
    }

    const float alpha = cfg_.liveness_ema_alpha;
    const float ema = state.liveness_ema.has_value()
        ? (alpha * raw_live + (1.0f - alpha) * state.liveness_ema.value())
        : raw_live;

    if (raw_is_real) {
        state.real_streak++;
        state.fake_streak = 0;
    } else {
        state.fake_streak++;
        state.real_streak = 0;
    }

    std::optional<bool> smoothed_real;
    if (cfg_.liveness_min_real_streak <= 1) {
        if (state.is_real.has_value() && state.is_real.value()) {
            bool drop = (ema < (cfg_.liveness_thresh - cfg_.liveness_hysteresis)) ||
                        (raw_live < 0.35f && state.fake_streak >= 2);
            smoothed_real = !drop;
        } else {
            smoothed_real = (ema >= cfg_.liveness_thresh && raw_is_real);
        }
    } else if (state.is_real.has_value() && state.is_real.value()) {
        if (ema < (cfg_.liveness_thresh - cfg_.liveness_hysteresis) ||
            (raw_live < 0.35f && state.fake_streak >= 2)) {
            smoothed_real = false;
        } else {
            smoothed_real = true;
        }
    } else {
        if (ema >= cfg_.liveness_thresh && state.real_streak >= cfg_.liveness_min_real_streak) {
            smoothed_real = true;
        } else if (raw_is_real && !state.is_real.has_value()) {
            smoothed_real = std::nullopt;  // First positive frame -> VERIFYING
        } else {
            smoothed_real = false;
        }
    }

    state.liveness_ema = ema;
    state.is_real = smoothed_real;
    {
        std::lock_guard<std::mutex> lk(state_mtx_);
        person_states_[person_id] = state;
    }

    res.liveness_score = std::round(ema * 1000.0f) / 1000.0f;

    if (!smoothed_real.has_value()) {
        res.status = AuthStatus::VERIFYING;
        return res;
    }

    if (!smoothed_real.value()) {
        res.status = AuthStatus::SPOOF_WARNING;
        return res;
    }

    // Liveness passed -> align face, extract embedding, and match against UserDatabase
    res.aligned_face = aligner_.align(image_bgr, face.landmarks);

    MatchResult m;
    {
        std::lock_guard<std::mutex> vlk(verify_mtx_);
        auto emb = recognizer_.extract_embedding(res.aligned_face);
        std::lock_guard<std::mutex> slk(state_mtx_);
        m = db_.match(emb, cfg_.similarity_thresh);
    }

    res.similarity = std::round(std::max(0.0f, m.similarity) * 1000.0f) / 1000.0f;
    if (m.matched) {
        res.status = AuthStatus::RECOGNIZED;
        res.identity = m.identity;
        res.auth_level = m.auth_level;
    } else {
        res.status = AuthStatus::UNREGISTERED;
        res.identity.clear();
        res.auth_level = 0;
    }
    return res;
}

EnrollResult FaceRecognitionModule::register_user(const std::string& identity,
                                                  int auth_level,
                                                  const cv::Mat& image_bgr) {
    EnrollResult out;
    out.identity = identity;
    out.auth_level = auth_level;

    if (identity.empty()) {
        out.message = "Identity name cannot be empty.";
        return out;
    }
    if (image_bgr.empty()) {
        out.message = "Empty image.";
        return out;
    }

    std::vector<FaceDetection> dets;
    {
        std::lock_guard<std::mutex> lk(det_mtx_);
        dets = detector_.detect(image_bgr, cfg_.track_high_thresh);
    }
    if (dets.size() > 1) {
        out.message = "Multiple face detected: " + std::to_string(dets.size()) + " faces.";
        std::cout << "[Sign-Up] " << out.message << "\n";
        return out;
    }
    if (dets.empty()) {
        out.message = "No face detected.";
        std::cout << "[Sign-Up] " << out.message << "\n";
        return out;
    }

    const auto& face = dets[0];
    bool is_real = false;
    float live_score = 0.0f;
    {
        std::lock_guard<std::mutex> lk(verify_mtx_);
        auto [r, s] = antispoof_.check_liveness(image_bgr, face.bbox);
        is_real = r;
        live_score = s;
    }
    out.liveness_score = live_score;

    if (!is_real) {
        std::ostringstream oss;
        oss << "Sign-up rejected: Spoof detected (liveness=" << std::fixed << live_score << ").";
        out.message = oss.str();
        std::cout << "[Sign-Up] " << out.message << "\n";
        return out;
    }

    cv::Mat aligned = aligner_.align(image_bgr, face.landmarks);
    std::vector<std::vector<float>> tpls;
    {
        std::lock_guard<std::mutex> lk(verify_mtx_);
        tpls = recognizer_.build_enrollment_templates(aligned);
    }

    int tpl_count = 0;
    {
        std::lock_guard<std::mutex> lk(state_mtx_);
        tpl_count = db_.upsert_user(identity, auth_level, tpls, cfg_.max_templates_per_user);
        db_.save(cfg_.db_path);
        person_states_.clear();
    }

    fs::create_directories(cfg_.weights_dir);
    std::string ref_img_path = (fs::path(cfg_.weights_dir) / ("enrolled_" + identity + ".jpg")).string();
    cv::imwrite(ref_img_path, aligned);

    std::ostringstream oss;
    oss << "Registered '" << identity << "' (L" << auth_level << ", template " << tpl_count
        << "/" << cfg_.max_templates_per_user << ", liveness=" << live_score << ")";
    out.success = true;
    out.template_count = tpl_count;
    out.message = oss.str();
    std::cout << "[Sign-Up] " << out.message << "\n";
    return out;
}

void FaceRecognitionModule::clear_users() {
    std::lock_guard<std::mutex> lk(state_mtx_);
    db_.clear();
    db_.save(cfg_.db_path);
    person_states_.clear();
    std::cout << "[Database] Cleared all enrolled users.\n";
}

bool FaceRecognitionModule::remove_user(const std::string& identity) {
    std::lock_guard<std::mutex> lk(state_mtx_);
    bool removed = db_.remove_user(identity);
    if (removed) db_.save(cfg_.db_path);
    return removed;
}

std::vector<std::pair<std::string, int>> FaceRecognitionModule::list_users() const {
    std::lock_guard<std::mutex> lk(state_mtx_);
    return db_.list_users();
}

void FaceRecognitionModule::reset_person(int person_id) {
    std::lock_guard<std::mutex> lk(state_mtx_);
    person_states_.erase(person_id);
}

void FaceRecognitionModule::prune_persons(const std::unordered_set<int>& active_ids) {
    std::lock_guard<std::mutex> lk(state_mtx_);
    for (auto it = person_states_.begin(); it != person_states_.end();) {
        if (active_ids.find(it->first) == active_ids.end()) it = person_states_.erase(it);
        else ++it;
    }
}

}  // namespace fr
