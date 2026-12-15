#include <cassert>
#include <cstdlib>
#include <filesystem>
#include <iostream>
#include <string>

#include <opencv2/core.hpp>
#include <opencv2/imgcodecs.hpp>

#include "fr_module/face_recognition_module.hpp"
#include "fr_module/tracker.hpp"

namespace fs = std::filesystem;

namespace {

std::string copy_weights_dir(const fs::path& src_dir, const fs::path& dst_dir) {
    fs::create_directories(dst_dir);
    for (const char* fname :
         {"scrfd_2.5g_bnkps.onnx", "edgeface_finetuned.onnx", "edgeface_xs_gamma_06.onnx",
          "MiniFASNetV2.onnx", "repghostfas_finetuned.onnx"}) {
        fs::path s = src_dir / fname;
        fs::path d = dst_dir / fname;
        if (fs::exists(s) && !fs::exists(d)) {
            fs::create_symlink(fs::absolute(s), d);
        }
    }
    return dst_dir.string();
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 4) {
        std::cerr << "Usage: " << argv[0] << " <real_img> <spoof_img> <impostor_img>\n";
        return 1;
    }

    const cv::Mat real_img = cv::imread(argv[1]);
    const cv::Mat spoof_img = cv::imread(argv[2]);
    const cv::Mat impostor_img = cv::imread(argv[3]);
    assert(!real_img.empty() && "Could not read real_img");
    assert(!spoof_img.empty() && "Could not read spoof_img");
    assert(!impostor_img.empty() && "Could not read impostor_img");

    fs::path tmp_root = fs::temp_directory_path() / "fr_module_test_tmp";
    fs::remove_all(tmp_root);
    fs::create_directories(tmp_root);

    const std::string tmp_weights = copy_weights_dir("./weights", tmp_root / "weights");
    const std::string tmp_db = (tmp_root / "test_db.bin").string();

    {
        fr::PipelineConfig cfg;
        cfg.weights_dir = tmp_weights;
        cfg.db_path = tmp_db;
        cfg.fas_backend = "minifasnet";
        cfg.liveness_thresh = 0.50f;
        cfg.liveness_min_real_streak = 2;

        fr::FaceRecognitionModule mod(cfg);

        // 1. NO_FACE on blank dark image
        cv::Mat blank = cv::Mat::zeros(480, 640, CV_8UC3);
        auto r_blank = mod.verify(blank, 1);
        assert(r_blank.status == fr::AuthStatus::NO_FACE);
        assert(!r_blank.has_face);
        auto e_blank = mod.register_user("Blank", 1, blank);
        assert(!e_blank.success);
        std::cout << "[PASS 1] NO_FACE verified on empty frame.\n";

        // 2. Spoof rejection at registration & verification
        auto e_spoof = mod.register_user("Attacker", 5, spoof_img);
        assert(!e_spoof.success);
        auto r_spoof = mod.verify(spoof_img, 10);
        assert(r_spoof.status == fr::AuthStatus::SPOOF_WARNING);
        assert(r_spoof.person_id == 10);
        assert(r_spoof.identity.empty());
        assert(r_spoof.auth_level == 0);
        std::cout << "[PASS 2] SPOOF_WARNING verified (liveness=" << r_spoof.liveness_score << ").\n";

        // 3. Registration with identity + auth_level & multi-template persistence
        auto e1 = mod.register_user("Alice", 3, real_img);
        assert(e1.success && e1.identity == "Alice" && e1.auth_level == 3 && e1.template_count == 1);
        auto e2 = mod.register_user("Alice", 3, real_img);
        assert(e2.success && e2.template_count == 2 && e2.auth_level == 3);
        std::cout << "[PASS 3a] Registered 'Alice' L3 (templates=" << e2.template_count << ").\n";
    }

    // 3b. Reload fresh module instance from persisted FDB2 database
    {
        fr::PipelineConfig cfg;
        cfg.weights_dir = tmp_weights;
        cfg.db_path = tmp_db;
        cfg.fas_backend = "minifasnet";
        cfg.liveness_thresh = 0.50f;
        cfg.liveness_min_real_streak = 2;

        fr::FaceRecognitionModule mod_reloaded(cfg);
        auto users = mod_reloaded.list_users();
        assert(users.size() == 1 && users[0].first == "Alice" && users[0].second == 3);
        std::cout << "[PASS 3b] FDB2 persistence verified on reload.\n";

        // 4. Temporal verify(real_img, 20) with streak=2: VERIFYING -> RECOGNIZED
        auto r1 = mod_reloaded.verify(real_img, 20);
        assert(r1.status == fr::AuthStatus::VERIFYING);
        assert(r1.person_id == 20);
        auto r2 = mod_reloaded.verify(real_img, 20);
        assert(r2.status == fr::AuthStatus::RECOGNIZED);
        assert(r2.identity == "Alice");
        assert(r2.auth_level == 3);
        assert(r2.similarity >= 0.90f);
        std::cout << "[PASS 4] Temporal VERIFYING -> RECOGNIZED ('" << r2.identity
                  << "' L" << r2.auth_level << ", sim=" << r2.similarity << ").\n";
    }

    // 5 & 6 & 7. Single-shot verification (streak=1), UNREGISTERED impostor, clear_users()
    {
        fr::PipelineConfig cfg;
        cfg.weights_dir = tmp_weights;
        cfg.db_path = tmp_db;
        cfg.fas_backend = "minifasnet";
        cfg.liveness_thresh = 0.50f;
        cfg.liveness_min_real_streak = 1;

        fr::FaceRecognitionModule mod_single(cfg);

        auto r_rec = mod_single.verify(real_img, 21);
        assert(r_rec.status == fr::AuthStatus::RECOGNIZED);
        assert(r_rec.identity == "Alice" && r_rec.auth_level == 3);
        std::cout << "[PASS 5] Single-shot RECOGNIZED verified.\n";

        auto r_imp = mod_single.verify(impostor_img, 30);
        assert(r_imp.status == fr::AuthStatus::UNREGISTERED);
        assert(r_imp.person_id == 30);
        assert(r_imp.identity.empty());
        assert(r_imp.auth_level == 0);
        std::cout << "[PASS 6] UNREGISTERED verified on live impostor (sim=" << r_imp.similarity
                  << ", liveness=" << r_imp.liveness_score << ").\n";

        mod_single.clear_users();
        auto r_cleared = mod_single.verify(real_img, 50);
        assert(r_cleared.status == fr::AuthStatus::UNREGISTERED);
        std::cout << "[PASS 7] clear_users() verified.\n";

        // 8. ByteTracker anti-blink center-distance fallback preservation
        fr::ByteTracker trk(cfg);
        fr::FaceDetection d1;
        d1.bbox = {100.0f, 100.0f, 200.0f, 220.0f};
        d1.score = 0.90f;
        d1.landmarks = {{{130, 140}, {170, 140}, {150, 165}, {135, 195}, {165, 195}}};
        auto out1 = trk.update({d1});
        assert(out1.empty());  // min_track_hits=2 suppresses 1st hit

        // Jump horizontally by 115px (IoU = 0 < 0.20, but distance < 1.25 * 120px = 150px!)
        fr::FaceDetection d2 = d1;
        d2.bbox = {215.0f, 100.0f, 315.0f, 220.0f};
        auto out2 = trk.update({d2});
        assert(out2.size() == 1);
        int kept_id = out2[0].track_id;

        fr::FaceDetection d3 = d1;
        d3.bbox = {320.0f, 100.0f, 420.0f, 220.0f};
        auto out3 = trk.update({d3});
        assert(out3.size() == 1 && out3[0].track_id == kept_id);
        std::cout << "[PASS 8] ByteTracker anti-blink ID preservation verified (ID=" << kept_id << ").\n";
    }

    fs::remove_all(tmp_root);
    std::cout << "ALL 8 TESTS PASSED.\n";
    return 0;
}
