#include <algorithm>
#include <atomic>
#include <cctype>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <csignal>
#include <deque>
#include <iomanip>
#include <iostream>
#include <memory>
#include <mutex>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <unordered_map>
#include <unordered_set>

#include <opencv2/highgui.hpp>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>
#include <opencv2/videoio.hpp>

#include "fr_module/face_recognition_module.hpp"
#include "fr_module/ort_utils.hpp"
#include "fr_module/tracker.hpp"

namespace {

std::atomic<bool> g_sigint_quit{false};

void handle_sigint(int) {
    g_sigint_quit = true;
}

struct HudTrackState {
    fr::AuthStatus status = fr::AuthStatus::VERIFYING;
    std::string identity;
    int auth_level = 0;
    float similarity = 0.0f;
    float liveness_score = 0.0f;
    double last_checked = 0.0;
    bool pending = false;
};

struct SlowJob {
    int track_id = 0;
    std::shared_ptr<const cv::Mat> full_frame;
    fr::FaceDetection det;
};

std::string trim_copy(std::string s) {
    while (!s.empty() && std::isspace(static_cast<unsigned char>(s.back()))) s.pop_back();
    while (!s.empty() && std::isspace(static_cast<unsigned char>(s.front()))) s.erase(s.begin());
    return s;
}

void print_usage(const char* prog) {
    std::cout << "Usage: " << prog << " [options]\n"
              << "  --camera <idx>              Webcam index (default: 0)\n"
              << "  --gst-pipeline <str>        Optional GStreamer pipeline (e.g. Jetson CSI nvarguscamerasrc)\n"
              << "  --user-name <name>          Default identity for [R] sign-up (default: Me)\n"
              << "  --auth-level <int>          Default auth level for [R] sign-up (default: 1)\n"
              << "  --signup-image <path>       Register from an image before opening camera\n"
              << "  --scrfd-onnx <path>         Custom SCRFD ONNX path\n"
              << "  --edgeface-onnx <path>      Custom EdgeFace ONNX path\n"
              << "  --repghostfas-ckpt <path>   Custom RepGhostFAS ONNX path\n"
              << "  --fas-backend <mode>        auto | minifasnet | repghostfas (default: minifasnet)\n"
              << "  --det-thresh <val>          SCRFD high detection threshold (default: 0.50)\n"
              << "  --liveness-thresh <val>     Liveness threshold (default: 0.50 MiniFASNet, 0.695 RepGhost)\n"
              << "  --sim-thresh <val>          Cosine similarity threshold (default: 0.48)\n"
              << "  --det-threads <n>           ORT threads for SCRFD (default: 4)\n"
              << "  --worker-threads <n>        ORT threads for EdgeFace/FAS (default: 2)\n"
              << "  --db-path <path>            User database binary path\n"
              << "  --weights-dir <path>        Model weights directory (default: ./weights)\n"
              << "  --trt-cache-dir <path>      TensorRT engine cache dir (default: ./weights/trt_cache)\n"
              << "  --no-trt                    Disable TensorRT Execution Provider\n"
              << "  --no-trt-fp16               Disable TensorRT FP16 mode\n"
              << "  --no-cuda                   Disable CUDA Execution Provider\n"
              << "  --no-dynamic-pad            Use fixed 640x640 SCRFD canvas\n"
              << "  --no-lowlight-fallback      Disable low-light/haze detection fallback\n"
              << "  --no-sanity-filter          Disable SCRFD 5-landmark geometry sanity filter\n"
              << "  --roi-enhance               Enable aligned ROI LAB CLAHE\n"
              << "  --flip-tta                  Enable EdgeFace horizontal flip TTA\n"
              << "  --synth-mask-template       Enable synthetic masked template at enrollment\n"
              << "  --headless                  Run without OpenCV GUI window (logs status changes)\n";
}

}  // namespace

int main(int argc, char** argv) {
    fr::PipelineConfig cfg;
    std::string current_user = "Me";
    int current_auth_level = 1;
    std::string signup_image;
    std::string custom_scrfd;
    std::string custom_edgeface;
    std::string custom_fas;
    bool liveness_explicit = false;
    bool fas_backend_explicit = false;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto need = [&](const char* flag) -> std::string {
            if (i + 1 >= argc) throw std::runtime_error(std::string("Missing value for ") + flag);
            return argv[++i];
        };
        if (a == "--help" || a == "-h") { print_usage(argv[0]); return 0; }
        else if (a == "--camera") cfg.camera_id = std::stoi(need("--camera"));
        else if (a == "--gst-pipeline") cfg.gst_pipeline = need("--gst-pipeline");
        else if (a == "--user-name") current_user = need("--user-name");
        else if (a == "--auth-level") current_auth_level = std::stoi(need("--auth-level"));
        else if (a == "--signup-image") signup_image = need("--signup-image");
        else if (a == "--scrfd-onnx") custom_scrfd = need("--scrfd-onnx");
        else if (a == "--edgeface-onnx") custom_edgeface = need("--edgeface-onnx");
        else if (a == "--repghostfas-ckpt") {
            custom_fas = need("--repghostfas-ckpt");
            if (!fas_backend_explicit) cfg.fas_backend = "repghostfas";
        }
        else if (a == "--fas-backend") {
            cfg.fas_backend = need("--fas-backend");
            fas_backend_explicit = true;
        }
        else if (a == "--det-thresh") {
            float v = std::stof(need("--det-thresh"));
            cfg.track_high_thresh = v;
            cfg.new_track_thresh = v;
        }
        else if (a == "--liveness-thresh") {
            cfg.liveness_thresh = std::stof(need("--liveness-thresh"));
            liveness_explicit = true;
        }
        else if (a == "--sim-thresh") cfg.similarity_thresh = std::stof(need("--sim-thresh"));
        else if (a == "--det-threads") cfg.det_threads = std::stoi(need("--det-threads"));
        else if (a == "--worker-threads") cfg.worker_threads = std::stoi(need("--worker-threads"));
        else if (a == "--db-path") cfg.db_path = need("--db-path");
        else if (a == "--weights-dir") cfg.weights_dir = need("--weights-dir");
        else if (a == "--trt-cache-dir") cfg.trt_cache_dir = need("--trt-cache-dir");
        else if (a == "--no-trt") cfg.enable_tensorrt = false;
        else if (a == "--no-trt-fp16") cfg.enable_trt_fp16 = false;
        else if (a == "--no-cuda") cfg.enable_cuda = false;
        else if (a == "--no-dynamic-pad") cfg.enable_dynamic_pad = false;
        else if (a == "--no-lowlight-fallback") cfg.enable_lowlight_fallback = false;
        else if (a == "--no-sanity-filter") cfg.enable_face_sanity_filter = false;
        else if (a == "--roi-enhance") cfg.enable_roi_enhance = true;
        else if (a == "--flip-tta") cfg.enable_flip_tta = true;
        else if (a == "--synth-mask-template") cfg.enable_synth_mask_template = true;
        else if (a == "--headless") cfg.headless = true;
        else {
            std::cerr << "Unknown option: " << a << "\n";
            print_usage(argv[0]);
            return 1;
        }
    }

    if (!liveness_explicit) {
        auto [_, is_mfn] = fr::resolve_fas_path(cfg, custom_fas);
        cfg.liveness_thresh = is_mfn ? 0.50f : 0.695f;
    }

    std::signal(SIGINT, handle_sigint);

    fr::FaceRecognitionModule module(cfg, custom_scrfd, custom_edgeface, custom_fas);
    fr::ByteTracker tracker(cfg);

    if (!signup_image.empty()) {
        cv::Mat img = cv::imread(signup_image);
        if (img.empty()) {
            std::cerr << "Could not read --signup-image: " << signup_image << "\n";
            return 1;
        }
        module.register_user(current_user, current_auth_level, img);
    }

    cv::VideoCapture cap;
    if (!cfg.gst_pipeline.empty()) {
        cap.open(cfg.gst_pipeline, cv::CAP_GSTREAMER);
        if (!cap.isOpened()) {
            std::cerr << "Could not open GStreamer pipeline:\n  " << cfg.gst_pipeline << "\n";
            return 1;
        }
        std::cout << "[Camera] Opened GStreamer pipeline.\n";
    } else {
        cap.open(cfg.camera_id, cv::CAP_V4L2);
        cap.set(cv::CAP_PROP_BUFFERSIZE, 1);
        cap.set(cv::CAP_PROP_FOURCC, cv::VideoWriter::fourcc('M', 'J', 'P', 'G'));
        cap.set(cv::CAP_PROP_FRAME_WIDTH, cfg.frame_width);
        cap.set(cv::CAP_PROP_FRAME_HEIGHT, cfg.frame_height);
        cap.set(cv::CAP_PROP_FPS, cfg.target_fps);

        if (!cap.isOpened()) {
            std::cerr << "Could not open camera index " << cfg.camera_id << "\n";
            return 1;
        }
        int actual_w = static_cast<int>(cap.get(cv::CAP_PROP_FRAME_WIDTH));
        int actual_h = static_cast<int>(cap.get(cv::CAP_PROP_FRAME_HEIGHT));
        double actual_fps = cap.get(cv::CAP_PROP_FPS);
        uint32_t fc = static_cast<uint32_t>(cap.get(cv::CAP_PROP_FOURCC));
        char fc_str[5] = {
            static_cast<char>(fc & 0xFF),
            static_cast<char>((fc >> 8) & 0xFF),
            static_cast<char>((fc >> 16) & 0xFF),
            static_cast<char>((fc >> 24) & 0xFF),
            '\0',
        };
        std::cout << "[Camera] Negotiated stream: " << actual_w << "x" << actual_h
                  << " @ " << std::fixed << std::setprecision(1) << actual_fps
                  << " FPS (FOURCC=" << fc_str << ")\n";
    }

    // Background worker running FaceRecognitionModule::verify_detected
    std::mutex status_mtx;
    std::unordered_map<int, HudTrackState> track_states;
    std::deque<SlowJob> work_queue;
    std::mutex q_mtx;
    std::condition_variable q_cv;
    std::atomic<bool> worker_running{true};

    std::thread slow_worker([&]() {
        while (true) {
            SlowJob job;
            {
                std::unique_lock<std::mutex> lk(q_mtx);
                q_cv.wait(lk, [&]() { return !worker_running || !work_queue.empty(); });
                if (!worker_running && work_queue.empty()) break;
                job = std::move(work_queue.front());
                work_queue.pop_front();
            }

            fr::AuthResult res = module.verify_detected(*job.full_frame, job.track_id, job.det);
            {
                std::lock_guard<std::mutex> lk(status_mtx);
                auto& st = track_states[job.track_id];
                st.status = res.status;
                st.identity = res.identity;
                st.auth_level = res.auth_level;
                st.similarity = res.similarity;
                st.liveness_score = res.liveness_score;
                st.last_checked = fr::now_seconds();
                st.pending = false;
            }
        }
    });

    // Dedicated asynchronous camera capture thread (flip only if V4L2 webcam; move Mat with zero clone)
    std::mutex cap_mtx;
    std::condition_variable cap_cv;
    std::shared_ptr<const cv::Mat> latest_frame;
    uint64_t frame_seq = 0;
    std::atomic<bool> cap_running{true};
    const bool flip_horizontal = cfg.gst_pipeline.empty();

    std::thread cap_thread([&]() {
        cv::Mat raw;
        while (cap_running && !g_sigint_quit) {
            if (!cap.read(raw) || raw.empty()) {
                cap_running = false;
                cap_cv.notify_all();
                break;
            }
            cv::Mat processed;
            if (flip_horizontal) {
                cv::flip(raw, processed, 1);
            } else {
                processed = raw.clone();
            }
            auto sp = std::make_shared<const cv::Mat>(std::move(processed));
            {
                std::lock_guard<std::mutex> lk(cap_mtx);
                latest_frame = std::move(sp);
                frame_seq++;
            }
            cap_cv.notify_one();
        }
    });

    const std::string window_name =
        "Face Recognition Module C++ (SCRFD + ByteTrack + EdgeFace + FAS)";
    if (!cfg.headless) {
        cv::namedWindow(window_name, cv::WINDOW_NORMAL);
    }

    std::string banner_text;
    double banner_until = 0.0;
    uint64_t last_seen_seq = 0;

    std::cout << "\n" << std::string(76, '=') << "\n"
              << "LIVE PIPELINE RUNNING (" << (cfg.headless ? "Headless" : "GUI") << " C++)!\n"
              << "  - Default profile: '" << current_user << "' (Auth Level L" << current_auth_level << ")\n"
              << "  - Press [R] or [S] to register / add pose for current user.\n"
              << "  - Press [N] to enter a new identity & auth level in terminal and register.\n"
              << "  - Press [C] to clear enrolled users.\n"
              << "  - Press [Q] or [ESC] to quit.\n"
              << std::string(76, '=') << "\n\n";

    while (cap_running && !g_sigint_quit) {
        std::shared_ptr<const cv::Mat> cur_frame;
        {
            std::unique_lock<std::mutex> lk(cap_mtx);
            cap_cv.wait_for(lk, std::chrono::milliseconds(50),
                            [&]() { return !cap_running || g_sigint_quit || frame_seq != last_seen_seq; });
            if (g_sigint_quit) break;
            if (frame_seq == last_seen_seq || !latest_frame) continue;
            cur_frame = latest_frame;
            last_seen_seq = frame_seq;
        }

        const auto t0 = std::chrono::steady_clock::now();
        auto detections = module.detect_faces(*cur_frame, cfg.track_low_thresh);
        auto active_tracks = tracker.update(detections);

        const double now = fr::now_seconds();
        std::unordered_set<int> keep_ids;
        for (const auto& t : tracker.internal_tracked()) keep_ids.insert(t.track_id);
        for (const auto& t : tracker.internal_lost()) keep_ids.insert(t.track_id);

        cv::Mat vis;
        if (!cfg.headless) {
            vis = cur_frame->clone();
        }
        bool has_pip = false;
        cv::Mat latest_aligned;

        for (const auto& trk : active_tracks) {
            const int tid = trk.track_id;
            keep_ids.insert(tid);

            if (!cfg.headless && !has_pip) {
                latest_aligned = module.align_face(*cur_frame, trk.landmarks);
                has_pip = true;
            }

            HudTrackState st;
            {
                std::lock_guard<std::mutex> lk(status_mtx);
                auto& entry = track_states[tid];
                if (trk.time_since_update == 0 && !entry.pending &&
                    (now - entry.last_checked >= cfg.reverify_interval_sec)) {
                    std::lock_guard<std::mutex> qlk(q_mtx);
                    if (work_queue.size() < cfg.queue_maxsize) {
                        entry.pending = true;
                        fr::FaceDetection fd;
                        fd.bbox = trk.raw_bbox;
                        fd.score = trk.score;
                        fd.landmarks = trk.landmarks;
                        work_queue.push_back(SlowJob{tid, cur_frame, fd});
                        q_cv.notify_one();
                    }
                }
                st = entry;
            }

            if (cfg.headless) {
                continue;
            }

            const int x1 = static_cast<int>(trk.bbox[0]);
            const int y1 = static_cast<int>(trk.bbox[1]);
            const int x2 = static_cast<int>(trk.bbox[2]);
            const int y2 = static_cast<int>(trk.bbox[3]);

            cv::Scalar color(0, 190, 255);  // Amber: VERIFYING / UNREGISTERED
            std::ostringstream lbl;
            lbl << "ID:" << tid << " | ";

            if (st.status == fr::AuthStatus::SPOOF_WARNING) {
                color = cv::Scalar(0, 0, 255);  // Red
                lbl << "SPOOF WARNING | FAKE:" << std::fixed << std::setprecision(2) << st.liveness_score;
            } else if (st.status == fr::AuthStatus::RECOGNIZED) {
                color = cv::Scalar(0, 220, 0);  // Green
                lbl << st.identity << " [L" << st.auth_level << "] ("
                    << std::fixed << std::setprecision(2) << st.similarity
                    << ") | REAL:" << st.liveness_score;
            } else if (st.status == fr::AuthStatus::UNREGISTERED) {
                lbl << "UNREGISTERED (" << std::fixed << std::setprecision(2) << st.similarity
                    << ") | REAL:" << st.liveness_score;
            } else {
                lbl << "VERIFYING...";
            }

            cv::rectangle(vis, cv::Point(x1, y1), cv::Point(x2, y2), color, 2);
            for (const auto& lp : trk.landmarks) {
                cv::circle(vis, cv::Point(static_cast<int>(lp.x), static_cast<int>(lp.y)),
                           3, cv::Scalar(255, 255, 0), -1);
            }

            const std::string label = lbl.str();
            int base = 0;
            cv::Size ts = cv::getTextSize(label, cv::FONT_HERSHEY_SIMPLEX, 0.55, 2, &base);
            int ly_top = std::max(ts.height + 8, y1);
            cv::rectangle(vis, cv::Point(x1, ly_top - ts.height - 8),
                          cv::Point(x1 + ts.width + 8, ly_top), color, -1);
            cv::putText(vis, label, cv::Point(x1 + 4, ly_top - 5),
                        cv::FONT_HERSHEY_SIMPLEX, 0.55, cv::Scalar(0, 0, 0), 2);
        }

        // Prune stale tracks in both local HUD cache and FaceRecognitionModule
        {
            std::lock_guard<std::mutex> lk(status_mtx);
            for (auto it = track_states.begin(); it != track_states.end();) {
                if (keep_ids.find(it->first) == keep_ids.end()) it = track_states.erase(it);
                else ++it;
            }
        }
        module.prune_persons(keep_ids);

        if (cfg.headless) {
            continue;
        }

        if (has_pip && vis.rows >= 140 && vis.cols >= 140 &&
            latest_aligned.rows == 112 && latest_aligned.cols == 112) {
            int pip_x1 = vis.cols - 124;
            int pip_y1 = 12;
            latest_aligned.copyTo(vis(cv::Rect(pip_x1, pip_y1, 112, 112)));
            cv::rectangle(vis, cv::Point(pip_x1, pip_y1), cv::Point(pip_x1 + 112, pip_y1 + 112),
                          cv::Scalar(255, 255, 255), 1);
            cv::putText(vis, "Aligned 112x112", cv::Point(pip_x1 - 4, pip_y1 + 128),
                        cv::FONT_HERSHEY_SIMPLEX, 0.42, cv::Scalar(255, 255, 255), 1);
        }

        const double dt_ms = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - t0).count();
        const double fps = 1000.0 / std::max(1e-3, dt_ms);

        auto users = module.list_users();
        std::ostringstream hud;
        hud << "C++ Fast: " << std::fixed << std::setprecision(1) << dt_ms << "ms ("
            << static_cast<int>(std::round(fps)) << " FPS) | Enrolled: [";
        if (users.empty()) {
            hud << "None";
        } else {
            for (size_t i = 0; i < users.size(); ++i) {
                if (i) hud << ", ";
                hud << users[i].first << "(L" << users[i].second << ")";
            }
        }
        hud << "]";
        cv::putText(vis, hud.str(), cv::Point(12, 28), cv::FONT_HERSHEY_SIMPLEX, 0.62,
                    cv::Scalar(50, 255, 50), 2);
        cv::putText(vis, "Controls: [R] Sign-Up | [N] Name + AuthLevel | [C] Clear DB | [Q] Quit",
                    cv::Point(12, 54), cv::FONT_HERSHEY_SIMPLEX, 0.52,
                    cv::Scalar(230, 230, 230), 1);
        if (now < banner_until && !banner_text.empty()) {
            cv::putText(vis, banner_text, cv::Point(12, 84), cv::FONT_HERSHEY_SIMPLEX, 0.60,
                        cv::Scalar(0, 255, 255), 2);
        }

        cv::imshow(window_name, vis);
        int key = cv::waitKey(1) & 0xFF;
        if (key == 'q' || key == 27) {
            break;
        } else if (key == 'r' || key == 's') {
            auto er = module.register_user(current_user, current_auth_level, *cur_frame);
            if (er.success) {
                std::lock_guard<std::mutex> lk(status_mtx);
                for (auto& [_, st] : track_states) st.last_checked = 0.0;
            }
            banner_text = er.message;
            banner_until = fr::now_seconds() + 4.0;
        } else if (key == 'n') {
            std::cout << "\n[Input] Enter user identity (name): " << std::flush;
            std::string typed_name;
            if (std::getline(std::cin, typed_name)) {
                typed_name = trim_copy(typed_name);
                if (!typed_name.empty()) {
                    current_user = typed_name;
                    std::cout << "[Input] Enter auth level integer [Enter = "
                              << current_auth_level << "]: " << std::flush;
                    std::string typed_lvl;
                    if (std::getline(std::cin, typed_lvl)) {
                        typed_lvl = trim_copy(typed_lvl);
                        if (!typed_lvl.empty()) {
                            try {
                                current_auth_level = std::stoi(typed_lvl);
                            } catch (const std::exception&) {
                                std::cout << "[Input] Invalid number; keeping auth level "
                                          << current_auth_level << ".\n";
                            }
                        }
                    }
                    auto er = module.register_user(current_user, current_auth_level, *cur_frame);
                    if (er.success) {
                        std::lock_guard<std::mutex> lk(status_mtx);
                        for (auto& [_, st] : track_states) st.last_checked = 0.0;
                    }
                    banner_text = er.message;
                    banner_until = fr::now_seconds() + 4.0;
                }
            }
        } else if (key == 'c') {
            module.clear_users();
            {
                std::lock_guard<std::mutex> lk(status_mtx);
                for (auto& [_, st] : track_states) {
                    if (st.status == fr::AuthStatus::RECOGNIZED) {
                        st.status = fr::AuthStatus::UNREGISTERED;
                    }
                    st.identity.clear();
                    st.auth_level = 0;
                    st.similarity = 0.0f;
                    st.last_checked = 0.0;
                }
            }
            banner_text = "Cleared all enrolled users.";
            banner_until = fr::now_seconds() + 3.0;
        }
    }

    cap_running = false;
    cap_cv.notify_all();
    if (cap_thread.joinable()) cap_thread.join();

    worker_running = false;
    {
        std::lock_guard<std::mutex> lk(q_mtx);
        q_cv.notify_all();
    }
    if (slow_worker.joinable()) slow_worker.join();

    cap.release();
    if (!cfg.headless) cv::destroyAllWindows();
    return 0;
}
