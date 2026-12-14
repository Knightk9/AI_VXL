# C++17 Face Recognition & Anti-Spoofing Module (`fr_module`)

A modular, Jetson Orin Nano–ready C++17 library (`face_recognition_module`), interactive webcam application (`face_pipeline`), and correctness test suite (`test_module`) wrapping **SCRFD_2.5G_KPS**, **5-Point Umeyama Alignment**, **ByteTrack**, **EdgeFace-XS**, and **MiniFASNetV2 / RepGhostFAS**.

---

## 1. Modular Directory Structure

```text
cpp/
├── CMakeLists.txt                       # Builds face_recognition_module (static lib), face_pipeline, test_module
├── README.md                            # Architecture, Jetson Orin Nano optimizations, API & build guide
├── third_party/onnxruntime/include/     # ONNX Runtime 1.21.0 C/C++ headers
├── include/fr_module/
│   ├── types.hpp                        # PipelineConfig, FaceDetection, AuthStatus, AuthResult, EnrollResult, UserRecord
│   ├── ort_utils.hpp                    # SessionOptions (TensorRT/CUDA/CPU), path resolvers, bbox_iou, now_seconds
│   ├── aligner.hpp                      # FivePointAligner (112x112 5-point similarity warp)
│   ├── detector.hpp                     # SCRFDDetector (SCRFD_2.5G_KPS + sanity filter + lowlight/haze fallback)
│   ├── recognizer.hpp                   # EdgeFaceONNX (512-D L2-normalized embeddings)
│   ├── antispoof.hpp                    # AntiSpoofEngine (MiniFASNetV2 80x80 BGR + RepGhostFAS 3/6-ch 112x112 RGB)
│   ├── tracker.hpp                      # KalmanBoxFilter, solve_hungarian, FaceTrack, ByteTracker
│   ├── user_db.hpp                      # UserDatabase (FDB2 binary store with identity + auth_level + templates)
│   └── face_recognition_module.hpp      # Public module facade: fr::FaceRecognitionModule
├── src/                                 # Implementations matching each header above
├── apps/main.cpp                        # Thin multi-threaded live webcam / GStreamer demo app
└── tests/test_module.cpp                # Functional correctness verification suite
```

---

## 2. Module Contract & Team Integration API

Your team's application integrates directly through [`fr::FaceRecognitionModule`](include/fr_module/face_recognition_module.hpp).

### Input & Output Contract
- **Input:** Variable-size BGR frame (`const cv::Mat& image_bgr`) + tracked/detected caller `int person_id`.
- **Output (`fr::AuthResult`):**
  - `status` (`fr::AuthStatus`):
    - `NO_FACE (0)` — No valid face detected in frame.
    - `VERIFYING (1)` — First positive liveness check when temporal confirmation (`liveness_min_real_streak >= 2`) is enabled.
    - `SPOOF_WARNING (2)` — Presentation attack / spoof detected.
    - `UNREGISTERED (3)` — Live real face passed anti-spoofing, but did not match any enrolled template (`similarity < similarity_thresh`).
    - `RECOGNIZED (4)` — Both anti-spoofing and recognition passed; populates `identity` (`std::string`) and `auth_level` (`int`).
  - `person_id`, `identity`, `auth_level`, `similarity`, `liveness_score`, `has_face`, `detection`, `aligned_face`.
- **Registration (`register_user(identity, auth_level, image_bgr)`):** Enforces single-face + liveness verification, extracts normalized 512-D template(s), stores `(identity, auth_level, templates)` up to `max_templates_per_user` (default `5`), and persists binary `FDB2` database (`./weights/enrolled_users_cpp.bin`, backward-compatible reading `FDB1`).

### Drop-in C++ Integration Example

In your project's `CMakeLists.txt`:
```cmake
add_subdirectory(path/to/AI/cpp)
target_link_libraries(your_app PRIVATE face_recognition_module)
```

In your C++ code:
```cpp
#include <fr_module/face_recognition_module.hpp>

fr::PipelineConfig cfg;
cfg.weights_dir = "./weights";
cfg.db_path = "./weights/enrolled_users_cpp.bin";
cfg.fas_backend = "minifasnet";   // or "repghostfas"
cfg.liveness_thresh = 0.50f;      // 0.50 for MiniFASNetV2, 0.695 for RepGhostFAS
cfg.liveness_min_real_streak = 1; // 1 = immediate decision per call, 2 = temporal streak

fr::FaceRecognitionModule module(cfg);

// Enroll a user with name + clearance level:
fr::EnrollResult enr = module.register_user("Khanh", /*auth_level=*/3, enroll_frame_bgr);

// Verify an incoming frame + person_id from upstream detector/tracker:
fr::AuthResult res = module.verify(frame_bgr, /*person_id=*/42);
if (res.status == fr::AuthStatus::SPOOF_WARNING) {
    // Reject spoof
} else if (res.status == fr::AuthStatus::UNREGISTERED) {
    // Live stranger
} else if (res.status == fr::AuthStatus::RECOGNIZED) {
    // Grant access for res.identity at clearance res.auth_level
}
```
> Callers running their own detection/tracking loop (`module.detect_faces(...)` + `fr::ByteTracker`) can call `module.verify_detected(frame_bgr, track_id, face_detection)` to skip re-running SCRFD. `detect_faces()` and `verify_detected()` use separate mutexes (`det_mtx_`, `verify_mtx_`, `state_mtx_`) so fast tracking and slow recognition execute concurrently.

---

## 3. Performance & Jetson Orin Nano Optimizations

### A. Jetson Orin Nano GPU / TensorRT Execution
1. **TensorRT FP16 + Engine Cache (`ort_utils.cpp`):** Automatically enables `TensorrtExecutionProvider` when available (`trt_fp16_enable = 1`, `trt_max_workspace_size = 256 MB`), persists compiled `.engine` files under `./weights/trt_cache` so subsequent launches skip engine compilation, and sets `trt_force_sequential_engine_build = 1` to avoid peak-RAM OOM during parallel builds on the Orin Nano's 8 GB shared memory.
2. **CUDA EP Unified-Memory Tuning (`ort_utils.cpp`):** Appends `CUDAExecutionProvider` as TensorRT op fallback with `OrtCudnnConvAlgoSearchHeuristic` (fast startup), `arena_extend_strategy = 1` (`kSameAsRequested` to prevent doubling allocations on unified LPDDR5), and `do_copy_in_default_stream = 1`.
3. **ARM64 Architecture Flags (`CMakeLists.txt`):** Compiles Release builds with `-O3 -mcpu=native -DNDEBUG` + Link-Time Optimization (`INTERPROCEDURAL_OPTIMIZATION`) on `aarch64` (enabling Cortex-A78AE NEON/FP16/dotprod instructions), and `-O3 -march=native -DNDEBUG` on `x86_64`.
4. **CSI & V4L2 Capture Options (`apps/main.cpp`):** Supports GStreamer hardware capture strings (`--gst-pipeline`, e.g., `nvarguscamerasrc`), sets `CAP_PROP_BUFFERSIZE = 1` and `FOURCC = MJPG` before `1280×720 @ 30 FPS`, and supports `--headless` to skip GUI `cv::Mat::clone()`, HUD drawing, PiP copy, and `cv::imshow`.

### B. CPU, Memory & Latency Optimizations
5. **Dynamic Aspect-Aware Stride-32 SCRFD Padding (`detector.cpp`):** Pads `1280×720` (`640×360` scaled) height to the next multiple of 32 (`640×384`) instead of squaring to `640×640`, preserving `det_scale = 0.5` while removing ~40% wasted FLOPs (use `--no-dynamic-pad` to force fixed `640×640` if desired for fixed-shape TensorRT caches).
6. **Filter-Before-Decode + Precomputed Anchor Stride Grids (`detector.cpp`):** Scans raw `scores` first and only decodes `distance2bbox` and 5-point `distance2kps` on anchors passing `min_score`, using cached `(feat_h, feat_w, stride)` anchor coordinate tables.
7. **Zero-Allocation Tensor Buffers + `__restrict__` Contiguous Loops (`detector.cpp`, `recognizer.cpp`, `antispoof.cpp`):** Pre-allocates ONNX Runtime `input_buf_` and `Ort::MemoryInfo` once per session; fuses uint8 BGR→RGB scaling directly into NCHW planar buffers using `__restrict__` pointers and `isContinuous()` flat loops for NEON/AVX2 vectorization; reuses scratch `cv::Mat` buffers (`canvas_`, `small_`, `lab_`, `crop_buf_`, `border_buf_`, pre-created `cv::CLAHE`) and zero-copy stack `cv::Mat` wrappers in `FivePointAligner`.
8. **$O(N)$ Histogram Lighting Stats + 256-Entry 3-Channel LUT Haze Stretch (`detector.cpp`):** Computes `mean`, `p05`, `p20`, `p95`, and `p02/p98` quantiles via 256-bin histograms on a `160×90` downsample (no pixel sorting) and applies contrast stretching through `cv::LUT(frame_bgr, lut_3ch_, ...)`.
9. **Thread Partitioning (`types.hpp`, `face_recognition_module.cpp`):** Pins OpenCV to `2` threads and splits ORT pools (`det_threads = 4`, `worker_threads = 2`) so background verification does not contend with the fast detection loop.
10. **Asynchronous Capture + Zero-Copy Frame Sharing (`apps/main.cpp`):** Capture thread moves flipped frames (`std::move`) into `std::shared_ptr<const cv::Mat>` slots shared zero-copy with the background verification worker.
11. **Stack-Allocated `7×4` Kalman + Anti-Blink Center-Distance Matching (`tracker.cpp`):** Replaces heap-allocated `cv::KalmanFilter` with fixed-size `float` arrays, pure C++ `solve_hungarian`, responsive velocity process noise (`3e-3`), `match_iou_thresh = 0.20`, and a `1.25×` center-distance fallback so rapid movement preserves track IDs instead of blinking `"VERIFYING..."`.

---

## 4. Build & Usage

### Build (x86_64 Laptop or Jetson Orin Nano)
```bash
mkdir -p cpp/build && cd cpp/build
# Optional on Jetson if ORT is installed in a custom location:
# cmake -DCMAKE_BUILD_TYPE=Release -DONNXRUNTIME_ROOT=/path/to/onnxruntime ..
cmake -DCMAKE_BUILD_TYPE=Release ..
cmake --build . -j4
```

### Jetson Orin Nano Recommended Runtime Prep
```bash
sudo nvpmodel -m 0      # MAXN / highest performance mode
sudo jetson_clocks      # Lock CPU/GPU clocks
```
*(The very first launch compiles TensorRT FP16 engines into `./weights/trt_cache`; subsequent runs load the cached engines in seconds.)*

### Run Interactive Webcam Application
```bash
# Default: MiniFASNetV2 (thresh 0.50) + fine-tuned EdgeFace + 1280x720 MJPG
./cpp/build/face_pipeline

# Prompt or preset identity + auth level:
./cpp/build/face_pipeline --user-name "Khanh" --auth-level 3

# Use RepGhostFAS (thresh 0.695) instead:
./cpp/build/face_pipeline --fas-backend repghostfas

# Jetson CSI camera via GStreamer + headless mode:
./cpp/build/face_pipeline --headless --gst-pipeline \
  "nvarguscamerasrc ! video/x-raw(memory:NVMM),width=1280,height=720,framerate=30/1 ! nvvidconv ! video/x-raw,format=BGRx ! videoconvert ! video/x-raw,format=BGR ! appsink drop=1"
```

Interactive controls:
- **`[R]` / `[S]`**: Register / append a pose template for the active user & auth level.
- **`[N]`**: Prompt in terminal for a new **identity (name)** and **auth level** integer, then capture and enroll.
- **`[C]`**: Clear the enrolled database.
- **`[Q]` / `[ESC]`**: Quit.

### Run Correctness Test Suite
```bash
./cpp/build/test_module <real_img> <spoof_img> <impostor_img>
```
