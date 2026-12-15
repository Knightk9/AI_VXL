# Module Nhận Diện Khuôn Mặt & Chống Giả Mạo C++17 (`fr_module`)

Tài liệu kỹ thuật chi tiết cho thư viện C++17 `face_recognition_module`, ứng dụng webcam/GStreamer thời gian thực `face_pipeline` và bộ kiểm thử `test_module`, tối ưu cho Laptop (x86_64) và NVIDIA Jetson Orin Nano (ARM64 + TensorRT FP16 / CUDA).

---

## 1. Tổng quan & Kiến trúc hệ thống

### 1.1 Mục tiêu thiết kế
Module `fr_module` triển khai toàn bộ pipeline nhận diện khuôn mặt + chống giả mạo (Face Recognition & Presentation Attack Detection) hoàn toàn bằng C++17 trên nền **ONNX Runtime** và **OpenCV**, tách biệt khỏi Python runtime để đạt độ trễ thấp, bộ nhớ ổn định trên hệ thống RAM hợp nhất (Jetson Orin Nano 8 GB) và dễ nhúng trực tiếp vào các ứng dụng C++ khác thông qua facade [`fr::FaceRecognitionModule`](include/fr_module/face_recognition_module.hpp).

### 1.2 Cấu trúc thư mục `Face_Verification/cpp/`

```text
Face_Verification/cpp/
├── CMakeLists.txt                       # Build 3 targets: face_recognition_module (static), face_pipeline, test_module
├── README.md                            # Tài liệu kỹ thuật chi tiết
├── third_party/onnxruntime/include/     # Header ONNX Runtime 1.21.0 C/C++ fallback
├── include/fr_module/
│   ├── types.hpp                        # PipelineConfig, FaceDetection, AuthStatus, AuthResult, EnrollResult, UserRecord
│   ├── ort_utils.hpp                    # Khởi tạo Ort::SessionOptions (TRT/CUDA/CPU), resolve đường dẫn model, bbox_iou, now_seconds
│   ├── aligner.hpp                      # FivePointAligner (chuẩn hóa khuôn mặt 112x112 theo 5 điểm ArcFace)
│   ├── detector.hpp                     # SCRFDDetector (SCRFD_2.5G_KPS + sanity filter + lowlight/haze fallback)
│   ├── recognizer.hpp                   # EdgeFaceONNX (trích xuất embedding 512-D chuẩn hóa L2 + cosine similarity)
│   ├── antispoof.hpp                    # AntiSpoofEngine (MiniFASNetV2 80x80 BGR & RepGhostFAS 3/6-ch 112x112 RGB)
│   ├── tracker.hpp                      # KalmanBoxFilter (7-state), solve_hungarian, FaceTrack, ByteTracker
│   ├── user_db.hpp                      # UserDatabase (định dạng nhị phân FDB2, tương thích đọc FDB1)
│   └── face_recognition_module.hpp      # Public API facade: fr::FaceRecognitionModule
├── src/
│   ├── ort_utils.cpp
│   ├── aligner.cpp
│   ├── detector.cpp
│   ├── recognizer.cpp
│   ├── antispoof.cpp
│   ├── tracker.cpp
│   ├── user_db.cpp
│   └── face_recognition_module.cpp
├── apps/
│   └── main.cpp                         # Ứng dụng đa luồng (Capture thread + Fast loop + Slow verification worker)
└── tests/
    └── test_module.cpp                  # Bộ 8 test chức năng end-to-end
```

### 1.3 Luồng xử lý (Fast Path vs. Slow Path)

```text
[Camera V4L2 / Jetson CSI GStreamer]
   │  (cap_thread: flip nếu V4L2, std::move -> shared_ptr<const cv::Mat>, zero-clone)
   ▼
[Main Thread — Fast Path (mỗi frame)]
   ├─► SCRFDDetector::detect()        (det_mtx_, dynamic stride-32 pad, filter-before-decode, NMS)
   └─► ByteTracker::update()          (7-state Kalman + Hungarian 2-stage + center-distance fallback)
          │
          │  (mỗi reverify_interval_sec = 0.25s/track, đẩy SlowJob vào work_queue maxsize=4)
          ▼
[Slow Worker Thread — FaceRecognitionModule::verify_detected()]
   ├─► 1. AntiSpoofEngine::check_liveness()    (verify_mtx_) -> raw_is_real, raw_live
   ├─► 2. Temporal EMA + Hysteresis + Streak   (state_mtx_)  -> VERIFYING / SPOOF_WARNING / tiếp tục
   ├─► 3. FivePointAligner::align()            (warpAffine 112x112 theo 5 landmarks)
   ├─► 4. EdgeFaceONNX::extract_embedding()    (verify_mtx_, 512-D L2-normalized)
   └─► 5. UserDatabase::match()                (state_mtx_, max cosine dot-product)
          └─► AuthResult: RECOGNIZED (identity, auth_level) hoặc UNREGISTERED
```

### 1.4 Định dạng dữ liệu Vào / Ra của toàn khối (Module I/O Contract)

#### A. Giao diện Public C++ API (`fr::FaceRecognitionModule`)

| Phương thức | Dữ liệu đầu vào (Input) | Dữ liệu đầu ra (Output) | Ghi chú |
| :--- | :--- | :--- | :--- |
| `verify(image_bgr, person_id)` | `const cv::Mat& image_bgr` (`CV_8UC3` BGR, kích thước `H×W` bất kỳ)<br>`int person_id` (ID người dùng / track từ caller) | `fr::AuthResult` | Tự chạy SCRFD chọn mặt lớn nhất rồi qua Anti-Spoof + Align + EdgeFace + DB |
| `verify_detected(image_bgr, person_id, face)` | `const cv::Mat& image_bgr` (`CV_8UC3` BGR)<br>`int person_id`<br>`const FaceDetection& face` | `fr::AuthResult` | Bỏ qua bước SCRFD khi caller đã có sẵn bbox & 5 landmarks |
| `register_user(identity, auth_level, image_bgr)` | `const std::string& identity` (UTF-8, khác rỗng)<br>`int auth_level`<br>`const cv::Mat& image_bgr` (`CV_8UC3` BGR) | `fr::EnrollResult` + ghi DB `FDB2` + ảnh `<weights_dir>/enrolled_<identity>.jpg` (`112×112` `CV_8UC3` BGR) | Yêu cầu đúng 1 khuôn mặt thật hợp lệ trong khung hình |
| `detect_faces(image_bgr, min_score)` | `const cv::Mat& image_bgr` (`CV_8UC3` BGR)<br>`float min_score` (`[0.0 .. 1.0]`) | `std::vector<fr::FaceDetection>` | Danh sách khuôn mặt đã qua NMS & sanity filter |
| `align_face(image_bgr, landmarks)` | `const cv::Mat& image_bgr` (`CV_8UC3` BGR)<br>`const std::array<cv::Point2f, 5>& landmarks` | `cv::Mat` (`aligned_size × aligned_size`, mặc định `112×112` `CV_8UC3` BGR) | Căn chỉnh theo 5 điểm chuẩn ArcFace |
| `list_users()` | *(không)* | `std::vector<std::pair<std::string, int>>` | Danh sách `{identity, auth_level}` |
| `remove_user(identity)` / `clear_users()` | `const std::string& identity` / *(không)* | `bool` / `void` (cập nhật file DB trên đĩa) | Xóa 1 user hoặc toàn bộ DB |
| `reset_person(person_id)` / `prune_persons(active_ids)` | `int person_id` / `const std::unordered_set<int>&` | `void` | Xóa trạng thái liveness EMA/streak theo ID |

#### B. Chi tiết định dạng các Struct Vào / Ra cốt lõi (`types.hpp`)
- **`fr::FaceDetection`**:
  - `bbox`: `std::array<float, 4>` = `[x1, y1, x2, y2]` theo tọa độ pixel ảnh gốc.
  - `score`: `float` (`[0.0 .. 1.0]`), độ tin cậy phát hiện khuôn mặt.
  - `landmarks`: `std::array<cv::Point2f, 5>` theo thứ tự `[left_eye, right_eye, nose_tip, left_mouth, right_mouth]` (tọa độ pixel ảnh gốc).
- **`fr::AuthResult`**:
  - `status`: `fr::AuthStatus` (`NO_FACE=0`, `VERIFYING=1`, `SPOOF_WARNING=2`, `UNREGISTERED=3`, `RECOGNIZED=4`).
  - `person_id`: `int` (truyền lại từ caller).
  - `identity`: `std::string` (tên người dùng khi `RECOGNIZED`; chuỗi rỗng ở các trạng thái khác).
  - `auth_level`: `int` (cấp quyền khi `RECOGNIZED`; `0` ở các trạng thái khác).
  - `similarity`: `float` (`[0.0 .. 1.0]`, làm tròn 3 chữ số thập phân — cosine similarity lớn nhất).
  - `liveness_score`: `float` (`[0.0 .. 1.0]`, làm tròn 3 chữ số thập phân — giá trị EMA liveness).
  - `has_face`: `bool` (`false` khi `NO_FACE`, `true` ở các trạng thái còn lại).
  - `detection`: `fr::FaceDetection` (bbox, score, 5 landmarks của khuôn mặt được đánh giá).
  - `aligned_face`: `cv::Mat` (`112×112` `CV_8UC3` BGR — **chỉ được gán khi vượt qua liveness**, rỗng nếu `NO_FACE` / `VERIFYING` / `SPOOF_WARNING`).
- **`fr::EnrollResult`**:
  - `success` (`bool`), `message` (`std::string`), `identity` (`std::string`), `auth_level` (`int`), `template_count` (`int`, `1..max_templates_per_user`), `liveness_score` (`float`).

#### C. Đầu vào / Đầu ra của ứng dụng thực thi `face_pipeline` (`apps/main.cpp`)
- **Đầu vào:** Luồng video V4L2 (`MJPG 1280×720 @ 30 FPS`, lật ngang) hoặc GStreamer (`--gst-pipeline`), các CLI flags cấu hình, ảnh đăng ký tĩnh tùy chọn (`--signup-image`), và phím tương tác (`[R]/[S]/[N]/[C]/[Q]`).
- **Đầu ra:** Cửa sổ OpenCV HUD (`1280×720` kèm PiP `112×112` ở góc phải trên, hoặc log console khi bật `--headless`), file DB nhị phân `FDB2` tại `--db-path`, và ảnh mẫu `<weights_dir>/enrolled_<identity>.jpg`.

---

## 2. Đặc tả kỹ thuật & Định dạng Vào / Ra từng module con

### Bảng tổng hợp Vào / Ra giữa các khối con

| Khối con | Input chính | Output chính | Tensor ONNX (nếu có) |
| :--- | :--- | :--- | :--- |
| **`ort_utils`** | `PipelineConfig`, `intra_threads`, custom paths | `Ort::SessionOptions`, tên EP, đường dẫn ONNX & cờ `is_minifasnet` | — |
| **`SCRFDDetector`** | `cv::Mat` (`CV_8UC3` BGR `H×W`), `min_score` | `std::vector<FaceDetection>` (`[x1,y1,x2,y2]`, `score`, 5 pts) | In: `float32[1,3,Hc,Wc]` RGB `(x-127.5)/128`<br>Out: 9 tensors (scores/bboxes/kps × 3 strides) |
| **`ByteTracker`** | `std::vector<FaceDetection>` | `std::vector<FaceTrack>` (`track_id`, `bbox`, `raw_bbox`, `landmarks`, `hits`) | — |
| **`AntiSpoofEngine`** | `cv::Mat` (`CV_8UC3` BGR), `bbox[4]` | `std::pair<bool, float>` (`{is_real, real_prob}`) | MiniFAS: `float32[1,3,80,80]` BGR `[0..255]`<br>RepGhost: `float32[1,3\|6,112,112]` RGB `[0..1]`<br>Out: `float32[1,n_cls]` logits |
| **`FivePointAligner`** | `cv::Mat` (`CV_8UC3` BGR), 5 `cv::Point2f` | `cv::Mat` (`112×112` `CV_8UC3` BGR đã align) | — |
| **`EdgeFaceONNX`** | `cv::Mat` (`112×112` `CV_8UC3` BGR) | `std::vector<float>` (`512` chiều L2-norm) / cosine `float` | In: `float32[1,3,112,112]` RGB `[-1..1]`<br>Out: `float32[1,512]` |
| **`FaceRecognitionModule`** | `cv::Mat` BGR + `person_id` (+ `FaceDetection`) | `fr::AuthResult` / `fr::EnrollResult` | Điều phối Fast/Slow + EMA/Streak |
| **`UserDatabase`** | `embedding[512]`, `identity`, `auth_level` | `fr::MatchResult`, file nhị phân `FDB2` | — |

### 2.1 Khởi tạo ONNX Runtime & Resolve Weights (`ort_utils.hpp` / `ort_utils.cpp`)

- **Định dạng Vào / Ra:**
  - `make_session_options(const PipelineConfig& cfg, int intra_threads, std::string& ep_used)` $\rightarrow$ `Ort::SessionOptions` (ghi tên provider đã chọn vào `ep_used`, ví dụ `"TensorRT(FP16)+CUDA"` hoặc `"CPUExecutionProvider"`).
  - `resolve_scrfd_path(cfg, custom)` $\rightarrow$ `std::string`; `resolve_edgeface_path(cfg, custom)` $\rightarrow$ `std::string`.
  - `resolve_fas_path(cfg, custom_ckpt)` $\rightarrow$ `std::pair<std::string, bool>` (`{onnx_path, is_minifasnet}`).
  - `bbox_iou(const std::array<float, 4>& a, const std::array<float, 4>& b)` $\rightarrow$ `float` (`[0.0 .. 1.0]`); `now_seconds()` $\rightarrow$ `double` (giây từ `steady_clock`).

#### Thứ tự ưu tiên Execution Provider (EP)
Hàm `make_session_options(cfg, intra_threads, ep_used)` cấu hình session theo chế độ `ORT_SEQUENTIAL`, `ORT_ENABLE_ALL`, bật CPU Memory Arena & Memory Pattern, `inter_op_num_threads = 1`, `intra_op_num_threads = max(1, intra_threads)`, sau đó gắn EP theo thứ tự:
1. **`TensorrtExecutionProvider`** (nếu `cfg.enable_tensorrt == true` và có sẵn trong `Ort::GetAvailableProviders()`):
   - `device_id = 0`
   - `trt_fp16_enable = cfg.enable_trt_fp16 ? 1 : 0` (mặc định bật FP16)
   - `trt_max_workspace_size = max(64, cfg.trt_max_workspace_mb) * 1024 * 1024` (mặc định `256 MB`)
   - `trt_max_partition_iterations = 1000`, `trt_min_subgraph_size = 1`
   - `trt_engine_cache_enable = 1`, lưu cache engine tại `cfg.trt_cache_dir` (`./weights/trt_cache`) để các lần chạy sau nạp trực tiếp mà không biên dịch lại.
   - `trt_force_sequential_engine_build = 1`: ép build tuần tự từng subgraph để tránh tràn RAM đỉnh (OOM) trên bộ nhớ chia sẻ 8 GB của Jetson Orin Nano.
2. **`CUDAExecutionProvider`** (làm fallback cho các op TensorRT không hỗ trợ hoặc chạy thuần CUDA):
   - `cudnn_conv_algo_search = OrtCudnnConvAlgoSearchHeuristic` (khởi động nhanh, không exhaustive tuning)
   - `arena_extend_strategy = 1` (`kSameAsRequested`, tránh nhân đôi cấp phát bộ nhớ đột biến trên LPDDR5 unified memory)
   - `do_copy_in_default_stream = 1`
3. **`CPUExecutionProvider`**: tự động dùng khi không có GPU/TRT.

#### Tự động chọn file weights
- `resolve_scrfd_path`: dùng `custom` nếu truyền vào; mặc định `<weights_dir>/scrfd_2.5g_bnkps.onnx`.
- `resolve_edgeface_path`: ưu tiên `<weights_dir>/edgeface_finetuned.onnx`; nếu chưa có sẽ fallback về `<weights_dir>/edgeface_xs_gamma_06.onnx`.
- `resolve_fas_path`:
  - `fas_backend == "minifasnet"` (mặc định): `<weights_dir>/MiniFASNetV2.onnx` (`is_minifasnet = true`).
  - `fas_backend == "repghostfas"`: `<weights_dir>/repghostfas_finetuned.onnx` (`is_minifasnet = false`).
  - `fas_backend == "auto"`: ưu tiên `MiniFASNetV2.onnx` nếu tồn tại, không có mới fallback sang `repghostfas_finetuned.onnx`. Nếu truyền đường dẫn custom với `"auto"`, kiểm tra chuỗi tên file có chứa `"minifas"` (không phân biệt hoa thường).

> **Lưu ý thực nghiệm:** Nên giữ mặc định dùng **`edgeface_finetuned.onnx`** kết hợp với **`MiniFASNetV2.onnx`** (`--fas-backend minifasnet`). Weight `repghostfas_finetuned.onnx` hiện tại cho kết quả chống giả mạo kém ổn định hơn trên webcam thực tế so với `MiniFASNetV2.onnx`.

---

### 2.2 Phát hiện khuôn mặt & Fallback ánh sáng yếu (`detector.hpp` / `detector.cpp`)

Lớp `SCRFDDetector` bọc mô hình SCRFD 2.5G kèm 5 điểm mốc (`leye`, `reye`, `nose`, `lmouth`, `rmouth`):

- **Định dạng Vào / Ra:**
  - **C++ API (`detect`):** Input là `const cv::Mat& frame_bgr` (`CV_8UC3` BGR kích thước `H×W` bất kỳ) và `float min_score`; Output là `std::vector<FaceDetection>` (tọa độ `bbox` và 5 `landmarks` đã quy đổi về pixel ảnh gốc, qua NMS `0.40` và sanity filter).
  - **ONNX Tensor I/O:** Input `float32[1, 3, canvas_h, canvas_w]` (RGB NCHW, chuẩn hóa `(x - 127.5) / 128.0`); Output gồm 9 tensors ứng với 3 FPN strides `{8, 16, 32}` (`outs[0..2]` scores `[N_s, 1]`, `outs[3..5]` bbox distances `[N_s, 4]`, `outs[6..8]` landmark offsets `[N_s, 10]`, với `N_s = (canvas_h / s) * (canvas_w / s) * 2`).

1. **Tiền xử lý & Dynamic Stride-32 Padding (`enable_dynamic_pad = true`):**
   - Resize khung hình bảo toàn tỉ lệ sao cho vừa khung tối đa `det_size_w × det_size_h` (`640×640`).
   - Khi `enable_dynamic_pad == true`, kích thước canvas được làm tròn lên bội số của 32 (`((dim + 31) / 32) * 32`). Với đầu vào `1280×720`, ảnh resize thành `640×360` và pad thành **`640×384`** thay vì `640×640` — giữ nguyên `det_scale = 0.5` nhưng giảm ~40% số phép tính FLOPs.
   - Đóng gói BGR uint8 → NCHW RGB float32 theo công thức `(x - 127.5) / 128.0` trực tiếp vào `input_buf_` cấp phát sẵn (dùng con trỏ `__restrict__` và nhánh vòng lặp phẳng khi `canvas_.isContinuous()` để trình biên dịch tự vector hóa NEON/AVX2).
2. **Decode FPN & Filter-Before-Decode:**
   - Duyệt 3 tầng stride `{8, 16, 32}` (`kFmc = 3`), mỗi ô lưới có 2 anchor. Bảng tọa độ anchor `(fh, fw, stride)` được cache trong `anchor_cache_`.
   - Kiểm tra `scores[a] >= min_score` trước khi giải mã `distance2bbox` và `distance2kps` (tiết kiệm chi phí giải mã trên các anchor nền).
   - Sắp xếp giảm dần theo `score` và áp dụng Greedy NMS với ngưỡng `kNmsThresh = 0.40f`.
3. **Bộ lọc hình học khuôn mặt (`is_valid_face`, bật khi `enable_face_sanity_filter = true`):**
   Loại bỏ false positive từ nền/vật thể khi thỏa bất kỳ điều kiện nào sau đây:
   - Chiều rộng hoặc chiều cao bbox `< min_face_size` (mặc định `24 px`).
   - Tỉ lệ khung `bw / bh` nằm ngoài `[0.40, 2.0]`.
   - Bất kỳ landmark nào nằm ngoài vùng bbox nới rộng ±25%.
   - Trung bình tung độ miệng không nằm dưới trung bình tung độ mắt tối thiểu `0.08 * bh`, hoặc mũi lệch ngoài khoảng `[eye_y - 0.15*bh, mouth_y + 0.15*bh]`.
   - Khoảng cách hai mắt `< 0.10 * bw`.
4. **Adaptive Low-Light & Haze/Backlight Fallback (`enable_lowlight_fallback = true`):**
   - Chỉ kích hoạt khi `max_score < cfg_.track_high_thresh` (`0.50`).
   - Resize nhanh về `160×90`, chuyển sang không gian CIE `Lab`, lập histogram 256 bin trên kênh `L` (độ phức tạp $O(N)$, không sắp xếp pixel) để tính `mean_l`, `p05_l`, `p20_l`, `p95_l`:
     - **Low-light (`mean_l < 95.0`):** áp dụng CLAHE (`clipLimit=2.2`, `tileGridSize=8×8`) trên kênh `L` + Gamma LUT $\gamma = 0.60$.
     - **Haze / Ngược sáng (`(p95_l - p20_l) > 140.0` hoặc `(p05_l > 30.0 && (p95_l - p05_l) < 200.0)`):** giãn tương phản 2%–98% trên từng kênh BGR qua `cv::LUT(frame_bgr, lut_3ch_, ...)` kết hợp CLAHE kênh `L`.
   - Chạy lại `run_raw_detect()` trên ảnh tăng cường, gộp với kết quả gốc bằng NMS theo `score` (`IoU >= 0.45`).

---

### 2.3 Căn chỉnh khuôn mặt 5 điểm (`aligner.hpp` / `aligner.cpp`)

`FivePointAligner` chuẩn hóa khuôn mặt về kích thước `output_size × output_size` (mặc định `112×112`):
- **Định dạng Vào / Ra (`align`):**
  - **Input:** `const cv::Mat& frame_bgr` (`CV_8UC3` BGR) + `const std::array<cv::Point2f, 5>& landmarks` (5 điểm pixel theo thứ tự `[leye, reye, nose, lmouth, rmouth]`).
  - **Output:** `cv::Mat` kích thước `output_size × output_size` (mặc định `112×112`), định dạng `CV_8UC3` BGR.
- Tọa độ chuẩn ArcFace cho `112×112`:
  - Mắt trái: `(38.2946, 51.6963)`
  - Mắt phải: `(73.5318, 51.5014)`
  - Đầu mũi: `(56.0252, 71.7366)`
  - Khóe miệng trái: `(41.5493, 92.3655)`
  - Khóe miệng phải: `(70.7299, 92.2041)`
- Tạo non-owning `cv::Mat` trên stack trỏ trực tiếp tới mảng `landmarks` đầu vào (zero heap allocation), ước lượng ma trận biến đổi đồng dạng 4-DOF bằng `cv::estimateAffinePartial2D(..., cv::LMEDS)`. Nếu suy biến (ma trận rỗng), fallback sang biến đổi affine 3 điểm (`leye, reye, nose`) qua `cv::getAffineTransform`.
- Warp bằng `cv::warpAffine` với `cv::INTER_LINEAR` và `cv::BORDER_CONSTANT`.

---

### 2.4 Theo dõi đa khuôn mặt ByteTrack (`tracker.hpp` / `tracker.cpp`)

- **Định dạng Vào / Ra:**
  - `ByteTracker::update(const std::vector<FaceDetection>& detections)` $\rightarrow$ `std::vector<FaceTrack>` (chỉ trả về các track đã xác nhận `hits >= min_track_hits`). Mỗi `FaceTrack` gồm: `track_id` (`int`), `bbox` (`std::array<float, 4>` đã lọc Kalman), `raw_bbox` (`std::array<float, 4>` từ detector), `score` (`float`), `landmarks` (`std::array<cv::Point2f, 5>`), `tracked` (`bool`), `frame_id`, `time_since_update`, `hits`.
  - `KalmanBoxFilter::predict()` / `update(bbox)`: nhận và trả về `std::array<float, 4>` `[x1, y1, x2, y2]` (nội bộ ánh xạ sang vector đo `z = [cx, cy, s, r]`).
  - `solve_hungarian(const std::vector<std::vector<float>>& cost)` $\rightarrow$ `std::vector<int>` kích thước `n` (chỉ số cột được gán cho từng hàng, hoặc `-1` nếu chưa ghép).

1. **`KalmanBoxFilter` (không phụ thuộc `cv::KalmanFilter` heap-allocated):**
   - Vector trạng thái 7 chiều trên stack: $x = [c_x, c_y, s, r, v_x, v_y, v_s]^\top$ với diện tích $s = w \cdot h$, tỉ lệ $r = w / h$.
   - Đo đạc 4 chiều: $z = [c_x, c_y, s, r]^\top$.
   - Nhiễu quá trình: vị trí/kích thước $Q_{0..3} = 10^{-2}$, vận tốc $Q_{4..6} = 3 \times 10^{-3}$ (bám nhanh khi đầu di chuyển); nhiễu đo đạc $R = 10^{-1}$.
   - Nghịch đảo ma trận $S$ kích thước $4 \times 4$ bằng khử Gauss-Jordan tại chỗ.
2. **Liên kết 2 chặng (`ByteTracker::update`):**
   - Chia detection thành `dets_high` (`score >= track_high_thresh = 0.50`) và `dets_low` (`track_low_thresh = 0.25 <= score < 0.50`).
   - Giải bài toán gán tối ưu bằng `solve_hungarian` (thuật toán Hungarian $O(n^2 m)$ thuần C++).
   - **Chặng 1:** Khớp toàn bộ `tracked_ + lost_` với `dets_high` (ngưỡng `match_iou_thresh = 0.20`).
   - **Chặng 2:** Khớp các track còn active chưa ghép được với `dets_low` (ngưỡng `max(0.15, match_iou_thresh)`).
   - **Anti-Blink Center-Distance Fallback:** Khi `IoU < iou_thresh` (ví dụ quay đầu nhanh gây trượt bbox), nếu tỉ lệ diện tích `area_ratio` nằm trong `[0.4, 2.5]` và khoảng cách tâm `dist <= center_dist_thresh_mult * max(tw, th, dw, dh)` (mặc định `1.25×`), tracker vẫn nối lại vào track cũ với chi phí `0.1 + dist / max_dist`, tránh rớt ID và nhấp nháy nhãn `"VERIFYING..."`.
   - Khởi tạo track mới từ `dets_high` chưa ghép (`score >= new_track_thresh`), giữ track mất dấu tối đa `max_frames_lost = 30` frame, và chỉ trả ra các track đã xác nhận (`hits >= min_track_hits = 2`).

---

### 2.5 Chống giả mạo (`antispoof.hpp` / `antispoof.cpp`)

`AntiSpoofEngine` tự động đọc shape đầu vào từ metadata của ONNX graph (`in_chans_`, `in_h_`, `in_w_`) và hỗ trợ hai kiến trúc:

- **Định dạng Vào / Ra (`check_liveness`):**
  - **C++ API:** Input là `const cv::Mat& frame_bgr` (`CV_8UC3` BGR) và `const std::array<float, 4>& bbox` (`[x1, y1, x2, y2]` pixel); Output là `std::pair<bool, float>` gồm `{is_real, real_prob}` (`real_prob` trong `[0.0 .. 1.0]`, làm tròn 3 chữ số thập phân).
  - **ONNX Tensor Output:** `float32[1, n_cls]` logits thô; tính softmax và lấy xác suất lớp `1` (`softmax[1]`) làm `real_prob`.

| Tham số / Hành vi | **MiniFASNetV2** (`is_minifasnet = true`) | **RepGhostFAS** (`is_minifasnet = false`) |
| :--- | :--- | :--- |
| Kích thước tensor mặc định | `[1, 3, 80, 80]` | `[1, 3 hoặc 6, 112, 112]` |
| Kênh màu & Chuẩn hóa | **BGR thô** `[0.0 .. 255.0]` | **RGB chuẩn hóa** `[0.0 .. 1.0]` (`* 1/255.0`) |
| Vùng crop | `crop_with_scale` với `fas_crop_scale = 2.7` | Kênh `0..2`: `crop_with_scale(2.7)`; nếu `in_chans == 6`, kênh `3..5` ghép thêm `crop_native_patch` 1:1 quanh tâm (`BORDER_REFLECT_101`) |
| Luật quyết định | `argmax == 1 && softmax[1] >= liveness_thresh` (`0.50`) | `softmax[1] >= liveness_thresh` (`0.695`) |

---

### 2.6 Trích xuất đặc trưng nhận diện (`recognizer.hpp` / `recognizer.cpp`)

`EdgeFaceONNX` nhận ảnh đã align `112×112` BGR:
- **Định dạng Vào / Ra:**
  - **C++ API:**
    - `extract_embedding(const cv::Mat& aligned_bgr_112)` (`112×112` `CV_8UC3` BGR; tự resize nếu khác cỡ) $\rightarrow$ `std::vector<float>` (`512` phần tử, chuẩn hóa L2 `||v||_2 = 1`).
    - `build_enrollment_templates(const cv::Mat& aligned_bgr_112)` $\rightarrow$ `std::vector<std::vector<float>>` (`1` vector 512-D, hoặc `2` vector nếu bật `enable_synth_mask_template`).
    - `compute_template_similarity(emb, refs)` $\rightarrow$ `float` (max cosine dot-product trong `[-1.0 .. 1.0]`, trả `-1.0` nếu `refs` rỗng).
  - **ONNX Tensor I/O:** Input `float32[1, 3, 112, 112]` (RGB NCHW chuẩn hóa `[-1.0, 1.0]`); Output `float32[1, 512]` raw embedding (sau đó chuẩn hóa L2 trong C++).
- Đóng gói BGR → NCHW RGB chuẩn hóa về `[-1.0, 1.0]` qua công thức `pixel * (1 / 127.5) - 1.0`, chạy inference ra vector 512 chiều rồi chuẩn hóa L2.
- Các cờ tăng cường suy luận (mặc định `false` để tối đa tốc độ):
  - `enable_roi_enhance`: nếu kênh `L` trung bình trên ảnh aligned `< 80.0`, chạy CLAHE (`2.0, 4×4`) + gamma thích nghi `clamp(mean_l / 95.0, 0.55, 0.95)`.
  - `enable_flip_tta`: cộng vector embedding của ảnh gốc và ảnh lật ngang rồi chuẩn hóa L2 lại.
  - `enable_synth_mask_template`: khi đăng ký (`build_enrollment_templates`), tạo thêm 1 template phụ che vùng mũi-miệng bằng đa giác màu đồng nhất để tăng độ bền khi đeo khẩu trang.
- So khớp: `compute_template_similarity` tính tích vô hướng (`dot product`) giữa embedding đầu vào và toàn bộ template của user, lấy giá trị lớn nhất (`max cosine similarity`).

---

### 2.7 Quản lý trạng thái & Đa luồng (`face_recognition_module.hpp` / `face_recognition_module.cpp`)

- **Định dạng Vào / Ra nội bộ (`evaluate_face`):** Nhận `frame_bgr` (`CV_8UC3`), `person_id` (`int`), `face` (`FaceDetection`) cùng trạng thái lịch sử `PersonLivenessState{liveness_ema, is_real, real_streak, fake_streak}` được tra cứu/cập nhật theo `person_id` trong `person_states_`, trả ra `fr::AuthResult` hoàn chỉnh.

1. **Làm mượt liveness theo thời gian (`evaluate_face`, khóa theo `person_id`):**
   - Tính trung bình trượt mũ: $\text{ema}_t = \alpha \cdot \text{raw\_live}_t + (1 - \alpha) \cdot \text{ema}_{t-1}$ với $\alpha = 0.45$.
   - Theo dõi `real_streak` và `fake_streak` liên tiếp.
   - **Nếu `liveness_min_real_streak >= 2` (mặc định `2`):**
     - Frame thật đầu tiên khi chưa có quyết định trước đó (`!state.is_real.has_value()`) trả về `AuthStatus::VERIFYING`.
     - Chỉ xác nhận thật khi `ema >= liveness_thresh && real_streak >= liveness_min_real_streak`.
     - Khi đang ở trạng thái thật, giữ ổn định bằng vùng trễ (hysteresis): chỉ tụt xuống giả mạo nếu `ema < (liveness_thresh - liveness_hysteresis)` (`0.10`) **hoặc** (`raw_live < 0.35 && fake_streak >= 2`).
   - **Nếu `liveness_min_real_streak <= 1`:** quyết định ngay ở lần gọi đầu tiên (`ema >= liveness_thresh && raw_is_real`), vẫn giữ hysteresis khi đang là thật.
2. **Khóa đa luồng (3 mutex độc lập):**
   - `det_mtx_`: bảo vệ `SCRFDDetector` (Fast Path).
   - `verify_mtx_`: bảo vệ `AntiSpoofEngine` và `EdgeFaceONNX` (Slow Worker Path).
   - `state_mtx_`: bảo vệ `person_states_` và `UserDatabase` (`db_`).
   - Thiết kế tách mutex này cho phép `detect_faces()` và `verify_detected()` chạy song song không nghẽn lẫn nhau.

---

### 2.8 Cơ sở dữ liệu người dùng nhị phân (`user_db.hpp` / `user_db.cpp`)

`UserDatabase` lưu danh sách người dùng và template 512-D trên đĩa (`./weights/enrolled_users_cpp.bin`) bằng định dạng nhị phân **FDB2** (hỗ trợ đọc ngược chuẩn cũ **FDB1**, tự gán `auth_level = 1`):

- **Định dạng Vào / Ra C++ API:**
  - `load(path)` / `save(path)` $\rightarrow$ `bool`.
  - `upsert_user(identity, auth_level, new_templates, max_templates)` $\rightarrow$ `int` (tổng số template hiện có của user sau khi thêm/cắt FIFO).
  - `match(const std::vector<float>& embedding_512, float similarity_thresh)` $\rightarrow$ `fr::MatchResult{bool matched, std::string identity, int auth_level, float similarity}`.
  - `list_users()` $\rightarrow$ `std::vector<std::pair<std::string, int>>` (`{identity, auth_level}`).
  - Lưu trữ nội bộ dạng `std::map<std::string, UserRecord>` với `UserRecord{identity, auth_level, std::vector<std::vector<float>> templates}` (`kEmbeddingDim = 512`).

```text
[Header]
  4 bytes : Magic "FDB2" (hoặc "FDB1")
  4 bytes : uint32_t num_users

[Lặp num_users lần]
  4 bytes             : uint32_t name_len (1 .. 4096)
  name_len bytes      : char[] identity (UTF-8, không null-terminator)
  4 bytes (chỉ FDB2)  : int32_t auth_level
  4 bytes             : uint32_t num_templates (<= 1024)
  num_templates * 512 * 4 bytes : float32[] embedding (đã chuẩn hóa L2)
```

- Khi `upsert_user`, nếu số template vượt `max_templates_per_user` (mặc định `5`), các template cũ nhất ở đầu vector sẽ bị đẩy ra (sliding window FIFO).
- Khi gọi `register_user()`, ngoài ghi file `.bin`, module còn lưu ảnh khuôn mặt chuẩn hóa `112×112` tại `<weights_dir>/enrolled_<identity>.jpg` và xóa bộ nhớ cache `person_states_` để ép đánh giá lại.

---

## 3. Public C++ API & Cấu hình `fr::PipelineConfig`

### 3.1 Các kiểu dữ liệu chính (`types.hpp`)
- **`fr::AuthStatus`**:
  - `NO_FACE (0)`: Không phát hiện thấy khuôn mặt hợp lệ.
  - `VERIFYING (1)`: Frame đầu tiên đạt liveness khi `liveness_min_real_streak >= 2`, đang chờ frame kế tiếp xác nhận.
  - `SPOOF_WARNING (2)`: Bị phát hiện giả mạo (ảnh/màn hình).
  - `UNREGISTERED (3)`: Người thật nhưng cosine similarity cao nhất `< similarity_thresh`.
  - `RECOGNIZED (4)`: Người thật và khớp danh tính (`identity`, `auth_level`).
- **`fr::AuthResult`**: `status`, `person_id`, `identity`, `auth_level`, `similarity`, `liveness_score`, `has_face`, `detection` (`bbox`, `score`, `landmarks`), `aligned_face` (`112×112` BGR khi qua liveness).
- **`fr::EnrollResult`**: `success`, `message`, `identity`, `auth_level`, `template_count`, `liveness_score`.

### 3.2 Tham số `fr::PipelineConfig` (giá trị mặc định)

| Nhóm | Trường | Mặc định | Mô tả |
| :--- | :--- | :--- | :--- |
| **Camera** | `camera_id`, `frame_width`, `frame_height`, `target_fps` | `0`, `1280`, `720`, `30` | Cấu hình luồng V4L2 |
| **SCRFD** | `det_size_w`, `det_size_h`, `enable_dynamic_pad` | `640`, `640`, `true` | Kích thước tối đa & stride-32 pad |
| **Sanity Filter** | `min_face_size`, `enable_face_sanity_filter` | `24`, `true` | Lọc kích thước tối thiểu & hình học 5 điểm |
| **ByteTrack** | `track_high_thresh`, `track_low_thresh`, `new_track_thresh` | `0.50`, `0.25`, `0.50` | Ngưỡng 2-stage ByteTrack |
| **ByteTrack** | `match_iou_thresh`, `center_dist_thresh_mult` | `0.20`, `1.25` | Ngưỡng IoU & fallback khoảng cách tâm |
| **ByteTrack** | `max_frames_lost`, `min_track_hits` | `30`, `2` | Thời gian giữ track mất dấu & số hit xác nhận |
| **EdgeFace** | `aligned_size`, `similarity_thresh`, `max_templates_per_user` | `112`, `0.48`, `5` | Kích thước align, ngưỡng cosine, số mẫu/user |
| **Anti-Spoof** | `fas_backend`, `liveness_thresh`, `fas_crop_scale` | `"minifasnet"`, `0.50`, `2.7` | Backend (`auto`/`minifasnet`/`repghostfas`) & tỉ lệ crop |
| **Temporal FAS** | `liveness_ema_alpha`, `liveness_hysteresis`, `liveness_min_real_streak` | `0.45`, `0.10`, `2` | EMA, vùng trễ và số frame thật liên tiếp |
| **Enhance Flags** | `enable_lowlight_fallback`, `enable_roi_enhance`, `enable_flip_tta`, `enable_synth_mask_template` | `true`, `false`, `false`, `false` | Cờ tăng cường không cần train lại |
| **Async & Thread** | `reverify_interval_sec`, `queue_maxsize`, `det_threads`, `worker_threads` | `0.25`, `4`, `4`, `2` | Chu kỳ kiểm tra lại & phân vùng thread ORT |
| **GPU / Jetson** | `enable_tensorrt`, `enable_trt_fp16`, `trt_max_workspace_mb`, `trt_cache_dir`, `enable_cuda` | `true`, `true`, `256`, `"./weights/trt_cache"`, `true` | TensorRT FP16 + cache + CUDA fallback |
| **Capture / UI** | `gst_pipeline`, `headless` | `""`, `false` | Pipeline GStreamer & tắt GUI |
| **Paths** | `weights_dir`, `db_path` | `"./weights"`, `"./weights/enrolled_users_cpp.bin"` | Thư mục model & file DB nhị phân |

### 3.3 Nhúng vào dự án CMake khác

Trong `CMakeLists.txt` của ứng dụng ngoài:
```cmake
add_subdirectory(path/to/AI/Face_Verification/cpp)
target_link_libraries(your_app PRIVATE face_recognition_module)
```

Ví dụ sử dụng tối giản trong C++:
```cpp
#include <fr_module/face_recognition_module.hpp>

fr::PipelineConfig cfg;
cfg.weights_dir = "./weights";
cfg.db_path = "./weights/enrolled_users_cpp.bin";
cfg.fas_backend = "minifasnet";
cfg.liveness_thresh = 0.50f;
cfg.liveness_min_real_streak = 1; // 1 = quyết định tức thì trong 1 lần gọi verify()

fr::FaceRecognitionModule module(cfg);

// Đăng ký khuôn mặt (yêu cầu đúng 1 khuôn mặt thật trong khung hình)
fr::EnrollResult enr = module.register_user("Khanh", /*auth_level=*/3, enroll_frame_bgr);

// Xác thực trực tiếp từ frame + ID đối tượng (hoặc gọi verify_detected nếu đã có FaceDetection)
fr::AuthResult res = module.verify(frame_bgr, /*person_id=*/42);
if (res.status == fr::AuthStatus::RECOGNIZED) {
    // Cho phép truy cập với res.identity và cấp quyền res.auth_level
}
```

---

## 4. Ứng dụng `face_pipeline` (`apps/main.cpp`)

`face_pipeline` chạy 3 luồng độc lập:
1. **`cap_thread`:** Đọc frame liên tục từ V4L2 (`FOURCC=MJPG`, `BUFFERSIZE=1`, `1280×720 @ 30 FPS`) hoặc `cv::CAP_GSTREAMER`; lật ngang (`cv::flip`) nếu là V4L2 webcam và đẩy vào `latest_frame` (`std::shared_ptr<const cv::Mat>`).
2. **Main thread:** Chờ `cap_cv` (timeout `50 ms`), chạy `detect_faces(..., cfg.track_low_thresh)` + `ByteTracker::update()`, đẩy `SlowJob` vào `work_queue` (tối đa `queue_maxsize = 4`, chu kỳ `reverify_interval_sec = 0.25s`), dọn các track hết hạn bằng `module.prune_persons(keep_ids)` và vẽ HUD + PiP `112×112` (trừ khi bật `--headless`).
3. **`slow_worker`:** Rút job từ `work_queue`, gọi `module.verify_detected(...)` và cập nhật bảng trạng thái `track_states`.

### 4.1 Tham số dòng lệnh (CLI Flags)

| Flag | Mặc định | Mô tả |
| :--- | :--- | :--- |
| `--camera <idx>` | `0` | Chỉ số thiết bị webcam V4L2 |
| `--gst-pipeline <str>` | `""` | Chuỗi GStreamer pipeline (ví dụ CSI `nvarguscamerasrc` trên Jetson) |
| `--user-name <name>` | `"Me"` | Tên mặc định khi nhấn `[R]` / `[S]` |
| `--auth-level <int>` | `1` | Cấp quyền mặc định khi nhấn `[R]` / `[S]` |
| `--signup-image <path>` | `""` | Đăng ký trước từ file ảnh trước khi mở camera |
| `--scrfd-onnx <path>` | `""` | Đường dẫn tùy chỉnh tới file ONNX SCRFD |
| `--edgeface-onnx <path>` | `""` | Đường dẫn tùy chỉnh tới file ONNX EdgeFace |
| `--repghostfas-ckpt <path>` | `""` | Đường dẫn tùy chỉnh tới file ONNX RepGhostFAS (tự đặt `fas_backend=repghostfas` nếu chưa truyền `--fas-backend`) |
| `--fas-backend <mode>` | `minifasnet` | `auto` \| `minifasnet` \| `repghostfas` |
| `--det-thresh <val>` | `0.50` | Ngưỡng `track_high_thresh` và `new_track_thresh` |
| `--liveness-thresh <val>` | `0.50` / `0.695` | Ngưỡng liveness (`0.50` cho MiniFASNet, `0.695` cho RepGhostFAS nếu không truyền tay) |
| `--sim-thresh <val>` | `0.48` | Ngưỡng cosine similarity cho EdgeFace |
| `--det-threads <n>` | `4` | Số luồng ORT cho SCRFD |
| `--worker-threads <n>` | `2` | Số luồng ORT cho EdgeFace & Anti-Spoof |
| `--db-path <path>` | `./weights/enrolled_users_cpp.bin` | Đường dẫn file database nhị phân FDB2 |
| `--weights-dir <path>` | `./weights` | Thư mục chứa weights ONNX |
| `--trt-cache-dir <path>` | `./weights/trt_cache` | Thư mục lưu TensorRT engine cache |
| `--no-trt` | `false` | Tắt `TensorrtExecutionProvider` |
| `--no-trt-fp16` | `false` | Tắt FP16 trong TensorRT (chạy FP32) |
| `--no-cuda` | `false` | Tắt `CUDAExecutionProvider` |
| `--no-dynamic-pad` | `false` | Ép canvas SCRFD cố định `640×640` |
| `--no-lowlight-fallback` | `false` | Tắt chế độ fallback tăng sáng / khử mù |
| `--no-sanity-filter` | `false` | Tắt bộ lọc hình học 5 điểm SCRFD |
| `--roi-enhance` | `false` | Bật CLAHE + Gamma trên ROI `112×112` khi tối |
| `--flip-tta` | `false` | Bật Test-Time Augmentation lật ngang cho EdgeFace |
| `--synth-mask-template` | `false` | Tạo thêm template che khẩu trang giả lập khi đăng ký |
| `--headless` | `false` | Chạy không mở cửa sổ OpenCV GUI (bỏ clone ảnh, vẽ HUD và PiP) |

### 4.2 Điều khiển tương tác trên cửa sổ GUI
- **`[R]` hoặc `[S]`**: Chụp khung hình hiện tại và đăng ký / bổ sung template cho `current_user` & `current_auth_level`.
- **`[N]`**: Nhập tên (`identity`) và cấp quyền (`auth_level`) mới trên terminal, sau đó tự động chụp & đăng ký.
- **`[C]`**: Xóa toàn bộ người dùng đã đăng ký trong database.
- **`[Q]` hoặc `[ESC]`**: Thoát an toàn (hỗ trợ cả `SIGINT` / `Ctrl+C`).

---

## 5. Build, Triển khai Jetson & Bộ kiểm thử (`test_module`)

### 5.1 Yêu cầu hệ thống
- **Trình biên dịch:** C++17 (`g++` / `clang++`), CMake `>= 3.16`.
- **OpenCV:** các component `core`, `imgproc`, `imgcodecs`, `videoio`, `highgui`, `calib3d`.
- **ONNX Runtime:** khuyến nghị `1.21.0` (`libonnxruntime.so`). `CMakeLists.txt` tự tìm header trong `ONNXRUNTIME_ROOT/include`, `/usr/include/onnxruntime`, `/usr/local/include/...` hoặc fallback về `Face_Verification/cpp/third_party/onnxruntime/include`; và tự tìm `libonnxruntime.so*` trong `ONNXRUNTIME_ROOT/lib`, `/usr/lib/aarch64-linux-gnu`, `/usr/lib/x86_64-linux-gnu`, `/usr/local/lib`.
- **Cờ tối ưu CMake Release:** tự động bật `-O3 -mcpu=native -DNDEBUG` trên `aarch64/arm64` (kích hoạt NEON/FP16/dotprod), `-O3 -march=native -DNDEBUG` trên `x86_64`, và bật Link-Time Optimization (`INTERPROCEDURAL_OPTIMIZATION`) nếu trình biên dịch hỗ trợ.

### 5.2 Lệnh Build
Chạy từ thư mục gốc của repository:
```bash
mkdir -p Face_Verification/cpp/build && cd Face_Verification/cpp/build
# Nếu ONNX Runtime cài ở thư mục riêng (ví dụ trên Jetson), thêm:
# cmake -DCMAKE_BUILD_TYPE=Release -DONNXRUNTIME_ROOT=/path/to/onnxruntime ..
cmake -DCMAKE_BUILD_TYPE=Release ..
cmake --build . -j4
cd ../../..
```

### 5.3 Chạy `face_pipeline` & Thiết lập Jetson Orin Nano
```bash
# Chạy mặc định trên laptop (dùng MiniFASNetV2 + edgeface_finetuned.onnx)
./Face_Verification/cpp/build/face_pipeline --user-name "Khanh" --auth-level 3

# Chỉ chạy trên CPU (bỏ qua TensorRT/CUDA nếu muốn test CPU thuần)
./Face_Verification/cpp/build/face_pipeline --no-trt --no-cuda

# Chuẩn bị hiệu năng tối đa trên Jetson Orin Nano trước khi chạy
sudo nvpmodel -m 0
sudo jetson_clocks

# Chạy camera CSI Jetson qua GStreamer ở chế độ headless
./Face_Verification/cpp/build/face_pipeline --headless --gst-pipeline \
  "nvarguscamerasrc ! video/x-raw(memory:NVMM),width=1280,height=720,framerate=30/1 ! nvvidconv ! video/x-raw,format=BGRx ! videoconvert ! video/x-raw,format=BGR ! appsink drop=1"
```
*(Lần chạy đầu tiên bật TensorRT sẽ mất thời gian biên dịch engine FP16 và lưu vào `./weights/trt_cache`; các lần sau sẽ nạp trực tiếp trong vài giây.)*

### 5.4 Chạy bộ test `test_module`
`test_module` tạo thư mục tạm trong `/tmp/fr_module_test_tmp`, symlink các file ONNX từ `./weights` và kiểm tra 8 assertion bắt buộc:
```bash
./Face_Verification/cpp/build/test_module <real_img> <spoof_img> <impostor_img>
```
8 kịch bản được kiểm tra tự động:
1. **`NO_FACE`**: Ảnh đen trống trả về `AuthStatus::NO_FACE` và `register_user` từ chối.
2. **`SPOOF_WARNING`**: Từ chối đăng ký ảnh giả mạo và `verify()` trả về `SPOOF_WARNING` với `identity` rỗng.
3. **Đăng ký & lưu bền vững `FDB2`**: Đăng ký 2 mẫu cho `"Alice"` (`auth_level = 3`), khởi tạo lại `FaceRecognitionModule` mới để kiểm tra đọc lại từ file nhị phân `FDB2`.
4. **Chuỗi xác thực theo thời gian (`streak = 2`)**: Lần gọi 1 trả về `VERIFYING`, lần gọi 2 trả về `RECOGNIZED` với `similarity >= 0.90`.
5. **Single-shot (`streak = 1`)**: Xác thực nhận diện ngay trong 1 lần gọi.
6. **`UNREGISTERED`**: Ảnh người thật lạ trả về `UNREGISTERED`.
7. **`clear_users()`**: Xóa DB khiến người dùng đã đăng ký trước đó trở thành `UNREGISTERED`.
8. **`ByteTracker` anti-blink**: Giữ nguyên `track_id` khi bbox dịch ngang `115 px` (`IoU = 0 < 0.20`, nhưng khoảng cách tâm `< 1.25 * 120 px`).
