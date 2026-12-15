# FR_Python — Pipeline Nhận Diện Khuôn Mặt, Bộ Công Cụ Dữ Liệu & Huấn Luyện

Thư mục `FR_Python/` tập hợp toàn bộ mã nguồn Python cho nhánh **Face Recognition & Anti-Spoofing**: từ demo nhận diện thời gian thực trên webcam (`main.py`), các công cụ thu thập/xử lý dữ liệu/huấn luyện/đánh giá (`tool/`), đến các script bash tự động hóa pipeline (`toolPipeline/`).

> **Lưu ý về thư mục làm việc (Working Directory):** Tất cả đường dẫn mặc định (`./weights`, `./dataset_root`, `./collected_data`) được thiết kế để chạy các lệnh từ **thư mục gốc của repository** (`AI/`).

---

## 1. Cấu trúc thư mục & Yêu cầu cài đặt

```text
FR_Python/
├── README.md                            # Tài liệu hướng dẫn chi tiết (file này)
├── main.py                              # Demo nhận diện & chống giả mạo thời gian thực qua webcam
├── tool/                                # Các script công cụ xử lý dữ liệu, train & benchmark
│   ├── collect_dataset.py               # Thu thập dữ liệu webcam theo tỉ lệ phân cấp + tự gán nhãn SCRFD
│   ├── stream_public_datasets.py        # Tải LFW, tạo RMFD giả lập, stream CelebA-Spoof (RAM < 50 MB)
│   ├── build_ground_truth.py            # Pre-label SCRFD -> LabelMe JSON, augment có kiểm soát, compile manifest
│   ├── merge_and_split_dataset.py       # Chuẩn hóa public dataset + chia tập train/val/test tách biệt danh tính
│   ├── train_repghostfas.py             # Fine-tune RepGhostFAS (3-ch/6-ch) và xuất .pth + .onnx
│   ├── train_edgeface.py                # Fine-tune EdgeFace-XS (CosFace + LoRaLin/Stage3) và xuất .pth + .onnx
│   └── benchmark_pipeline.py            # Hiệu chỉnh ngưỡng trên Val & đánh giá toàn trình trên Test
└── toolPipeline/                        # Các script Bash điều phối quy trình nhiều bước
    ├── 01_prepare_and_split.bash        # Pre-label local -> (tùy chọn LabelMe) -> build-splits -> nén zip Colab
    ├── 02_colab_finetune.bash           # Chạy fine-tune RepGhostFAS + EdgeFace trên GPU Google Colab
    └── 03_benchmark_and_report.bash     # Benchmark Baseline vs Fine-tuned & xuất comparison_report.md
```

### Cài đặt thư viện cần thiết
```bash
# Chạy inference / demo webcam (Laptop):
pip install opencv-python numpy scipy onnxruntime insightface timm torch

# Bổ sung cho bộ công cụ tải public dataset & gán nhãn:
pip install datasets pillow labelme

# Bổ sung khi xuất / kiểm tra ONNX trên Colab hoặc máy train:
pip install onnx onnxscript onnxruntime-gpu
```

---

## 2. Chương trình chính: `FR_Python/main.py`

### 2.1 Kiến trúc & Chức năng
[`FR_Python/main.py`](main.py) là phiên bản prototype Python của pipeline nhận diện khuôn mặt và chống giả mạo thời gian thực ở 30 FPS, gồm 5 khối lõi (đồng thời được [`tool/benchmark_pipeline.py`](tool/benchmark_pipeline.py) import lại để benchmark):
1. **SCRFD (`SCRFDDetector`)**: Phát hiện khuôn mặt + 5 điểm mốc qua `buffalo_m` (`det_2.5g.onnx`), `buffalo_s`, hoặc file `--scrfd-onnx` chỉ định riêng; tích hợp bộ lọc hình học khuôn mặt (`enable_face_sanity_filter`) và tùy chọn fallback ánh sáng yếu.
2. **5-Point Alignment (`FivePointAligner`)**: Biến đổi đồng dạng (`cv2.estimateAffinePartial2D`) căn chỉnh khuôn mặt về `112×112` theo tọa độ chuẩn ArcFace.
3. **ByteTrack (`ByteTracker`)**: Kalman filter + thuật toán Hungarian (`scipy.optimize.linear_sum_assignment`) ghép 2 tầng (`track_high_thresh = 0.50`, `track_low_thresh = 0.25`, `max_frames_lost = 30`).
4. **EdgeFace (`EdgeFaceONNX`)**: Trích xuất vector embedding 512-D chuẩn hóa L2 (tự động tải `edgeface_xs_gamma_06.onnx` nếu chưa có weights custom), so khớp cosine similarity (`similarity_thresh = 0.48`), lưu tối đa 5 template mỗi người trong `./weights/enrolled_users.npz`.
5. **Anti-Spoofing (`RepGhostFAS`)**: Hỗ trợ nạp checkpoint PyTorch `.pth` (kể cả model 6 kênh ghép ảnh ngữ cảnh `2.7×` + patch gốc `1:1`) hoặc `.onnx`, kết hợp làm mượt theo thời gian (EMA $\alpha = 0.45$, hysteresis `0.10`, `liveness_min_real_streak = 2`).

Luồng chạy tách **Fast Loop** (đọc webcam MJPG `1280×720 @ 30 FPS`, SCRFD + ByteTrack + vẽ HUD + PiP `112×112`) khỏi **Slow Async Worker** (chạy `RepGhostFAS` + `EdgeFace` mỗi `0.25s` trên mỗi track).

### 2.2 Cách chạy & Tham số CLI
Chạy từ thư mục gốc của repository:
```bash
# Chạy mặc định với weights trong ./weights/
python3 FR_Python/main.py --user-name "Khanh"

# Chỉ định rõ các file ONNX/checkpoint custom và ngưỡng:
python3 FR_Python/main.py \
  --camera 0 \
  --user-name "Khanh" \
  --scrfd-onnx ./weights/scrfd_2.5g_bnkps.onnx \
  --edgeface-onnx ./weights/edgeface_finetuned.onnx \
  --repghostfas-ckpt ./weights/repghostfas_finetuned.onnx \
  --det-thresh 0.50 \
  --liveness-thresh 0.695 \
  --sim-thresh 0.48

# Đăng ký trước từ ảnh tĩnh rồi mới mở webcam:
python3 FR_Python/main.py --user-name "Khanh" --signup-image path/to/face.jpg
```

**Điều khiển khi đang mở cửa sổ webcam:**
- **`[R]` hoặc `[S]`**: Chụp khung hình hiện tại để đăng ký / thêm mẫu cho `--user-name` hiện hành (bị từ chối nếu có > 1 khuôn mặt hoặc không qua kiểm tra liveness).
- **`[N]`**: Nhập tên người dùng mới trên terminal rồi tự động chụp & đăng ký.
- **`[C]`**: Xóa toàn bộ cơ sở dữ liệu người dùng đã đăng ký (`./weights/enrolled_users.npz`).
- **`[Q]` hoặc `[ESC]`**: Thoát chương trình.

---

## 3. Chi tiết các công cụ trong `FR_Python/tool/`

### 3.1 `collect_dataset.py` — Thu thập dữ liệu webcam theo kế hoạch phân cấp
- **Làm gì:** Sinh một kế hoạch chụp ảnh có cấu trúc theo tỉ lệ (`RatioConfig`, mặc định `target_total = 160` ảnh/người) để giảm số lần đổi điều kiện vật lý (ánh sáng, kính, khẩu trang, khoảng cách) nhưng vẫn phủ đủ các góc mặt (`front`, `yawl`, `yawr`, `pitchu`, `pitchd`, `rolll`, `rollr` và góc kết hợp):
  - **75% REAL (120 ảnh):** chia theo ánh sáng (`norm` 30%, `low` 30%, `back` 40%) $\rightarrow$ che khuất (`clean` 40%, `glass` 40%, `mask` 10%, `glass+mask` 10%) $\rightarrow$ khoảng cách (`close` 70%, `far` 30%).
  - **25% SPOOF (40 ảnh):** ảnh mặt phát lại trên điện thoại (`spoof-oled` 60%) và ảnh in giấy (`spoof-printm` 40%) dưới các điều kiện ánh sáng khác nhau.
- **Đầu ra:** Ảnh `.png` không nén đặt tên đúng chuẩn 9 trường, kèm file LabelMe `.json` tự động gán nhãn bằng `SCRFD_10G_KPS` (`buffalo_l`), và hỗ trợ đóng gói `.zip` để người tham gia gửi dữ liệu.
- **Cách dùng:**
```bash
# Xem trước bảng phân bổ số lượng ảnh (không mở camera)
python3 FR_Python/tool/collect_dataset.py --person-id p03 --role knw --plan-only

# Mở giao diện thu thập cho người p03 (mặc định 160 ảnh, tự hẹn giờ 5s)
python3 FR_Python/tool/collect_dataset.py --person-id p03 --role knw --out-dir ./collected_data
```
**Phím điều khiển trong tool:** `[SPACE]` chụp ngay (hoặc bắt đầu đếm ngược nếu bật Timer), `[T]` bật đếm ngược, `[M]` mở menu chỉnh camera/timer, `[B]` quay lại bước trước để chụp lại, `[S]` bỏ qua shot hiện tại, `[Z]` đóng gói zip.

---

### 3.2 `stream_public_datasets.py` — Tải bộ dữ liệu công khai (Low-RAM, chống HTTP 429)
- **Làm gì:** Tải và chuẩn bị 3 nguồn dữ liệu công khai vào `dataset_root/02_public_raw/` với lượng RAM đỉnh `< 50 MB` (đọc/ghi từng ảnh một, tránh lỗi rate-limit Hugging Face):
  1. **`lfw_or_recog/`:** Stream trực tiếp tarball LFW (hoặc tái sử dụng cache `~/scikit_learn_data/lfw_home/lfw_funneled`).
  2. **`rmfd_masked/`:** Lấy một tập danh tính tách biệt từ LFW và tổng hợp khẩu trang y tế/vải thực tế lên vùng mũi-miệng, giữ nguyên cấu trúc thư mục theo `person_name`.
  3. **`celeba_spoof/`:** Stream từ các Parquet shard của `nguyenkhoa/celeba-spoof-for-face-antispoofing-test` vào `{live, spoof}/`, có cờ `--mine-hard-fas` để lọc thêm các mẫu spoof khó (VGA / bão hòa màu cao) vào riêng tập train/val.
- **Cách dùng:**
```bash
python3 FR_Python/tool/stream_public_datasets.py \
  --root ./dataset_root \
  --only all \
  --lfw-people 300 --lfw-per-person 10 \
  --masked-people 100 --masked-per-person 6 \
  --fas-real 400 --fas-spoof 400 \
  --mine-hard-fas
```

---

### 3.3 `build_ground_truth.py` — Pre-label, Augment có kiểm soát & Đóng gói Manifest
- **Làm gì:** Quản lý vòng đời annotation LabelMe JSON cho dữ liệu ảnh theo chuẩn tên file 9 trường với 3 subcommand:
  1. `prelabel`: Chạy `InsightFace` (`buffalo_l`) để tạo sẵn file `.json` LabelMe (bbox `face_0:<id>` + 5 điểm mốc); **giữ nguyên các file `.json` đã chỉnh tay trước đó** trừ khi truyền `--overwrite`.
  2. `augment`: Sinh ảnh tăng cường có kiểm soát (biến đổi hình học/ánh sáng nhẹ) và tự động cập nhật lại tọa độ bbox/landmarks trong file `.json` tương ứng.
  3. `compile`: Tổng hợp ảnh + LabelMe `.json` thành một file manifest `.json` chuẩn.
- **Cách dùng:**
```bash
# Bước 1: Tự động pre-label các ảnh mới chưa có .json
python3 FR_Python/tool/build_ground_truth.py prelabel --data-dir ./dataset_root/01_local_verified

# Bước 2: Mở LabelMe để kiểm tra/kéo chỉnh thủ công nếu cần
labelme ./dataset_root/01_local_verified/p01_both_bundle

# Bước 3 (tùy chọn): Tạo dữ liệu augment + cập nhật nhãn tự động
python3 FR_Python/tool/build_ground_truth.py augment --data-dir ./dataset_root/01_local_verified/p01_both_bundle

# Bước 4 (nếu cần compile riêng 1 thư mục):
python3 FR_Python/tool/build_ground_truth.py compile --data-dir ./benchmark_data/val --out ./benchmark_data/val_manifest.json
```

---

### 3.4 `merge_and_split_dataset.py` — Chuẩn hóa dữ liệu công khai & Chia tách Train/Val/Test
- **Làm gì:** Hợp nhất dữ liệu local (`01_local_verified/`) và dữ liệu public (`02_public_raw/` $\rightarrow$ `03_public_converted/`) rồi biên dịch 4 file manifest cuối trong `04_manifests/`:
  - `init`: Tạo cấu trúc thư mục chuẩn dưới `dataset_root/`.
  - `ingest-recog`: Chuyển dữ liệu nhận diện (LFW, RMFD...) sang tên file chuẩn 9 trường + LabelMe `.json` dưới mã định danh `pubXXXX` (dùng `--id-offset 1000` khi nạp tiếp RMFD để không trùng ID với LFW).
  - `ingest-fas`: Chuyển dữ liệu chống giả mạo (CelebA-Spoof) dưới mã `fasXXXX`, dùng chiến lược `extract_face_for_tight_crop` (thử phát hiện trực tiếp $\rightarrow$ pad 50% nếu ảnh crop quá sát $\rightarrow$ fallback khung chuẩn nếu mờ/lóa nặng).
  - `build-splits`: Chia `train_edgeface.json`, `train_fas.json`, `val_manifest.json`, `test_manifest.json` bảo đảm tách biệt danh tính và cân bằng điều kiện (Greedy Marginal Group Stratification).
- **Cách dùng:**
```bash
# 1. Khởi tạo cây thư mục
python3 FR_Python/tool/merge_and_split_dataset.py init --root ./dataset_root

# 2. Nạp tập nhận diện LFW và RMFD (khẩu trang)
python3 FR_Python/tool/merge_and_split_dataset.py ingest-recog \
  --src ./dataset_root/02_public_raw/lfw_or_recog \
  --out ./dataset_root/03_public_converted/edgeface_pub \
  --max-people 300 --max-per-person 10 --occ clean

python3 FR_Python/tool/merge_and_split_dataset.py ingest-recog \
  --src ./dataset_root/02_public_raw/rmfd_masked \
  --out ./dataset_root/03_public_converted/edgeface_pub \
  --max-people 100 --max-per-person 6 --occ mask --id-offset 1000

# 3. Nạp tập chống giả mạo CelebA-Spoof
python3 FR_Python/tool/merge_and_split_dataset.py ingest-fas \
  --src ./dataset_root/02_public_raw/celeba_spoof \
  --out ./dataset_root/03_public_converted/fas_pub \
  --max-real 400 --max-spoof 400

# 4. Biên dịch 4 manifest tách biệt danh tính (hoặc dùng --local-mode auto)
python3 FR_Python/tool/merge_and_split_dataset.py build-splits \
  --root ./dataset_root --local-weight 6.0 --local-mode auto
```

---

### 3.5 `train_repghostfas.py` — Fine-tune mô hình chống giả mạo RepGhostFAS
- **Làm gì:** Đọc `train_fas.json` và `val_manifest.json`, fine-tune backbone `timm/repghostnet_050.in1k` với cơ chế lấy mẫu có trọng số (`WeightedRandomSampler` theo `--local-ratio` và `sample_weight`), hỗ trợ đầu vào **3 kênh** (crop ngữ cảnh `2.7×`) hoặc **6 kênh** (ghép thêm patch gốc `1:1` quanh tâm mặt ở kích thước `112×112`). Mỗi epoch tính các chỉ số ISO/IEC 30107-3 (**APCER / BPCER / ACER**) trên tập Val; khi xong thực hiện structural re-parameterization và xuất cả `.pth` lẫn `.onnx`.
- **Cách dùng:**
```bash
python3 FR_Python/tool/train_repghostfas.py \
  --train-manifest ./dataset_root/04_manifests/train_fas.json \
  --val-manifest   ./dataset_root/04_manifests/val_manifest.json \
  --out-dir        ./weights/repghostfas \
  --epochs 30 --batch-size 32 --lr 3e-4 \
  --in-chans 6 --local-ratio 0.30 --samples-per-epoch 1800
```

---

### 3.6 `train_edgeface.py` — Fine-tune mô hình nhận diện EdgeFace-XS
- **Làm gì:** Fine-tune có chọn lọc tầng cuối của `edgeface_xs_gamma_06` (đóng băng các stage đầu để tránh quên kiến thức gốc — catastrophic forgetting, trừ khi truyền `--unfreeze-stage2` hoặc `--unfreeze-all`) bằng **CosFace / ArcFace Margin Loss** kết hợp augmentation online cho các ca khó (Random Gamma/Brightness/Contrast cho `low`/`back`, Random Horizontal Flip cho `yawl`/`yawr`, Random Lower-Half Mask Cutout cho `mask`). Đánh giá **1:1 EER** và **TAR@FAR=1%** mỗi epoch trên `val_manifest.json`, rồi xuất `edgeface_finetuned.pth` và `edgeface_finetuned.onnx` (`[batch, 3, 112, 112] -> [batch, 512]`).
- **Cách dùng:**
```bash
python3 FR_Python/tool/train_edgeface.py \
  --train-manifest ./dataset_root/04_manifests/train_edgeface.json \
  --val-manifest   ./dataset_root/04_manifests/val_manifest.json \
  --out-dir        ./weights/edgeface \
  --epochs 15 --batch-size 32 --lr 8e-5 \
  --local-ratio 0.30 --samples-per-epoch 1600
```

---

### 3.7 `benchmark_pipeline.py` — Hiệu chỉnh ngưỡng & Đánh giá toàn trình
- **Làm gì:** Import các class cốt lõi từ `FR_Python/main.py` để đo lường toàn bộ 4 tầng trên `val_manifest.json` hoặc `test_manifest.json`:
  1. **SCRFD:** Recall, Precision, AP@50, Mean NME, PCK@0.08.
  2. **EdgeFace (Oracle Align vs Pipeline Align):** TAR@FAR, EER, Open-Set FPIR/FNIR, Closed-Set Rank-1.
  3. **Anti-Spoofing (ISO/IEC 30107-3):** APCER theo từng loại tấn công (`oled`, `printm`, v.v.), Worst-Case APCER, BPCER, ACER.
  4. **End-to-End Cascade & Latency:** Tỉ lệ pass user đã đăng ký (TAR), tỉ lệ chặn kẻ giả danh, tỉ lệ chặn spoof, độ trễ `p50/p95/p99` ms và phân rã theo điều kiện ánh sáng/che khuất.
- **Nguyên tắc chống rò rỉ dữ liệu:** Luôn dùng `--mode calibrate` trên `val_manifest.json` để tìm và lưu ngưỡng tối ưu (`--save-thresholds`), sau đó dùng `--mode evaluate --load-thresholds ...` khóa ngưỡng cố định khi chấm `test_manifest.json`.
- **Cách dùng:**
```bash
# Bước A: Hiệu chỉnh ngưỡng trên tập Validation
python3 FR_Python/tool/benchmark_pipeline.py \
  --manifest ./dataset_root/04_manifests/val_manifest.json \
  --mode calibrate \
  --scrfd-onnx ./weights/scrfd_2.5g_bnkps.onnx \
  --edgeface-onnx ./weights/edgeface_finetuned.onnx \
  --repghostfas-ckpt ./weights/repghostfas_finetuned.onnx \
  --save-thresholds ./weights/calibrated_thresholds_finetuned.json \
  --report ./val_after_finetune_report.md

# Bước B: Đánh giá trên tập Test với ngưỡng đã khóa
python3 FR_Python/tool/benchmark_pipeline.py \
  --manifest ./dataset_root/04_manifests/test_manifest.json \
  --mode evaluate \
  --load-thresholds ./weights/calibrated_thresholds_finetuned.json \
  --scrfd-onnx ./weights/scrfd_2.5g_bnkps.onnx \
  --edgeface-onnx ./weights/edgeface_finetuned.onnx \
  --repghostfas-ckpt ./weights/repghostfas_finetuned.onnx \
  --report ./test_after_finetune_report.md
```

---

## 4. Pipeline tự động trong `FR_Python/toolPipeline/`

| Thứ tự | Script | Mục đích & Đầu ra |
| :---: | :--- | :--- |
| **1** | [`01_prepare_and_split.bash`](toolPipeline/01_prepare_and_split.bash) | Tự động gọi `build_ground_truth.py prelabel` trên `01_local_verified/`, tùy chọn mở `labelme` kiểm tra (`--review p03`), chạy `merge_and_split_dataset.py build-splits` tạo 4 manifest, và đóng gói `dataset_for_colab.zip` (chế độ nén `-0` Store-only). |
| **2** | [`02_colab_finetune.bash`](toolPipeline/02_colab_finetune.bash) | Chạy trên Google Colab GPU: cài đặt `timm`, `onnx`, `onnxscript`, `onnxruntime`, `opencv-python-headless`; giải nén `dataset_for_colab.zip` ra SSD `/content`; train tuần tự `train_repghostfas.py` (30 epoch, 6-ch) và `train_edgeface.py` (15 epoch); lưu weights về Google Drive (`$DRIVE_DIR/weights`). |
| **3** | [`03_benchmark_and_report.bash`](toolPipeline/03_benchmark_and_report.bash) | Chạy tự động bước calibrate (Val) $\rightarrow$ evaluate (Test) cho `baseline`, `finetuned`, hoặc `all`, và sinh bảng đối chiếu `comparison_report.md`. |

**Ví dụ chạy từ thư mục gốc repo:**
```bash
# Bước 1: Chuẩn bị dữ liệu & build splits trên máy local
bash FR_Python/toolPipeline/01_prepare_and_split.bash
# (Tùy chọn chỉ định tay ID cho từng tập hoặc bỏ nén zip):
bash FR_Python/toolPipeline/01_prepare_and_split.bash --local-weight 6.0 --no-zip

# Bước 2 (trên Google Colab sau khi mount Drive và upload dataset_for_colab.zip + 2 file train_*.py):
# !DRIVE_DIR="/content/drive/MyDrive/HUST/AI_VXL/FacePipeline_Colab" bash 02_colab_finetune.bash

# Bước 3: Chấm điểm đối chiếu Baseline vs Fine-tuned
bash FR_Python/toolPipeline/03_benchmark_and_report.bash all
```

---

## 5. Cách tổ chức tập dữ liệu Train / Fine-tune hệ thống FR

### 5.1 Sơ đồ phân tầng thư mục `dataset_root/`

```text
dataset_root/
├── 01_local_quarantine/        # [Gitignored] Ảnh lỗi / chưa kiểm duyệt tách ra khỏi tập sạch
├── 01_local_verified/          # [Tracked] Ảnh webcam thực tế đã kiểm duyệt + LabelMe .json
│   ├── p01_both_bundle/        # Toàn bộ ảnh REAL + SPOOF của chủ thể p01
│   └── p02_both_bundle/        # Toàn bộ ảnh REAL + SPOOF của chủ thể p02
├── 02_public_raw/              # [Gitignored] Dữ liệu thô tải từ public
│   ├── lfw_or_recog/           # LFW theo từng thư mục tên người
│   ├── rmfd_masked/            # LFW gắn khẩu trang tổng hợp
│   └── celeba_spoof/           # CelebA-Spoof (live/ và spoof/)
├── 03_public_converted/        # [Gitignored] Dữ liệu public đã chuẩn hóa về schema 9 trường + .json
│   ├── edgeface_pub/           # Danh tính pubXXXX (chỉ dùng cho nhận diện)
│   └── fas_pub/                # Chia sẵn train/ val/ test/ (chứa ảnh fasXXXX dùng cho Anti-Spoof)
└── 04_manifests/               # [Tracked] 4 file JSON chỉ mục tối ưu cho train & benchmark
    ├── train_edgeface.json     # 1,247 mẫu (1,138 edgeface_pub + 109 local)
    ├── train_fas.json          # 1,481 mẫu (1,346 fas_pub + 135 local)
    ├── val_manifest.json       #   473 mẫu (266 fas_pub + 154 edgeface_pub + 53 local)
    └── test_manifest.json      #   603 mẫu (294 fas_pub + 228 edgeface_pub + 81 local)
```

### 5.2 Quy ước đặt tên file 9 trường (Filename Schema)
Mọi ảnh sau khi chuẩn hóa đều tuân theo đúng 9 trường phân tách bởi dấu gạch dưới `_`:

```text
{0:id}_{1:role}_{2:live}_{3:pose}_{4:light}_{5:dist}_{6:occ}_{7:deg}_{8:seq}.{png|jpg}
```
Ví dụ: `p01_knw_real_front_norm_close_clean_raw_01.png` hoặc `p01_knw_spoof-oled_front_norm_close_clean_raw_08.jpg`.

| Vị trí | Tên trường | Giá trị tiêu chuẩn | Ý nghĩa |
| :---: | :--- | :--- | :--- |
| `0` | `id` | `p01`, `p02`... / `pub0001`... / `fas0001`... | Mã định danh tách biệt theo nguồn dữ liệu |
| `1` | `role` | `gal` (gallery đăng ký), `knw` (known probe), `unk` (impostor) | Vai trò trong đánh giá Open-Set / 1:N |
| `2` | `live` | `real`, `spoof-oled`, `spoof-printm` | Nhãn thật/giả và loại tấn công (PAI) |
| `3` | `pose` | `front`, `yawl`, `yawr`, `pitchu`, `pitchd`, `rolll`, `rollr`, hoặc tổ hợp (`yawl+pitchd`...) | Tư thế đầu |
| `4` | `light` | `norm`, `low`, `back`, `side` | Điều kiện chiếu sáng |
| `5` | `dist` | `close`, `mid`, `far` | Khoảng cách tới camera |
| `6` | `occ` | `clean`, `glass`, `mask`, `glass+mask` | Vật cản / phụ kiện trên mặt |
| `7` | `deg` | `raw`, `aug`... | Ảnh gốc hay ảnh sinh tăng cường |
| `8` | `seq` | `01`, `02`... | Số thứ tự ảnh |

### 5.3 Định dạng Annotation LabelMe `.json`
Mỗi ảnh đi kèm 1 file `.json` cùng tên chứa 1 hình chữ nhật (`rectangle`) và 5 điểm (`point`) liên kết cùng `group_id`:
- Hình chữ nhật: `label = "face_0:<person_id>"` (ví dụ `"face_0:p01"`), gồm 2 đỉnh `[[x1, y1], [x2, y2]]`.
- 5 điểm mốc: `leye_0`, `reye_0`, `nose_0`, `lmouth_0`, `rmouth_0`.

### 5.4 Bốn nguyên tắc tổ chức & chống rò rỉ dữ liệu
1. **Tách biệt không gian tên (Namespace Separation):** `pXX` là dữ liệu webcam local, `pubXXXX` là dữ liệu nhận diện public (`edgeface_pub`), `fasXXXX` là dữ liệu chống giả mạo public (`fas_pub`) — không bao giờ trộn lẫn ID giữa 3 nguồn.
2. **Không rò rỉ danh tính & dữ liệu test (`Disjoint-ID` / `Per-User-Stratified`):**
   - Các identity public (`pubXXXX`, `fasXXXX`) tách rời hoàn toàn giữa train, val và test.
   - Các biến thể cục bộ hỗ trợ cân bằng theo điều kiện (`Greedy Marginal Group Stratification`); riêng tập `val_manifest.json` chỉ dùng để calibrate ngưỡng và `test_manifest.json` bị khóa hoàn toàn để đánh giá cuối.
3. **Độ sạch Anti-Spoofing (`Anti-Spoofing Purity`):** Ảnh web nén lại từ `edgeface_pub` (LFW/RMFD) bị đánh dấu `use_for_fas = False` để tuyệt đối không đưa vào `train_fas.json`, tránh làm nhiễu đặc trưng kết cấu màn hình/giấy thật của bộ lọc giả mạo. Ảnh tăng cường (`aug`) cũng bị loại khỏi tập train FAS.
4. **Cân bằng miền dữ liệu bằng trọng số (`Domain-Balanced Oversampling`):** Ảnh webcam local ít hơn public nên được gắn `sample_weight` cao hơn (ví dụ `6.0`) khi `build-splits`, đồng thời `train_edgeface.py` và `train_repghostfas.py` dùng `WeightedRandomSampler` theo `--local-ratio 0.30` để mỗi epoch mô hình thấy ~30% mẫu camera thật mà không làm quên kiến thức tổng quát từ dữ liệu public.
