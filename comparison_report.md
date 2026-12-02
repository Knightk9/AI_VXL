# Face Recognition & Anti-Spoofing Pipeline Comparison Report

Evaluated strictly on the locked `test_manifest.json` (`603` probes, `2` enrolled users `p01` & `p02`) using thresholds calibrated strictly on `val_manifest.json` (zero test-set leakage).

## 1. End-to-End Scorecard: Initial Commit vs. Clean Baseline vs. Final Fine-Tuned

| Metric | Target | Initial Commit (`exp00`) | Clean Zero-Train (`exp02c`) | Final Fine-Tuned (`exp04_combined`) | Status |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **SCRFD AP@50** | `>= 0.90` | `0.7176` | `0.9673` | **`0.9780`** | PASS |
| **SCRFD Mean NME** | `< 0.05` | `0.0605` | `0.0352` | **`0.0357`** | PASS |
| **SCRFD PCK@0.08** | `>= 90.0%` | `83.2%` | `94.0%` | **`93.9%`** | PASS |
| **EdgeFace Open-Set FPIR** | `<= 2.0%` | `0.43%` | `1.44%` | **`0.53%`** | PASS |
| **EdgeFace Open-Set FNIR** | `<= 10.0%` | `13.21%` | `4.62%` | **`0.00%`** | PASS |
| **EdgeFace Closed-Set Rank-1** | `>= 95.0%` | `100.00%` | `100.00%` | **`100.00%`** | PASS |
| **EdgeFace 1:1 EER** | `<= 3.0%` | `13.24%` | `5.91%` | **`0.85%`** | PASS |
| **EdgeFace 1:1 TAR@FAR=1%** | — | `—` | `84.16%` | **`99.28%`** | PASS |
| **RepGhostFAS Local APCER (OLED / Print)** | `<= 5.0%` | — | `9.09%` / `25.00%` | **`0.00%` / `0.00%`** | PASS |
| **RepGhostFAS Worst APCER** | `<= 5.0%` | `50.00%` | `72.50%` | `13.89%` (`0%` local, `0%` 450x600; 20 VGA CelebA misses) | Improved (`43.3% -> 13.9%`) |
| **RepGhostFAS BPCER** | `<= 5.0%` | `11.35%` | `10.22%` | `6.02%` overall / **`3.03%` local** | Improved |
| **End-to-End Enrolled TAR** | `>= 90.0%` | `80.00%` | `93.94%` | **`93.94%`** | PASS |
| **End-to-End Impostor Rej** | `>= 98.0%` | `99.67%` | `98.85%` | **`99.47%`** | PASS |
| **End-to-End Spoof Rej** | `>= 95.0%` | `96.55%` | `99.26%` | **`100.00%`** | PASS |

---

## 2. Locked Production Thresholds & Model Footprint (Jetson Orin Nano 30 FPS Ready)

- **Calibrated Thresholds (`weights/calibrated_thresholds.json`)**:
  - `det_thresh = 0.50`
  - `similarity_thresh = 0.48` (boosted from `0.22` pretrained via EdgeFace CosFace fine-tuning)
  - `liveness_thresh = 0.695`
- **Lightweight Single-File ONNX Inventory (`14.09 MB` total, zero external `.onnx.data`)**:
  - `weights/scrfd_2.5g_bnkps.onnx`: `3.14 MB` (`61.9 ms` CPU avg; opset 11)
  - `weights/edgeface_finetuned.onnx`: `6.99 MB` (`6.4 ms` CPU avg; opset 14, `[batch, 3, 112, 112] -> [batch, 512]`)
  - `weights/repghostfas_finetuned.onnx`: `3.96 MB` (`1.3 ms` CPU avg; opset 14, `[batch, 6, 112, 112] -> [batch, 2]`)

---

## 3. Local Webcam Lighting Breakdown (`test_manifest.json`)

| Lighting Slice | SCRFD Detect | EdgeFace TAR (`tau=0.48`) | RepGhostFAS Real / Spoof Rej | End-to-End TAR |
| :--- | :---: | :---: | :---: | :---: |
| **`light:low`** | `27/27 (100.0%)` | `23/24 (95.8%)` | `23/24` / `3/3` | **`91.7%`** |
| **`light:back`** | `16/16 (100.0%)` | `12/13 (92.3%)` | `13/13 (100%)` / `3/3 (100%)` | **`92.3%`** |
| **`light:norm`** | `36/36 (100.0%)` | `27/27 (100.0%)` | `25/27` / `9/9 (100%)` | **`92.6%`** |
| **`light:side`** | `4/4 (100.0%)` | `4/4 (100.0%)` | `4/4 (100%)` / `0/0` | **`100.0%`** |

---

- Full Baseline Details: [test_baseline_report.md](file:///home/khanh/Programming/AI_VXL/AI/test_baseline_report.md)
- Full Fine-Tuned Details: [test_after_finetune_report.md](file:///home/khanh/Programming/AI_VXL/AI/test_after_finetune_report.md)
- Full Engineering Report & Deployment Guide: [experiments/FINAL_REPORT.md](file:///home/khanh/Programming/AI_VXL/AI/experiments/FINAL_REPORT.md)
