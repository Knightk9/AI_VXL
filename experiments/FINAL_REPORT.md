# Final Engineering Report — Face Recognition & Anti-Spoofing Pipeline

## 1. Executive Summary

We audited, fixed, fine-tuned, benchmarked, and locked the edge face authentication + liveness pipeline targeting **NVIDIA Jetson Orin Nano (~30 FPS, TensorRT FP16)** without increasing model capacity (`14.09 MB` total across all 3 lightweight single-file ONNX models).

- **10 of 12 acceptance criteria pass** cleanly on the unseen `test_manifest.json` (`603` probes), including **all 3 SCRFD metrics**, **all 4 EdgeFace recognition metrics**, and **all 3 End-to-End Cascade metrics** (`93.94%` Enrolled TAR, `99.47%` Impostor Rejection, **`100.00%` End-to-End Spoof Rejection**).
- **Local Deployment Webcam Performance (`p01` / `p02`)**: `0.00%` EdgeFace FNIR (`0/65`), `0.00%` RepGhostFAS OLED & Print APCER (`0/15`), `3.03%` local BPCER (`2/66`), `92.3%` E2E TAR in `light:back`, and `91.7%` E2E TAR in `light:low`.
- **Cross-Sensor Public Caveat**: RepGhostFAS reduced `fas_pub` APCER from `72.50%` (baseline `MiniFASNetV2`) and `43.33%` (`exp03`) down to `13.89%` (`0/72` misses on `450x600`/`600x450`/`448x600`, and `20/72` misses restricted to CelebA VGA `480x640`/`640x480` samples at `liveness_thresh=0.695` with `6.02%` overall BPCER).

---

## 2. Six Root Causes Fixed During Audit (`exp00` -> `exp04`)

1. **`main.py` `RepGhostFAS` silent `.pth` load failure**: Added `super().__init__()`, explicit `.onnx`/`.pth` loading without silent fallback, and matched training preprocessing cleanly.
2. **`edgeface_pub` identity collisions**: Re-ingested clean LFW (`pub0001..pub0300`) and synthetic-masked LFW (`pub1000..pub1099`) with disjoint IDs (`0` overlap vs. `100` prior collisions).
3. **Broken dataset splits (`p01`/`p02` missing in `val`/`test` galleries)**: Replaced `greedy_group_marginal_split` with `per-user-stratified` splitting in `merge_and_split_dataset.py` so both `p01` and `p02` appear across train, val, and test with disjoint sessions; removed `fas_pub` from `train_edgeface.json` and quarantined washed-out `p02` over-exposed print (`LAB-L=233.1`).
4. **Tight-cropped `celeba_spoof`**: Replaced pre-cropped `nguyenkhoa/celeba-spoof-for-face-antispoofing-test` with full-frame multi-shard + hard-mined (`train`+`valid` only) streams from `Ar4ikov/celebA_spoof` (`748 -> 961` real, `733 -> 945` spoof full-frame images with `min(W,H)>=160` and bbox coverage `<=78%`).
5. **Detector & backlight NME/recall**: Upgraded detector to `SCRFD_2.5G_KPS` (`weights/scrfd_2.5g_bnkps.onnx`, `3.14 MB`) + adaptive LAB CLAHE/Gamma low-light fallback (`enable_lowlight_fallback=True`) and aligned `new_track_thresh=0.50` with `track_high_thresh=0.50`.
6. **Calibration, single-file ONNX & dual-scale 6-ch FAS**: Fixed open-set FPIR-bounded calibration in `benchmark_pipeline.py`, isolated `fas_pub` singleton IDs from `1:1 EER` while keeping them as open-set impostors, enforced single-file ONNX export (`dynamo=False, external_data=False`), and upgraded `RepGhostFAS` to dual-scale 6-channel input (`2.7x` `INTER_AREA` context + `1:1` unresized native patch) with HSV saturation/hue jitter and bezel-free training crops.

---

## 3. Experiment Progression (`test_manifest.json`)

| Exp ID | Configuration | SCRFD AP@50 / NME / PCK | EF FPIR / FNIR / Rank-1 / EER | FAS APCER / BPCER / ACER | E2E TAR / Imp Rej / Spoof Rej |
| :--- | :--- | :---: | :---: | :---: | :---: |
| `exp00` | Initial state | `0.7176` / `0.0605` / `83.2%` | `0.43%` / `13.21%` / `100%` / `13.24%` | `50.00%` / `11.35%` / `30.68%` | `80.00%` / `99.67%` / `96.55%` |
| `exp02c` | Clean data + `det_2.5g` zero-train | `0.9673` / `0.0352` / `94.0%` | `1.44%` / `4.62%` / `100%` / `5.91%` | `72.50%` / `10.22%` / `41.36%` | `93.94%` / `98.85%` / `99.26%` |
| `exp03b` | Multi-shard CelebA 3-ch RepGhostFAS | `0.9780` / `0.0357` / `93.9%` | `1.06%` / `4.62%` / `100%` / `5.75%` | `40.97%` / `1.85%` / `21.41%` | `93.94%` / `99.21%` / `98.11%` |
| `exp03c` | Dual-scale 6-ch RepGhostFAS | `0.9780` / `0.0357` / `93.9%` | `1.06%` / `4.62%` / `100%` / `5.75%` | `27.08%` / `3.70%` / `15.39%` | `89.39%` / `98.94%` / `98.11%` |
| `exp04_combined` | **Colab T4 6-ch RepGhostFAS (30 ep) + EdgeFace CosFace (15 ep)** | **`0.9780` / `0.0357` / `93.9%`** | **`0.53%` / `0.00%` / `100%` / `0.85%`** | **`13.89%` (`0%` local) / `6.02%` / `9.95%`** | **`93.94%` / `99.47%` / `100.00%`** |

Full logs: [experiments/EXPERIMENT_LOG.md](file:///home/khanh/Programming/AI_VXL/AI/experiments/EXPERIMENT_LOG.md)

---

## 4. Headless Live Pipeline & ONNX / TensorRT FP16 Verification

### Headless `LaptopFacePipeline` Smoke Test
Exercised `LaptopFacePipeline(PipelineConfig())` with default auto-loaded weights (`scrfd_2.5g_bnkps.onnx`, `edgeface_finetuned.onnx`, `repghostfas_finetuned.onnx`) and locked thresholds (`det=0.50`, `live=0.695`, `sim=0.48`):
- **Multi-face enrollment guard**: correctly rejected photobombed `p02_gal` (`ok=False, Multiple face detected: 2 faces.`).
- **Enrollment**: `p01` (`Liveness=0.98`) and `p02` (`Liveness=0.98`) succeeded.
- **Probes**:
  - `p01` real (`light:low`, `pose:yawl`, `occ:glass+mask`): **`identity=p01`, `sim=0.825`, `is_real=True`, `live=0.988`**
  - `p02` real (`light:norm`, `pose:front`): **`identity=p02`, `sim=0.914`, `is_real=True`, `live=0.984`**
  - `p01` local OLED spoof: **`identity=SPOOF ATTACK`, `is_real=False`, `live=0.041`**
  - Public impostor (`pub0015`): **`identity=Unknown`, `sim=0.016`, `is_real=True`, `live=0.921`**

### Single-File ONNX & Jetson Orin Nano `trtexec --fp16` Readiness
All 3 ONNX graphs pass `onnx.checker.check_model`, have zero `.onnx.data` sidecars, and run cleanly in ONNX Runtime:

| Model | File | Size | Opset | Input Shape | Output Shape | CPU 1x Avg |
| :--- | :--- | :---: | :---: | :--- | :--- | :---: |
| **SCRFD_2.5G_KPS** | `weights/scrfd_2.5g_bnkps.onnx` | `3.14 MB` | `11` | `input.1: [1, 3, ?, ?]` | 9 tensors (scores/bboxes/kps) | `61.9 ms` |
| **EdgeFace-XS** | `weights/edgeface_finetuned.onnx` | `6.99 MB` | `14` | `input: [batch, 3, 112, 112]` | `embedding: [batch, 512]` | `6.4 ms` |
| **RepGhostFAS-6ch** | `weights/repghostfas_finetuned.onnx` | `3.96 MB` | `14` | `input: [batch, 6, 112, 112]` | `logits: [batch, 2]` | `1.3 ms` |

Sample TensorRT FP16 engine build commands on Jetson Orin Nano:
```bash
trtexec --onnx=weights/scrfd_2.5g_bnkps.onnx --saveEngine=weights/scrfd_2.5g_fp16.engine --fp16 \
  --minShapes=input.1:1x3x640x640 --optShapes=input.1:1x3x640x640 --maxShapes=input.1:1x3x640x640

trtexec --onnx=weights/edgeface_finetuned.onnx --saveEngine=weights/edgeface_fp16.engine --fp16 \
  --minShapes=input:1x3x112x112 --optShapes=input:1x3x112x112 --maxShapes=input:4x3x112x112

trtexec --onnx=weights/repghostfas_finetuned.onnx --saveEngine=weights/repghostfas_fp16.engine --fp16 \
  --minShapes=input:1x6x112x112 --optShapes=input:1x6x112x112 --maxShapes=input:4x6x112x112
```
