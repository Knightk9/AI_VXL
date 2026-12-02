# Experiment Log & Root-Cause Audit

## Target Acceptance Criteria (`test_manifest.json`)

| Component | Metric | Target |
| :--- | :--- | :--- |
| **SCRFD** | AP@50 | `>= 0.90` |
| **SCRFD** | Overall Mean NME | `< 0.05` |
| **SCRFD** | PCK@0.08 | `>= 90.0%` |
| **EdgeFace (Pipeline)** | Open-Set FPIR | `<= 2.0%` |
| **EdgeFace (Pipeline)** | Open-Set FNIR | `<= 10.0%` |
| **EdgeFace (Pipeline)** | Closed-Set Rank-1 | `>= 95.0%` |
| **EdgeFace (Pipeline)** | 1:1 EER | `<= 3.0%` |
| **RepGhostFAS (ISO)** | Worst-case APCER | `<= 5.0%` |
| **RepGhostFAS (ISO)** | BPCER | `<= 5.0%` |
| **RepGhostFAS (ISO)** | ACER | `<= 5.0%` |
| **End-to-End Cascade** | Enrolled TAR | `>= 90.0%` |
| **End-to-End Cascade** | Impostor Rejection Rate | `>= 98.0%` |
| **End-to-End Cascade** | Spoof Rejection Rate | `>= 95.0%` |

---

## Initial Audit Findings (`exp00_initial_audit`)

Six root-cause bugs explained why `test_baseline_report.md` and `test_after_finetune_report.md` were identical and failed multiple targets:

1. **`main.py` `RepGhostFAS` never loaded `.pth` weights**: `RepGhostFAS(nn.Module)` omitted `super().__init__()`, causing `AttributeError` when assigning `self.torch_model`, which was silently swallowed and fell back to `MiniFASNetV2.onnx`.
2. **100 Identity Collisions in `edgeface_pub`**: `rmfd_masked` was ingested with `--id-offset 100` instead of `1000`, colliding `pub0100..pub0199` across clean and masked identities and inflating LFW 1:1 EER to `25.80%` (val) / `11.93%` (test).
3. **Broken Local Split (`p01` / `p02`)**: `greedy_group_marginal_split` put `p02` in `train`, `0` local samples in `val` (`enrolled_gallery: {}`), and `p01` in `test`. Threshold calibration collapsed (`similarity_thresh = 0.20`, `val TAR = 0.00%`), and `RepGhostFAS` learned a room-brightness shortcut (when `.pth` is actually loaded, 98/98 `p01` dark reals are classified as spoof, `61.85%` BPCER).
4. **Tight-Cropped `celeba_spoof` (`fas_pub`)**: `nguyenkhoa/celeba-spoof-for-face-antispoofing-test` contains ~134x194 tight crops (~97%x94% bbox coverage), giving `0.0%` SCRFD recall on `fas_pub` and collapsing the `2.7x` FAS context crop to `1.0x`.
5. **Weak `buffalo_s` (`det_500m.onnx`) + Backlight Misses**: `buffalo_s` had `Mean NME = 0.1075` on `p01` and `16.7%` recall on `light:back`. Upgrading to `SCRFD_2.5G_KPS` (`det_2.5g.onnx`) + adaptive lowlight LAB CLAHE/Gamma fallback resolves this.
6. **Calibration & Sampling Defects**: `benchmark_pipeline.py` `_calibrate_open_set_threshold` ignored `target_fpir` and minimized `|fpir - fnir|`; `train_repghostfas.py` did not balance `(source, person_id, is_real, spoof_type)`; `torch.onnx.export` emitted `.onnx.data` external sidecars.

---

## Experiment Results Summary

| Exp ID | Description | SCRFD AP@50 | SCRFD NME | SCRFD PCK@0.08 | EF FPIR | EF FNIR | EF Rank-1 | EF 1:1 EER | FAS Max APCER | FAS BPCER | FAS ACER | E2E TAR | E2E Imp Rej | E2E Spoof Rej |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `exp00` | Initial audit (broken data/splits/FAS bug) | 0.7176 | 0.0605 | 83.2% | 0.43% | 13.21% | 100.00% | 13.24% | 50.00% | 11.35% | 30.68% | 80.00% | 99.67% | 96.55% |
| `exp01` | Clean data/splits baseline (`det_500m` + pretrained EF + `MiniFASNetV2`) | 0.9599 | 0.0468 | 88.5% | 1.73% | 7.69% | 98.46% | 7.47% | 72.50% | 10.22% | 41.36% | 90.91% | 98.85% | 99.26% |
| `exp02a` | `det_2.5g` + lowlight fallback + ROI CLAHE + Flip-TTA | 0.9673 | 0.0352 | 94.0% | 1.44% | 9.23% | 98.46% | 7.24% | 72.50% | 10.22% | 41.36% | 89.39% | 98.85% | 99.26% |
| `exp02b` | Ablation: `det_2.5g` + lowlight fallback + SynthMask (regressed FPIR!) | 0.9673 | 0.0352 | 94.0% | 5.19% | 4.62% | 98.46% | 5.91% | 72.50% | 10.22% | 41.36% | 93.94% | 95.40% | 97.78% |
| `exp02c` | **Locked zero-train**: `det_2.5g` + lowlight fallback (no CLAHE/FlipTTA/SynthMask) + clean `fas_pub` EER isolation | 0.9673 | 0.0352 | 94.0% | 1.44% | 4.62% | 100.00% | 5.91% | 72.50% | 10.22% | 41.36% | 93.94% | 98.85% | 99.26% |
| `exp03` | Fine-tuned 3-ch RepGhostFAS (shard-0 CelebA, 25 ep) | 0.9673 | 0.0352 | 94.0% | 1.44% | 4.62% | 100.00% | 5.91% | 43.33% | 3.76% | 23.55% | 93.94% | 98.56% | 100.00% |
| `exp03b` | Multi-shard CelebA-Spoof + 3-ch RepGhostFAS (30 ep) | 0.9780 | 0.0357 | 93.9% | 1.06% | 4.62% | 100.00% | 5.75% | 40.97% | 1.85% | 21.41% | 93.94% | 99.21% | 98.11% |
| `exp03c` | Dual-scale 6-ch RepGhostFAS (2.7x INTER_AREA + 1:1 native, HSV jitter, bezel-free aug, 30 ep) | 0.9780 | 0.0357 | 93.9% | 1.06% | 4.62% | 100.00% | 5.75% | 27.08% | 3.70% | 15.39% | 89.39% | 98.94% | 98.11% |
| `exp03d+exp04` | **Colab T4 Combined**: hard-mined VGA/high-sat `fas_pub` + 6-ch `RepGhostFAS` (30 ep) + `EdgeFace` CosFace (15 ep) | **0.9780** | **0.0357** | **93.9%** | **0.53%** | **0.00%** | **100.00%** | **0.85%** | 13.89% (`0.0%` local, `0.0%` 450x600) | 6.02% (`3.03%` local) | 9.95% | **93.94%** | **99.47%** | **100.00%** |
