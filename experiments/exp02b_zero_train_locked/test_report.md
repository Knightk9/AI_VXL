# Face Recognition Pipeline Benchmark Report

## 1. Operating Thresholds & End-to-End Summary

| Metric / Parameter | Value |
| :--- | :--- |
| **SCRFD Detection Threshold (`det_thresh`)** | `0.5` |
| **RepGhostFAS Liveness Threshold (`liveness_thresh`)** | `0.73` |
| **EdgeFace Similarity Threshold (`similarity_thresh`)** | `0.215` |
| **End-to-End Enrolled User Pass Rate (TAR)** | `93.94%` |
| **End-to-End Impostor Rejection Rate** | `95.40%` |
| **End-to-End Spoof Attack Rejection Rate** | `97.78%` |
| **End-to-End Frame Latency (p50 / p95)** | `165.51 ms / 202.11 ms` |

## 2. SCRFD Detection & 5-Landmark Accuracy (`AP@50 = 0.9673`)

| Condition Slice | GT Faces | Recall | Precision | Mean NME | PCK@0.08 |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `OVERALL` | 549 | 99.3% | 86.8% | 0.0352 | 94.0% |
| `deg:raw` | 549 | 99.3% | 86.8% | 0.0352 | 94.0% |
| `dist:close` | 68 | 97.1% | 93.0% | 0.0611 | 79.1% |
| `dist:far` | 7 | 100.0% | 100.0% | 0.0793 | 71.4% |
| `dist:med` | 1 | 100.0% | 100.0% | 0.0316 | 100.0% |
| `dist:mid` | 5 | 100.0% | 100.0% | 0.0441 | 82.0% |
| `dist:na` | 468 | 99.6% | 85.7% | 0.0307 | 96.6% |
| `light:back` | 16 | 87.5% | 100.0% | 0.0650 | 69.3% |
| `light:low` | 27 | 96.3% | 86.7% | 0.0588 | 82.3% |
| `light:na` | 228 | 99.1% | 81.6% | 0.0303 | 97.1% |
| `light:norm` | 276 | 100.0% | 90.8% | 0.0350 | 94.1% |
| `light:side` | 4 | 100.0% | 100.0% | 0.0879 | 60.0% |
| `occ:clean` | 457 | 99.3% | 85.7% | 0.0320 | 96.1% |
| `occ:glass` | 30 | 100.0% | 100.0% | 0.0684 | 69.3% |
| `occ:hand` | 1 | 100.0% | 100.0% | 0.0478 | 100.0% |
| `occ:mask` | 67 | 98.5% | 90.4% | 0.0459 | 87.1% |
| `pose:front` | 27 | 96.3% | 96.3% | 0.0647 | 80.0% |
| `pose:na` | 468 | 99.6% | 85.7% | 0.0307 | 96.6% |
| `pose:pitchd` | 9 | 100.0% | 100.0% | 0.0427 | 87.8% |
| `pose:pitchu` | 11 | 100.0% | 84.6% | 0.0648 | 72.7% |
| `pose:rolll` | 6 | 100.0% | 85.7% | 0.0587 | 86.7% |
| `pose:rollr` | 6 | 100.0% | 85.7% | 0.0599 | 86.7% |
| `pose:yawl` | 14 | 100.0% | 93.3% | 0.0810 | 58.6% |
| `pose:yawr` | 25 | 96.0% | 96.0% | 0.0569 | 81.7% |

## 3. EdgeFace Recognition (Oracle Landmarks vs. SCRFD Landmarks)

| Alignment Mode | Open-Set FNIR | Open-Set FPIR | Closed-Set Rank-1 | 1:1 EER | 1:1 TAR@FAR=1% |
| :--- | ---: | ---: | ---: | ---: | ---: |
| **Oracle GT Landmarks** | 3.03% | 6.32% | 100.00% | 5.96% | 83.63% |
| **Pipeline SCRFD Landmarks** | 4.62% | 5.19% | 98.46% | 5.91% | 84.16% |

## 4. RepGhostFAS Anti-Spoofing (ISO/IEC 30107-3)

- **BPCER (Real Faces Falsely Rejected)**: `10.22%`
- **Worst-Case APCER (Spoofs Accepted)**: `72.50%`
- **ACER (Average Classification Error Rate)**: `41.36%`
- **Per-PAI Breakdown**: `{"celeba": 0.725, "oled": 0.0909, "printm": 0.25}`
