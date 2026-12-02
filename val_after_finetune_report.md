# Face Recognition Pipeline Benchmark Report

## 1. Operating Thresholds & End-to-End Summary

| Metric / Parameter | Value |
| :--- | :--- |
| **SCRFD Detection Threshold (`det_thresh`)** | `0.5` |
| **RepGhostFAS Liveness Threshold (`liveness_thresh`)** | `0.695` |
| **EdgeFace Similarity Threshold (`similarity_thresh`)** | `0.48` |
| **End-to-End Enrolled User Pass Rate (TAR)** | `95.45%` |
| **End-to-End Impostor Rejection Rate** | `99.65%` |
| **End-to-End Spoof Attack Rejection Rate** | `100.00%` |
| **End-to-End Frame Latency (p50 / p95)** | `154.01 ms / 246.58 ms` |

## 2. SCRFD Detection & 5-Landmark Accuracy (`AP@50 = 0.9866`)

| Condition Slice | GT Faces | Recall | Precision | Mean NME | PCK@0.08 |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `OVERALL` | 473 | 99.6% | 90.6% | 0.0363 | 93.2% |
| `deg:raw` | 473 | 99.6% | 90.6% | 0.0363 | 93.2% |
| `dist:close` | 42 | 97.6% | 93.2% | 0.0512 | 85.9% |
| `dist:far` | 8 | 100.0% | 100.0% | 0.0593 | 72.5% |
| `dist:med` | 1 | 100.0% | 100.0% | 0.0330 | 100.0% |
| `dist:mid` | 2 | 100.0% | 100.0% | 0.0485 | 90.0% |
| `dist:na` | 420 | 99.8% | 90.1% | 0.0344 | 94.3% |
| `light:back` | 9 | 88.9% | 100.0% | 0.0432 | 91.2% |
| `light:low` | 19 | 94.7% | 85.7% | 0.0520 | 77.2% |
| `light:na` | 154 | 100.0% | 81.0% | 0.0298 | 96.3% |
| `light:norm` | 289 | 99.7% | 96.6% | 0.0379 | 92.9% |
| `light:side` | 3 | 100.0% | 100.0% | 0.1087 | 70.0% |
| `occ:clean` | 411 | 99.8% | 91.5% | 0.0349 | 94.2% |
| `occ:glass` | 19 | 94.7% | 100.0% | 0.0635 | 76.1% |
| `occ:mask` | 51 | 100.0% | 82.3% | 0.0466 | 87.2% |
| `pose:front` | 14 | 100.0% | 100.0% | 0.0501 | 85.0% |
| `pose:na` | 420 | 99.8% | 90.1% | 0.0344 | 94.3% |
| `pose:pitchd` | 7 | 100.0% | 87.5% | 0.0535 | 75.7% |
| `pose:pitchu` | 11 | 100.0% | 91.7% | 0.0479 | 93.6% |
| `pose:pitchup` | 1 | 100.0% | 100.0% | 0.0404 | 80.0% |
| `pose:rolll` | 2 | 100.0% | 100.0% | 0.0335 | 100.0% |
| `pose:rollr` | 7 | 100.0% | 100.0% | 0.0509 | 78.6% |
| `pose:yawl` | 12 | 100.0% | 85.7% | 0.0607 | 81.7% |
| `pose:yawr` | 15 | 93.3% | 100.0% | 0.0568 | 78.6% |

## 3. EdgeFace Recognition (Oracle Landmarks vs. SCRFD Landmarks)

| Alignment Mode | Open-Set FNIR | Open-Set FPIR | Closed-Set Rank-1 | 1:1 EER | 1:1 TAR@FAR=1% |
| :--- | ---: | ---: | ---: | ---: | ---: |
| **Oracle GT Landmarks** | 0.00% | 0.35% | 100.00% | 0.40% | 99.75% |
| **Pipeline SCRFD Landmarks** | 0.00% | 0.35% | 100.00% | 0.49% | 99.75% |

## 4. RepGhostFAS Anti-Spoofing (ISO/IEC 30107-3)

- **BPCER (Real Faces Falsely Rejected)**: `3.93%`
- **Worst-Case APCER (Spoofs Accepted)**: `1.52%`
- **ACER (Average Classification Error Rate)**: `2.73%`
- **Per-PAI Breakdown**: `{"celeba": 0.0152, "oled": 0.0, "printm": 0.0}`
