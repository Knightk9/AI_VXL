# Face Recognition Pipeline Benchmark Report

## 1. Operating Thresholds & End-to-End Summary

| Metric / Parameter | Value |
| :--- | :--- |
| **SCRFD Detection Threshold (`det_thresh`)** | `0.5` |
| **RepGhostFAS Liveness Threshold (`liveness_thresh`)** | `0.47` |
| **EdgeFace Similarity Threshold (`similarity_thresh`)** | `0.22` |
| **End-to-End Enrolled User Pass Rate (TAR)** | `84.09%` |
| **End-to-End Impostor Rejection Rate** | `99.21%` |
| **End-to-End Spoof Attack Rejection Rate** | `100.00%` |
| **End-to-End Frame Latency (p50 / p95)** | `162.01 ms / 215.2 ms` |

## 2. SCRFD Detection & 5-Landmark Accuracy (`AP@50 = 0.9859`)

| Condition Slice | GT Faces | Recall | Precision | Mean NME | PCK@0.08 |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `OVERALL` | 405 | 99.5% | 89.6% | 0.0363 | 93.3% |
| `deg:raw` | 405 | 99.5% | 89.6% | 0.0363 | 93.3% |
| `dist:close` | 42 | 97.6% | 93.2% | 0.0512 | 85.9% |
| `dist:far` | 8 | 100.0% | 100.0% | 0.0593 | 72.5% |
| `dist:med` | 1 | 100.0% | 100.0% | 0.0330 | 100.0% |
| `dist:mid` | 2 | 100.0% | 100.0% | 0.0485 | 90.0% |
| `dist:na` | 352 | 99.7% | 88.9% | 0.0340 | 94.6% |
| `light:back` | 9 | 88.9% | 100.0% | 0.0432 | 91.2% |
| `light:low` | 19 | 94.7% | 85.7% | 0.0520 | 77.2% |
| `light:na` | 154 | 100.0% | 81.0% | 0.0298 | 96.3% |
| `light:norm` | 221 | 99.6% | 96.5% | 0.0383 | 92.9% |
| `light:side` | 3 | 100.0% | 100.0% | 0.1087 | 70.0% |
| `occ:clean` | 343 | 99.7% | 90.5% | 0.0345 | 94.5% |
| `occ:glass` | 19 | 94.7% | 100.0% | 0.0635 | 76.1% |
| `occ:mask` | 51 | 100.0% | 82.3% | 0.0466 | 87.2% |
| `pose:front` | 14 | 100.0% | 100.0% | 0.0501 | 85.0% |
| `pose:na` | 352 | 99.7% | 88.9% | 0.0340 | 94.6% |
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
| **Oracle GT Landmarks** | 18.18% | 0.79% | 97.73% | 6.22% | 83.50% |
| **Pipeline SCRFD Landmarks** | 15.91% | 0.79% | 95.45% | 6.24% | 82.88% |

## 4. RepGhostFAS Anti-Spoofing (ISO/IEC 30107-3)

- **BPCER (Real Faces Falsely Rejected)**: `2.80%`
- **Worst-Case APCER (Spoofs Accepted)**: `3.03%`
- **ACER (Average Classification Error Rate)**: `2.91%`
- **Per-PAI Breakdown**: `{"celeba": 0.0303, "oled": 0.0, "printm": 0.0}`
