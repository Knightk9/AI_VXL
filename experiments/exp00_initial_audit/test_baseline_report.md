# Face Recognition Pipeline Benchmark Report

## 1. Operating Thresholds & End-to-End Summary

| Metric / Parameter | Value |
| :--- | :--- |
| **SCRFD Detection Threshold (`det_thresh`)** | `0.5` |
| **RepGhostFAS Liveness Threshold (`liveness_thresh`)** | `0.325` |
| **EdgeFace Similarity Threshold (`similarity_thresh`)** | `0.2` |
| **End-to-End Enrolled User Pass Rate (TAR)** | `80.00%` |
| **End-to-End Impostor Rejection Rate** | `99.67%` |
| **End-to-End Spoof Attack Rejection Rate** | `96.55%` |
| **End-to-End Frame Latency (p50 / p95)** | `97.27 ms / 166.91 ms` |

## 2. SCRFD Detection & 5-Landmark Accuracy (`AP@50 = 0.7176`)

| Condition Slice | GT Faces | Recall | Precision | Mean NME | PCK@0.08 |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `OVERALL` | 502 | 67.1% | 88.4% | 0.0605 | 83.2% |
| `deg:raw` | 502 | 67.1% | 88.4% | 0.0605 | 83.2% |
| `dist:close` | 111 | 89.2% | 99.0% | 0.1137 | 60.5% |
| `dist:med` | 3 | 100.0% | 100.0% | 0.0505 | 93.3% |
| `dist:mid` | 8 | 100.0% | 100.0% | 0.1049 | 41.2% |
| `dist:na` | 380 | 59.7% | 84.1% | 0.0358 | 94.4% |
| `light:back` | 12 | 16.7% | 100.0% | 0.2129 | 10.0% |
| `light:low` | 34 | 88.2% | 96.8% | 0.0843 | 65.0% |
| `light:na` | 230 | 98.7% | 84.1% | 0.0358 | 94.4% |
| `light:norm` | 214 | 29.4% | 100.0% | 0.1199 | 60.5% |
| `light:side` | 16 | 100.0% | 100.0% | 0.1253 | 51.2% |
| `occ:clean` | 386 | 60.1% | 88.2% | 0.0571 | 87.9% |
| `occ:glass` | 48 | 85.4% | 100.0% | 0.0905 | 58.3% |
| `occ:hand` | 2 | 100.0% | 100.0% | 0.0654 | 70.0% |
| `occ:mask` | 82 | 92.7% | 85.4% | 0.0649 | 75.7% |
| `pose:front` | 72 | 91.7% | 98.5% | 0.1268 | 63.0% |
| `pose:na` | 380 | 59.7% | 84.1% | 0.0358 | 94.4% |
| `pose:pitchd` | 11 | 90.9% | 100.0% | 0.0853 | 56.0% |
| `pose:pitchu` | 12 | 91.7% | 100.0% | 0.0812 | 50.9% |
| `pose:pitchup` | 1 | 100.0% | 100.0% | 0.0430 | 80.0% |
| `pose:rolll` | 3 | 66.7% | 100.0% | 0.0427 | 100.0% |
| `pose:rollr` | 9 | 77.8% | 100.0% | 0.0849 | 60.0% |
| `pose:yawl` | 19 | 94.7% | 100.0% | 0.0894 | 48.9% |
| `pose:yawr` | 29 | 82.8% | 100.0% | 0.0884 | 60.0% |

## 3. EdgeFace Recognition (Oracle Landmarks vs. SCRFD Landmarks)

| Alignment Mode | Open-Set FNIR | Open-Set FPIR | Closed-Set Rank-1 | 1:1 EER | 1:1 TAR@FAR=1% |
| :--- | ---: | ---: | ---: | ---: | ---: |
| **Oracle GT Landmarks** | 10.91% | 1.31% | 100.00% | 11.93% | 76.28% |
| **Pipeline SCRFD Landmarks** | 13.21% | 0.43% | 100.00% | 13.24% | 73.92% |

## 4. RepGhostFAS Anti-Spoofing (ISO/IEC 30107-3)

- **BPCER (Real Faces Falsely Rejected)**: `11.35%`
- **Worst-Case APCER (Spoofs Accepted)**: `50.00%`
- **ACER (Average Classification Error Rate)**: `30.68%`
- **Per-PAI Breakdown**: `{"oled": 0.5, "printm": 0.4}`
