# Face Recognition Pipeline Benchmark Report

## 1. Operating Thresholds & End-to-End Summary

| Metric / Parameter | Value |
| :--- | :--- |
| **SCRFD Detection Threshold (`det_thresh`)** | `0.5` |
| **RepGhostFAS Liveness Threshold (`liveness_thresh`)** | `0.73` |
| **EdgeFace Similarity Threshold (`similarity_thresh`)** | `0.205` |
| **End-to-End Enrolled User Pass Rate (TAR)** | `90.91%` |
| **End-to-End Impostor Rejection Rate** | `98.85%` |
| **End-to-End Spoof Attack Rejection Rate** | `99.26%` |
| **End-to-End Frame Latency (p50 / p95)** | `115.88 ms / 189.05 ms` |

## 2. SCRFD Detection & 5-Landmark Accuracy (`AP@50 = 0.9599`)

| Condition Slice | GT Faces | Recall | Precision | Mean NME | PCK@0.08 |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `OVERALL` | 549 | 99.5% | 87.8% | 0.0468 | 88.5% |
| `deg:raw` | 549 | 99.5% | 87.8% | 0.0468 | 88.5% |
| `dist:close` | 68 | 97.1% | 95.7% | 0.0955 | 60.9% |
| `dist:far` | 7 | 100.0% | 100.0% | 0.1413 | 28.6% |
| `dist:med` | 1 | 100.0% | 100.0% | 0.0391 | 100.0% |
| `dist:mid` | 5 | 100.0% | 100.0% | 0.1000 | 38.0% |
| `dist:na` | 468 | 99.8% | 86.5% | 0.0380 | 93.8% |
| `light:back` | 16 | 87.5% | 100.0% | 0.1020 | 56.4% |
| `light:low` | 27 | 96.3% | 89.7% | 0.0913 | 56.1% |
| `light:na` | 228 | 99.6% | 82.5% | 0.0382 | 93.3% |
| `light:norm` | 276 | 100.0% | 91.7% | 0.0466 | 89.6% |
| `light:side` | 4 | 100.0% | 100.0% | 0.1196 | 45.0% |
| `occ:clean` | 457 | 99.3% | 86.5% | 0.0418 | 92.0% |
| `occ:glass` | 30 | 100.0% | 100.0% | 0.0998 | 54.0% |
| `occ:hand` | 1 | 100.0% | 100.0% | 0.0781 | 40.0% |
| `occ:mask` | 67 | 100.0% | 93.1% | 0.0628 | 77.6% |
| `pose:front` | 27 | 96.3% | 100.0% | 0.1139 | 61.9% |
| `pose:na` | 468 | 99.8% | 86.5% | 0.0380 | 93.8% |
| `pose:pitchd` | 9 | 100.0% | 100.0% | 0.0742 | 66.7% |
| `pose:pitchu` | 11 | 100.0% | 84.6% | 0.0886 | 50.0% |
| `pose:rolll` | 6 | 100.0% | 100.0% | 0.0787 | 66.7% |
| `pose:rollr` | 6 | 100.0% | 85.7% | 0.1050 | 40.0% |
| `pose:yawl` | 14 | 100.0% | 93.3% | 0.1088 | 38.6% |
| `pose:yawr` | 25 | 96.0% | 96.0% | 0.0928 | 56.2% |

## 3. EdgeFace Recognition (Oracle Landmarks vs. SCRFD Landmarks)

| Alignment Mode | Open-Set FNIR | Open-Set FPIR | Closed-Set Rank-1 | 1:1 EER | 1:1 TAR@FAR=1% |
| :--- | ---: | ---: | ---: | ---: | ---: |
| **Oracle GT Landmarks** | 4.55% | 2.59% | 100.00% | 6.54% | 33.82% |
| **Pipeline SCRFD Landmarks** | 7.69% | 1.73% | 98.46% | 7.47% | 30.90% |

## 4. RepGhostFAS Anti-Spoofing (ISO/IEC 30107-3)

- **BPCER (Real Faces Falsely Rejected)**: `10.22%`
- **Worst-Case APCER (Spoofs Accepted)**: `72.50%`
- **ACER (Average Classification Error Rate)**: `41.36%`
- **Per-PAI Breakdown**: `{"celeba": 0.725, "oled": 0.0909, "printm": 0.25}`
