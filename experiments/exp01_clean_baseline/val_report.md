# Face Recognition Pipeline Benchmark Report

## 1. Operating Thresholds & End-to-End Summary

| Metric / Parameter | Value |
| :--- | :--- |
| **SCRFD Detection Threshold (`det_thresh`)** | `0.5` |
| **RepGhostFAS Liveness Threshold (`liveness_thresh`)** | `0.73` |
| **EdgeFace Similarity Threshold (`similarity_thresh`)** | `0.205` |
| **End-to-End Enrolled User Pass Rate (TAR)** | `79.55%` |
| **End-to-End Impostor Rejection Rate** | `99.57%` |
| **End-to-End Spoof Attack Rejection Rate** | `98.86%` |
| **End-to-End Frame Latency (p50 / p95)** | `111.84 ms / 177.0 ms` |

## 2. SCRFD Detection & 5-Landmark Accuracy (`AP@50 = 0.9801`)

| Condition Slice | GT Faces | Recall | Precision | Mean NME | PCK@0.08 |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `OVERALL` | 366 | 98.9% | 89.6% | 0.0466 | 88.3% |
| `deg:raw` | 366 | 98.9% | 89.6% | 0.0466 | 88.3% |
| `dist:close` | 42 | 95.2% | 97.6% | 0.0790 | 61.5% |
| `dist:far` | 8 | 100.0% | 100.0% | 0.1281 | 52.5% |
| `dist:med` | 1 | 100.0% | 100.0% | 0.0518 | 80.0% |
| `dist:mid` | 2 | 100.0% | 100.0% | 0.0913 | 40.0% |
| `dist:na` | 313 | 99.4% | 88.3% | 0.0400 | 93.0% |
| `light:back` | 9 | 88.9% | 100.0% | 0.0783 | 65.0% |
| `light:low` | 19 | 94.7% | 94.7% | 0.1012 | 62.2% |
| `light:na` | 154 | 100.0% | 82.3% | 0.0386 | 94.2% |
| `light:norm` | 182 | 98.4% | 95.7% | 0.0458 | 87.4% |
| `light:side` | 3 | 100.0% | 100.0% | 0.0917 | 60.0% |
| `occ:clean` | 304 | 99.3% | 90.4% | 0.0423 | 91.0% |
| `occ:glass` | 19 | 89.5% | 100.0% | 0.0967 | 57.6% |
| `occ:mask` | 51 | 98.0% | 83.3% | 0.0621 | 76.0% |
| `pose:front` | 14 | 100.0% | 100.0% | 0.0823 | 55.7% |
| `pose:na` | 313 | 99.4% | 88.3% | 0.0400 | 93.0% |
| `pose:pitchd` | 7 | 100.0% | 100.0% | 0.0829 | 62.9% |
| `pose:pitchu` | 11 | 90.9% | 100.0% | 0.0706 | 64.0% |
| `pose:pitchup` | 1 | 100.0% | 100.0% | 0.0430 | 80.0% |
| `pose:rolll` | 2 | 100.0% | 100.0% | 0.0470 | 80.0% |
| `pose:rollr` | 7 | 100.0% | 100.0% | 0.1337 | 48.6% |
| `pose:yawl` | 12 | 100.0% | 92.3% | 0.0900 | 56.7% |
| `pose:yawr` | 15 | 86.7% | 100.0% | 0.1073 | 56.9% |

## 3. EdgeFace Recognition (Oracle Landmarks vs. SCRFD Landmarks)

| Alignment Mode | Open-Set FNIR | Open-Set FPIR | Closed-Set Rank-1 | 1:1 EER | 1:1 TAR@FAR=1% |
| :--- | ---: | ---: | ---: | ---: | ---: |
| **Oracle GT Landmarks** | 13.64% | 0.43% | 97.73% | 6.11% | 84.12% |
| **Pipeline SCRFD Landmarks** | 16.28% | 0.43% | 97.67% | 5.94% | 83.74% |

## 4. RepGhostFAS Anti-Spoofing (ISO/IEC 30107-3)

- **BPCER (Real Faces Falsely Rejected)**: `12.90%`
- **Worst-Case APCER (Spoofs Accepted)**: `18.99%`
- **ACER (Average Classification Error Rate)**: `15.95%`
- **Per-PAI Breakdown**: `{"celeba": 0.1899, "oled": 0.1667, "printm": 0.0}`
