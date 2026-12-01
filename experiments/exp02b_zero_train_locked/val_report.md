# Face Recognition Pipeline Benchmark Report

## 1. Operating Thresholds & End-to-End Summary

| Metric / Parameter | Value |
| :--- | :--- |
| **SCRFD Detection Threshold (`det_thresh`)** | `0.5` |
| **RepGhostFAS Liveness Threshold (`liveness_thresh`)** | `0.73` |
| **EdgeFace Similarity Threshold (`similarity_thresh`)** | `0.215` |
| **End-to-End Enrolled User Pass Rate (TAR)** | `90.91%` |
| **End-to-End Impostor Rejection Rate** | `99.15%` |
| **End-to-End Spoof Attack Rejection Rate** | `98.86%` |
| **End-to-End Frame Latency (p50 / p95)** | `162.47 ms / 207.82 ms` |

## 2. SCRFD Detection & 5-Landmark Accuracy (`AP@50 = 0.9854`)

| Condition Slice | GT Faces | Recall | Precision | Mean NME | PCK@0.08 |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `OVERALL` | 366 | 99.2% | 88.8% | 0.0337 | 94.8% |
| `deg:raw` | 366 | 99.2% | 88.8% | 0.0337 | 94.8% |
| `dist:close` | 42 | 97.6% | 93.2% | 0.0512 | 85.9% |
| `dist:far` | 8 | 100.0% | 100.0% | 0.0593 | 72.5% |
| `dist:med` | 1 | 100.0% | 100.0% | 0.0330 | 100.0% |
| `dist:mid` | 2 | 100.0% | 100.0% | 0.0485 | 90.0% |
| `dist:na` | 313 | 99.4% | 87.8% | 0.0307 | 96.6% |
| `light:back` | 9 | 88.9% | 100.0% | 0.0432 | 91.2% |
| `light:low` | 19 | 94.7% | 85.7% | 0.0520 | 77.2% |
| `light:na` | 154 | 100.0% | 81.0% | 0.0298 | 96.3% |
| `light:norm` | 182 | 98.9% | 96.3% | 0.0336 | 95.8% |
| `light:side` | 3 | 100.0% | 100.0% | 0.1087 | 70.0% |
| `occ:clean` | 304 | 99.3% | 89.6% | 0.0312 | 96.5% |
| `occ:glass` | 19 | 94.7% | 100.0% | 0.0635 | 76.1% |
| `occ:mask` | 51 | 100.0% | 82.3% | 0.0466 | 87.2% |
| `pose:front` | 14 | 100.0% | 100.0% | 0.0501 | 85.0% |
| `pose:na` | 313 | 99.4% | 87.8% | 0.0307 | 96.6% |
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
| **Oracle GT Landmarks** | 6.82% | 1.28% | 100.00% | 6.14% | 84.00% |
| **Pipeline SCRFD Landmarks** | 6.82% | 0.85% | 93.18% | 6.23% | 82.88% |

## 4. RepGhostFAS Anti-Spoofing (ISO/IEC 30107-3)

- **BPCER (Real Faces Falsely Rejected)**: `12.90%`
- **Worst-Case APCER (Spoofs Accepted)**: `18.99%`
- **ACER (Average Classification Error Rate)**: `15.95%`
- **Per-PAI Breakdown**: `{"celeba": 0.1899, "oled": 0.1667, "printm": 0.0}`
