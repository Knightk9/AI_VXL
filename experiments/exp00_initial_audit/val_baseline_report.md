# Face Recognition Pipeline Benchmark Report

## 1. Operating Thresholds & End-to-End Summary

| Metric / Parameter | Value |
| :--- | :--- |
| **SCRFD Detection Threshold (`det_thresh`)** | `0.5` |
| **RepGhostFAS Liveness Threshold (`liveness_thresh`)** | `0.325` |
| **EdgeFace Similarity Threshold (`similarity_thresh`)** | `0.2` |
| **End-to-End Enrolled User Pass Rate (TAR)** | `0.00%` |
| **End-to-End Impostor Rejection Rate** | `100.00%` |
| **End-to-End Spoof Attack Rejection Rate** | `100.00%` |
| **End-to-End Frame Latency (p50 / p95)** | `114.29 ms / 198.5 ms` |

## 2. SCRFD Detection & 5-Landmark Accuracy (`AP@50 = 0.6636`)

| Condition Slice | GT Faces | Recall | Precision | Mean NME | PCK@0.08 |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `OVERALL` | 254 | 60.6% | 87.0% | 0.0372 | 94.0% |
| `deg:raw` | 254 | 60.6% | 87.0% | 0.0372 | 94.0% |
| `dist:na` | 254 | 60.6% | 87.0% | 0.0372 | 94.0% |
| `light:na` | 154 | 100.0% | 87.0% | 0.0372 | 94.0% |
| `light:norm` | 100 | 0.0% | 0.0% | 0.0000 | 0.0% |
| `occ:clean` | 215 | 53.5% | 87.8% | 0.0317 | 99.3% |
| `occ:mask` | 39 | 100.0% | 84.8% | 0.0536 | 78.2% |
| `pose:na` | 254 | 60.6% | 87.0% | 0.0372 | 94.0% |

## 3. EdgeFace Recognition (Oracle Landmarks vs. SCRFD Landmarks)

| Alignment Mode | Open-Set FNIR | Open-Set FPIR | Closed-Set Rank-1 | 1:1 EER | 1:1 TAR@FAR=1% |
| :--- | ---: | ---: | ---: | ---: | ---: |
| **Oracle GT Landmarks** | 0.00% | 0.00% | 0.00% | 25.80% | 63.02% |
| **Pipeline SCRFD Landmarks** | 0.00% | 0.00% | 0.00% | 25.99% | 63.02% |

## 4. RepGhostFAS Anti-Spoofing (ISO/IEC 30107-3)

- **BPCER (Real Faces Falsely Rejected)**: `46.00%`
- **Worst-Case APCER (Spoofs Accepted)**: `24.00%`
- **ACER (Average Classification Error Rate)**: `35.00%`
- **Per-PAI Breakdown**: `{"printm": 0.24}`
