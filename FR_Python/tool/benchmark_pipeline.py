#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Comprehensive Benchmark & Threshold Calibration Suite for Face Pipeline
Evaluates:
  1. SCRFD (Face Detection & 5-Point Landmarks): Recall, Precision, AP@50, Mean NME, PCK@0.08
  2. EdgeFace (1:1 Verification & 1:N Open-Set Identification): Oracle Align vs. Pipeline Align,
     TAR@FAR, EER, FPIR, FNIR, Rank-1 Accuracy
  3. RepGhostFAS / Anti-Spoofing (ISO/IEC 30107-3): Per-PAI APCER, Max APCER, BPCER, ACER
  4. End-to-End Cascade & Latency Profiler: Full pipeline pass/reject rates + p50/p95/p99 ms

Usage:
  Step A — Calibrate optimal thresholds on Validation set:
      python benchmark_pipeline.py --manifest ./dataset_root/04_manifests/val_manifest.json --mode calibrate --edgeface-onnx ./weights/edgeface_finetuned.onnx --repghostfas-ckpt ./weights/repghostfas_finetuned.pth --save-thresholds ./weights/calibrated_thresholds_finetuned.json

  Step B — Run locked evaluation on Test set and export Markdown report:
      python benchmark_pipeline.py --manifest ./dataset_root/04_manifests/test_manifest.json --mode evaluate --load-thresholds ./weights/calibrated_thresholds_finetuned.json --edgeface-onnx ./weights/edgeface_finetuned.onnx --repghostfas-ckpt ./weights/repghostfas_finetuned.pth --report ./test_after_finetune_report.md
"""

import os
import sys
import json
import time
import math
import argparse
from collections import defaultdict
from typing import Dict, List, Any, Tuple, Optional

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment

# Ensure FR_Python/main.py is imported instead of repo-root Air-Writing main.py
_FR_PYTHON_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if _FR_PYTHON_DIR not in sys.path:
    sys.path.insert(0, _FR_PYTHON_DIR)

# Import core pipeline modules from FR_Python/main.py
from main import (
    PipelineConfig,
    SCRFDDetector,
    FivePointAligner,
    EdgeFaceONNX,
    RepGhostFAS,
)


# ==============================================================================
# 1. GEOMETRIC HELPERS (IOU, NME, PCK@0.08)
# ==============================================================================

def compute_iou(box_a: List[float], box_b: List[float]) -> float:
    x1 = max(float(box_a[0]), float(box_b[0]))
    y1 = max(float(box_a[1]), float(box_b[1]))
    x2 = min(float(box_a[2]), float(box_b[2]))
    y2 = min(float(box_a[3]), float(box_b[3]))
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    area_a = max(0.0, float(box_a[2] - box_a[0])) * max(0.0, float(box_a[3] - box_a[1]))
    area_b = max(0.0, float(box_b[2] - box_b[0])) * max(0.0, float(box_b[3] - box_b[1]))
    return inter / (area_a + area_b - inter + 1e-6)


def compute_landmark_nme_and_pck(
    pred_lms: np.ndarray,
    gt_lms: np.ndarray,
    occlusions: List[str],
    pck_Multiple: float = 0.08,
) -> Tuple[float, float]:
    """
    Computes Normalized Mean Error (NME) and PCK@0.08 normalized by ground-truth
    inter-ocular distance `d_iod`.
    If 'mask' is in `occlusions`, evaluates only the unoccluded eye landmarks (indices 0, 1).
    """
    pred = np.asarray(pred_lms, dtype=np.float32).reshape(5, 2)
    gt = np.asarray(gt_lms, dtype=np.float32).reshape(5, 2)

    d_iod = float(np.linalg.norm(gt[0] - gt[1]))
    if d_iod < 1e-3:
        return 0.0, 1.0

    valid_indices = [0, 1] if "mask" in occlusions else [0, 1, 2, 3, 4]
    dists = np.linalg.norm(pred[valid_indices] - gt[valid_indices], axis=1) / d_iod

    nme = float(np.mean(dists))
    pck = float(np.mean(dists <= pck_Multiple))
    return nme, pck


def compute_average_precision(all_scores: List[float], all_tp_flags: List[int], total_gt: int) -> float:
    """Computes VOC/WIDER FACE 11-point / continuous interpolated Average Precision (AP@50)."""
    if total_gt == 0 or not all_scores:
        return 0.0
    order = np.argsort(-np.asarray(all_scores, dtype=np.float32))
    tp = np.asarray(all_tp_flags, dtype=np.float32)[order]
    fp = 1.0 - tp

    tp_cum = np.cumsum(tp)
    fp_cum = np.cumsum(fp)
    recalls = tp_cum / float(total_gt)
    precisions = tp_cum / np.maximum(tp_cum + fp_cum, 1e-6)

    mrec = np.concatenate(([0.0], recalls, [1.0]))
    mpre = np.concatenate(([0.0], precisions, [0.0]))
    for i in range(mpre.size - 1, 0, -1):
        mpre[i - 1] = np.maximum(mpre[i - 1], mpre[i])
    idx = np.where(mrec[1:] != mrec[:-1])[0]
    return float(np.sum((mrec[idx + 1] - mrec[idx]) * mpre[idx + 1]))


# ==============================================================================
# 2. BENCHMARK SUITE RUNNER
# ==============================================================================

class PipelineBenchmarkSuite:
    def __init__(
        self,
        config: PipelineConfig,
        scrfd_onnx: Optional[str] = None,
        edgeface_onnx: Optional[str] = None,
        repghostfas_ckpt: Optional[str] = None,
    ):
        self.cfg = config
        self.detector = SCRFDDetector(config, custom_onnx_path=scrfd_onnx)
        self.aligner = FivePointAligner(output_size=config.aligned_size)
        self.recognizer = EdgeFaceONNX(config, custom_onnx_path=edgeface_onnx)
        self.antispoof = RepGhostFAS(config, custom_fas_ckpt=repghostfas_ckpt)

    @staticmethod
    def _resolve_path(manifest_path: str, rel_path: str) -> str:
        base_dir = os.path.dirname(os.path.abspath(manifest_path))
        return os.path.normpath(os.path.join(base_dir, rel_path))

    def load_enrolled_gallery(self, manifest: Dict[str, Any], manifest_path: str) -> Dict[str, np.ndarray]:
        gallery_db: Dict[str, np.ndarray] = {}
        for pid, ginfo in manifest.get("enrolled_gallery", {}).items():
            img_path = self._resolve_path(manifest_path, ginfo["file_path"])
            img = cv2.imread(img_path)
            if img is None:
                raise FileNotFoundError(f"Gallery image not found for '{pid}': {img_path}")
            lms = np.asarray(ginfo["landmarks"], dtype=np.float32)
            aligned = self.aligner.align(img, lms)
            gallery_db[pid] = self.recognizer.build_enrollment_template(aligned)
        return gallery_db

    def evaluate_scrfd(
        self, manifest: Dict[str, Any], manifest_path: str, det_thresh: float = 0.50
    ) -> Dict[str, Any]:
        all_scores: List[float] = []
        all_tp: List[int] = []
        total_gt_faces = 0

        slice_stats: Dict[str, Dict[str, float]] = defaultdict(
            lambda: {"gt": 0, "tp": 0, "fp": 0, "nme_sum": 0.0, "pck_sum": 0.0, "matched": 0}
        )
        src_stats: Dict[str, Dict[str, float]] = defaultdict(
            lambda: {"gt": 0, "tp": 0, "nme_sum": 0.0, "pck_sum": 0.0, "matched": 0}
        )
        latencies_ms: List[float] = []

        for sample in manifest["samples"]:
            img_path = self._resolve_path(manifest_path, sample["file_path"])
            img = cv2.imread(img_path)
            if img is None:
                continue

            src = sample.get("source", "unknown")
            gt_faces = sample["faces"]
            cond = sample["conditions"]
            occlusions = cond.get("occlusion", ["clean"])

            tags = ["OVERALL"]
            tags.extend([f"pose:{p}" for p in cond.get("pose", [])])
            tags.extend([f"light:{l}" for l in cond.get("light", [])])
            tags.extend([f"dist:{d}" for d in cond.get("dist", [])])
            tags.extend([f"occ:{o}" for o in occlusions])
            tags.extend([f"deg:{g}" for g in cond.get("degradation", [])])

            t0 = time.perf_counter()
            preds = self.detector.detect(img, min_score=0.05)
            latencies_ms.append((time.perf_counter() - t0) * 1000.0)

            total_gt_faces += len(gt_faces)
            matched_gt_ap = set()
            for p in sorted(preds, key=lambda x: -x.score):
                best_iou, best_gi = 0.0, -1
                for gi, gf in enumerate(gt_faces):
                    if gi in matched_gt_ap:
                        continue
                    iou = compute_iou(p.bbox.tolist(), gf["bbox"])
                    if iou > best_iou:
                        best_iou, best_gi = iou, gi
                all_scores.append(p.score)
                if best_iou >= 0.50 and best_gi >= 0:
                    all_tp.append(1)
                    matched_gt_ap.add(best_gi)
                else:
                    all_tp.append(0)

            active_preds = [p for p in preds if p.score >= det_thresh]
            iou_mat = np.zeros((len(gt_faces), len(active_preds)), dtype=np.float32)
            for gi, gf in enumerate(gt_faces):
                for pi, p in enumerate(active_preds):
                    iou_mat[gi, pi] = compute_iou(gf["bbox"], p.bbox.tolist())

            row_ind, col_ind = linear_sum_assignment(-iou_mat) if iou_mat.size > 0 else ([], [])
            tp_count = 0
            nme_vals, pck_vals = [], []
            for r, c in zip(row_ind, col_ind):
                if iou_mat[r, c] >= 0.50:
                    tp_count += 1
                    nme, pck = compute_landmark_nme_and_pck(
                        active_preds[c].landmarks, np.asarray(gt_faces[r]["landmarks"]), occlusions
                    )
                    nme_vals.append(nme)
                    pck_vals.append(pck)

            fp_count = max(0, len(active_preds) - tp_count)
            for tag in set(tags):
                st = slice_stats[tag]
                st["gt"] += len(gt_faces)
                st["tp"] += tp_count
                st["fp"] += fp_count
                st["matched"] += len(nme_vals)
                st["nme_sum"] += sum(nme_vals)
                st["pck_sum"] += sum(pck_vals)

            ss = src_stats[src]
            ss["gt"] += len(gt_faces)
            ss["tp"] += tp_count
            ss["matched"] += len(nme_vals)
            ss["nme_sum"] += sum(nme_vals)
            ss["pck_sum"] += sum(pck_vals)

        ap50 = compute_average_precision(all_scores, all_tp, total_gt_faces)
        breakdown = {}
        for tag, st in sorted(slice_stats.items()):
            recall = st["tp"] / max(1.0, st["gt"])
            precision = st["tp"] / max(1.0, st["tp"] + st["fp"])
            mean_nme = st["nme_sum"] / max(1.0, st["matched"])
            mean_pck = st["pck_sum"] / max(1.0, st["matched"])
            breakdown[tag] = {
                "gt_faces": int(st["gt"]),
                "recall": round(recall, 4),
                "precision": round(precision, 4),
                "mean_nme": round(mean_nme, 4),
                "pck_at_0.08": round(mean_pck, 4),
            }

        for src, ss in sorted(src_stats.items()):
            rec = ss["tp"] / max(1.0, ss["gt"]) * 100.0
            nme = ss["nme_sum"] / max(1.0, ss["matched"])
            pck = ss["pck_sum"] / max(1.0, ss["matched"]) * 100.0
            print(f"    [SCRFD {src}] gt={int(ss['gt'])}, recall={rec:.1f}%, mean_nme={nme:.4f}, pck@0.08={pck:.1f}%")

        return {
            "ap50": round(ap50, 4),
            "det_thresh": det_thresh,
            "latency_ms": self._summarize_latency(latencies_ms),
            "slices": breakdown,
        }

    def evaluate_edgeface(
        self,
        manifest: Dict[str, Any],
        manifest_path: str,
        gallery_db: Dict[str, np.ndarray],
        sim_thresh: float = 0.42,
        calibrate: bool = False,
        target_fpir: float = 0.01,
    ) -> Dict[str, Any]:
        records = {"oracle": [], "pipeline": []}
        latencies_ms: List[float] = []

        for sample in manifest["samples"]:
            img_path = self._resolve_path(manifest_path, sample["file_path"])
            img = cv2.imread(img_path)
            if img is None:
                continue

            cond = sample["conditions"]
            src = sample.get("source", "unknown")
            preds = self.detector.detect(img, min_score=0.30)

            for gf in sample["faces"]:
                if not gf["is_real"]:
                    continue

                gt_lms = np.asarray(gf["landmarks"], dtype=np.float32)
                t0 = time.perf_counter()
                oracle_crop = self.aligner.align(img, gt_lms)
                oracle_emb = self.recognizer.extract_embedding(oracle_crop)
                latencies_ms.append((time.perf_counter() - t0) * 1000.0)

                best_pid, best_sim = self._match_gallery(oracle_emb, gallery_db)
                records["oracle"].append({
                    "person_id": gf["person_id"],
                    "is_enrolled": gf["is_enrolled"],
                    "pred_id": best_pid,
                    "max_sim": best_sim,
                    "emb": oracle_emb,
                    "conditions": cond,
                    "source": src,
                })

                best_p = None
                best_iou = 0.0
                for p in preds:
                    iou = compute_iou(gf["bbox"], p.bbox.tolist())
                    if iou > best_iou:
                        best_iou, best_p = iou, p

                if best_p is not None and best_iou >= 0.50:
                    pipe_crop = self.aligner.align(img, best_p.landmarks)
                    pipe_emb = self.recognizer.extract_embedding(pipe_crop)
                    p_pid, p_sim = self._match_gallery(pipe_emb, gallery_db)
                    records["pipeline"].append({
                        "person_id": gf["person_id"],
                        "is_enrolled": gf["is_enrolled"],
                        "pred_id": p_pid,
                        "max_sim": p_sim,
                        "emb": pipe_emb,
                        "conditions": cond,
                        "source": src,
                    })

        if calibrate and records["pipeline"]:
            sim_thresh = self._calibrate_open_set_threshold(records["pipeline"], target_fpir=target_fpir)

        for src in sorted({r["source"] for r in records["pipeline"]}):
            sub = [r for r in records["pipeline"] if r["source"] == src]
            enr = [r for r in sub if r["is_enrolled"]]
            imp = [r for r in sub if not r["is_enrolled"]]
            fnir = sum(1 for r in enr if r["max_sim"] < sim_thresh or r["pred_id"] != r["person_id"]) / max(1, len(enr)) if enr else 0.0
            fpir = sum(1 for r in imp if r["max_sim"] >= sim_thresh) / max(1, len(imp)) if imp else 0.0
            print(f"    [EdgeFace {src}] enr={len(enr)} (FNIR={fnir*100:.2f}%), imp={len(imp)} (FPIR={fpir*100:.2f}%) @ tau={sim_thresh:.3f}")

        return {
            "similarity_thresh": round(sim_thresh, 4),
            "latency_ms": self._summarize_latency(latencies_ms),
            "oracle_alignment": self._compute_recognition_metrics(records["oracle"], sim_thresh),
            "pipeline_alignment": self._compute_recognition_metrics(records["pipeline"], sim_thresh),
        }

    @staticmethod
    def _match_gallery(emb: np.ndarray, gallery_db: Dict[str, np.ndarray]) -> Tuple[str, float]:
        best_id, best_sim = "Unknown", -1.0
        for pid, ref_emb in gallery_db.items():
            sim = EdgeFaceONNX.compute_template_similarity(emb, ref_emb)
            if sim > best_sim:
                best_sim = sim
                best_id = pid
        return best_id, best_sim

    @staticmethod
    def _calibrate_open_set_threshold(recs: List[Dict[str, Any]], target_fpir: float = 0.01) -> float:
        impostors = [r for r in recs if not r["is_enrolled"]]
        enrolled = [r for r in recs if r["is_enrolled"]]
        if not impostors or not enrolled:
            return 0.42

        grid = np.linspace(0.15, 0.85, 141)
        stats = []
        for tau in grid:
            fpir = sum(1 for r in impostors if r["max_sim"] >= tau) / len(impostors)
            fnir = sum(
                1 for r in enrolled if (r["max_sim"] < tau or r["pred_id"] != r["person_id"])
            ) / len(enrolled)
            stats.append((float(tau), fpir, fnir))

        feasible = [st for st in stats if st[1] <= target_fpir]
        if feasible:
            min_fnir = min(st[2] for st in feasible)
            tied = [st for st in feasible if st[2] <= min_fnir + 1e-9]
            return float(tied[len(tied) // 2][0])

        # Fallback if target_fpir cannot be met: pick min FPIR, breaking ties by min FNIR
        min_fpir = min(st[1] for st in stats)
        tied_fpir = [st for st in stats if st[1] <= min_fpir + 1e-9]
        min_fnir = min(st[2] for st in tied_fpir)
        best = [st for st in tied_fpir if st[2] <= min_fnir + 1e-9]
        return float(best[0][0])

    @staticmethod
    def _compute_recognition_metrics(recs: List[Dict[str, Any]], tau: float) -> Dict[str, Any]:
        if not recs:
            return {}
        enrolled = [r for r in recs if r["is_enrolled"]]
        impostors = [r for r in recs if not r["is_enrolled"]]

        fn_count = sum(1 for r in enrolled if (r["max_sim"] < tau or r["pred_id"] != r["person_id"]))
        fp_count = sum(1 for r in impostors if r["max_sim"] >= tau)
        rank1_correct = sum(1 for r in enrolled if r["pred_id"] == r["person_id"])

        fnir = fn_count / max(1, len(enrolled))
        fpir = fp_count / max(1, len(impostors))
        rank1 = rank1_correct / max(1, len(enrolled))

        gen_sims, imp_sims = [], []
        n = len(recs)
        for i in range(n):
            for j in range(i + 1, n):
                # Skip fas_pub-vs-fas_pub pairs because CelebA-Spoof images carry synthetic per-image IDs (`fasXXXX`)
                if recs[i].get("source") == "fas_pub" and recs[j].get("source") == "fas_pub":
                    continue
                s = float(np.dot(recs[i]["emb"], recs[j]["emb"]))
                if recs[i]["person_id"] == recs[j]["person_id"]:
                    gen_sims.append(s)
                else:
                    imp_sims.append(s)

        eer = 0.0
        tar_at_far_1e2 = 0.0
        if gen_sims and imp_sims:
            gen_arr = np.asarray(gen_sims)
            imp_arr = np.asarray(imp_sims)
            best_diff = 999.0
            for t in np.linspace(0.1, 0.9, 161):
                far = float(np.mean(imp_arr >= t))
                frr = float(np.mean(gen_arr < t))
                if abs(far - frr) < best_diff:
                    best_diff = abs(far - frr)
                    eer = 0.5 * (far + frr)
            thresh_1e2 = float(np.quantile(imp_arr, 0.99))
            tar_at_far_1e2 = float(np.mean(gen_arr >= thresh_1e2))

        return {
            "num_enrolled_probes": len(enrolled),
            "num_impostor_probes": len(impostors),
            "open_set_FNIR": round(fnir, 4),
            "open_set_FPIR": round(fpir, 4),
            "closed_set_Rank1": round(rank1, 4),
            "verification_1to1_EER": round(eer, 4),
            "verification_TAR_at_FAR_1pct": round(tar_at_far_1e2, 4),
        }

    def evaluate_fas(
        self,
        manifest: Dict[str, Any],
        manifest_path: str,
        liveness_thresh: float = 0.55,
        calibrate: bool = False,
    ) -> Dict[str, Any]:
        real_scores: List[float] = []
        spoof_scores_by_pai: Dict[str, List[float]] = defaultdict(list)
        by_source: Dict[str, Dict[str, List[float]]] = defaultdict(lambda: {"real": [], "spoof": []})
        latencies_ms: List[float] = []

        for sample in manifest["samples"]:
            if not sample["conditions"].get("use_for_fas", True):
                continue

            src = sample.get("source", "unknown")
            img_path = self._resolve_path(manifest_path, sample["file_path"])
            img = cv2.imread(img_path)
            if img is None:
                continue

            for gf in sample["faces"]:
                bbox = np.asarray(gf["bbox"], dtype=np.float32)
                t0 = time.perf_counter()
                _, score = self.antispoof.check_liveness(img, bbox)
                latencies_ms.append((time.perf_counter() - t0) * 1000.0)

                if gf["is_real"]:
                    real_scores.append(score)
                    by_source[src]["real"].append(score)
                else:
                    pai = gf.get("spoof_type", "unknown")
                    spoof_scores_by_pai[pai].append(score)
                    by_source[src]["spoof"].append(score)

        if calibrate and real_scores and spoof_scores_by_pai:
            candidates = []
            for theta in np.linspace(0.05, 0.95, 181):
                bpcer = sum(1 for s in real_scores if s < theta) / len(real_scores)
                apcer = max(
                    sum(1 for s in scores if s >= theta) / max(1, len(scores))
                    for scores in spoof_scores_by_pai.values()
                )
                acer = 0.5 * (apcer + bpcer)
                candidates.append((float(theta), acer, apcer, bpcer))
            min_acer = min(c[1] for c in candidates)
            near_opt = [c for c in candidates if c[1] <= min_acer + 1e-9]
            min_apcer = min(c[2] for c in near_opt)
            best_tied = [c for c in near_opt if c[2] <= min_apcer + 1e-9]
            liveness_thresh = float(best_tied[len(best_tied) // 2][0])

        bpcer = sum(1 for s in real_scores if s < liveness_thresh) / max(1, len(real_scores))
        apcer_per_pai = {
            pai: round(sum(1 for s in scores if s >= liveness_thresh) / max(1, len(scores)), 4)
            for pai, scores in sorted(spoof_scores_by_pai.items())
        }
        max_apcer = max(apcer_per_pai.values()) if apcer_per_pai else 0.0
        acer = 0.5 * (max_apcer + bpcer)

        for src, d in sorted(by_source.items()):
            s_bpcer = sum(1 for s in d["real"] if s < liveness_thresh) / max(1, len(d["real"])) * 100.0 if d["real"] else 0.0
            s_apcer = sum(1 for s in d["spoof"] if s >= liveness_thresh) / max(1, len(d["spoof"])) * 100.0 if d["spoof"] else 0.0
            print(f"    [FAS {src}] real={len(d['real'])} (BPCER={s_bpcer:.2f}%), spoof={len(d['spoof'])} (APCER={s_apcer:.2f}%) @ th={liveness_thresh:.3f}")

        return {
            "liveness_thresh": round(liveness_thresh, 4),
            "num_real_faces": len(real_scores),
            "num_spoof_faces": sum(len(v) for v in spoof_scores_by_pai.values()),
            "APCER_per_PAI": apcer_per_pai,
            "APCER_worst_case": round(max_apcer, 4),
            "BPCER": round(bpcer, 4),
            "ACER": round(acer, 4),
            "latency_ms": self._summarize_latency(latencies_ms),
        }

    def evaluate_end_to_end(
        self,
        manifest: Dict[str, Any],
        manifest_path: str,
        gallery_db: Dict[str, np.ndarray],
        det_thresh: float,
        liveness_thresh: float,
        sim_thresh: float,
    ) -> Dict[str, Any]:
        enrolled_total, enrolled_success = 0, 0
        impostor_total, impostor_blocked = 0, 0
        spoof_total, spoof_blocked = 0, 0
        e2e_latencies_ms: List[float] = []

        for sample in manifest["samples"]:
            img_path = self._resolve_path(manifest_path, sample["file_path"])
            img = cv2.imread(img_path)
            if img is None:
                continue

            t0 = time.perf_counter()
            preds = [p for p in self.detector.detect(img, min_score=det_thresh)]

            for gf in sample["faces"]:
                best_p, best_iou = None, 0.0
                for p in preds:
                    iou = compute_iou(gf["bbox"], p.bbox.tolist())
                    if iou > best_iou:
                        best_iou, best_p = iou, p

                if not gf["is_real"]:
                    if not sample["conditions"].get("use_for_fas", True):
                        continue
                    spoof_total += 1
                    if best_p is None or best_iou < 0.50:
                        spoof_blocked += 1
                        continue
                    _, live_score = self.antispoof.check_liveness(img, best_p.bbox)
                    if live_score < liveness_thresh:
                        spoof_blocked += 1
                    else:
                        aligned = self.aligner.align(img, best_p.landmarks)
                        emb = self.recognizer.extract_embedding(aligned)
                        _, sim = self._match_gallery(emb, gallery_db)
                        if sim < sim_thresh:
                            spoof_blocked += 1
                    continue

                if not gf["is_enrolled"]:
                    impostor_total += 1
                    if best_p is None or best_iou < 0.50:
                        impostor_blocked += 1
                        continue
                    _, live_score = self.antispoof.check_liveness(img, best_p.bbox)
                    if live_score < liveness_thresh:
                        impostor_blocked += 1
                        continue
                    aligned = self.aligner.align(img, best_p.landmarks)
                    emb = self.recognizer.extract_embedding(aligned)
                    _, sim = self._match_gallery(emb, gallery_db)
                    if sim < sim_thresh:
                        impostor_blocked += 1
                    continue

                enrolled_total += 1
                if best_p is None or best_iou < 0.50:
                    continue
                if sample["conditions"].get("use_for_fas", True):
                    _, live_score = self.antispoof.check_liveness(img, best_p.bbox)
                    if live_score < liveness_thresh:
                        continue
                aligned = self.aligner.align(img, best_p.landmarks)
                emb = self.recognizer.extract_embedding(aligned)
                pred_id, sim = self._match_gallery(emb, gallery_db)
                if sim >= sim_thresh and pred_id == gf["person_id"]:
                    enrolled_success += 1

            e2e_latencies_ms.append((time.perf_counter() - t0) * 1000.0)

        return {
            "enrolled_end_to_end_TAR": round(enrolled_success / max(1, enrolled_total), 4),
            "impostor_rejection_rate": round(impostor_blocked / max(1, impostor_total), 4),
            "spoof_rejection_rate": round(spoof_blocked / max(1, spoof_total), 4),
            "end_to_end_latency_ms": self._summarize_latency(e2e_latencies_ms),
        }

    @staticmethod
    def _summarize_latency(arr: List[float]) -> Dict[str, float]:
        if not arr:
            return {"mean": 0.0, "p50": 0.0, "p95": 0.0, "p99": 0.0}
        a = np.asarray(arr, dtype=np.float32)
        return {
            "mean": round(float(np.mean(a)), 2),
            "p50": round(float(np.percentile(a, 50)), 2),
            "p95": round(float(np.percentile(a, 95)), 2),
            "p99": round(float(np.percentile(a, 99)), 2),
        }


# ==============================================================================
# 3. MARKDOWN REPORT GENERATOR & CLI
# ==============================================================================

def write_markdown_report(results: Dict[str, Any], out_path: str):
    scrfd = results["scrfd"]
    ef = results["edgeface"]
    fas = results["repghostfas"]
    e2e = results["end_to_end"]

    lines = [
        "# Face Recognition Pipeline Benchmark Report",
        "",
        "## 1. Operating Thresholds & End-to-End Summary",
        "",
        "| Metric / Parameter | Value |",
        "| :--- | :--- |",
        f"| **SCRFD Detection Threshold (`det_thresh`)** | `{scrfd['det_thresh']}` |",
        f"| **RepGhostFAS Liveness Threshold (`liveness_thresh`)** | `{fas['liveness_thresh']}` |",
        f"| **EdgeFace Similarity Threshold (`similarity_thresh`)** | `{ef['similarity_thresh']}` |",
        f"| **End-to-End Enrolled User Pass Rate (TAR)** | `{e2e['enrolled_end_to_end_TAR'] * 100:.2f}%` |",
        f"| **End-to-End Impostor Rejection Rate** | `{e2e['impostor_rejection_rate'] * 100:.2f}%` |",
        f"| **End-to-End Spoof Attack Rejection Rate** | `{e2e['spoof_rejection_rate'] * 100:.2f}%` |",
        f"| **End-to-End Frame Latency (p50 / p95)** | `{e2e['end_to_end_latency_ms']['p50']} ms / {e2e['end_to_end_latency_ms']['p95']} ms` |",
        "",
        f"## 2. SCRFD Detection & 5-Landmark Accuracy (`AP@50 = {scrfd['ap50']}`)",
        "",
        "| Condition Slice | GT Faces | Recall | Precision | Mean NME | PCK@0.08 |",
        "| :--- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for tag, st in scrfd["slices"].items():
        lines.append(
            f"| `{tag}` | {st['gt_faces']} | {st['recall'] * 100:.1f}% | {st['precision'] * 100:.1f}% | {st['mean_nme']:.4f} | {st['pck_at_0.08'] * 100:.1f}% |"
        )

    lines.extend([
        "",
        "## 3. EdgeFace Recognition (Oracle Landmarks vs. SCRFD Landmarks)",
        "",
        "| Alignment Mode | Open-Set FNIR | Open-Set FPIR | Closed-Set Rank-1 | 1:1 EER | 1:1 TAR@FAR=1% |",
        "| :--- | ---: | ---: | ---: | ---: | ---: |",
    ])
    for mode_key, label in [("oracle_alignment", "Oracle GT Landmarks"), ("pipeline_alignment", "Pipeline SCRFD Landmarks")]:
        m = ef.get(mode_key, {})
        if m:
            lines.append(
                f"| **{label}** | {m['open_set_FNIR'] * 100:.2f}% | {m['open_set_FPIR'] * 100:.2f}% | {m['closed_set_Rank1'] * 100:.2f}% | {m['verification_1to1_EER'] * 100:.2f}% | {m['verification_TAR_at_FAR_1pct'] * 100:.2f}% |"
            )

    lines.extend([
        "",
        "## 4. RepGhostFAS Anti-Spoofing (ISO/IEC 30107-3)",
        "",
        f"- **BPCER (Real Faces Falsely Rejected)**: `{fas['BPCER'] * 100:.2f}%`",
        f"- **Worst-Case APCER (Spoofs Accepted)**: `{fas['APCER_worst_case'] * 100:.2f}%`",
        f"- **ACER (Average Classification Error Rate)**: `{fas['ACER'] * 100:.2f}%`",
        f"- **Per-PAI Breakdown**: `{json.dumps(fas['APCER_per_PAI'])}`",
        "",
    ])

    with open(out_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    print(f"[Report] Saved Markdown benchmark report to '{out_path}'")


def main():
    parser = argparse.ArgumentParser(description="Run Face Pipeline Benchmark & Threshold Calibration")
    parser.add_argument("--manifest", type=str, required=True, help="Path to val_manifest.json or test_manifest.json")
    parser.add_argument("--mode", choices=["calibrate", "evaluate"], default="evaluate", help="Calibrate thresholds on Val or Evaluate on Test")
    parser.add_argument("--save-thresholds", type=str, default=None, help="Path to save calibrated thresholds JSON")
    parser.add_argument("--load-thresholds", type=str, default=None, help="Path to load calibrated thresholds JSON")
    parser.add_argument("--scrfd-onnx", type=str, default=None, help="Optional custom SCRFD ONNX model path")
    parser.add_argument("--edgeface-onnx", type=str, default=None, help="Optional custom fine-tuned EdgeFace ONNX path")
    parser.add_argument("--repghostfas-ckpt", type=str, default=None, help="Optional custom fine-tuned RepGhostFAS (.pth or .onnx) path")
    parser.add_argument("--no-lowlight-fallback", action="store_true", help="Disable adaptive low-light SCRFD fallback")
    parser.add_argument("--roi-enhance", action="store_true", help="Enable adaptive CLAHE/Gamma on dark aligned crops")
    parser.add_argument("--no-roi-enhance", action="store_true", help="Disable adaptive CLAHE/Gamma on dark aligned crops")
    parser.add_argument("--flip-tta", action="store_true", help="Enable horizontal-flip TTA for EdgeFace")
    parser.add_argument("--no-flip-tta", action="store_true", help="Disable horizontal-flip TTA for EdgeFace")
    parser.add_argument("--synth-mask-template", action="store_true", help="Enable synthetic masked gallery template")
    parser.add_argument("--no-synth-mask-template", action="store_true", help="Disable synthetic masked gallery template")
    parser.add_argument("--target-fpir", type=float, default=0.01, help="Target open-set FPIR ceiling for calibration (default: 0.01)")
    parser.add_argument("--save-json", type=str, default=None, help="Optional path to save full JSON metrics")
    parser.add_argument("--report", type=str, default="benchmark_report.md", help="Output Markdown report path")
    args = parser.parse_args()

    with open(args.manifest, "r", encoding="utf-8") as f:
        manifest = json.load(f)

    cfg = PipelineConfig(
        enable_lowlight_fallback=not args.no_lowlight_fallback,
        enable_roi_enhance=args.roi_enhance and (not args.no_roi_enhance),
        enable_flip_tta=args.flip_tta and (not args.no_flip_tta),
        enable_synth_mask_template=args.synth_mask_template and (not args.no_synth_mask_template),
    )
    if args.load_thresholds and os.path.exists(args.load_thresholds):
        with open(args.load_thresholds, "r", encoding="utf-8") as f:
            t_data = json.load(f)
        cfg.track_high_thresh = t_data.get("det_thresh", cfg.track_high_thresh)
        cfg.liveness_thresh = t_data.get("liveness_thresh", cfg.liveness_thresh)
        cfg.similarity_thresh = t_data.get("similarity_thresh", cfg.similarity_thresh)
        print(f"[Thresholds] Loaded locked thresholds from '{args.load_thresholds}': {t_data}")

    suite = PipelineBenchmarkSuite(
        cfg,
        scrfd_onnx=args.scrfd_onnx,
        edgeface_onnx=args.edgeface_onnx,
        repghostfas_ckpt=args.repghostfas_ckpt,
    )
    gallery_db = suite.load_enrolled_gallery(manifest, args.manifest)
    calibrate = (args.mode == "calibrate")

    print("[1/4] Evaluating SCRFD Detection & 5-Point Landmarks...")
    res_scrfd = suite.evaluate_scrfd(manifest, args.manifest, det_thresh=cfg.track_high_thresh)

    print("[2/4] Evaluating EdgeFace Recognition (Oracle vs. Pipeline Alignment)...")
    res_ef = suite.evaluate_edgeface(
        manifest, args.manifest, gallery_db, sim_thresh=cfg.similarity_thresh, calibrate=calibrate, target_fpir=args.target_fpir
    )

    print("[3/4] Evaluating RepGhostFAS Anti-Spoofing (ISO/IEC 30107-3)...")
    res_fas = suite.evaluate_fas(
        manifest, args.manifest, liveness_thresh=cfg.liveness_thresh, calibrate=calibrate
    )

    print("[4/4] Evaluating End-to-End Cascade & Latency...")
    res_e2e = suite.evaluate_end_to_end(
        manifest,
        args.manifest,
        gallery_db,
        det_thresh=res_scrfd["det_thresh"],
        liveness_thresh=res_fas["liveness_thresh"],
        sim_thresh=res_ef["similarity_thresh"],
    )

    if args.save_thresholds:
        os.makedirs(os.path.dirname(os.path.abspath(args.save_thresholds)), exist_ok=True)
        calibrated = {
            "det_thresh": res_scrfd["det_thresh"],
            "liveness_thresh": res_fas["liveness_thresh"],
            "similarity_thresh": res_ef["similarity_thresh"],
        }
        with open(args.save_thresholds, "w", encoding="utf-8") as f:
            json.dump(calibrated, f, indent=2)
        print(f"[Thresholds] Saved calibrated thresholds to '{args.save_thresholds}': {calibrated}")

    all_results = {
        "scrfd": res_scrfd,
        "edgeface": res_ef,
        "repghostfas": res_fas,
        "end_to_end": res_e2e,
    }
    if args.save_json:
        os.makedirs(os.path.dirname(os.path.abspath(args.save_json)), exist_ok=True)
        with open(args.save_json, "w", encoding="utf-8") as f:
            json.dump(all_results, f, indent=2)
    write_markdown_report(all_results, args.report)


if __name__ == "__main__":
    main()