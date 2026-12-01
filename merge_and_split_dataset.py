#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Master Dataset Organizer, Public Dataset Ingestor & Disjoint-ID Split Compiler
==============================================================================
Builds the unified directory structure combining your locally collected real-world
images (`01_local_verified/pXX`) with Public Datasets (`LFW / RMFD / CelebA-Spoof`),
strictly enforcing:
  1. Disjoint-Identity Splits (zero person_id overlap across train / val / test)
  2. Namespace Separation (`pXX` = local, `pubXXXX` = public recognition, `fasXXXX` = public FAS)
  3. Anti-Spoofing Purity (`pubXXXX` web-compressed images have `use_for_fas = False`)
  4. Greedy Marginal Group Stratification for balanced condition tags across splits

Complete 4-Command Workflow:
  1. Initialize folder tree:
       python merge_and_split_dataset.py init --root ./dataset_root

  2. Ingest public recognition dataset (LFW / CASIA / RMFD):
       python merge_and_split_dataset.py ingest-recog \
         --src ./dataset_root/02_public_raw/lfw \
         --out ./dataset_root/03_public_converted/edgeface_pub \
         --max-people 300 --max-per-person 10 --occ clean

       # Optional: also ingest RMFD masked faces (append with --id-offset 1000)
       python merge_and_split_dataset.py ingest-recog \
         --src ./dataset_root/02_public_raw/rmfd_masked \
         --out ./dataset_root/03_public_converted/edgeface_pub \
         --max-people 100 --max-per-person 10 --occ mask --id-offset 1000

  3. Ingest public Anti-Spoofing dataset (CelebA-Spoof or live/spoof folder):
       python merge_and_split_dataset.py ingest-fas \
         --src ./dataset_root/02_public_raw/celeba_spoof \
         --out ./dataset_root/03_public_converted/fas_pub \
         --max-real 1500 --max-spoof 1500

  4. Build Disjoint Train / Val / Test Manifests:
       python merge_and_split_dataset.py build-splits \
         --root ./dataset_root \
         --local-train p01,p02 \
         --local-val p03,p04,p05 \
         --local-test p06,p07,p08
"""

import os
import sys
import json
import random
import argparse
from collections import Counter, defaultdict
from typing import Dict, List, Any, Optional, Tuple

import cv2
import numpy as np

try:
    import onnxruntime as ort
    from insightface.app import FaceAnalysis
    INSIGHTFACE_AVAILABLE = True
except ImportError:
    INSIGHTFACE_AVAILABLE = False


LANDMARK_NAMES = ["leye", "reye", "nose", "lmouth", "rmouth"]
IMAGE_EXTS = (".png", ".jpg", ".jpeg", ".bmp", ".webp")


# ==============================================================================
# 1. SCRFD AUTO-LABELER HELPER (ZERO MANUAL LABELING FOR PUBLIC DATASETS)
# ==============================================================================

class PublicSCRFDExtractor:
    def __init__(self, det_pack: str = "buffalo_l", det_thresh: float = 0.45):
        if not INSIGHTFACE_AVAILABLE:
            raise ImportError("Please install insightface and onnxruntime: pip install insightface onnxruntime")
        providers = (
            ["CUDAExecutionProvider", "CPUExecutionProvider"]
            if "CUDAExecutionProvider" in ort.get_available_providers()
            else ["CPUExecutionProvider"]
        )
        ctx_id = 0 if "CUDAExecutionProvider" in providers else -1
        app = FaceAnalysis(name=det_pack, allowed_modules=["detection"], providers=providers)
        app.prepare(ctx_id=ctx_id, det_thresh=det_thresh, det_size=(640, 640))
        self.det_model = app.det_model
        print(f"[SCRFD] Initialized '{det_pack}' on {providers[0]} for public dataset ingestion.")

    def extract_single_face(self, img_bgr: np.ndarray) -> Optional[Tuple[List[float], List[List[float]]]]:
        bboxes, kpss = self.det_model.detect(img_bgr, input_size=(640, 640), max_num=0, metric="default")
        if bboxes is None or len(bboxes) == 0 or kpss is None:
            return None
        # Choose largest prominent face
        areas = (bboxes[:, 2] - bboxes[:, 0]) * (bboxes[:, 3] - bboxes[:, 1])
        best_i = int(np.argmax(bboxes[:, 4] * np.sqrt(np.maximum(1.0, areas))))
        bbox = [round(float(v), 2) for v in bboxes[best_i, :4]]
        lms = [[round(float(x), 2), round(float(y), 2)] for x, y in kpss[best_i].reshape(5, 2)]
        return bbox, lms

    def extract_face_for_tight_crop(self, img_bgr: np.ndarray) -> Tuple[List[float], List[List[float]]]:
        """
        Detects face on tight-cropped FAS images (e.g. CelebA-Spoof `cropped_image`):
        1. Tries direct SCRFD detection.
        2. If missed because face fills the frame edge-to-edge, pads with 50% border and retries SCRFD.
        3. If still missed (extreme spoof glare/blur), falls back to full-frame box + canonical 5-pts.
        """
        res = self.extract_single_face(img_bgr)
        if res is not None:
            return res

        h, w = img_bgr.shape[:2]
        pad = int(max(h, w) * 0.5)
        padded = cv2.copyMakeBorder(img_bgr, pad, pad, pad, pad, cv2.BORDER_REPLICATE)
        res_pad = self.extract_single_face(padded)
        if res_pad is not None:
            pb, plms = res_pad
            bbox = [
                round(float(np.clip(pb[0] - pad, 0, w - 1)), 2),
                round(float(np.clip(pb[1] - pad, 0, h - 1)), 2),
                round(float(np.clip(pb[2] - pad, 1, w)), 2),
                round(float(np.clip(pb[3] - pad, 1, h)), 2),
            ]
            lms = [
                [round(float(np.clip(x - pad, 0, w - 1)), 2), round(float(np.clip(y - pad, 0, h - 1)), 2)]
                for x, y in plms
            ]
            return bbox, lms

        # Fallback: tight crop IS the face box
        bbox = [0.0, 0.0, float(w), float(h)]
        lms = [
            [round(0.34 * w, 2), round(0.42 * h, 2)],
            [round(0.66 * w, 2), round(0.42 * h, 2)],
            [round(0.50 * w, 2), round(0.60 * h, 2)],
            [round(0.37 * w, 2), round(0.78 * h, 2)],
            [round(0.63 * w, 2), round(0.78 * h, 2)],
        ]
        return bbox, lms


def save_labelme_json(
    img_path: str, img_h: int, img_w: int, person_id: str,
    bbox: List[float], landmarks: List[List[float]],
):
    shapes = [{
        "label": f"face_0:{person_id}",
        "points": [[bbox[0], bbox[1]], [bbox[2], bbox[3]]],
        "group_id": 0,
        "shape_type": "rectangle",
        "flags": {},
    }]
    for pt_idx, pt_name in enumerate(LANDMARK_NAMES):
        shapes.append({
            "label": f"{pt_name}_0",
            "points": [[landmarks[pt_idx][0], landmarks[pt_idx][1]]],
            "group_id": 0,
            "shape_type": "point",
            "flags": {},
        })
    data = {
        "version": "5.4.1",
        "flags": {},
        "shapes": shapes,
        "imagePath": os.path.basename(img_path),
        "imageData": None,
        "imageHeight": int(img_h),
        "imageWidth": int(img_w),
    }
    json_path = os.path.splitext(img_path)[0] + ".json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)


# ==============================================================================
# 2. SUBCOMMAND 1: INIT MASTER DIRECTORY TREE
# ==============================================================================

def cmd_init(root_dir: str):
    dirs = [
        "01_local_verified",
        "02_public_raw/lfw_or_recog",
        "02_public_raw/rmfd_masked",
        "02_public_raw/celeba_spoof",
        "03_public_converted/edgeface_pub",
        "03_public_converted/fas_pub",
        "04_manifests",
    ]
    for d in dirs:
        os.makedirs(os.path.join(root_dir, d), exist_ok=True)

    print(f"[Init] Created master dataset directory structure under '{root_dir}':")
    for d in dirs:
        print(f"  - {os.path.join(root_dir, d)}")
    print("\nNext steps:")
    print("  1. Unzip your contributors' verified folders (p01/, p02/, ...) into 01_local_verified/.")
    print("  2. Place downloaded LFW/RMFD/CelebA-Spoof into 02_public_raw/.")
    print("  3. Run `ingest-recog` and `ingest-fas`, then run `build-splits`.")


# ==============================================================================
# 3. SUBCOMMAND 2: INGEST PUBLIC RECOGNITION DATASET (LFW / CASIA / RMFD)
# ==============================================================================

def cmd_ingest_recog(
    src_dir: str,
    out_dir: str,
    max_people: int = 300,
    max_per_person: int = 10,
    occ_tag: str = "clean",
    id_offset: int = 1,
    seed: int = 42,
):
    """
    Converts a standard folder-per-identity recognition dataset (e.g., LFW, CASIA-WebFace,
    RMFD) into the 9-field naming convention (`pubXXXX_unk_real_na_na_na_{occ}_raw_{seq}.jpg`)
    with automatic SCRFD BBox + 5-landmark LabelMe JSONs.
    """
    rng = random.Random(seed)
    os.makedirs(out_dir, exist_ok=True)
    existing_ids = {
        fn.split("_")[0]
        for fn in os.listdir(out_dir)
        if fn.startswith("pub") and "_" in fn
    }
    extractor = PublicSCRFDExtractor()

    person_folders = sorted([
        d for d in os.listdir(src_dir)
        if os.path.isdir(os.path.join(src_dir, d))
    ])
    if not person_folders:
        print(f"[Ingest-Recog] No person subfolders found in '{src_dir}'.")
        return

    rng.shuffle(person_folders)
    selected_folders = person_folders[:max_people]

    for idx in range(len(selected_folders)):
        cand_id = f"pub{id_offset + idx:04d}"
        if cand_id in existing_ids:
            raise ValueError(
                f"[Ingest-Recog] Identity ID collision detected: '{cand_id}' already exists in '{out_dir}'. "
                f"Pass a non-overlapping --id-offset (e.g. --id-offset 1000)."
            )

    total_saved = 0
    total_skipped = 0

    for idx, folder_name in enumerate(selected_folders):
        pub_id = f"pub{id_offset + idx:04d}"
        folder_path = os.path.join(src_dir, folder_name)
        imgs = sorted([
            os.path.join(folder_path, fn)
            for fn in os.listdir(folder_path)
            if fn.lower().endswith(IMAGE_EXTS)
        ])
        if not imgs:
            continue
        rng.shuffle(imgs)
        chosen_imgs = imgs[:max_per_person]

        seq = 1
        for img_path in chosen_imgs:
            img = cv2.imread(img_path)
            if img is None:
                continue
            res = extractor.extract_single_face(img)
            if res is None:
                total_skipped += 1
                continue

            bbox, lms = res
            h, w = img.shape[:2]
            out_name = f"{pub_id}_unk_real_na_na_na_{occ_tag}_raw_{seq:02d}.jpg"
            out_path = os.path.join(out_dir, out_name)
            cv2.imwrite(out_path, img, [int(cv2.IMWRITE_JPEG_QUALITY), 95])
            save_labelme_json(out_path, h, w, pub_id, bbox, lms)
            seq += 1
            total_saved += 1

    print(
        f"[Ingest-Recog] Done! Saved {total_saved} images across up to {len(selected_folders)} "
        f"public identities into '{out_dir}' (skipped {total_skipped} undetectable faces)."
    )


# ==============================================================================
# 4. SUBCOMMAND 3: INGEST PUBLIC ANTI-SPOOFING DATASET (CELEBA-SPOOF / LIVE-SPOOF)
# ==============================================================================

def _infer_fas_tags_from_path(filepath: str, celeba_meta: Optional[Dict[str, Any]] = None) -> Tuple[str, str, str]:
    """
    Infers (fas_person_id, live_tag, light_tag) from either:
      - CelebA-Spoof directory structure (`.../Data/{split}/{subject_id}/{live|spoof}/{img}.jpg`)
        + optional `train_label.json` / `test_label.json`
      - Generic `live/` vs `spoof/` folder layout (e.g., LCC_FASD).
    """
    norm_parts = filepath.replace("\\", "/").split("/")
    lower_parts = [p.lower() for p in norm_parts]

    # Determine real vs spoof (ignore root folder name like 'celeba_spoof')
    rel_parts = [p for p in lower_parts[:-1] if p not in ("celeba_spoof", "02_public_raw", "03_public_converted", "fas_pub")]
    if any(p in ("live", "real") for p in rel_parts):
        is_spoof = False
    else:
        is_spoof = any(
            any(k in part for k in ("spoof", "fake", "attack", "print", "replay"))
            for part in rel_parts
        )
    live_tag = "real"
    light_tag = "norm"

    if is_spoof:
        # Infer PAI type from folder/filename or CelebA-Spoof metadata
        joined = "/".join(rel_parts + [lower_parts[-1]])
        if "oled" in joined or "phone" in joined:
            live_tag = "spoof-oled"
        elif "lcd" in joined or "pad" in joined or "pc" in joined or "replay" in joined:
            live_tag = "spoof-lcd"
        elif "printg" in joined or "gloss" in joined or "photo" in joined:
            live_tag = "spoof-printg"
        elif "print" in joined:
            live_tag = "spoof-printm"
        else:
            live_tag = "spoof-celeba"

    # Extract subject ID from folder hierarchy:
    # Supports both `{split}/{subj_id}/{live|spoof}/file` and `{split}/{class_dir}/{subj_id}/file`
    subject_key = os.path.splitext(os.path.basename(filepath))[0]
    reserved = {
        "celeba_spoof", "02_public_raw", "data", "train", "test", "val", "valid",
        "live", "spoof", "real", "fake", "spoof-printm", "spoof-printg", "spoof-lcd", "spoof-oled", "spoof-celeba",
    }
    if len(norm_parts) >= 2 and norm_parts[-2].lower() not in reserved:
        subject_key = norm_parts[-2]
    else:
        for i, part in enumerate(lower_parts):
            if (part in ("live", "spoof", "real", "fake") or part.startswith("spoof-")) and i >= 1:
                cand = norm_parts[i - 1]
                if cand.lower() not in reserved:
                    subject_key = cand
                break

    # Override with exact CelebA-Spoof 44-dim label array if JSON metadata is available
    # CelebA-Spoof indices: [40]=spoof_type (0=Live, 1-3=Print, 4-6=Paper/Mask, 7-9=Replay), [41]=illumination, [43]=is_spoof
    if celeba_meta:
        for rel_key in (os.path.basename(filepath), "/".join(norm_parts[-4:])):
            if rel_key in celeba_meta:
                vec = celeba_meta[rel_key]
                if isinstance(vec, list) and len(vec) >= 44:
                    if int(vec[43]) == 0:
                        live_tag = "real"
                    else:
                        stype = int(vec[40])
                        if stype in (1, 2, 3):
                            live_tag = "spoof-printm"
                        elif stype in (7, 8, 9):
                            live_tag = "spoof-oled" if stype == 9 else "spoof-lcd"
                        else:
                            live_tag = "spoof-printg"
                    illum = int(vec[41])
                    if illum == 2:
                        light_tag = "low"
                    elif illum == 3:
                        light_tag = "back"
                break

    return subject_key, live_tag, light_tag


def cmd_ingest_fas(
    src_dir: str,
    out_dir: str,
    max_real: int = 1500,
    max_spoof: int = 1500,
    label_json: Optional[str] = None,
    seed: int = 42,
):
    """
    Converts CelebA-Spoof or any `live/` + `spoof/` (optionally split into `train/`, `val/`, `test/`)
    FAS dataset into 9-field format (`fasXXXX_unk_{live}_na_{light}_na_clean_raw_{seq}.jpg`)
    with strict full-frame SCRFD LabelMe JSONs (rejecting tight crops > 80% bbox coverage).
    """
    rng = random.Random(seed)
    os.makedirs(out_dir, exist_ok=True)
    extractor = PublicSCRFDExtractor()

    celeba_meta = None
    if label_json and os.path.exists(label_json):
        with open(label_json, "r", encoding="utf-8") as f:
            celeba_meta = json.load(f)
        print(f"[Ingest-FAS] Loaded CelebA-Spoof metadata JSON ({len(celeba_meta)} entries).")

    # Detect explicit split subdirectories (train / val|valid / test)
    split_dirs: List[Tuple[Optional[str], str]] = []
    for sp_cand, norm_sp in [("train", "train"), ("val", "val"), ("valid", "val"), ("test", "test")]:
        sp_path = os.path.join(src_dir, sp_cand)
        if os.path.isdir(sp_path):
            split_dirs.append((norm_sp, sp_path))
    if not split_dirs:
        split_dirs = [(None, src_dir)]

    def _collect_candidates(scan_root: str) -> Tuple[List[Any], List[Any]]:
        reals, spoofs = [], []
        for dirpath, _, filenames in os.walk(scan_root):
            for fn in sorted(filenames):
                if not fn.lower().endswith(IMAGE_EXTS):
                    continue
                fpath = os.path.join(dirpath, fn)
                subj, live_tag, light_tag = _infer_fas_tags_from_path(fpath, celeba_meta)
                item = (fpath, subj, live_tag, light_tag)
                if live_tag == "real":
                    reals.append(item)
                else:
                    spoofs.append(item)
        rng.shuffle(reals)
        rng.shuffle(spoofs)
        return reals, spoofs

    subj_to_fas_id: Dict[str, str] = {}
    seq_counters: Dict[str, int] = defaultdict(int)
    saved_real, saved_spoof, skipped_scrfd, skipped_tight = 0, 0, 0, 0

    for split_name, scan_root in split_dirs:
        reals, spoofs = _collect_candidates(scan_root)
        # Allocate quota across splits if split dirs exist (or full quota if flat)
        if split_name == "train":
            cap_r = int(max_real * 0.70)
            cap_s = int(max_spoof * 0.70)
        elif split_name == "val":
            cap_r = int(max_real * 0.15)
            cap_s = int(max_spoof * 0.15)
        elif split_name == "test":
            cap_r = max_real - int(max_real * 0.70) - int(max_real * 0.15)
            cap_s = max_spoof - int(max_spoof * 0.70) - int(max_spoof * 0.15)
        else:
            cap_r, cap_s = max_real, max_spoof

        chosen = reals[:cap_r] + spoofs[:cap_s]
        target_dir = os.path.join(out_dir, split_name) if split_name else out_dir
        os.makedirs(target_dir, exist_ok=True)
        print(
            f"[Ingest-FAS] Split='{split_name or 'flat'}': found {len(reals)} real & {len(spoofs)} spoof "
            f"-> processing {len(chosen)} images into '{target_dir}'..."
        )

        for fpath, subj, live_tag, light_tag in chosen:
            img = cv2.imread(fpath)
            if img is None:
                continue
            h, w = img.shape[:2]
            if min(h, w) < 120:
                skipped_tight += 1
                continue

            res = extractor.extract_single_face(img)
            if res is None:
                skipped_scrfd += 1
                continue

            bbox, lms = res
            bw, bh = bbox[2] - bbox[0], bbox[3] - bbox[1]
            if (bw / max(1, w)) > 0.80 or (bh / max(1, h)) > 0.80:
                skipped_tight += 1
                continue

            subj_key = f"{split_name or 'flat'}:{subj}"
            if subj_key not in subj_to_fas_id:
                subj_to_fas_id[subj_key] = f"fas{len(subj_to_fas_id) + 1:04d}"
            fas_id = subj_to_fas_id[subj_key]

            prefix = f"{fas_id}_unk_{live_tag}_na_{light_tag}_na_clean_raw"
            seq_counters[prefix] += 1
            out_name = f"{prefix}_{seq_counters[prefix]:02d}.jpg"
            out_path = os.path.join(target_dir, out_name)

            cv2.imwrite(out_path, img, [int(cv2.IMWRITE_JPEG_QUALITY), 95])
            save_labelme_json(out_path, h, w, fas_id, bbox, lms)

            if live_tag == "real":
                saved_real += 1
            else:
                saved_spoof += 1

    print(
        f"[Ingest-FAS] Done! Saved {saved_real} real + {saved_spoof} spoof full-frame images across "
        f"{len(subj_to_fas_id)} FAS identities into '{out_dir}' "
        f"(skipped: {skipped_scrfd} no-SCRFD, {skipped_tight} tight-crop/tiny)."
    )


# ==============================================================================
# 5. SUBCOMMAND 4: DISJOINT GROUP SPLIT & 4-MANIFEST COMPILER
# ==============================================================================

def parse_9field_and_labelme(img_path: str, source_tag: str) -> Optional[Dict[str, Any]]:
    json_path = os.path.splitext(img_path)[0] + ".json"
    if not os.path.exists(json_path):
        return None

    fn = os.path.basename(img_path)
    parts = os.path.splitext(fn)[0].split("_")
    if len(parts) != 9:
        return None

    id_str, role_str, live_str, pose, light, dist, occ, deg, seq = parts
    person_ids = id_str.split("+")
    roles = role_str.split("+")
    if len(roles) == 1 and len(person_ids) > 1:
        roles = roles * len(person_ids)
    if len(roles) != len(person_ids):
        return None

    with open(json_path, "r", encoding="utf-8") as f:
        lm_data = json.load(f)

    boxes_by_idx: Dict[int, List[float]] = {}
    lms_by_idx: Dict[int, Dict[str, List[float]]] = {}
    for shape in lm_data.get("shapes", []):
        label = shape.get("label", "")
        stype = shape.get("shape_type", "")
        pts = shape.get("points", [])
        if stype == "rectangle" and label.startswith("face_"):
            idx = int(label.split(":")[0].split("_")[1])
            xs, ys = [pts[0][0], pts[1][0]], [pts[0][1], pts[1][1]]
            boxes_by_idx[idx] = [round(min(xs), 2), round(min(ys), 2), round(max(xs), 2), round(max(ys), 2)]
        elif stype == "point" and "_" in label:
            pt_name, idx_str = label.rsplit("_", 1)
            if pt_name in LANDMARK_NAMES and idx_str.isdigit():
                lms_by_idx.setdefault(int(idx_str), {})[pt_name] = [round(pts[0][0], 2), round(pts[0][1], 2)]

    is_real = (live_str == "real")
    spoof_type = "none" if is_real else live_str.replace("spoof-", "")
    deg_list = deg.split("+")
    is_augmented = any(d not in ("raw", "realblur") for d in deg_list)

    # GOLDEN RULE: Web-compressed public recognition datasets (`edgeface_pub`) MUST NOT enter RepGhostFAS!
    use_for_fas = (source_tag in ("local", "fas_pub")) and (not is_augmented)

    faces = []
    for idx, (pid, role) in enumerate(zip(person_ids, roles)):
        if idx not in boxes_by_idx:
            return None
        lm_dict = lms_by_idx.get(idx, {})
        if any(name not in lm_dict for name in LANDMARK_NAMES):
            return None
        faces.append({
            "person_id": pid,
            "role": role,
            "is_enrolled": (role in ("gal", "knw")),
            "is_real": is_real,
            "spoof_type": spoof_type,
            "bbox": boxes_by_idx[idx],
            "landmarks": [lm_dict[name] for name in LANDMARK_NAMES],
        })

    # Marginal tags for Greedy Group Stratification
    tags = [f"live:{live_str}"]
    for o in occ.split("+"):
        if o != "na":
            tags.append(f"occ:{o}")
    for l in light.split("+"):
        if l != "na":
            tags.append(f"light:{l}")

    return {
        "file_name": fn,
        "abs_path": os.path.abspath(img_path),
        "source": source_tag,  # 'local', 'edgeface_pub', or 'fas_pub'
        "primary_pid": person_ids[0],
        "width": lm_data.get("imageWidth"),
        "height": lm_data.get("imageHeight"),
        "tags": tags,
        "conditions": {
            "is_multiface": len(person_ids) > 1,
            "pose": pose.split("+"),
            "light": light.split("+"),
            "dist": dist.split("+"),
            "occlusion": occ.split("+"),
            "degradation": deg_list,
            "is_augmented": is_augmented,
            "use_for_fas": use_for_fas,
            "seq": seq,
        },
        "faces": faces,
    }


def greedy_group_marginal_split(
    records_by_pid: Dict[str, List[Dict[str, Any]]],
    ratios: Tuple[float, float, float] = (0.75, 0.10, 0.15),
) -> Dict[str, List[str]]:
    """
    Assigns entire `person_id` groups to ('train', 'val', 'test') with ZERO identity
    leakage while balancing marginal condition tag distributions.
    """
    split_names = ["train", "val", "test"]
    total_tags = Counter()
    for items in records_by_pid.values():
        for it in items:
            total_tags.update(it["tags"])

    targets = {
        name: {tag: cnt * r for tag, cnt in total_tags.items()}
        for name, r in zip(split_names, ratios)
    }
    current = {name: Counter() for name in split_names}
    assigned: Dict[str, List[str]] = {name: [] for name in split_names}

    sorted_pids = sorted(records_by_pid.keys(), key=lambda p: -len(records_by_pid[p]))
    for pid in sorted_pids:
        pid_tags = Counter()
        for it in records_by_pid[pid]:
            pid_tags.update(it["tags"])

        best_split = max(
            split_names,
            key=lambda s: sum(
                (targets[s][t] - current[s][t]) / max(1.0, targets[s][t]) * cnt
                for t, cnt in pid_tags.items()
            ),
        )
        assigned[best_split].append(pid)
        current[best_split].update(pid_tags)

    return assigned


def _scan_source_dir(directory: str, source_tag: str) -> List[Dict[str, Any]]:
    records = []
    if not os.path.isdir(directory):
        return records
    for dirpath, _, filenames in os.walk(directory):
        for fn in sorted(filenames):
            if fn.lower().endswith(IMAGE_EXTS):
                rec = parse_9field_and_labelme(os.path.join(dirpath, fn), source_tag)
                if rec is not None:
                    records.append(rec)
    return records


def _stratified_local_split(
    local_recs: List[Dict[str, Any]], seed: int = 42
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], List[Dict[str, Any]], List[Dict[str, Any]]]:
    """
    When only 1-3 local enrolled subjects exist, separates `gal` enrollment images
    (placed into BOTH val & test `enrolled_gallery`) from probe images, and splits
    probes deterministically 50% train / 20% val / 30% test stratified per
    (person_id, is_real, spoof_type, primary_light, primary_occ).
    """
    rng = random.Random(seed)
    galleries: List[Dict[str, Any]] = []
    probes_by_stratum: Dict[Tuple[str, bool, str, str, str], List[Dict[str, Any]]] = defaultdict(list)

    for r in local_recs:
        if len(r["faces"]) == 1 and r["faces"][0]["role"] == "gal":
            galleries.append(r)
        else:
            f0 = r["faces"][0]
            cond = r["conditions"]
            key = (
                f0["person_id"],
                bool(f0["is_real"]),
                str(f0["spoof_type"]),
                cond["light"][0] if cond["light"] else "norm",
                cond["occlusion"][0] if cond["occlusion"] else "clean",
            )
            probes_by_stratum[key].append(r)

    # First ensure minority (person_id, is_real, spoof_type) buckets have representation in val/test/train
    train_l, val_l, test_l = [], [], []
    by_user_class: Dict[Tuple[str, bool, str], List[Dict[str, Any]]] = defaultdict(list)
    for key in sorted(probes_by_stratum.keys()):
        items = list(probes_by_stratum[key])
        rng.shuffle(items)
        by_user_class[(key[0], key[1], key[2])].extend(items)

    # Deterministic interleaved stratified assignment per (person_id, is_real, spoof_type)
    # 10-slot pattern: 5 train, 2 val, 3 test -> [tr, te, tr, va, tr, te, tr, va, te, tr]
    pattern = ["train", "test", "train", "val", "train", "test", "train", "val", "test", "train"]
    for uc_key in sorted(by_user_class.keys()):
        bucket = by_user_class[uc_key]
        # Keep stratum order while interleaving within strata: sort by stratum tag then shuffle deterministically inside each
        grouped: Dict[Tuple[str, str], List[Dict[str, Any]]] = defaultdict(list)
        for r in bucket:
            c = r["conditions"]
            grouped[(c["light"][0], c["occlusion"][0])].append(r)
        ordered = []
        for sk in sorted(grouped.keys()):
            sub = grouped[sk]
            rng.shuffle(sub)
            ordered.extend(sub)
        # Re-interleave by taking every stride so conditions spread across train/val/test
        for idx, rec in enumerate(ordered):
            slot = pattern[idx % len(pattern)]
            if slot == "train":
                train_l.append(rec)
            elif slot == "val":
                val_l.append(rec)
            else:
                test_l.append(rec)

    return galleries, train_l, val_l, test_l


def cmd_build_splits(
    root_dir: str,
    local_train: Optional[str],
    local_val: Optional[str],
    local_test: Optional[str],
    local_oversample_weight: float = 4.0,
    local_mode: str = "auto",
):
    manifests_dir = os.path.join(root_dir, "04_manifests")
    os.makedirs(manifests_dir, exist_ok=True)

    # 1. Load all 3 sources
    local_recs = _scan_source_dir(os.path.join(root_dir, "01_local_verified"), "local")
    ef_pub_recs = _scan_source_dir(os.path.join(root_dir, "03_public_converted/edgeface_pub"), "edgeface_pub")

    fas_pub_root = os.path.join(root_dir, "03_public_converted/fas_pub")
    has_fas_presplit = all(
        os.path.isdir(os.path.join(fas_pub_root, sp)) for sp in ("train", "val", "test")
    )
    if has_fas_presplit:
        fas_train_recs = _scan_source_dir(os.path.join(fas_pub_root, "train"), "fas_pub")
        fas_val_recs = _scan_source_dir(os.path.join(fas_pub_root, "val"), "fas_pub")
        fas_test_recs = _scan_source_dir(os.path.join(fas_pub_root, "test"), "fas_pub")
        fas_pub_recs = fas_train_recs + fas_val_recs + fas_test_recs
    else:
        fas_pub_recs = _scan_source_dir(fas_pub_root, "fas_pub")

    print(f"[Scan] Loaded {len(local_recs)} local | {len(ef_pub_recs)} edgeface_pub | {len(fas_pub_recs)} fas_pub verified images.")

    # Group by primary_pid
    def _group(recs):
        g = defaultdict(list)
        for r in recs:
            g[r["primary_pid"]].append(r)
        return g

    local_by_pid = _group(local_recs)
    ef_by_pid = _group(ef_pub_recs)
    fas_by_pid = _group(fas_pub_recs)

    # 2. Split Local IDs (per-user-stratified for <=3 enrolled subjects, else disjoint-ID)
    use_per_user = (local_mode == "per-user-stratified") or (
        local_mode == "auto"
        and not (local_train or local_val or local_test)
        and len(local_by_pid) <= 3
    )

    if use_per_user:
        local_galleries, local_tr_recs, local_va_recs, local_te_recs = _stratified_local_split(local_recs, seed=42)
        local_splits_info = f"per-user-stratified ({sorted(local_by_pid.keys())})"
    else:
        local_galleries = []
        if local_train or local_val or local_test:
            l_tr = [x.strip() for x in (local_train or "").split(",") if x.strip()]
            l_va = [x.strip() for x in (local_val or "").split(",") if x.strip()]
            l_te = [x.strip() for x in (local_test or "").split(",") if x.strip()]
            overlap = (set(l_tr) & set(l_va)) | (set(l_tr) & set(l_te)) | (set(l_va) & set(l_te))
            if overlap:
                raise ValueError(f"Identity leakage detected in local split arguments: {overlap}")
            local_splits = {"train": l_tr, "val": l_va, "test": l_te}
        else:
            local_splits = greedy_group_marginal_split(local_by_pid, ratios=(0.25, 0.35, 0.40))
        local_tr_recs = [r for pid in local_splits["train"] for r in local_by_pid.get(pid, [])]
        local_va_recs = [r for pid in local_splits["val"] for r in local_by_pid.get(pid, [])]
        local_te_recs = [r for pid in local_splits["test"] for r in local_by_pid.get(pid, [])]
        local_splits_info = f"train={local_splits['train']} | val={local_splits['val']} | test={local_splits['test']}"

    # 3. Split Public IDs using Greedy Marginal Group Stratification (75% train / 10% val / 15% test)
    ef_splits = greedy_group_marginal_split(ef_by_pid, ratios=(0.75, 0.10, 0.15))

    if has_fas_presplit:
        fas_split_map = {"train": fas_train_recs, "val": fas_val_recs, "test": fas_test_recs}
    else:
        fas_splits = greedy_group_marginal_split(fas_by_pid, ratios=(0.75, 0.10, 0.15))
        fas_split_map = {
            sp: [r for pid in fas_splits[sp] for r in fas_by_pid.get(pid, [])]
            for sp in ("train", "val", "test")
        }

    train_all = local_tr_recs + [r for pid in ef_splits["train"] for r in ef_by_pid.get(pid, [])] + fas_split_map["train"]
    val_all = local_galleries + local_va_recs + [r for pid in ef_splits["val"] for r in ef_by_pid.get(pid, [])] + fas_split_map["val"]
    test_all = local_galleries + local_te_recs + [r for pid in ef_splits["test"] for r in ef_by_pid.get(pid, [])] + fas_split_map["test"]

    # Post-split integrity assertions
    tr_paths = {r["abs_path"] for r in train_all}
    va_paths = {r["abs_path"] for r in val_all if r not in local_galleries}
    te_paths = {r["abs_path"] for r in test_all if r not in local_galleries}
    assert not (tr_paths & va_paths), "Probe file leakage between train and val!"
    assert not (tr_paths & te_paths), "Probe file leakage between train and test!"
    assert not (va_paths & te_paths), "Probe file leakage between val and test!"
    ef_pid_sets = {sp: set(ef_splits[sp]) for sp in ("train", "val", "test")}
    assert not (ef_pid_sets["train"] & ef_pid_sets["val"]), "edgeface_pub PID leakage train/val!"
    assert not (ef_pid_sets["train"] & ef_pid_sets["test"]), "edgeface_pub PID leakage train/test!"
    assert not (ef_pid_sets["val"] & ef_pid_sets["test"]), "edgeface_pub PID leakage val/test!"

    # 4A. Export `train_edgeface.json` (real faces with true person IDs ONLY: local + edgeface_pub, excluding fas_pub)
    train_ef_items = []
    for r in train_all:
        if r["source"] == "fas_pub":
            continue
        rel_p = os.path.relpath(r["abs_path"], start=manifests_dir)
        weight = local_oversample_weight if r["source"] == "local" else 1.0
        for f in r["faces"]:
            if not f["is_real"]:
                continue
            train_ef_items.append({
                "file_path": rel_p,
                "source": r["source"],
                "sample_weight": weight,
                "person_id": f["person_id"],
                "bbox": f["bbox"],
                "landmarks": f["landmarks"],
                "conditions": r["conditions"],
            })

    with open(os.path.join(manifests_dir, "train_edgeface.json"), "w", encoding="utf-8") as fp:
        json.dump({
            "num_samples": len(train_ef_items),
            "num_identities": len({x["person_id"] for x in train_ef_items}),
            "samples": train_ef_items,
        }, fp, indent=2, ensure_ascii=False)

    # 4B. Export `train_fas.json` (ONLY `use_for_fas == True`: local + CelebA-Spoof, ZERO LFW/RMFD)
    train_fas_items = []
    for r in train_all:
        if not r["conditions"]["use_for_fas"]:
            continue
        rel_p = os.path.relpath(r["abs_path"], start=manifests_dir)
        weight = local_oversample_weight if r["source"] == "local" else 1.0
        for f in r["faces"]:
            train_fas_items.append({
                "file_path": rel_p,
                "source": r["source"],
                "sample_weight": weight,
                "person_id": f["person_id"],
                "is_real": f["is_real"],
                "spoof_type": f["spoof_type"],
                "bbox": f["bbox"],
                "conditions": r["conditions"],
            })

    with open(os.path.join(manifests_dir, "train_fas.json"), "w", encoding="utf-8") as fp:
        json.dump({
            "num_samples": len(train_fas_items),
            "num_real": sum(1 for x in train_fas_items if x["is_real"]),
            "num_spoof": sum(1 for x in train_fas_items if not x["is_real"]),
            "samples": train_fas_items,
        }, fp, indent=2, ensure_ascii=False)

    # 4C. Export `val_manifest.json` & `test_manifest.json` (100% compatible with benchmark_pipeline.py)
    def _write_eval_manifest(records: List[Dict[str, Any]], out_name: str):
        enrolled_gallery: Dict[str, Dict[str, Any]] = {}
        samples = []
        for idx, r in enumerate(records):
            rel_p = os.path.relpath(r["abs_path"], start=manifests_dir)
            if len(r["faces"]) == 1 and r["faces"][0]["role"] == "gal":
                f0 = r["faces"][0]
                enrolled_gallery[f0["person_id"]] = {
                    "file_path": rel_p,
                    "bbox": f0["bbox"],
                    "landmarks": f0["landmarks"],
                }
            else:
                samples.append({
                    "image_id": f"{out_name.split('_')[0]}_{idx:05d}",
                    "file_name": r["file_name"],
                    "file_path": rel_p,
                    "source": r["source"],
                    "width": r["width"],
                    "height": r["height"],
                    "conditions": r["conditions"],
                    "faces": r["faces"],
                })

        for s in samples:
            for f in s["faces"]:
                if f["role"] == "knw":
                    assert f["person_id"] in enrolled_gallery, (
                        f"Missing '{f['person_id']}' in enrolled_gallery of {out_name}!"
                    )

        out_path = os.path.join(manifests_dir, out_name)
        with open(out_path, "w", encoding="utf-8") as fp:
            json.dump({
                "num_enrolled_identities": len(enrolled_gallery),
                "num_probe_samples": len(samples),
                "enrolled_gallery": enrolled_gallery,
                "samples": samples,
            }, fp, indent=2, ensure_ascii=False)
        return len(enrolled_gallery), len(samples)

    val_gal, val_n = _write_eval_manifest(val_all, "val_manifest.json")
    test_gal, test_n = _write_eval_manifest(test_all, "test_manifest.json")

    print("\n" + "=" * 78)
    print("DATASET MERGE & SPLIT COMPLETE -> 04_manifests/")
    print("=" * 78)
    print(f"  Local Split     : {local_splits_info}")
    print(f"  train_edgeface  : {len(train_ef_items):5d} faces ({len({x['person_id'] for x in train_ef_items})} IDs, local weight={local_oversample_weight}x)")
    print(f"  train_fas       : {len(train_fas_items):5d} faces (real={sum(1 for x in train_fas_items if x['is_real'])}, spoof={sum(1 for x in train_fas_items if not x['is_real'])})")
    print(f"  val_manifest    : {val_n:5d} probes | {val_gal} enrolled gallery IDs")
    print(f"  test_manifest   : {test_n:5d} probes | {test_gal} enrolled gallery IDs")
    print("=" * 78 + "\n")


# ==============================================================================
# 6. CLI ENTRY POINT
# ==============================================================================

def main():
    parser = argparse.ArgumentParser(description="Unified Local + Public Dataset Organizer & Split Compiler")
    sub = parser.add_subparsers(dest="command", required=True)

    p_init = sub.add_parser("init", help="Create master dataset_root directory tree")
    p_init.add_argument("--root", type=str, default="./dataset_root", help="Root dataset folder")

    p_rec = sub.add_parser("ingest-recog", help="Ingest public recognition dataset (LFW/CASIA/RMFD) into 9-field format")
    p_rec.add_argument("--src", type=str, required=True, help="Source folder containing one subfolder per person")
    p_rec.add_argument("--out", type=str, required=True, help="Output folder (e.g. ./dataset_root/03_public_converted/edgeface_pub)")
    p_rec.add_argument("--max-people", type=int, default=300, help="Max identities to sample")
    p_rec.add_argument("--max-per-person", type=int, default=10, help="Max images per identity")
    p_rec.add_argument("--occ", type=str, default="clean", help="Occlusion tag (e.g. 'clean' for LFW, 'mask' for RMFD)")
    p_rec.add_argument("--id-offset", type=int, default=1, help="Starting pubXXXX number (use 1000 when appending RMFD)")

    p_fas = sub.add_parser("ingest-fas", help="Ingest public anti-spoofing dataset (CelebA-Spoof / live-spoof) into 9-field format")
    p_fas.add_argument("--src", type=str, required=True, help="Source FAS root directory")
    p_fas.add_argument("--out", type=str, required=True, help="Output folder (e.g. ./dataset_root/03_public_converted/fas_pub)")
    p_fas.add_argument("--max-real", type=int, default=1500, help="Max real images to sample")
    p_fas.add_argument("--max-spoof", type=int, default=1500, help="Max spoof images to sample")
    p_fas.add_argument("--label-json", type=str, default=None, help="Optional CelebA-Spoof train_label.json / test_label.json")

    p_spl = sub.add_parser("build-splits", help="Build disjoint train_edgeface, train_fas, val_manifest, and test_manifest JSONs")
    p_spl.add_argument("--root", type=str, default="./dataset_root", help="Root dataset folder")
    p_spl.add_argument("--local-train", type=str, default=None, help="Comma-separated local IDs for train (e.g. p01,p02)")
    p_spl.add_argument("--local-val", type=str, default=None, help="Comma-separated local IDs for val (e.g. p03,p04)")
    p_spl.add_argument("--local-test", type=str, default=None, help="Comma-separated local IDs for test (e.g. p05,p06)")
    p_spl.add_argument("--local-weight", type=float, default=4.0, help="Oversampling weight for local images during training (default: 4.0)")
    p_spl.add_argument("--local-mode", choices=["auto", "disjoint-id", "per-user-stratified"], default="auto", help="Local split mode (default: auto)")

    args = parser.parse_args()
    if args.command == "init":
        cmd_init(args.root)
    elif args.command == "ingest-recog":
        cmd_ingest_recog(args.src, args.out, args.max_people, args.max_per_person, args.occ, args.id_offset)
    elif args.command == "ingest-fas":
        cmd_ingest_fas(args.src, args.out, args.max_real, args.max_spoof, args.label_json)
    elif args.command == "build-splits":
        cmd_build_splits(args.root, args.local_train, args.local_val, args.local_test, args.local_weight, args.local_mode)


if __name__ == "__main__":
    main()