#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Ground-Truth, Controlled Augmentation & Manifest Builder for Face Pipeline Benchmark
Supports the 9-field filename convention:
    {0:id}_{1:role}_{2:live}_{3:pose}_{4:light}_{5:dist}_{6:occ}_{7:deg}_{8:seq}.png

Complete Workflow:
  Step 1 (Auto Pre-Labeling with InsightFace SCRFD_10G_KPS -> LabelMe JSONs):
      python build_ground_truth.py prelabel --data-dir ./benchmark_data/val

  Step 2 (Visual Inspection & Drag-Fix in LabelMe GUI):
      labelme ./benchmark_data/val

  Step 3 (Generate Controlled Augmentations + Auto-Updated LabelMe JSONs):
      python build_ground_truth.py augment --data-dir ./benchmark_data/val

  Step 4 (Compile Verified + Augmented LabelMe JSONs -> manifest.json):
      python build_ground_truth.py compile --data-dir ./benchmark_data/val --out ./benchmark_data/val_manifest.json
"""

import os
import sys
import json
import copy
import argparse
from typing import Dict, List, Any, Tuple

import cv2
import numpy as np

try:
    import onnxruntime as ort
    from insightface.app import FaceAnalysis
    INSIGHTFACE_AVAILABLE = True
except ImportError:
    INSIGHTFACE_AVAILABLE = False


LANDMARK_NAMES = ["leye", "reye", "nose", "lmouth", "rmouth"]
IMAGE_EXTENSIONS = (".png", ".jpg", ".jpeg", ".bmp")


# ==============================================================================
# 1. PARSE & FORMAT 9-FIELD FILENAME SCHEMA
# ==============================================================================

def parse_benchmark_filename(filepath: str) -> Dict[str, Any]:
    """
    Parses the standardized 9-field filename:
    {0:id}_{1:role}_{2:live}_{3:pose}_{4:light}_{5:dist}_{6:occ}_{7:deg}_{8:seq}.ext
    """
    filename = os.path.basename(filepath)
    stem = os.path.splitext(filename)[0]
    parts = stem.split("_")
    if len(parts) != 9:
        raise ValueError(
            f"Invalid filename '{filename}': expected 9 fields separated by '_', got {len(parts)}."
        )

    id_str, role_str, live_str, pose, light, dist, occ, deg, seq = parts

    person_ids = id_str.split("+")
    roles = role_str.split("+")
    if len(roles) == 1 and len(person_ids) > 1:
        roles = roles * len(person_ids)
    if len(roles) != len(person_ids):
        raise ValueError(
            f"Mismatch in '{filename}': {len(person_ids)} person_ids ({person_ids}) vs {len(roles)} roles ({roles})."
        )

    is_real = (live_str == "real")
    spoof_type = "none" if is_real else live_str.replace("spoof-", "")

    deg_list = deg.split("+")
    is_augmented = any(d not in ("raw", "realblur") for d in deg_list)
    use_for_fas = not is_augmented

    return {
        "file_name": filename,
        "file_path": filepath,
        "raw_parts": parts,
        "faces_meta": [
            {
                "person_id": pid,
                "role": r,                  # 'gal', 'knw', or 'unk'
                "is_enrolled": (r in ("gal", "knw")),
                "is_real": is_real,
                "spoof_type": spoof_type,   # 'none', 'oled', 'lcd', 'printm', 'printg'
            }
            for pid, r in zip(person_ids, roles)
        ],
        "conditions": {
            "is_multiface": len(person_ids) > 1,
            "pose": pose.split("+"),        # e.g. ['front'] or ['yawl', 'pitchd']
            "light": light.split("+"),      # e.g. ['norm'], ['low', 'back']
            "dist": dist.split("+"),        # e.g. ['close'], ['mid'], ['far']
            "occlusion": occ.split("+"),    # e.g. ['clean'] or ['glass', 'mask']
            "degradation": deg_list,        # e.g. ['raw'] or ['mblur', 'snoise']
            "is_augmented": is_augmented,
            "use_for_fas": use_for_fas,
            "seq": seq,
        },
    }


def list_images_recursively(root_dir: str) -> List[str]:
    image_paths = []
    for dirpath, _, filenames in os.walk(root_dir):
        for fn in sorted(filenames):
            if fn.lower().endswith(IMAGE_EXTENSIONS):
                image_paths.append(os.path.join(dirpath, fn))
    return sorted(image_paths)


# ==============================================================================
# 2. STEP 1: AUTO PRE-LABELING (SCRFD_10G_KPS -> LABELME JSON)
# ==============================================================================

def create_labelme_json(
    image_path: str,
    img_h: int,
    img_w: int,
    bboxes: List[List[float]],
    landmarks_list: List[List[List[float]]],
    faces_meta: List[Dict[str, Any]],
) -> Dict[str, Any]:
    shapes = []
    for idx in range(len(bboxes)):
        pid = faces_meta[idx]["person_id"] if idx < len(faces_meta) else f"unknown{idx}"
        x1, y1, x2, y2 = bboxes[idx]

        shapes.append({
            "label": f"face_{idx}:{pid}",
            "points": [[float(x1), float(y1)], [float(x2), float(y2)]],
            "group_id": idx,
            "shape_type": "rectangle",
            "flags": {},
        })

        lms = landmarks_list[idx]
        for pt_idx, pt_name in enumerate(LANDMARK_NAMES):
            lx, ly = lms[pt_idx]
            shapes.append({
                "label": f"{pt_name}_{idx}",
                "points": [[float(lx), float(ly)]],
                "group_id": idx,
                "shape_type": "point",
                "flags": {},
            })

    return {
        "version": "5.4.1",
        "flags": {},
        "shapes": shapes,
        "imagePath": os.path.basename(image_path),
        "imageData": None,
        "imageHeight": int(img_h),
        "imageWidth": int(img_w),
    }


def run_prelabel(data_dir: str, det_pack: str = "buffalo_l", det_thresh: float = 0.25, overwrite: bool = False):
    if not INSIGHTFACE_AVAILABLE:
        raise ImportError("Please install insightface and onnxruntime: pip install insightface onnxruntime")

    providers = ["CUDAExecutionProvider", "CPUExecutionProvider"] if "CUDAExecutionProvider" in ort.get_available_providers() else ["CPUExecutionProvider"]
    app = FaceAnalysis(name=det_pack, allowed_modules=["detection"], providers=providers)
    app.prepare(ctx_id=0 if "CUDAExecutionProvider" in providers else -1, det_thresh=det_thresh, det_size=(1280, 1280))
    detector = app.det_model

    image_paths = list_images_recursively(data_dir)
    if not image_paths:
        print(f"[Pre-Label] No images found in {data_dir}")
        return

    print(f"[Pre-Label] Processing {len(image_paths)} images in '{data_dir}' using '{det_pack}'...")
    flagged_images = []

    for img_path in image_paths:
        json_path = os.path.splitext(img_path)[0] + ".json"
        if os.path.exists(json_path) and not overwrite:
            continue

        try:
            meta = parse_benchmark_filename(img_path)
        except ValueError as exc:
            print(f"  [Skip] {exc}")
            continue

        img = cv2.imread(img_path)
        if img is None:
            print(f"  [Warning] Could not read image: {img_path}")
            continue
        h, w = img.shape[:2]

        expected_faces = len(meta["faces_meta"])
        bboxes, kpss = detector.detect(img, input_size=(1280, 1280), max_num=0, metric="default")

        selected_boxes: List[List[float]] = []
        selected_lms: List[List[List[float]]] = []

        if bboxes is not None and len(bboxes) > 0:
            scores = bboxes[:, 4]
            areas = (bboxes[:, 2] - bboxes[:, 0]) * (bboxes[:, 3] - bboxes[:, 1])
            rank_order = np.argsort(-(scores * np.sqrt(np.maximum(1.0, areas))))[:expected_faces]

            chosen = [(bboxes[i, :4].tolist(), kpss[i].tolist()) for i in rank_order]
            chosen.sort(key=lambda item: item[0][0])

            selected_boxes = [c[0] for c in chosen]
            selected_lms = [c[1] for c in chosen]

        if len(selected_boxes) != expected_faces:
            flagged_images.append((img_path, expected_faces, len(selected_boxes)))

        labelme_dict = create_labelme_json(
            img_path, h, w, selected_boxes, selected_lms, meta["faces_meta"]
        )
        with open(json_path, "w", encoding="utf-8") as f:
            json.dump(labelme_dict, f, indent=2)

    print(f"\n[Pre-Label] Done! Generated LabelMe JSONs in '{data_dir}'.")
    if flagged_images:
        print(f"[Attention] {len(flagged_images)} image(s) had a face count mismatch and MUST be checked in LabelMe:")
        for path, exp_n, got_n in flagged_images:
            print(f"  - {path} (expected {exp_n} face(s), detector found {got_n})")
    print(f"\nNext step -> Run:  labelme {data_dir}  to review/drag-fix BBoxes & 5 Landmarks.")


# ==============================================================================
# 3. STEP 3: CONTROLLED AUGMENTATION GENERATOR (IMAGE + AUTO JSON TRANSFORM)
# ==============================================================================

def _apply_degradation_op(
    img_bgr: np.ndarray, shapes: List[Dict[str, Any]], op_name: str, rng: np.random.Generator
) -> Tuple[np.ndarray, List[Dict[str, Any]]]:
    """
    Applies a single degradation operator (`mblur`, `snoise`, `lowres`, `jpeg25`, `scale05`, `scale03`)
    to `img_bgr` and updates `shapes` (bounding boxes and 5 landmarks) if geometry changes.
    """
    h, w = img_bgr.shape[:2]
    new_shapes = copy.deepcopy(shapes)

    if op_name == "mblur":
        ksize = 11
        kernel = np.zeros((ksize, ksize), dtype=np.float32)
        kernel[ksize // 2, :] = 1.0 / ksize
        out_img = cv2.filter2D(img_bgr, -1, kernel)
        return out_img, new_shapes

    elif op_name == "snoise":
        # Realistic Poisson-Gaussian sensor noise
        sigma = 18.0
        noise = rng.normal(0.0, sigma, size=img_bgr.shape).astype(np.float32)
        out_img = np.clip(img_bgr.astype(np.float32) + noise, 0, 255).astype(np.uint8)
        return out_img, new_shapes

    elif op_name == "lowres":
        small_w, small_h = max(16, w // 4), max(16, h // 4)
        down = cv2.resize(img_bgr, (small_w, small_h), interpolation=cv2.INTER_AREA)
        out_img = cv2.resize(down, (w, h), interpolation=cv2.INTER_LINEAR)
        return out_img, new_shapes

    elif op_name == "jpeg25":
        ok, enc = cv2.imencode(".jpg", img_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 25])
        out_img = cv2.imdecode(enc, cv2.IMREAD_COLOR) if ok else img_bgr.copy()
        return out_img, new_shapes

    elif op_name in ("scale05", "scale03"):
        scale = 0.5 if op_name == "scale05" else 0.3
        nw, nh = max(16, int(w * scale)), max(16, int(h * scale))
        pad_x, pad_y = (w - nw) // 2, (h - nh) // 2

        canvas = np.full_like(img_bgr, 114)
        canvas[pad_y : pad_y + nh, pad_x : pad_x + nw] = cv2.resize(
            img_bgr, (nw, nh), interpolation=cv2.INTER_AREA
        )
        for s in new_shapes:
            s["points"] = [
                [round(pt[0] * scale + pad_x, 2), round(pt[1] * scale + pad_y, 2)]
                for pt in s["points"]
            ]
        return canvas, new_shapes

    raise ValueError(f"Unsupported degradation operator: {op_name}")


def run_augment(data_dir: str, out_subdir: str = "augmented", seed: int = 42):
    """
    Expands verified raw images (`deg == 'raw'`, `live == 'real'`, `role != 'gal'`)
    by applying single and compound degradations while automatically transforming
    their verified LabelMe `.json` annotations.
    """
    rng = np.random.default_rng(seed)
    aug_dir = os.path.join(data_dir, out_subdir)
    os.makedirs(aug_dir, exist_ok=True)

    # Standard single-factor and compound degradation recipes matching the 9-field vocabulary
    recipes = [
        ["mblur"],
        ["snoise"],
        ["lowres"],
        ["jpeg25"],
        ["scale05"],
        ["scale03"],
        ["mblur", "snoise"],
        ["lowres", "jpeg25"],
    ]

    all_images = list_images_recursively(data_dir)
    created_count = 0

    for img_path in all_images:
        # Skip files already inside the augmented subfolder
        if os.path.abspath(img_path).startswith(os.path.abspath(aug_dir)):
            continue

        try:
            meta = parse_benchmark_filename(img_path)
        except ValueError:
            continue

        cond = meta["conditions"]
        roles = [f["role"] for f in meta["faces_meta"]]
        is_real = all(f["is_real"] for f in meta["faces_meta"])

        # Only augment verified 'raw' real probe images (skip gallery 'gal', skip 'spoof', skip 'low'/'back' to avoid double noise)
        if cond["degradation"] != ["raw"] or not is_real or "gal" in roles:
            continue
        if cond["light"] != ["norm"]:
            continue

        json_path = os.path.splitext(img_path)[0] + ".json"
        if not os.path.exists(json_path):
            continue

        img_bgr = cv2.imread(img_path)
        if img_bgr is None:
            continue
        with open(json_path, "r", encoding="utf-8") as f:
            labelme_data = json.load(f)

        ext = os.path.splitext(img_path)[1]
        base_parts = list(meta["raw_parts"])

        for recipe in recipes:
            # Skip scale03/scale05 on images that are already 'far'
            if any(op in ("scale05", "scale03") for op in recipe) and "far" in cond["dist"]:
                continue

            aug_img = img_bgr.copy()
            aug_shapes = copy.deepcopy(labelme_data.get("shapes", []))
            for op in recipe:
                aug_img, aug_shapes = _apply_degradation_op(aug_img, aug_shapes, op, rng)

            new_parts = list(base_parts)
            new_parts[7] = "+".join(recipe)  # Slot 7 = {deg}
            if "scale03" in recipe or "scale05" in recipe:
                new_parts[5] = "far"         # Slot 5 = {dist}

            new_filename = "_".join(new_parts) + ext
            new_img_path = os.path.join(aug_dir, new_filename)
            new_json_path = os.path.splitext(new_img_path)[0] + ".json"

            cv2.imwrite(new_img_path, aug_img)

            new_labelme = copy.deepcopy(labelme_data)
            new_labelme["shapes"] = aug_shapes
            new_labelme["imagePath"] = new_filename
            new_labelme["imageData"] = None
            with open(new_json_path, "w", encoding="utf-8") as f:
                json.dump(new_labelme, f, indent=2)

            created_count += 1

    print(f"[Augment] Generated {created_count} augmented image + JSON pairs in '{aug_dir}'.")


# ==============================================================================
# 4. STEP 4: COMPILE LABELME JSONS + FILENAME METADATA -> MANIFEST.JSON
# ==============================================================================

def parse_labelme_shapes(labelme_data: Dict[str, Any], expected_faces_meta: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    boxes_by_idx: Dict[int, List[float]] = {}
    lms_by_idx: Dict[int, Dict[str, List[float]]] = {}

    for shape in labelme_data.get("shapes", []):
        label = shape.get("label", "")
        stype = shape.get("shape_type", "")
        pts = shape.get("points", [])

        if stype == "rectangle" and label.startswith("face_"):
            prefix = label.split(":")[0]
            idx = int(prefix.split("_")[1])
            x_coords = [pts[0][0], pts[1][0]]
            y_coords = [pts[0][1], pts[1][1]]
            boxes_by_idx[idx] = [
                round(min(x_coords), 2),
                round(min(y_coords), 2),
                round(max(x_coords), 2),
                round(max(y_coords), 2),
            ]
        elif stype == "point" and "_" in label:
            pt_name, idx_str = label.rsplit("_", 1)
            if pt_name in LANDMARK_NAMES and idx_str.isdigit():
                idx = int(idx_str)
                lms_by_idx.setdefault(idx, {})[pt_name] = [round(pts[0][0], 2), round(pts[0][1], 2)]

    compiled_faces = []
    for idx, fmeta in enumerate(expected_faces_meta):
        if idx not in boxes_by_idx:
            raise ValueError(f"Missing rectangle 'face_{idx}' in LabelMe JSON.")
        lm_dict = lms_by_idx.get(idx, {})
        missing_pts = [name for name in LANDMARK_NAMES if name not in lm_dict]
        if missing_pts:
            raise ValueError(f"Face {idx} is missing landmark point(s): {missing_pts}")

        ordered_lms = [lm_dict[name] for name in LANDMARK_NAMES]
        compiled_faces.append({
            "person_id": fmeta["person_id"],
            "role": fmeta["role"],
            "is_enrolled": fmeta["is_enrolled"],
            "is_real": fmeta["is_real"],
            "spoof_type": fmeta["spoof_type"],
            "bbox": boxes_by_idx[idx],
            "landmarks": ordered_lms,
        })

    return compiled_faces


def run_compile(data_dir: str, output_manifest_path: str):
    image_paths = list_images_recursively(data_dir)
    enrolled_gallery: Dict[str, Dict[str, Any]] = {}
    samples: List[Dict[str, Any]] = []
    errors: List[str] = []

    for idx, img_path in enumerate(image_paths):
        json_path = os.path.splitext(img_path)[0] + ".json"
        try:
            meta = parse_benchmark_filename(img_path)
        except ValueError as exc:
            errors.append(str(exc))
            continue

        if not os.path.exists(json_path):
            errors.append(f"Missing LabelMe JSON for '{img_path}' (run `prelabel` first).")
            continue

        with open(json_path, "r", encoding="utf-8") as f:
            labelme_data = json.load(f)

        try:
            verified_faces = parse_labelme_shapes(labelme_data, meta["faces_meta"])
        except ValueError as exc:
            errors.append(f"{img_path}: {exc}")
            continue

        rel_path = os.path.relpath(img_path, start=os.path.dirname(os.path.abspath(output_manifest_path)))

        if len(verified_faces) == 1 and verified_faces[0]["role"] == "gal":
            pid = verified_faces[0]["person_id"]
            enrolled_gallery[pid] = {
                "file_path": rel_path,
                "bbox": verified_faces[0]["bbox"],
                "landmarks": verified_faces[0]["landmarks"],
            }
        else:
            samples.append({
                "image_id": f"sample_{idx:04d}",
                "file_name": meta["file_name"],
                "file_path": rel_path,
                "width": labelme_data.get("imageWidth"),
                "height": labelme_data.get("imageHeight"),
                "conditions": meta["conditions"],
                "faces": verified_faces,
            })

    if errors:
        print(f"[Compile Warning] Encountered {len(errors)} issue(s):")
        for err in errors[:15]:
            print(f"  - {err}")

    missing_gallery_ids = set()
    for s in samples:
        for f in s["faces"]:
            if f["role"] == "knw" and f["person_id"] not in enrolled_gallery:
                missing_gallery_ids.add(f["person_id"])

    if missing_gallery_ids:
        print(
            f"[Compile Warning] The following person_ids are marked 'knw' (enrolled) in probe images "
            f"but have no 'gal' sign-up image in enrolled_gallery: {sorted(missing_gallery_ids)}"
        )

    manifest = {
        "num_enrolled_identities": len(enrolled_gallery),
        "num_probe_samples": len(samples),
        "enrolled_gallery": enrolled_gallery,
        "samples": samples,
    }

    os.makedirs(os.path.dirname(os.path.abspath(output_manifest_path)), exist_ok=True)
    with open(output_manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2, ensure_ascii=False)

    print(
        f"[Compile Success] Saved '{output_manifest_path}' with "
        f"{len(enrolled_gallery)} enrolled gallery identities and {len(samples)} probe images."
    )


# ==============================================================================
# 5. CLI ENTRY POINT
# ==============================================================================

def main():
    parser = argparse.ArgumentParser(
        description="Auto Pre-Labeling (LabelMe), Controlled Augmentation & Manifest Compiler"
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    # Subcommand 1: prelabel
    p_pre = subparsers.add_parser("prelabel", help="Run SCRFD_10G_KPS to generate LabelMe JSON annotations")
    p_pre.add_argument("--data-dir", type=str, required=True, help="Directory containing raw named images")
    p_pre.add_argument("--det-pack", type=str, default="buffalo_l", help="InsightFace pack for pre-labeling")
    p_pre.add_argument("--det-thresh", type=float, default=0.25, help="Detection confidence threshold")
    p_pre.add_argument("--overwrite", action="store_true", help="Overwrite existing LabelMe .json files")

    # Subcommand 2: augment
    p_aug = subparsers.add_parser("augment", help="Generate augmented images + auto-updated LabelMe JSONs from verified raw images")
    p_aug.add_argument("--data-dir", type=str, required=True, help="Directory containing verified raw images + LabelMe .json files")
    p_aug.add_argument("--out-subdir", type=str, default="augmented", help="Subdirectory name for generated augmentations")

    # Subcommand 3: compile
    p_comp = subparsers.add_parser("compile", help="Compile verified + augmented LabelMe JSONs into manifest.json")
    p_comp.add_argument("--data-dir", type=str, required=True, help="Directory containing images + LabelMe .json files")
    p_comp.add_argument("--out", type=str, required=True, help="Output manifest.json path")

    args = parser.parse_args()
    if args.command == "prelabel":
        run_prelabel(args.data_dir, det_pack=args.det_pack, det_thresh=args.det_thresh, overwrite=args.overwrite)
    elif args.command == "augment":
        run_augment(args.data_dir, out_subdir=args.out_subdir)
    elif args.command == "compile":
        run_compile(args.data_dir, args.out)


if __name__ == "__main__":
    main()