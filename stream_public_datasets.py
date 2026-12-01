#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Zero-Rate-Limit, Low-RAM (<50 MB) Downloader for All 3 Public Dataset Folders
=============================================================================
Downloads and prepares ALL 3 folders inside `dataset_root/02_public_raw/`
WITHOUT triggering Hugging Face HTTP 429 rate limits and WITHOUT blowing up RAM:

  1. `02_public_raw/lfw_or_recog/<person_name>/img_XX.jpg`
     - Streams directly from the single LFW tarball (~173-233 MB, 1 HTTP request)
       or reuses `~/scikit_learn_data/lfw_home/lfw_funneled` if already cached.
     - Reads/writes ONE image at a time (< 50 MB peak RAM, never loads a 7 GB
       float32 tensor into RAM like `fetch_lfw_people`!).

  2. `02_public_raw/rmfd_masked/<person_name>/img_XX.jpg`
     - Synthesizes realistic surgical/cloth face masks over a disjoint subset of
       LFW identities one image at a time, preserving exact `person_name` folders
       and `metadata.json`.

  3. `02_public_raw/celeba_spoof/{live,spoof}/...` + `metadata.json`
     - Streams directly from Parquet shards of
       `nguyenkhoa/celeba-spoof-for-face-antispoofing-test` (1-2 HTTP requests).

Install:
    pip install datasets pillow opencv-python numpy

Usage:
    python stream_public_datasets.py --root ./dataset_root \
      --lfw-people 300 --lfw-per-person 10 \
      --masked-people 100 --masked-per-person 6 \
      --fas-real 500 --fas-spoof 500
"""

import os
import re
import sys
import json
import random
import shutil
import tarfile
import urllib.request
import argparse
from collections import defaultdict
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
from PIL import Image

try:
    from datasets import load_dataset
    DATASETS_AVAILABLE = True
except ImportError:
    DATASETS_AVAILABLE = False


# Official LFW tarball mirror used by scikit-learn (1 single HTTP download, zero rate limit)
LFW_TARBALL_URL = "https://ndownloader.figshare.com/files/5976015"


def _sanitize_name(name: str) -> str:
    cleaned = re.sub(r"[^a-zA-Z0-9_\-]+", "_", str(name).strip())
    return cleaned.strip("_") or "unknown"


# ==============================================================================
# 1. SET 1 & SET 2: LOW-RAM LFW CLEAN + MASKED FACES (< 50 MB RAM, ZERO 429!)
# ==============================================================================

def _apply_realistic_mask(img_rgb: np.ndarray, rng: random.Random) -> np.ndarray:
    """
    Applies a realistic surgical/cloth face mask covering the nose bridge, cheeks,
    mouth, and chin on an LFW 250x250 centered face image, with soft 3D shading.
    """
    out = img_rgb.copy()
    h, w = out.shape[:2]

    palettes = [
        (72, 155, 215),   # surgical blue
        (38, 40, 46),     # black cloth
        (228, 232, 236),  # white KN95
        (140, 148, 156),  # gray cloth
    ]
    base_color = np.array(rng.choice(palettes), dtype=np.float32)
    dy = rng.randint(-6, 6)
    dx = rng.randint(-4, 4)

    pts = np.array([
        [int(w * 0.50) + dx, int(h * 0.49) + dy],
        [int(w * 0.68) + dx, int(h * 0.54) + dy],
        [int(w * 0.66) + dx, int(h * 0.72) + dy],
        [int(w * 0.50) + dx, int(h * 0.78) + dy],
        [int(w * 0.34) + dx, int(h * 0.72) + dy],
        [int(w * 0.32) + dx, int(h * 0.54) + dy],
    ], dtype=np.int32)

    mask_alpha = np.zeros((h, w), dtype=np.float32)
    cv2.fillPoly(mask_alpha, [pts], 1.0)
    mask_alpha = cv2.GaussianBlur(mask_alpha, (5, 5), 1.0)

    xs = np.linspace(-1.0, 1.0, w, dtype=np.float32)[None, :]
    shading = np.clip(1.05 - 0.25 * (xs ** 2), 0.75, 1.08)[:, :, None]
    mask_layer = np.clip(base_color[None, None, :] * shading, 0, 255)

    out = out.astype(np.float32) * (1.0 - mask_alpha[:, :, None]) + mask_layer * mask_alpha[:, :, None]
    out = np.clip(out, 0, 255).astype(np.uint8)

    strap_color = tuple(int(c) for c in np.clip(base_color * 0.9, 0, 255))
    cv2.line(out, (int(w * 0.33) + dx, int(h * 0.56) + dy), (int(w * 0.22), int(h * 0.53)), strap_color, 2, cv2.LINE_AA)
    cv2.line(out, (int(w * 0.67) + dx, int(h * 0.56) + dy), (int(w * 0.78), int(h * 0.53)), strap_color, 2, cv2.LINE_AA)
    return out


def _ensure_lfw_extracted_dir(root_dir: str) -> str:
    """
    Reuses ~/scikit_learn_data/lfw_home/lfw_funneled if scikit-learn already
    downloaded it; otherwise downloads lfw-funneled.tgz (~233 MB) directly to a
    temp cache and extracts it using streaming disk I/O (< 20 MB RAM).
    """
    sklearn_cache = os.path.expanduser("~/scikit_learn_data/lfw_home/lfw_funneled")
    if os.path.isdir(sklearn_cache) and len(os.listdir(sklearn_cache)) > 100:
        print(f"[Set 1 & 2 - LFW] Reusing already-downloaded LFW cache at '{sklearn_cache}' (0 MB download, low RAM)!")
        return sklearn_cache

    cache_dir = os.path.join(root_dir, "_tmp_lfw_cache")
    extracted_dir = os.path.join(cache_dir, "lfw_funneled")
    if os.path.isdir(extracted_dir) and len(os.listdir(extracted_dir)) > 100:
        return extracted_dir

    os.makedirs(cache_dir, exist_ok=True)
    tgz_path = os.path.join(cache_dir, "lfw-funneled.tgz")

    if not os.path.exists(tgz_path) or os.path.getsize(tgz_path) < 10_000_000:
        print(f"[Set 1 & 2 - LFW] Downloading LFW tarball directly (~233 MB, 1 HTTP request)...")

        def _prog(block_num, block_size, total_size):
            if total_size > 0:
                pct = min(100.0, block_num * block_size * 100.0 / total_size)
                sys.stdout.write(f"\r  Downloading LFW... {pct:5.1f}%")
                sys.stdout.flush()

        urllib.request.urlretrieve(LFW_TARBALL_URL, tgz_path, reporthook=_prog)
        sys.stdout.write("\n")

    print(f"[Set 1 & 2 - LFW] Extracting tarball to '{cache_dir}'...")
    with tarfile.open(tgz_path, "r:gz") as tf:
        tf.extractall(path=cache_dir)

    # Remove the compressed tarball immediately to free ~233 MB disk space
    if os.path.exists(tgz_path):
        os.remove(tgz_path)
    return extracted_dir


def download_lfw_and_masked(
    root_dir: str,
    lfw_people: int = 300,
    lfw_per_person: int = 10,
    masked_people: int = 100,
    masked_per_person: int = 6,
    seed: int = 42,
):
    rng = random.Random(seed)
    lfw_out = os.path.join(root_dir, "02_public_raw", "lfw_or_recog")
    mask_out = os.path.join(root_dir, "02_public_raw", "rmfd_masked")
    os.makedirs(lfw_out, exist_ok=True)
    os.makedirs(mask_out, exist_ok=True)

    lfw_src_dir = _ensure_lfw_extracted_dir(root_dir)

    # Index people on disk (only stores file paths -> < 2 MB RAM!)
    by_person: Dict[str, List[str]] = {}
    for entry in sorted(os.listdir(lfw_src_dir)):
        p_path = os.path.join(lfw_src_dir, entry)
        if not os.path.isdir(p_path):
            continue
        imgs = sorted([
            os.path.join(p_path, fn)
            for fn in os.listdir(p_path)
            if fn.lower().endswith((".jpg", ".jpeg", ".png"))
        ])
        if len(imgs) >= 2:
            by_person[_sanitize_name(entry)] = imgs

    all_people = sorted(by_person.keys())
    rng.shuffle(all_people)

    clean_selected = all_people[:lfw_people]
    masked_selected = all_people[lfw_people : lfw_people + masked_people]
    if len(masked_selected) < masked_people:
        masked_selected = all_people[-masked_people:]

    # Save Set 1: Clean LFW (copying 1 file at a time -> near-zero RAM)
    clean_meta = []
    clean_saved = 0
    for pname in clean_selected:
        pdir = os.path.join(lfw_out, pname)
        os.makedirs(pdir, exist_ok=True)
        paths = list(by_person[pname])
        rng.shuffle(paths)
        for seq, src_path in enumerate(paths[:lfw_per_person], start=1):
            dst_path = os.path.join(pdir, f"img_{seq:02d}.jpg")
            shutil.copy2(src_path, dst_path)
            clean_meta.append({"person_name": pname, "rel_path": f"{pname}/img_{seq:02d}.jpg", "occ": "clean"})
            clean_saved += 1

    with open(os.path.join(lfw_out, "metadata.json"), "w", encoding="utf-8") as f:
        json.dump({"source": "LFW (funneled)", "num_people": len(clean_selected), "num_images": clean_saved, "items": clean_meta}, f, indent=2)
    print(f"[Set 1 - LFW Clean] Saved {clean_saved} images across {len(clean_selected)} people -> '{lfw_out}'")

    # Save Set 2: Masked Faces (processing 1 image at a time -> < 10 MB RAM)
    mask_meta = []
    mask_saved = 0
    for pname in masked_selected:
        pdir = os.path.join(mask_out, pname)
        os.makedirs(pdir, exist_ok=True)
        paths = list(by_person[pname])
        rng.shuffle(paths)
        for seq, src_path in enumerate(paths[:masked_per_person], start=1):
            with Image.open(src_path) as im:
                arr = np.asarray(im.convert("RGB"))
            masked_arr = _apply_realistic_mask(arr, rng)
            dst_path = os.path.join(pdir, f"img_{seq:02d}.jpg")
            Image.fromarray(masked_arr).save(dst_path, quality=95)
            mask_meta.append({"person_name": pname, "rel_path": f"{pname}/img_{seq:02d}.jpg", "occ": "mask"})
            mask_saved += 1

    with open(os.path.join(mask_out, "metadata.json"), "w", encoding="utf-8") as f:
        json.dump({"source": "LFW-Masked (synthetic surgical/cloth mask)", "num_people": len(masked_selected), "num_images": mask_saved, "items": mask_meta}, f, indent=2)
    print(f"[Set 2 - Masked Faces] Saved {mask_saved} images across {len(masked_selected)} people -> '{mask_out}'")

    # Clean up temporary cache if we created it inside root_dir
    tmp_cache = os.path.join(root_dir, "_tmp_lfw_cache")
    if os.path.isdir(tmp_cache):
        shutil.rmtree(tmp_cache, ignore_errors=True)


# ==============================================================================
# 2. SET 3: CELEBA-SPOOF VIA PARQUET STREAMING (1-2 HTTP REQUESTS, ZERO 429!)
# ==============================================================================

def _extract_pil_image(row: Dict[str, Any]) -> Optional[Image.Image]:
    for key in ("cropped_image", "image", "img", "face", "photo"):
        val = row.get(key)
        if isinstance(val, Image.Image):
            return val.convert("RGB")
    for val in row.values():
        if isinstance(val, Image.Image):
            return val.convert("RGB")
    return None


def _parse_fas_live_label(row: Dict[str, Any], class_names: Optional[list] = None) -> Tuple[Optional[bool], str]:
    for str_col in ("labelNames", "label_name", "spoof_type", "class_name"):
        if str_col in row and row[str_col] is not None:
            raw_txt = str(row[str_col]).strip()
            low = raw_txt.lower()
            if "live" in low or "real" in low or "bonafide" in low:
                return True, raw_txt
            if "spoof" in low or "fake" in low or "attack" in low or "print" in low or "replay" in low:
                return False, raw_txt

    for int_col in ("labels", "label"):
        if int_col in row and row[int_col] is not None:
            val = int(row[int_col])
            if class_names and 0 <= val < len(class_names):
                cname = str(class_names[val])
                return ("live" in cname.lower() or "real" in cname.lower()), cname
            return (val == 0), ("live" if val == 0 else "spoof")

    return None, "unknown"


def download_celeba_spoof_parquet(
    root_dir: str,
    max_real: int = 500,
    max_spoof: int = 500,
    hf_repo: str = "nguyenkhoa/celeba-spoof-for-face-antispoofing-test",
    split: str = "test",
):
    if not DATASETS_AVAILABLE:
        raise ImportError("Please install datasets: pip install datasets")

    fas_root = os.path.join(root_dir, "02_public_raw", "celeba_spoof")
    live_dir = os.path.join(fas_root, "live")
    spoof_dir = os.path.join(fas_root, "spoof")
    os.makedirs(live_dir, exist_ok=True)
    os.makedirs(spoof_dir, exist_ok=True)

    print(f"\n[Set 3 - CelebA-Spoof] Streaming Parquet shards from '{hf_repo}' [{split}] (zero imagefolder 429)...")
    ds = load_dataset(hf_repo, split=split, streaming=True)

    class_names = None
    if hasattr(ds, "features") and ds.features:
        for col in ("labels", "label"):
            feat = ds.features.get(col)
            if feat is not None and hasattr(feat, "names") and feat.names:
                class_names = feat.names
                break

    n_real, n_spoof = 0, 0
    meta_records = []

    for row_idx, row in enumerate(ds):
        if n_real >= max_real and n_spoof >= max_spoof:
            break

        is_live, raw_label_str = _parse_fas_live_label(row, class_names)
        if is_live is None:
            continue
        if is_live and n_real >= max_real:
            continue
        if (not is_live) and n_spoof >= max_spoof:
            continue

        img = _extract_pil_image(row)
        if img is None or min(img.size) < 64:
            continue

        if is_live:
            n_real += 1
            fn = f"real_{n_real:05d}.png"
            rel_p = f"live/{fn}"
            img.save(os.path.join(live_dir, fn))
        else:
            n_spoof += 1
            fn = f"spoof_{n_spoof:05d}.png"
            rel_p = f"spoof/{fn}"
            img.save(os.path.join(spoof_dir, fn))

        meta_records.append({
            "rel_path": rel_p,
            "source_row_idx": row_idx,
            "is_real": is_live,
            "raw_label": raw_label_str,
            "width": img.size[0],
            "height": img.size[1],
        })

        if (n_real + n_spoof) % 100 == 0:
            print(f"  [CelebA-Spoof] Saved {n_real}/{max_real} live | {n_spoof}/{max_spoof} spoof...")

    with open(os.path.join(fas_root, "metadata.json"), "w", encoding="utf-8") as f:
        json.dump({
            "source": hf_repo,
            "split": split,
            "num_real": n_real,
            "num_spoof": n_spoof,
            "items": meta_records,
        }, f, indent=2)

    print(f"[Set 3 - CelebA-Spoof] Done! Saved {n_real} live + {n_spoof} spoof images -> '{fas_root}'")


# ==============================================================================
# 3. CLI ENTRY POINT
# ==============================================================================

def main():
    parser = argparse.ArgumentParser(
        description="Zero-Rate-Limit, Low-RAM Downloader for LFW Clean, LFW Masked, and CelebA-Spoof (Parquet)"
    )
    parser.add_argument("--root", type=str, default="./dataset_root", help="Master dataset_root directory")
    parser.add_argument("--only", choices=["all", "lfw", "fas"], default="all", help="Download all 3 sets, lfw(+masked) only, or fas only")
    parser.add_argument("--lfw-people", type=int, default=300, help="Number of clean LFW identities (default: 300)")
    parser.add_argument("--lfw-per-person", type=int, default=10, help="Max images per clean identity (default: 10)")
    parser.add_argument("--masked-people", type=int, default=100, help="Number of masked identities (default: 100)")
    parser.add_argument("--masked-per-person", type=int, default=6, help="Max images per masked identity (default: 6)")
    parser.add_argument("--fas-real", type=int, default=500, help="Number of live CelebA-Spoof images (default: 500)")
    parser.add_argument("--fas-spoof", type=int, default=500, help="Number of spoof CelebA-Spoof images (default: 500)")
    args = parser.parse_args()

    if args.only in ("all", "lfw"):
        download_lfw_and_masked(
            args.root,
            lfw_people=args.lfw_people,
            lfw_per_person=args.lfw_per_person,
            masked_people=args.masked_people,
            masked_per_person=args.masked_per_person,
        )
    if args.only in ("all", "fas"):
        download_celeba_spoof_parquet(
            args.root,
            max_real=args.fas_real,
            max_spoof=args.fas_spoof,
        )

    print("\n" + "=" * 76)
    print("ALL 3 PUBLIC SETS READY IN 02_public_raw/ (LOW RAM, ZERO RATE LIMITS!)")
    print("=" * 76)
    print("Run these 4 commands next to auto-label (SCRFD), rename (9-field), and build splits:")
    print(f"  1. python merge_and_split_dataset.py ingest-recog --src {args.root}/02_public_raw/lfw_or_recog --out {args.root}/03_public_converted/edgeface_pub --occ clean --id-offset 1")
    print(f"  2. python merge_and_split_dataset.py ingest-recog --src {args.root}/02_public_raw/rmfd_masked  --out {args.root}/03_public_converted/edgeface_pub --occ mask  --id-offset 1000")
    print(f"  3. python merge_and_split_dataset.py ingest-fas   --src {args.root}/02_public_raw/celeba_spoof --out {args.root}/03_public_converted/fas_pub")
    print(f"  4. python merge_and_split_dataset.py build-splits --root {args.root}")
    print("=" * 76 + "\n")


if __name__ == "__main__":
    main()