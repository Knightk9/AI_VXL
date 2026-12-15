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
import io
import sys
import json
import time
import hashlib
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
    from huggingface_hub import HfApi, HfFileSystem
    import pyarrow.parquet as pq
    HF_PARQUET_AVAILABLE = True
except ImportError:
    HF_PARQUET_AVAILABLE = False

if not os.environ.get("HF_TOKEN") and os.path.exists("huggingFace_token.txt"):
    with open("huggingFace_token.txt", "r", encoding="utf-8") as _tf:
        _tok = _tf.read().strip()
        if _tok:
            os.environ["HF_TOKEN"] = _tok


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

def download_celeba_spoof_fullframe(
    root_dir: str,
    train_real: int = 400,
    train_spoof: int = 400,
    val_real: int = 80,
    val_spoof: int = 80,
    test_real: int = 120,
    test_spoof: int = 120,
    hf_repo: str = "Ar4ikov/celebA_spoof",
):
    """
    Streams genuine full-frame CelebA-Spoof images (`Filepath`, `Bbox`, `Class`) directly
    from `Ar4ikov/celebA_spoof` Parquet row groups via `HfFileSystem` + `pyarrow.parquet`,
    keeping official identity-disjoint `train/`, `val/`, and `test/` splits while enforcing
    `min(W, H) >= 160` and face bbox <= 78% of frame so 2.7x FAS context and SCRFD both work.
    """
    if not HF_PARQUET_AVAILABLE:
        raise ImportError("Please install huggingface_hub and pyarrow: pip install huggingface_hub pyarrow")

    fas_root = os.path.join(root_dir, "02_public_raw", "celeba_spoof")
    os.makedirs(fas_root, exist_ok=True)

    token = os.environ.get("HF_TOKEN")
    api = HfApi(token=token)
    fs = HfFileSystem(token=token)

    print(f"\n[Set 3 - CelebA-Spoof Full-Frame] Listing Parquet shards in '{hf_repo}'...")
    all_files = sorted(f for f in api.list_repo_files(hf_repo, repo_type="dataset") if f.endswith(".parquet"))
    split_shards = {
        "train": [f for f in all_files if "data/train-" in f],
        "val": [f for f in all_files if "data/valid-" in f],
        "test": [f for f in all_files if "data/test-" in f],
    }

    split_plan = [
        ("train", train_real, train_spoof, 18, 36),
        ("val", val_real, val_spoof, 5, 24),
        ("test", test_real, test_spoof, 6, 28),
    ]

    meta_records = []
    totals = {}
    rng = random.Random(42)

    for split_name, max_r, max_s, target_shards, per_shard_cap in split_plan:
        live_dir = os.path.join(fas_root, split_name, "live")
        spoof_dir = os.path.join(fas_root, split_name, "spoof")
        os.makedirs(live_dir, exist_ok=True)
        os.makedirs(spoof_dir, exist_ok=True)

        existing_live = sorted(fn for fn in os.listdir(live_dir) if fn.lower().endswith((".jpg", ".jpeg", ".png")))
        existing_spoof = sorted(fn for fn in os.listdir(spoof_dir) if fn.lower().endswith((".jpg", ".jpeg", ".png")))
        if len(existing_live) >= max_r and len(existing_spoof) >= max_s:
            print(f"  [CelebA-Spoof {split_name}] Already complete on disk ({len(existing_live)} live + {len(existing_spoof)} spoof) — skipping.")
            totals[split_name] = {"live": len(existing_live), "spoof": len(existing_spoof)}
            continue

        # Clean any partial split so spaced sampling stays uniform across shards
        for fn in existing_live:
            os.remove(os.path.join(live_dir, fn))
        for fn in existing_spoof:
            os.remove(os.path.join(spoof_dir, fn))

        n_real, n_spoof = 0, 0
        all_split_shards = split_shards[split_name]
        if len(all_split_shards) > target_shards:
            spaced_idx = sorted(set(
                int(round(x)) for x in np.linspace(0, len(all_split_shards) - 1, target_shards)
            ))
            # Append remaining shards as fallback only if spaced pass doesn't reach max_r/max_s
            remaining_idx = [idx for idx in range(len(all_split_shards)) if idx not in spaced_idx]
            rng.shuffle(remaining_idx)
            ordered_shards = [all_split_shards[idx] for idx in (spaced_idx + remaining_idx)]
        else:
            ordered_shards = list(all_split_shards)

        print(
            f"  [CelebA-Spoof {split_name}] Target: {max_r} live + {max_s} spoof "
            f"(multi-shard spaced sampling across {min(len(ordered_shards), target_shards)}/{len(all_split_shards)} shards, cap={per_shard_cap}/class/shard)..."
        )

        for shard_pos, shard in enumerate(ordered_shards):
            if n_real >= max_r and n_spoof >= max_s:
                break
            shard_r, shard_s = 0, 0
            # Relax per-shard cap only if we enter fallback shards
            eff_cap = per_shard_cap if shard_pos < target_shards else max(max_r, max_s)

            hf_path = f"datasets/{hf_repo}/{shard}"
            for attempt in range(1, 4):
                try:
                    with fs.open(hf_path, "rb") as f:
                        pf = pq.ParquetFile(f)
                        num_rgs = pf.metadata.num_row_groups
                        rg_order = list(range(num_rgs))
                        rng.shuffle(rg_order)
                        # Inspect at most 2 random row groups per shard on the main pass, 3 on fallback
                        rg_limit = 2 if shard_pos < target_shards else 3
                        if len(rg_order) > rg_limit:
                            rg_order = rg_order[:rg_limit]

                        for rg_idx in rg_order:
                            if (n_real >= max_r and n_spoof >= max_s) or (shard_r >= eff_cap and shard_s >= eff_cap):
                                break
                            need_live = (n_real < max_r) and (shard_r < eff_cap)
                            need_spoof = (n_spoof < max_s) and (shard_s < eff_cap)

                            # Read tiny metadata columns first so we never download image bytes unnecessarily
                            rg_meta = pf.read_row_group(rg_idx, columns=["Class", "Bbox"])
                            cls_list = rg_meta["Class"].to_pylist()
                            bbox_list = rg_meta["Bbox"].to_pylist()

                            want_indices = []
                            for i, (cls_val, bbox) in enumerate(zip(cls_list, bbox_list)):
                                c_low = str(cls_val).strip().lower()
                                if c_low == "live" and not need_live:
                                    continue
                                if c_low != "live" and not need_spoof:
                                    continue
                                if not bbox or len(bbox) != 4:
                                    continue
                                want_indices.append(i)

                            if not want_indices:
                                continue
                            rng.shuffle(want_indices)

                            rg_full = pf.read_row_group(rg_idx, columns=["Filepath", "Bbox", "Class"])
                            fp_list = rg_full["Filepath"].to_pylist()

                            for i in want_indices:
                                if (n_real >= max_r and n_spoof >= max_s) or (shard_r >= eff_cap and shard_s >= eff_cap):
                                    break
                                c_low = str(cls_list[i]).strip().lower()
                                is_live = (c_low == "live")
                                if is_live and (n_real >= max_r or shard_r >= eff_cap):
                                    continue
                                if (not is_live) and (n_spoof >= max_s or shard_s >= eff_cap):
                                    continue

                                item = fp_list[i]
                                raw_bytes = item.get("bytes") if isinstance(item, dict) else None
                                if not raw_bytes:
                                    continue
                                try:
                                    with Image.open(io.BytesIO(raw_bytes)) as im:
                                        img = im.convert("RGB")
                                except Exception:
                                    continue

                                w, h = img.size
                                if min(w, h) < 160:
                                    continue
                                x1, y1, x2, y2 = bbox_list[i]
                                bw, bh = float(x2 - x1), float(y2 - y1)
                                if bw <= 20 or bh <= 20 or (bw / w) > 0.78 or (bh / h) > 0.78:
                                    continue

                                if is_live:
                                    n_real += 1
                                    shard_r += 1
                                    fn = f"real_{n_real:05d}.jpg"
                                    rel_p = f"{split_name}/live/{fn}"
                                    img.save(os.path.join(live_dir, fn), quality=95)
                                else:
                                    n_spoof += 1
                                    shard_s += 1
                                    fn = f"spoof_{n_spoof:05d}.jpg"
                                    rel_p = f"{split_name}/spoof/{fn}"
                                    img.save(os.path.join(spoof_dir, fn), quality=95)

                                meta_records.append({
                                    "rel_path": rel_p,
                                    "split": split_name,
                                    "is_real": is_live,
                                    "class": c_low,
                                    "width": w,
                                    "height": h,
                                    "shard": os.path.basename(shard),
                                })
                    break
                except Exception as exc:
                    if attempt < 3:
                        wait_s = 5 * attempt
                        print(f"    [WARN] {os.path.basename(shard)} attempt {attempt}/3 failed ({type(exc).__name__}); retrying in {wait_s}s...")
                        time.sleep(wait_s)
                    else:
                        print(f"    [WARN] Skipping {os.path.basename(shard)} after 3 failures: {exc}")

            if (shard_r + shard_s) > 0:
                print(
                    f"    [{split_name}] {os.path.basename(shard)} (+{shard_r}L/+{shard_s}S): "
                    f"total {n_real}/{max_r} live | {n_spoof}/{max_s} spoof"
                )

        totals[split_name] = {"live": n_real, "spoof": n_spoof}

    with open(os.path.join(fas_root, "metadata.json"), "w", encoding="utf-8") as f:
        json.dump({
            "source": hf_repo,
            "splits": totals,
            "num_items": len(meta_records),
            "items": meta_records,
        }, f, indent=2)

    print(f"[Set 3 - CelebA-Spoof Full-Frame] Done! Totals: {totals} -> '{fas_root}'")


def _next_numbered_index(folder: str, prefix: str) -> int:
    best = 0
    if not os.path.isdir(folder):
        return 1
    for fn in os.listdir(folder):
        m = re.match(rf"^{re.escape(prefix)}(\d+)\.(?:jpg|jpeg|png)$", fn.lower())
        if m:
            best = max(best, int(m.group(1)))
    return best + 1


def _img_tiny_vec(img: Image.Image) -> np.ndarray:
    arr = np.asarray(img.resize((16, 16), Image.BILINEAR), dtype=np.float32).reshape(-1)
    norm = float(np.linalg.norm(arr))
    return arr / (norm + 1e-6)


def mine_hard_celeba_spoof_train_val(
    root_dir: str,
    add_train_spoof: int = 180,
    add_train_live: int = 180,
    add_val_spoof: int = 35,
    add_val_live: int = 35,
    hf_repo: str = "Ar4ikov/celebA_spoof",
):
    """
    Appends authentic VGA (480x640 / 640x480) and high-saturation (HSV S >= 90) spoofs
    plus matched live faces ONLY into `celeba_spoof/train` and `celeba_spoof/val` (never touches `test`).
    Uses perceptual 16x16 cosine < 0.96 dedup to avoid near-duplicate video frames.
    """
    if not HF_PARQUET_AVAILABLE:
        raise ImportError("Please install huggingface_hub and pyarrow: pip install huggingface_hub pyarrow")

    fas_root = os.path.join(root_dir, "02_public_raw", "celeba_spoof")
    token = os.environ.get("HF_TOKEN")
    api = HfApi(token=token)
    fs = HfFileSystem(token=token)

    meta_path = os.path.join(fas_root, "metadata.json")
    existing_items = []
    if os.path.exists(meta_path):
        try:
            with open(meta_path, "r", encoding="utf-8") as f:
                existing_items = json.load(f).get("items", [])
        except Exception:
            existing_items = []

    print(f"\n[Mine Hard FAS] Listing train/valid Parquet shards in '{hf_repo}' (`test/` untouched)...")
    all_files = sorted(f for f in api.list_repo_files(hf_repo, repo_type="dataset") if f.endswith(".parquet"))
    split_shards = {
        "train": [f for f in all_files if "data/train-" in f],
        "val": [f for f in all_files if "data/valid-" in f],
    }

    rng = random.Random(1337)
    plan = [
        ("train", add_train_live, add_train_spoof, 18, 25),
        ("val", add_val_live, add_val_spoof, 9, 8),
    ]

    for split_name, target_l, target_s, target_shards, per_shard_cap in plan:
        live_dir = os.path.join(fas_root, split_name, "live")
        spoof_dir = os.path.join(fas_root, split_name, "spoof")
        os.makedirs(live_dir, exist_ok=True)
        os.makedirs(spoof_dir, exist_ok=True)

        # Seed dedup banks from existing split files
        live_vecs: List[np.ndarray] = []
        spoof_vecs: List[np.ndarray] = []
        for d_path, vec_bank in ((live_dir, live_vecs), (spoof_dir, spoof_vecs)):
            for fn in sorted(os.listdir(d_path)):
                if not fn.lower().endswith((".jpg", ".jpeg", ".png")):
                    continue
                try:
                    with Image.open(os.path.join(d_path, fn)) as im:
                        vec_bank.append(_img_tiny_vec(im.convert("RGB")))
                except Exception:
                    pass

        next_l = _next_numbered_index(live_dir, "real_")
        next_s = _next_numbered_index(spoof_dir, "spoof_")
        added_l, added_s = 0, 0

        all_split_shards = split_shards[split_name]
        if len(all_split_shards) > target_shards:
            spaced_idx = sorted(set(
                int(round(x)) for x in np.linspace(0, len(all_split_shards) - 1, target_shards)
            ))
            remaining_idx = [idx for idx in range(len(all_split_shards)) if idx not in spaced_idx]
            rng.shuffle(remaining_idx)
            ordered_shards = [all_split_shards[idx] for idx in (spaced_idx + remaining_idx)]
        else:
            ordered_shards = list(all_split_shards)
            rng.shuffle(ordered_shards)

        print(
            f"  [Mine {split_name}] Existing: {len(live_vecs)}L + {len(spoof_vecs)}S | "
            f"Mining +{target_l}L / +{target_s} hard-S across {len(ordered_shards)} shards (dedup cos<0.96)..."
        )

        for shard_pos, shard in enumerate(ordered_shards):
            if added_l >= target_l and added_s >= target_s:
                break
            shard_l, shard_s = 0, 0
            eff_cap = per_shard_cap if shard_pos < len(all_split_shards) else max(target_l, target_s)
            hf_path = f"datasets/{hf_repo}/{shard}"

            for attempt in range(1, 4):
                try:
                    with fs.open(hf_path, "rb") as f:
                        pf = pq.ParquetFile(f)
                        rg_order = list(range(pf.metadata.num_row_groups))
                        rng.shuffle(rg_order)
                        rg_order = rg_order[:8]

                        for rg_idx in rg_order:
                            if (added_l >= target_l and added_s >= target_s) or (shard_l >= eff_cap and shard_s >= eff_cap):
                                break
                            need_l = (added_l < target_l) and (shard_l < eff_cap)
                            need_s = (added_s < target_s) and (shard_s < eff_cap)

                            rg_meta = pf.read_row_group(rg_idx, columns=["Class", "Bbox"])
                            cls_list = rg_meta["Class"].to_pylist()
                            bbox_list = rg_meta["Bbox"].to_pylist()

                            want_indices = []
                            for i, (cls_val, bbox) in enumerate(zip(cls_list, bbox_list)):
                                c_low = str(cls_val).strip().lower()
                                if c_low == "live" and not need_l:
                                    continue
                                if c_low != "live" and not need_s:
                                    continue
                                if not bbox or len(bbox) != 4:
                                    continue
                                want_indices.append(i)
                            if not want_indices:
                                continue
                            rng.shuffle(want_indices)

                            rg_full = pf.read_row_group(rg_idx, columns=["Filepath", "Bbox", "Class"])
                            fp_list = rg_full["Filepath"].to_pylist()

                            for i in want_indices:
                                if (added_l >= target_l and added_s >= target_s) or (shard_l >= eff_cap and shard_s >= eff_cap):
                                    break
                                c_low = str(cls_list[i]).strip().lower()
                                is_live = (c_low == "live")
                                if is_live and (added_l >= target_l or shard_l >= eff_cap):
                                    continue
                                if (not is_live) and (added_s >= target_s or shard_s >= eff_cap):
                                    continue

                                item = fp_list[i]
                                raw_bytes = item.get("bytes") if isinstance(item, dict) else None
                                if not raw_bytes:
                                    continue
                                try:
                                    with Image.open(io.BytesIO(raw_bytes)) as im:
                                        img = im.convert("RGB")
                                except Exception:
                                    continue

                                w, h = img.size
                                if min(w, h) < 160:
                                    continue
                                x1, y1, x2, y2 = bbox_list[i]
                                bw, bh = float(x2 - x1), float(y2 - y1)
                                if bw <= 20 or bh <= 20 or (bw / w) > 0.78 or (bh / h) > 0.78:
                                    continue

                                if not is_live:
                                    is_vga = (w, h) in ((480, 640), (640, 480))
                                    sat = float(cv2.cvtColor(np.asarray(img), cv2.COLOR_RGB2HSV)[:, :, 1].mean())
                                    if (not is_vga) and (sat < 90.0):
                                        continue

                                vec = _img_tiny_vec(img)
                                bank = live_vecs if is_live else spoof_vecs
                                if bank:
                                    max_sim = float(np.max(np.dot(np.asarray(bank), vec)))
                                    if max_sim >= 0.96:
                                        continue

                                bank.append(vec)
                                if is_live:
                                    fn = f"real_{next_l:05d}.jpg"
                                    next_l += 1
                                    added_l += 1
                                    shard_l += 1
                                    rel_p = f"{split_name}/live/{fn}"
                                    img.save(os.path.join(live_dir, fn), quality=95)
                                else:
                                    fn = f"spoof_{next_s:05d}.jpg"
                                    next_s += 1
                                    added_s += 1
                                    shard_s += 1
                                    rel_p = f"{split_name}/spoof/{fn}"
                                    img.save(os.path.join(spoof_dir, fn), quality=95)

                                existing_items.append({
                                    "rel_path": rel_p,
                                    "split": split_name,
                                    "is_real": is_live,
                                    "class": c_low,
                                    "width": w,
                                    "height": h,
                                    "shard": os.path.basename(shard),
                                    "hard_mined": True,
                                })
                    break
                except Exception as exc:
                    if attempt < 3:
                        wait_s = 5 * attempt
                        print(f"    [WARN] {os.path.basename(shard)} attempt {attempt}/3 failed ({type(exc).__name__}); retrying in {wait_s}s...")
                        time.sleep(wait_s)
                    else:
                        print(f"    [WARN] Skipping {os.path.basename(shard)} after 3 failures: {exc}")

            if (shard_l + shard_s) > 0:
                print(
                    f"    [Mine {split_name}] {os.path.basename(shard)} (+{shard_l}L/+{shard_s}S): "
                    f"added {added_l}/{target_l} live | {added_s}/{target_s} hard spoof"
                )

    totals = {}
    for sp in ("train", "val", "test"):
        ld = os.path.join(fas_root, sp, "live")
        sd = os.path.join(fas_root, sp, "spoof")
        totals[sp] = {
            "live": len([f for f in os.listdir(ld) if f.lower().endswith((".jpg", ".jpeg", ".png"))]) if os.path.isdir(ld) else 0,
            "spoof": len([f for f in os.listdir(sd) if f.lower().endswith((".jpg", ".jpeg", ".png"))]) if os.path.isdir(sd) else 0,
        }

    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump({
            "source": hf_repo,
            "splits": totals,
            "num_items": len(existing_items),
            "items": existing_items,
        }, f, indent=2)
    print(f"[Mine Hard FAS] Done! Updated totals (`test` untouched): {totals}")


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
    parser.add_argument("--fas-real", type=int, default=400, help="Number of live train CelebA-Spoof images (default: 400)")
    parser.add_argument("--fas-spoof", type=int, default=400, help="Number of spoof train CelebA-Spoof images (default: 400)")
    parser.add_argument("--mine-hard-fas", action="store_true", help="Append VGA + high-saturation hard spoofs & matched lives to train/val only")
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
        if args.mine_hard_fas and os.path.isdir(os.path.join(args.root, "02_public_raw", "celeba_spoof", "test", "spoof")):
            mine_hard_celeba_spoof_train_val(args.root)
        else:
            download_celeba_spoof_fullframe(
                args.root,
                train_real=args.fas_real,
                train_spoof=args.fas_spoof,
                val_real=max(100, args.fas_real // 5),
                val_spoof=max(100, args.fas_spoof // 5),
                test_real=max(120, (args.fas_real * 3) // 10),
                test_spoof=max(120, (args.fas_spoof * 3) // 10),
            )
            if args.mine_hard_fas:
                mine_hard_celeba_spoof_train_val(args.root)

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