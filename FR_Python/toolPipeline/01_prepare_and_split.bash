#!/usr/bin/env bash
# ==============================================================================
# Script 1/3: Pre-label New Local Data, Build Disjoint Splits & Package for Colab
# ==============================================================================
# Run on your Ubuntu laptop whenever you add new people into:
#     ./dataset_root/01_local_verified/pXX/
#
# Usage:
#   # Auto split local IDs (25% train / 35% val / 40% test):
#   bash FR_Python/toolPipeline/01_prepare_and_split.bash
#
#   # Open LabelMe to review a specific new person folder (e.g. p03) first:
#   bash FR_Python/toolPipeline/01_prepare_and_split.bash --review p03
#
#   # Specify exact local IDs for train / val / test:
#   bash FR_Python/toolPipeline/01_prepare_and_split.bash --local-train p01,p02 --local-val p03,p04 --local-test p05,p06
# ==============================================================================

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
TOOL_DIR="${SCRIPT_DIR}/../tool"

PYTHON="${PYTHON:-.venv/bin/python3}"
LABELME="${LABELME:-.venv/bin/labelme}"
ROOT_DIR="./dataset_root"
REVIEW_TARGET=""
LOCAL_TRAIN=""
LOCAL_VAL=""
LOCAL_TEST=""
LOCAL_WEIGHT="6.0"
SKIP_ZIP="false"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --root)         ROOT_DIR="$2"; shift 2 ;;
    --review)       REVIEW_TARGET="$2"; shift 2 ;;
    --local-train)  LOCAL_TRAIN="$2"; shift 2 ;;
    --local-val)    LOCAL_VAL="$2"; shift 2 ;;
    --local-test)   LOCAL_TEST="$2"; shift 2 ;;
    --local-weight) LOCAL_WEIGHT="$2"; shift 2 ;;
    --no-zip)       SKIP_ZIP="true"; shift ;;
    *) echo "[Error] Unknown option: $1"; exit 1 ;;
  esac
done

if [[ ! -x "$PYTHON" ]]; then
  PYTHON="python3"
fi

echo "======================================================================"
echo "[1/3] Auto Pre-Labeling new images in ${ROOT_DIR}/01_local_verified ..."
echo "      (Existing verified .json files are automatically preserved!)"
echo "======================================================================"
"$PYTHON" "${TOOL_DIR}/build_ground_truth.py" prelabel --data-dir "${ROOT_DIR}/01_local_verified"

# Optional interactive review in LabelMe
if [[ -n "$REVIEW_TARGET" ]]; then
  TARGET_PATH="${ROOT_DIR}/01_local_verified/${REVIEW_TARGET}"
  if [[ ! -d "$TARGET_PATH" ]]; then
    echo "[Warning] Folder '${TARGET_PATH}' not found; opening entire 01_local_verified/ instead."
    TARGET_PATH="${ROOT_DIR}/01_local_verified"
  fi
  echo ""
  echo "[LabelMe] Opening '${TARGET_PATH}' for visual inspection..."
  echo "          Close the LabelMe window when finished to continue splitting."
  if [[ -x "$LABELME" ]]; then
    "$LABELME" "$TARGET_PATH"
  elif command -v labelme >/dev/null 2>&1; then
    labelme "$TARGET_PATH"
  else
    echo "[Error] 'labelme' not found. Install it with: ${PYTHON} -m pip install labelme"
    exit 1
  fi
fi

echo ""
echo "======================================================================"
echo "[2/3] Merging Local + Public & Building Disjoint Train/Val/Test Splits"
echo "======================================================================"
SPLIT_ARGS=(--root "$ROOT_DIR" --local-weight "$LOCAL_WEIGHT")
[[ -n "$LOCAL_TRAIN" ]] && SPLIT_ARGS+=(--local-train "$LOCAL_TRAIN")
[[ -n "$LOCAL_VAL" ]]   && SPLIT_ARGS+=(--local-val "$LOCAL_VAL")
[[ -n "$LOCAL_TEST" ]]  && SPLIT_ARGS+=(--local-test "$LOCAL_TEST")

"$PYTHON" "${TOOL_DIR}/merge_and_split_dataset.py" build-splits "${SPLIT_ARGS[@]}"

if [[ "$SKIP_ZIP" == "false" ]]; then
  echo "======================================================================"
  echo "[3/3] Packaging lossless dataset_for_colab.zip (Store-only, fast)"
  echo "======================================================================"
  TMP_ZIP="dataset_for_colab.zip.tmp"
  rm -f "$TMP_ZIP"
  zip -r -0 -q "$TMP_ZIP" \
    "${ROOT_DIR}/01_local_verified" \
    "${ROOT_DIR}/03_public_converted" \
    "${ROOT_DIR}/04_manifests"
  mv "$TMP_ZIP" dataset_for_colab.zip
  ls -lh dataset_for_colab.zip
fi

echo ""
echo "[Done] Ready!"
echo "  - Run baseline benchmark : bash FR_Python/toolPipeline/03_benchmark_and_report.bash baseline"
echo "  - Or upload dataset_for_colab.zip to Google Drive & run FR_Python/toolPipeline/02_colab_finetune.bash on Colab."