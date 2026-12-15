#!/usr/bin/env bash
# ==============================================================================
# Script 2/3: One-Command Google Colab Fine-Tuning (RepGhostFAS + EdgeFace)
# ==============================================================================
# Upload `dataset_for_colab.zip`, `FR_Python/tool/train_repghostfas.py`,
# `FR_Python/tool/train_edgeface.py`, and this script into your Google Drive folder,
# then run in a Colab GPU cell:
#
#   from google.colab import drive
#   drive.mount('/content/drive')
#   !bash /content/drive/MyDrive/HUST/AI_VXL/FacePipeline_Colab/02_colab_finetune.bash
#
# Override Drive folder if needed:
#   !DRIVE_DIR="/content/drive/MyDrive/FacePipeline_Colab" bash 02_colab_finetune.bash
# ==============================================================================

set -euo pipefail

DRIVE_DIR="${DRIVE_DIR:-/content/drive/MyDrive/HUST/AI_VXL/FacePipeline_Colab}"
WORK_DIR="/content"
OUT_WEIGHTS="${DRIVE_DIR}/weights"

FAS_EPOCHS="${FAS_EPOCHS:-30}"
EF_EPOCHS="${EF_EPOCHS:-15}"
BATCH_SIZE="${BATCH_SIZE:-32}"

echo "======================================================================"
echo "[1/5] Checking GPU & Installing Dependencies (incl. onnxscript)"
echo "======================================================================"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true
pip install -q timm onnx onnxscript onnxruntime opencv-python-headless

echo ""
echo "======================================================================"
echo "[2/5] Copying Scripts & Extracting dataset_for_colab.zip to Colab SSD"
echo "======================================================================"
cp "${DRIVE_DIR}/train_repghostfas.py" "${WORK_DIR}/"
cp "${DRIVE_DIR}/train_edgeface.py"    "${WORK_DIR}/"
rm -rf "${WORK_DIR}/dataset_root"
unzip -q "${DRIVE_DIR}/dataset_for_colab.zip" -d "${WORK_DIR}/"

mkdir -p "${OUT_WEIGHTS}/repghostfas" "${OUT_WEIGHTS}/edgeface"

echo ""
echo "======================================================================"
echo "[3/5] Fine-Tuning RepGhostFAS (${FAS_EPOCHS} epochs, 6-ch dual-scale) -> Saving to Drive"
echo "======================================================================"
python3 "${WORK_DIR}/train_repghostfas.py" \
  --train-manifest "${WORK_DIR}/dataset_root/04_manifests/train_fas.json" \
  --val-manifest   "${WORK_DIR}/dataset_root/04_manifests/val_manifest.json" \
  --out-dir        "${OUT_WEIGHTS}/repghostfas" \
  --epochs         "${FAS_EPOCHS}" \
  --batch-size     "${BATCH_SIZE}" \
  --lr             3e-4 \
  --samples-per-epoch 1800 \
  --local-ratio    0.30 \
  --in-chans       6

echo ""
echo "======================================================================"
echo "[4/5] Fine-Tuning EdgeFace (${EF_EPOCHS} epochs) -> Saving to Drive"
echo "======================================================================"
python3 "${WORK_DIR}/train_edgeface.py" \
  --train-manifest "${WORK_DIR}/dataset_root/04_manifests/train_edgeface.json" \
  --val-manifest   "${WORK_DIR}/dataset_root/04_manifests/val_manifest.json" \
  --out-dir        "${OUT_WEIGHTS}/edgeface" \
  --epochs         "${EF_EPOCHS}" \
  --batch-size     "${BATCH_SIZE}" \
  --lr             8e-5 \
  --samples-per-epoch 1600 \
  --local-ratio    0.30

echo ""
echo "======================================================================"
echo "[5/5] Verifying Exported Weights on Google Drive"
echo "======================================================================"
ls -lh "${OUT_WEIGHTS}/repghostfas/" "${OUT_WEIGHTS}/edgeface/"
echo ""
echo "[Done] Download 'edgeface_finetuned.{pth,onnx}' and 'repghostfas_finetuned.{pth,onnx}'"
echo "       into ./weights/ on your laptop, then run: bash FR_Python/toolPipeline/03_benchmark_and_report.bash all"