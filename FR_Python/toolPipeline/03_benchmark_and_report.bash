#!/usr/bin/env bash
# ==============================================================================
# Script 3/3: Automated Benchmark, Threshold Calibration & Comparison Report
# ==============================================================================
# Runs validation calibration + test evaluation for Baseline and/or Fine-Tuned
# models, and generates a side-by-side `comparison_report.md`.
#
# Usage:
#   bash FR_Python/toolPipeline/03_benchmark_and_report.bash baseline    # Evaluate pretrained baseline only
#   bash FR_Python/toolPipeline/03_benchmark_and_report.bash finetuned   # Evaluate fine-tuned weights only
#   bash FR_Python/toolPipeline/03_benchmark_and_report.bash all         # Run both + build comparison_report.md
# ==============================================================================

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
TOOL_DIR="${SCRIPT_DIR}/../tool"

MODE="${1:-all}"
PYTHON="${PYTHON:-.venv/bin/python3}"
MANIFEST_DIR="./dataset_root/04_manifests"
VAL_MANIFEST="${MANIFEST_DIR}/val_manifest.json"
TEST_MANIFEST="${MANIFEST_DIR}/test_manifest.json"

SCRFD_ONNX="${SCRFD_ONNX:-./weights/scrfd_2.5g_bnkps.onnx}"
EF_ONNX="${EF_ONNX:-./weights/edgeface_finetuned.onnx}"
FAS_CKPT="${FAS_CKPT:-./weights/repghostfas_finetuned.onnx}"

if [[ ! -x "$PYTHON" ]]; then
  PYTHON="python3"
fi

run_baseline() {
  echo "======================================================================"
  echo "[Baseline 1/2] Calibrating Thresholds on Validation Set..."
  echo "======================================================================"
  "$PYTHON" "${TOOL_DIR}/benchmark_pipeline.py" \
    --manifest "$VAL_MANIFEST" \
    --mode calibrate \
    --scrfd-onnx "$SCRFD_ONNX" \
    --save-thresholds ./weights/calibrated_thresholds_baseline.json \
    --report ./val_baseline_report.md

  echo ""
  echo "======================================================================"
  echo "[Baseline 2/2] Evaluating Locked Thresholds on Test Set..."
  echo "======================================================================"
  "$PYTHON" "${TOOL_DIR}/benchmark_pipeline.py" \
    --manifest "$TEST_MANIFEST" \
    --mode evaluate \
    --scrfd-onnx "$SCRFD_ONNX" \
    --load-thresholds ./weights/calibrated_thresholds_baseline.json \
    --report ./test_baseline_report.md
}

run_finetuned() {
  if [[ ! -f "$EF_ONNX" || ! -f "$FAS_CKPT" ]]; then
    echo "[Error] Fine-tuned weights not found!"
    echo "        Expected: $EF_ONNX  and  $FAS_CKPT"
    exit 1
  fi

  echo "======================================================================"
  echo "[Fine-Tuned 1/2] Calibrating Thresholds on Validation Set..."
  echo "======================================================================"
  "$PYTHON" "${TOOL_DIR}/benchmark_pipeline.py" \
    --manifest "$VAL_MANIFEST" \
    --mode calibrate \
    --scrfd-onnx "$SCRFD_ONNX" \
    --edgeface-onnx "$EF_ONNX" \
    --repghostfas-ckpt "$FAS_CKPT" \
    --save-thresholds ./weights/calibrated_thresholds_finetuned.json \
    --report ./val_after_finetune_report.md

  echo ""
  echo "======================================================================"
  echo "[Fine-Tuned 2/2] Evaluating Locked Thresholds on Test Set..."
  echo "======================================================================"
  "$PYTHON" "${TOOL_DIR}/benchmark_pipeline.py" \
    --manifest "$TEST_MANIFEST" \
    --mode evaluate \
    --load-thresholds ./weights/calibrated_thresholds_finetuned.json \
    --scrfd-onnx "$SCRFD_ONNX" \
    --edgeface-onnx "$EF_ONNX" \
    --repghostfas-ckpt "$FAS_CKPT" \
    --report ./test_after_finetune_report.md
}

generate_comparison() {
  if [[ -f "./test_baseline_report.md" && -f "./test_after_finetune_report.md" ]]; then
    echo ""
    echo "======================================================================"
    echo "[Summary] Generating side-by-side comparison_report.md ..."
    echo "======================================================================"
    "$PYTHON" - << 'EOF'
import re
from datetime import datetime

def extract_metrics(path):
    with open(path, "r", encoding="utf-8") as f:
        text = f.read()
    m = {}
    for key, pat in [
        ("End-to-End Enrolled TAR", r"End-to-End Enrolled User Pass Rate \(TAR\)\*\* \| `([^`]+)`"),
        ("End-to-End Impostor Rej", r"End-to-End Impostor Rejection Rate\*\* \| `([^`]+)`"),
        ("End-to-End Spoof Rej",    r"End-to-End Spoof Attack Rejection Rate\*\* \| `([^`]+)`"),
        ("End-to-End Latency",      r"End-to-End Frame Latency \(p50 / p95\)\*\* \| `([^`]+)`"),
        ("FAS BPCER",               r"BPCER \(Real Faces Falsely Rejected\)\*\*: `([^`]+)`"),
        ("FAS Worst-Case APCER",    r"Worst-Case APCER \(Spoofs Accepted\)\*\*: `([^`]+)`"),
        ("FAS ACER",                r"ACER \(Average Classification Error Rate\)\*\*: `([^`]+)`"),
    ]:
        hit = re.search(pat, text)
        m[key] = hit.group(1) if hit else "N/A"
    pipe_row = re.search(r"\| \*\*Pipeline SCRFD Landmarks\*\* \| ([^|]+) \| ([^|]+) \| ([^|]+) \| ([^|]+) \| ([^|]+) \|", text)
    if pipe_row:
        m["EdgeFace Open-Set FNIR"] = pipe_row.group(1).strip()
        m["EdgeFace Open-Set FPIR"] = pipe_row.group(2).strip()
        m["EdgeFace Closed-Set Rank-1"] = pipe_row.group(3).strip()
        m["EdgeFace 1:1 EER"] = pipe_row.group(4).strip()
    return m

base = extract_metrics("test_baseline_report.md")
fine = extract_metrics("test_after_finetune_report.md")

lines = [
    f"# Face Pipeline Benchmark Comparison (Generated {datetime.now().strftime('%Y-%m-%d %H:%M')})",
    "",
    "| Metric | Baseline (Pretrained) | After Fine-Tuning |",
    "| :--- | :---: | :---: |",
]
for k in base:
    lines.append(f"| **{k}** | `{base.get(k, 'N/A')}` | `{fine.get(k, 'N/A')}` |")

lines.extend([
    "",
    "---",
    "- Full Baseline details: `test_baseline_report.md`",
    "- Full Fine-Tuned details: `test_after_finetune_report.md`",
])
with open("comparison_report.md", "w", encoding="utf-8") as f:
    f.write("\n".join(lines) + "\n")
print("[Report] Saved side-by-side summary to ./comparison_report.md")
EOF
  fi
}

case "$MODE" in
  baseline)  run_baseline ;;
  finetuned) run_finetuned; generate_comparison ;;
  all)       run_baseline; run_finetuned; generate_comparison ;;
  *) echo "Usage: $0 {baseline|finetuned|all}"; exit 1 ;;
esac