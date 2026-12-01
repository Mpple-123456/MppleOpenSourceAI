#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"

PY="${PYTHON:-python}"
if ! command -v "$PY" >/dev/null 2>&1; then PY="python3"; fi
if [ -x ".venv/bin/python" ]; then PY=".venv/bin/python"; fi

CONFIG="${CONFIG:-configs/finetune_qwen25_3b_16g.json}"
BASE_MODEL="${BASE_MODEL:-/data/coding/models/Qwen2.5-Coder-3B-Instruct}"
OUT_DIR="${OUT_DIR:-data/adapters/qwen25-coder-3b-infinite}"
START_ADAPTER="${START_ADAPTER:-}"
SAVE_EVERY="${SAVE_EVERY:-200}"
SKIP_EXAMPLES="${SKIP_EXAMPLES:-0}"

export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"

mkdir -p "$OUT_DIR"

args=(
  scripts/finetune.py
  --config "$CONFIG"
  --base-model "$BASE_MODEL"
  --out-dir "$OUT_DIR"
  --infinite
  --save-every "$SAVE_EVERY"
  --skip-examples "$SKIP_EXAMPLES"
)
if [ -n "$START_ADAPTER" ]; then
  args+=(--resume-adapter "$START_ADAPTER")
fi
args+=("$@")

echo "Single-process infinite training"
echo "  config:        $CONFIG"
echo "  base model:    $BASE_MODEL"
echo "  out dir:       $OUT_DIR"
echo "  save every:    $SAVE_EVERY steps"
echo "  start from:    ${START_ADAPTER:-scratch}"
echo "按键盘 Ctrl+C 停止并自动保存当前 adapter。"

"$PY" "${args[@]}"
