#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"

PY="${PYTHON:-python}"
if ! command -v "$PY" >/dev/null 2>&1; then PY="python3"; fi
if [ -x ".venv/bin/python" ]; then PY=".venv/bin/python"; fi

CONFIG="${CONFIG:-configs/finetune_qwen25_3b_16g.json}"
BASE_MODEL="${BASE_MODEL:-/data/coding/models/Qwen2.5-Coder-3B-Instruct}"
OUT_ROOT="${OUT_ROOT:-data/adapters/qwen25-coder-3b-forever}"
CYCLE_STEPS="${CYCLE_STEPS:-300}"
START_ADAPTER="${START_ADAPTER:-}"
MAX_CYCLES="${MAX_CYCLES:-0}"
BASE_SEED="${BASE_SEED:-42}"
export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"

mkdir -p "$OUT_ROOT"
current="$START_ADAPTER"
cycle=0

trap 'echo; echo "Stopping infinite training loop."; exit 0' INT TERM

echo "Infinite training loop"
echo "  config:       $CONFIG"
echo "  base model:   $BASE_MODEL"
echo "  out root:     $OUT_ROOT"
echo "  steps/cycle:  $CYCLE_STEPS"
echo "  start from:   ${current:-scratch}"
echo "按 Ctrl+C 停止（在 tmux 里按 Ctrl+B 再按 D 只是暂时离开）。"

while true; do
  cycle=$((cycle + 1))
  if [ "$MAX_CYCLES" -gt 0 ] && [ "$cycle" -gt "$MAX_CYCLES" ]; then
    echo "Reached MAX_CYCLES=$MAX_CYCLES"
    break
  fi

  stamp="$(date +%Y%m%d-%H%M%S)"
  out_dir="$OUT_ROOT/cycle-$(printf '%03d' "$cycle")-$stamp"
  mkdir -p "$out_dir"
  offset=$(( (cycle * 7919) % 100000 ))
  seed=$((BASE_SEED + cycle))

  args=(
    scripts/finetune.py
    --config "$CONFIG"
    --base-model "$BASE_MODEL"
    --out-dir "$out_dir"
    --steps "$CYCLE_STEPS"
    --skip-examples "$offset"
    --seed "$seed"
  )
  if [ -n "$current" ]; then
    args+=(--resume-adapter "$current")
  fi
  args+=("$@")

  echo
  echo "=== cycle $cycle -> $out_dir ==="
  "$PY" "${args[@]}"

  current="$out_dir"
  echo "cycle $cycle finished; next cycle resumes from $current"
done
