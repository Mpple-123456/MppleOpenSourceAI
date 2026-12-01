#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"

./setup_finetune.sh
./finetune.sh \
  --config configs/finetune_qwen25_7b_24g.json \
  --micro-batch 1 \
  --grad-accum 16 \
  --max-seq-len 768 \
  --steps 1000 \
  "$@"
