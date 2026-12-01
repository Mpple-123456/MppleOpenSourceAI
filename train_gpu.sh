#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
PY="python3"
if [ -x ".venv/bin/python" ]; then PY=".venv/bin/python"; fi
"$PY" scripts/check_gpu.py
"$PY" scripts/train.py --config configs/model_gpu_24g.json --batch-size 4 --grad-accum 4 --block-size 1024 --dtype auto --device cuda --steps 5000 --eval-every 250 --save-every 500 --log-every 20 "$@"
