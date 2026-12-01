#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
PY="${PYTHON:-python}"
if ! command -v "$PY" >/dev/null 2>&1; then PY="python3"; fi
if [ -x ".venv/bin/python" ]; then PY=".venv/bin/python"; fi
if [ "$#" -eq 0 ]; then
  "$PY" scripts/finetune.py --config configs/finetune_qwen25_7b_24g.json
else
  "$PY" scripts/finetune.py "$@"
fi
