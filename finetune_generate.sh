#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
PY="${PYTHON:-python}"
if ! command -v "$PY" >/dev/null 2>&1; then PY="python3"; fi
if [ -x ".venv/bin/python" ]; then PY=".venv/bin/python"; fi
if [ "$#" -eq 0 ]; then
  "$PY" scripts/inference_finetune.py --adapter-dir data/adapters/qwen25-coder-7b --prompt "Write a Python function to merge two sorted lists."
else
  "$PY" scripts/inference_finetune.py "$@"
fi
