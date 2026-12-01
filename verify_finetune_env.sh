#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
PY="${PYTHON:-python}"
if ! command -v "$PY" >/dev/null 2>&1; then PY="python3"; fi
if [ -x ".venv/bin/python" ]; then PY=".venv/bin/python"; fi
"$PY" scripts/verify_finetune_env.py "$@"
