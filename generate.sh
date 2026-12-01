#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
PY="python3"
if [ -x ".venv/bin/python" ]; then PY=".venv/bin/python"; fi
if [ "$#" -eq 0 ]; then
  "$PY" scripts/generate.py --interactive
else
  "$PY" scripts/generate.py "$@"
fi
