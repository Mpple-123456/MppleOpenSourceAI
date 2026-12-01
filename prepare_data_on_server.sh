#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
PY="${PYTHON:-python}"
if ! command -v "$PY" >/dev/null 2>&1; then PY="python3"; fi
if [ -x ".venv/bin/python" ]; then PY=".venv/bin/python"; fi

if ! "$PY" -c "import zstandard" >/dev/null 2>&1; then
  echo "Installing zstandard..."
  "$PY" -m pip install zstandard
fi

"$PY" scripts/synthesize.py --target-bytes 11.5GB --shard-bytes 128MB
"$PY" scripts/compress_dataset.py \
  --input-dir data/raw \
  --out-dir data/raw/compressed \
  --target-bytes 5GB \
  --shard-bytes 128MB \
  --level 1 \
  --window-log 12 \
  --reset

echo "Data ready:"
du -sh data/raw/compressed
