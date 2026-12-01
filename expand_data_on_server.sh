#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
PY="${PYTHON:-python}"
if ! command -v "$PY" >/dev/null 2>&1; then PY="python3"; fi
if [ -x ".venv/bin/python" ]; then PY=".venv/bin/python"; fi

PIP_INDEX="${PIP_INDEX:-https://pypi.tuna.tsinghua.edu.cn/simple}"
if ! "$PY" -c "import zstandard" >/dev/null 2>&1; then
  "$PY" -m pip install --disable-pip-version-check -i "$PIP_INDEX" zstandard
fi

"$PY" scripts/generate_full_programs.py \
  --target-bytes 5GB \
  --shard-bytes 128MB

"$PY" scripts/compress_dataset.py \
  --input-dir data/raw/full_programs \
  --out-dir data/raw/compressed \
  --prefix full \
  --target-bytes 2GB \
  --shard-bytes 128MB \
  --reset

echo "Expanded data ready:"
du -sh data/raw/compressed
