#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
PY="${PYTHON:-python}"
if ! command -v "$PY" >/dev/null 2>&1; then PY="python3"; fi
if [ -x ".venv/bin/python" ]; then PY=".venv/bin/python"; fi

PIP_INDEX="${PIP_INDEX:-https://pypi.tuna.tsinghua.edu.cn/simple}"
"$PY" -m pip install --disable-pip-version-check -i "$PIP_INDEX" \
  --timeout 120 --retries 10 beautifulsoup4 requests zstandard

"$PY" scripts/scrape_runoob.py \
  --target-bytes 30MB \
  --shard-bytes 8MB \
  --workers 12 \
  --delay 0.1 \
  --languages cpp,python3,java,go,sql,c,ds

"$PY" scripts/compress_dataset.py \
  --input-dir data/raw/runoob \
  --out-dir data/raw/compressed \
  --prefix runoob \
  --target-bytes 6MB \
  --shard-bytes 4MB \
  --reset

echo "Runoob data ready:"
du -sh data/raw/compressed
