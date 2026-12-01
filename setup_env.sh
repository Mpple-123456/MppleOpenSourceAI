#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"

PYTHON="${PYTHON:-python}"
if ! command -v "$PYTHON" >/dev/null 2>&1; then
  PYTHON="python3"
fi
if ! command -v "$PYTHON" >/dev/null 2>&1; then
  echo "Python not found. Install Python 3.10+." >&2
  exit 1
fi

# On rented GPU machines the conda "torch" environment already has the correct
# CUDA build. Never replace it with a fresh PyPI torch wheel.
PIP_INDEX="${PIP_INDEX:-https://pypi.tuna.tsinghua.edu.cn/simple}"

if "$PYTHON" -c "import torch" >/dev/null 2>&1; then
  echo "Existing torch found in $PYTHON; skipping venv and torch installation."
  "$PYTHON" -m pip install --disable-pip-version-check -i "$PIP_INDEX" \
    --timeout 120 --retries 10 \
    tokenizers numpy tqdm huggingface_hub zstandard
  echo
  echo "Environment ready in current interpreter."
  exit 0
fi

if [ ! -d ".venv" ]; then
  echo "Creating virtual environment..."
  "$PYTHON" -m venv .venv
fi

# shellcheck disable=SC1091
source .venv/bin/activate
python -m pip install --upgrade pip -i "$PIP_INDEX"
python -m pip install -r requirements.txt -i "$PIP_INDEX" --timeout 120 --retries 10

echo
echo "Environment ready. Activate later with: source .venv/bin/activate"
