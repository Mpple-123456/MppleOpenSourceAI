#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"

PYTHON="${PYTHON:-python}"
if ! command -v "$PYTHON" >/dev/null 2>&1; then PYTHON="python3"; fi

./setup_env.sh

if [ -f ".venv/bin/activate" ]; then
  # shellcheck disable=SC1091
  source .venv/bin/activate
  PYTHON="python"
fi

PIP_INDEX="${PIP_INDEX:-https://pypi.tuna.tsinghua.edu.cn/simple}"
"$PYTHON" -m pip install --disable-pip-version-check -i "$PIP_INDEX" \
  --timeout 120 --retries 10 \
  -r requirements-finetune.txt
echo "Fine-tuning dependencies ready."
