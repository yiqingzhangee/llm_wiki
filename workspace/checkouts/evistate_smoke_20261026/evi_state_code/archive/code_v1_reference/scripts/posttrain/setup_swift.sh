#!/bin/bash
# ms-swift environment for DPO (separate from qwen-vl-finetune: ms-swift needs transformers<5.17).
set -euo pipefail

REPO=$(cd "$(dirname "$0")/../.." && pwd)
VENV=${VENV:-${REPO}/third_party/.venv-swift}

uv venv --python 3.12 "${VENV}"
VIRTUAL_ENV="${VENV}" uv pip install \
    "ms-swift==4.5.3" "transformers>=4.57,<5.17" torch torchvision \
    deepspeed qwen_vl_utils pillow
VIRTUAL_ENV="${VENV}" uv pip install -e "${REPO}" --no-deps

echo "activate: source ${VENV}/bin/activate"
