#!/bin/bash
# Prepare the official Qwen3-VL fine-tuning framework in a separate GPU environment.
# Versions follow qwen-vl-finetune/README.md; the commit is pinned for reproducibility.
set -euo pipefail

QWEN_COMMIT=${QWEN_COMMIT:-96588727e44c78b25ba03ea03b8e12f7e64fd0da}
THIRD_PARTY=${THIRD_PARTY:-$(cd "$(dirname "$0")/../.." && pwd)/third_party}
VENV=${VENV:-${THIRD_PARTY}/.venv-qwen-finetune}

mkdir -p "${THIRD_PARTY}"
if [ ! -d "${THIRD_PARTY}/Qwen3-VL" ]; then
    git clone https://github.com/QwenLM/Qwen3-VL.git "${THIRD_PARTY}/Qwen3-VL"
fi
git -C "${THIRD_PARTY}/Qwen3-VL" fetch --depth 1 origin "${QWEN_COMMIT}"
git -C "${THIRD_PARTY}/Qwen3-VL" checkout "${QWEN_COMMIT}"

uv venv --python 3.12 "${VENV}"
VIRTUAL_ENV="${VENV}" uv pip install \
    torch==2.6.0 torchvision==0.21.0 \
    "transformers>=4.57.0" deepspeed==0.17.1 accelerate==1.7.0 peft==0.17.1 \
    triton==3.2.0 torchcodec==0.2 qwen-vl-utils pillow wandb
VIRTUAL_ENV="${VENV}" uv pip install flash_attn==2.7.4.post1 --no-build-isolation
VIRTUAL_ENV="${VENV}" uv pip install -e "$(cd "$(dirname "$0")/../.." && pwd)" --no-deps

echo "QWEN_VL_FINETUNE_DIR=${THIRD_PARTY}/Qwen3-VL/qwen-vl-finetune"
echo "activate: source ${VENV}/bin/activate"
