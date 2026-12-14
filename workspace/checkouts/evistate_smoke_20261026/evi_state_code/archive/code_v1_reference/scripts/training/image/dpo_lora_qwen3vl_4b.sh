#!/bin/bash
# Image-only DPO LoRA on Qwen3-VL-4B with ms-swift, starting from the image SFT LoRA.
set -euo pipefail
REPO=$(cd "$(dirname "$0")/../../.." && pwd)
DATASET=${DATASET:-/data/omnirisk/dpo/image/train.jsonl} \
SFT_ADAPTER=${SFT_ADAPTER-${REPO}/outputs/image/sft_lora_qwen3vl_4b} \
OUTPUT_DIR=${OUTPUT_DIR:-${REPO}/outputs/image/dpo_lora_qwen3vl_4b} \
    exec "${REPO}/scripts/posttrain/dpo_lora_qwen3vl_4b.sh" "$@"
