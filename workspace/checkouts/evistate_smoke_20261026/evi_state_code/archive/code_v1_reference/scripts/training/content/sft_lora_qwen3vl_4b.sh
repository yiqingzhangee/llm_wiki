#!/bin/bash
# Text-only SFT LoRA on Qwen3-VL-4B through the official qwen-vl-finetune trainer.
set -euo pipefail
REPO=$(cd "$(dirname "$0")/../../.." && pwd)
DATASETS=${DATASETS:-omnirisk_content_sft_train} \
OUTPUT_DIR=${OUTPUT_DIR:-${REPO}/outputs/content/sft_lora_qwen3vl_4b} \
    exec "${REPO}/scripts/posttrain/sft_lora_qwen3vl_4b.sh" "$@"
