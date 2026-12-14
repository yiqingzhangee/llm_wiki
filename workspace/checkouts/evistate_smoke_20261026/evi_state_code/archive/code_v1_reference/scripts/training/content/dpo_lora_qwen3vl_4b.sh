#!/bin/bash
# Text-only DPO LoRA on Qwen3-VL-4B with ms-swift, starting from the text SFT LoRA.
set -euo pipefail
REPO=$(cd "$(dirname "$0")/../../.." && pwd)
DATASET=${DATASET:-/data/omnirisk/dpo/content/train.jsonl} \
SFT_ADAPTER=${SFT_ADAPTER-${REPO}/outputs/content/sft_lora_qwen3vl_4b} \
OUTPUT_DIR=${OUTPUT_DIR:-${REPO}/outputs/content/dpo_lora_qwen3vl_4b} \
    exec "${REPO}/scripts/posttrain/dpo_lora_qwen3vl_4b.sh" "$@"
