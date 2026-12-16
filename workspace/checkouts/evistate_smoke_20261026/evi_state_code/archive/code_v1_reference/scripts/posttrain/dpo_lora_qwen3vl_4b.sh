#!/bin/bash
# DPO LoRA on Qwen3-VL-4B with ms-swift (GPU). Run inside the env from setup_swift.sh.
# If SFT_ADAPTER is set, the official-framework SFT LoRA is merged first and DPO starts from the merged model.
set -euo pipefail

REPO=$(cd "$(dirname "$0")/../.." && pwd)
BASE_MODEL=${BASE_MODEL:-Qwen/Qwen3-VL-4B-Instruct}
DATASET=${DATASET:?set DATASET to the DPO jsonl built by omnirisk.posttrain.dpo_data}
OUTPUT_DIR=${OUTPUT_DIR:-${REPO}/outputs/dpo_lora_qwen3vl_4b}
export NPROC_PER_NODE=${NPROC_PER_NODE:-$(nvidia-smi --list-gpus | wc -l)}

MODEL=${BASE_MODEL}
if [ -n "${SFT_ADAPTER:-}" ]; then
    MODEL=${SFT_MERGED:-${SFT_ADAPTER%/}-merged}
    if [ ! -f "${MODEL}/config.json" ]; then
        python -m omnirisk.posttrain.merge_lora --base "${BASE_MODEL}" --adapter "${SFT_ADAPTER}" --out "${MODEL}"
    fi
fi

DEEPSPEED_ARGS=()
if [ "${NPROC_PER_NODE}" -gt 1 ]; then
    DEEPSPEED_ARGS=(--deepspeed "${DEEPSPEED:-zero2}")
fi

swift rlhf \
    --rlhf_type dpo \
    --model "${MODEL}" \
    --tuner_type lora \
    --dataset "${DATASET}" \
    --split_dataset_ratio "${VAL_RATIO:-0.01}" \
    --torch_dtype bfloat16 \
    --freeze_vit true \
    --target_modules all-linear \
    --lora_rank "${LORA_R:-16}" \
    --lora_alpha "${LORA_ALPHA:-32}" \
    --beta "${BETA:-0.1}" \
    --rpo_alpha "${RPO_ALPHA:-0.1}" \
    --num_train_epochs "${EPOCHS:-1}" \
    --per_device_train_batch_size "${BATCH_SIZE:-1}" \
    --per_device_eval_batch_size "${BATCH_SIZE:-1}" \
    --gradient_accumulation_steps "${GRAD_ACCUM:-16}" \
    --learning_rate "${LR:-5e-6}" \
    --warmup_ratio 0.05 \
    --max_length "${MAX_LENGTH:-8192}" \
    --max_pixels 50176 \
    --gradient_checkpointing true \
    --eval_steps 200 \
    --save_steps 200 \
    --save_total_limit 2 \
    --logging_steps 10 \
    --dataloader_num_workers 4 \
    --dataset_num_proc 4 \
    --output_dir "${OUTPUT_DIR}" \
    "${DEEPSPEED_ARGS[@]}" "$@"
