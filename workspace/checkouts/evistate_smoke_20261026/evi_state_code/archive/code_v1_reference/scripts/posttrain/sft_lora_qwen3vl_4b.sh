#!/bin/bash
# SFT LoRA on Qwen3-VL-4B-Instruct via the official qwen-vl-finetune trainer (GPU, torchrun + DeepSpeed).
# Based on qwen-vl-finetune/scripts/sft_qwen3_4b.sh with --lora_enable True.
set -euo pipefail

REPO=$(cd "$(dirname "$0")/../.." && pwd)
: "${QWEN_VL_FINETUNE_DIR:=${REPO}/third_party/Qwen3-VL/qwen-vl-finetune}"
: "${OMNIRISK_QWEN_DATASETS:=${REPO}/configs/posttrain/datasets.json}"
export QWEN_VL_FINETUNE_DIR OMNIRISK_QWEN_DATASETS

MASTER_ADDR=${MASTER_ADDR:-"127.0.0.1"}
MASTER_PORT=${MASTER_PORT:-$(shuf -i 20001-29999 -n 1)}
NNODES=${NNODES:-1}
NODE_RANK=${NODE_RANK:-0}
NPROC_PER_NODE=${NPROC_PER_NODE:-$(nvidia-smi --list-gpus | wc -l)}

MODEL=${MODEL:-Qwen/Qwen3-VL-4B-Instruct}
DATASETS=${DATASETS:-omnirisk_sft_train}
OUTPUT_DIR=${OUTPUT_DIR:-${REPO}/outputs/sft_lora_qwen3vl_4b}
DEEPSPEED=${DEEPSPEED:-${QWEN_VL_FINETUNE_DIR}/scripts/zero2.json}

LR=${LR:-1e-4}
BATCH_SIZE=${BATCH_SIZE:-2}
GRAD_ACCUM=${GRAD_ACCUM:-8}
EPOCHS=${EPOCHS:-2}
LORA_R=${LORA_R:-64}
LORA_ALPHA=${LORA_ALPHA:-128}
LORA_DROPOUT=${LORA_DROPOUT:-0.05}

cd "${QWEN_VL_FINETUNE_DIR}"
torchrun --nnodes="${NNODES}" --node_rank="${NODE_RANK}" --nproc_per_node="${NPROC_PER_NODE}" \
    --master_addr="${MASTER_ADDR}" --master_port="${MASTER_PORT}" \
    -m omnirisk.posttrain.launch_sft \
    --deepspeed "${DEEPSPEED}" \
    --model_name_or_path "${MODEL}" \
    --dataset_use "${DATASETS}" \
    --data_flatten True \
    --lora_enable True \
    --lora_r "${LORA_R}" \
    --lora_alpha "${LORA_ALPHA}" \
    --lora_dropout "${LORA_DROPOUT}" \
    --bf16 \
    --output_dir "${OUTPUT_DIR}" \
    --num_train_epochs "${EPOCHS}" \
    --per_device_train_batch_size "${BATCH_SIZE}" \
    --gradient_accumulation_steps "${GRAD_ACCUM}" \
    --max_pixels 50176 \
    --min_pixels 784 \
    --eval_strategy "no" \
    --save_strategy "steps" \
    --save_steps 500 \
    --save_total_limit 2 \
    --learning_rate "${LR}" \
    --weight_decay 0 \
    --warmup_ratio 0.03 \
    --max_grad_norm 1 \
    --lr_scheduler_type "cosine" \
    --logging_steps 10 \
    --model_max_length 8192 \
    --gradient_checkpointing True \
    --dataloader_num_workers 4 \
    --run_name "omnirisk-sft-lora-4b" \
    --report_to "${REPORT_TO:-none}"
