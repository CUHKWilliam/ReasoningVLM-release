#!/usr/bin/env bash
set -euo pipefail

# Multi-step online GRPO training for Qwen2.5-VL on SimplerEnv.
# Start the vLLM workers first in another terminal:
#   MODEL_ID=/path/to/sft_ckpt bash scripts/dist_run_vllm_services.sh
# Then launch training:
#   MODEL_PATH=/path/to/sft_ckpt OUTPUT_DIR=./outputs/grpo_move_near bash scripts/train_vlm_simpler.sh

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export PYTHONPATH="${REPO_ROOT}/src:${PYTHONPATH:-}"
export VLLM_WORKER_MULTIPROC_METHOD="${VLLM_WORKER_MULTIPROC_METHOD:-spawn}"
export NCCL_P2P_DISABLE="${NCCL_P2P_DISABLE:-1}"

TRAIN_GPUS="${TRAIN_GPUS:-0,1,2,3}"
NPROC_PER_NODE="${NPROC_PER_NODE:-4}"
MASTER_ADDR="${MASTER_ADDR:-127.0.0.1}"
MASTER_PORT="${MASTER_PORT:-19429}"

MODEL_PATH="${MODEL_PATH:?Please set MODEL_PATH to a Qwen2.5-VL checkpoint (e.g. SFT warm-start)}"
OUTPUT_DIR="${OUTPUT_DIR:-${REPO_ROOT}/outputs/qwen2.5_vl_7b_grpo_simpler}"
DEEPSPEED_CONFIG="${DEEPSPEED_CONFIG:-${REPO_ROOT}/configs/zero3_offload.json}"
COMM_DIR="${COMM_DIR:-${REPO_ROOT}/.vllm_comm}"
SIMPLER_ENV_NAMES="${SIMPLER_ENV_NAMES:-google_robot_move_near_v0}"
RUN_NAME="${RUN_NAME:-qwen2.5_vl_7b_grpo_simpler}"
WANDB_PROJECT="${WANDB_PROJECT:-reasoning-vlm-simpler}"
DISABLE_WANDB="${DISABLE_WANDB:-false}"

NUM_GENERATIONS="${NUM_GENERATIONS:-8}"
GRAD_ACCUM="${GRAD_ACCUM:-8}"
LEARNING_RATE="${LEARNING_RATE:-4e-6}"
TRY_MAX_NUM="${TRY_MAX_NUM:-5}"

mkdir -p "${OUTPUT_DIR}" "${COMM_DIR}"

CUDA_VISIBLE_DEVICES="${TRAIN_GPUS}" torchrun \
    --nproc_per_node="${NPROC_PER_NODE}" \
    --master_addr="${MASTER_ADDR}" \
    --master_port="${MASTER_PORT}" \
    "${REPO_ROOT}/src/open_r1/grpo_vllm.py" \
    --deepspeed "${DEEPSPEED_CONFIG}" \
    --output_dir "${OUTPUT_DIR}" \
    --model_name_or_path "${MODEL_PATH}" \
    --dataset_name "simpler_online" \
    --env_names "${SIMPLER_ENV_NAMES}" \
    --comm_dir "${COMM_DIR}" \
    --try_max_num "${TRY_MAX_NUM}" \
    --max_prompt_length 2048 \
    --num_generations "${NUM_GENERATIONS}" \
    --max_completion_length 2048 \
    --per_device_train_batch_size 1 \
    --gradient_accumulation_steps "${GRAD_ACCUM}" \
    --logging_steps 1 \
    --bf16 \
    --gradient_checkpointing true \
    --max_pixels 802816 \
    --save_total_limit 2 \
    --num_train_epochs 1 \
    --run_name "${RUN_NAME}" \
    --wandb_project "${WANDB_PROJECT}" \
    --disable_wandb "${DISABLE_WANDB}" \
    --save_strategy steps \
    --save_steps 10 \
    --save_only_model true \
    --attn_implementation flash_attention_2 \
    --lr_scheduler_type "cosine" \
    --learning_rate "${LEARNING_RATE}" \
    --warmup_steps 5 \
    "$@"
