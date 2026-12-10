#!/usr/bin/env bash
set -euo pipefail

# Evaluation rollout via GRPOTrainer in test mode (no weight updates).
# Usage:
#   MODEL_PATH=/path/to/grpo_ckpt bash scripts/test_vlm_simpler.sh

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export PYTHONPATH="${REPO_ROOT}/src:${PYTHONPATH:-}"
export VLLM_WORKER_MULTIPROC_METHOD="${VLLM_WORKER_MULTIPROC_METHOD:-spawn}"

EVAL_GPUS="${EVAL_GPUS:-0}"
MASTER_ADDR="${MASTER_ADDR:-127.0.0.1}"
MASTER_PORT="${MASTER_PORT:-19439}"

MODEL_PATH="${MODEL_PATH:?Please set MODEL_PATH to the checkpoint to evaluate}"
OUTPUT_DIR="${OUTPUT_DIR:-${REPO_ROOT}/outputs/eval_simpler}"
DEEPSPEED_CONFIG="${DEEPSPEED_CONFIG:-${REPO_ROOT}/configs/zero3_offload.json}"
COMM_DIR="${COMM_DIR:-${REPO_ROOT}/.vllm_comm}"
SIMPLER_ENV_NAMES="${SIMPLER_ENV_NAMES:-google_robot_move_near_v0}"

mkdir -p "${OUTPUT_DIR}" "${COMM_DIR}"

CUDA_VISIBLE_DEVICES="${EVAL_GPUS}" torchrun \
    --nproc_per_node="1" \
    --master_addr="${MASTER_ADDR}" \
    --master_port="${MASTER_PORT}" \
    "${REPO_ROOT}/src/open_r1/grpo_vllm.py" \
    --is_test true \
    --disable_wandb true \
    --deepspeed "${DEEPSPEED_CONFIG}" \
    --output_dir "${OUTPUT_DIR}" \
    --model_name_or_path "${MODEL_PATH}" \
    --dataset_name "simpler_online" \
    --env_names "${SIMPLER_ENV_NAMES}" \
    --comm_dir "${COMM_DIR}" \
    --max_prompt_length 2048 \
    --num_generations 1 \
    --max_completion_length 2048 \
    --per_device_train_batch_size 1 \
    --gradient_accumulation_steps 1 \
    --logging_steps 1 \
    --bf16 \
    --gradient_checkpointing true \
    --max_pixels 802816 \
    --num_train_epochs 1 \
    --attn_implementation flash_attention_2 \
    "$@"
