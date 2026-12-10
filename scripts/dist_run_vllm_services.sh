#!/usr/bin/env bash
set -euo pipefail

# Launch distributed vLLM + SimplerEnv rollout workers on dedicated GPUs.
# Example (8-GPU node: GPUs 0-3 for DeepSpeed GRPO training, GPUs 4-7 for vLLM workers):
#   MODEL_ID=/path/to/Qwen2.5-VL-7B-sft-simpler bash scripts/dist_run_vllm_services.sh

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export PYTHONPATH="${REPO_ROOT}/src:${PYTHONPATH:-}"

NUM_PROCESSES="${NUM_PROCESSES:-4}"
GPU_OFFSET="${GPU_OFFSET:-4}"
MODEL_ID="${MODEL_ID:?Please set MODEL_ID to a local checkpoint path or HuggingFace model ID}"
COMM_DIR="${COMM_DIR:-${REPO_ROOT}/.vllm_comm}"
SIMPLER_ENV_NAMES="${SIMPLER_ENV_NAMES:-google_robot_move_near_v0}"
export SIMPLER_ENV_NAMES

mkdir -p "${COMM_DIR}"

pids=()
cleanup() {
    echo "Stopping vLLM worker processes..."
    for pid in "${pids[@]}"; do
        kill "${pid}" 2>/dev/null || true
    done
}
trap cleanup INT TERM

for ((i = GPU_OFFSET; i < GPU_OFFSET + NUM_PROCESSES; i++)); do
    process_idx=$((i - GPU_OFFSET))
    echo "Starting vLLM+SimplerEnv worker ${process_idx} on GPU ${i} (model=${MODEL_ID})"
    CUDA_VISIBLE_DEVICES="${i}" python "${REPO_ROOT}/scripts/run_vllm_service.py" \
        --process_idx "${process_idx}" \
        --model_id "${MODEL_ID}" \
        --comm_dir "${COMM_DIR}" &
    pids+=("$!")
done

wait
