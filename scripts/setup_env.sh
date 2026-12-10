#!/usr/bin/env bash
set -euo pipefail

# One-shot environment setup for ReasoningVLM (Qwen2.5-VL + vLLM + GRPO + SimplerEnv).
# Usage:
#   bash scripts/setup_env.sh
# Optional overrides:
#   ENV_NAME=reasoning_vlm PYTHON_VERSION=3.10 CUDA_TAG=cu121 SIMPLER_DIR=third_party/SimplerEnv bash scripts/setup_env.sh

ENV_NAME="${ENV_NAME:-reasoning_vlm}"
PYTHON_VERSION="${PYTHON_VERSION:-3.10}"
CUDA_TAG="${CUDA_TAG:-cu121}"
SIMPLER_DIR="${SIMPLER_DIR:-third_party/SimplerEnv}"
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

echo "[1/6] Creating conda environment '${ENV_NAME}' (Python ${PYTHON_VERSION})..."
if ! command -v conda >/dev/null 2>&1; then
    echo "Error: conda not found in PATH. Please install Miniforge/Anaconda first." >&2
    exit 1
fi

eval "$(conda shell.bash hook)"
if conda env list | awk '{print $1}' | grep -qx "${ENV_NAME}"; then
    echo "Conda environment '${ENV_NAME}' already exists; reusing it."
else
    conda create -y -n "${ENV_NAME}" "python=${PYTHON_VERSION}"
fi
conda activate "${ENV_NAME}"

echo "[2/6] Installing PyTorch (${CUDA_TAG})..."
pip install --upgrade pip wheel "setuptools<81"
pip install "torch==2.5.1" "torchvision==0.20.1" \
    --index-url "https://download.pytorch.org/whl/${CUDA_TAG}"

echo "[3/6] Installing core VLM + GRPO + vLLM dependencies..."
pip install -r "${REPO_ROOT}/requirements.txt"

echo "[4/6] Installing FlashAttention-2..."
pip install flash-attn --no-build-isolation

echo "[5/6] Installing SimplerEnv & ManiSkill2_real2sim..."
mkdir -p "${REPO_ROOT}/$(dirname "${SIMPLER_DIR}")"
if [ ! -d "${REPO_ROOT}/${SIMPLER_DIR}" ]; then
    git clone --recurse-submodules https://github.com/simpler-env/SimplerEnv.git "${REPO_ROOT}/${SIMPLER_DIR}"
fi
pip install -e "${REPO_ROOT}/${SIMPLER_DIR}/ManiSkill2_real2sim"
pip install -e "${REPO_ROOT}/${SIMPLER_DIR}"

echo "[6/6] Installing ReasoningVLM package in editable mode..."
pip install --no-deps -e "${REPO_ROOT}"

echo ""
echo "Environment '${ENV_NAME}' is ready."
echo "Activate with: conda activate ${ENV_NAME}"
echo "Verify with:   python -c 'import torch, transformers, trl, vllm, simpler_env, open_r1; print(\"OK\")'"
