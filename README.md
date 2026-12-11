# ReasoningVLM: Multi-Step Online GRPO for Robotic Manipulation

Multi-step online **GRPO (Group Relative Policy Optimization)** framework for training **Qwen2.5-VL** to perform geometric chain-of-thought reasoning (`<think>...</think>`) and output **10-DoF end-effector target actions** (`ACTION: np.array([...])`) evaluated online inside **SimplerEnv (ManiSkill2 / SAPIEN)**.

## Overview

Instead of predicting low-level high-frequency joint torques directly, the VLM operates in a closed-loop multi-turn reasoning cycle:

1. **Scene Prompting (`src/open_r1/reward_simpler.py`)**: Extracts 3D object poses, bounding dimensions, principal axes, and current gripper frame from SimplerEnv and pairs them with the current RGB observation.
2. **Reasoning & Action Prediction**: Qwen2.5-VL generates `<think>...</think><answer>...</answer>` containing a standalone line:
   ```text
   ACTION: np.array([x, y, z, long_x, long_y, long_z, binormal_x, binormal_y, binormal_z, gripper_0_or_1])
   ```
   - `[:3]`: Target gripper 3D position in robot base frame
   - `[3:6]`: Target gripper longitudinal (approach) axis
   - `[6:9]`: Target gripper lateral/binormal (opening/closing) axis
   - `[9]`: Gripper command (`0` = open, `1` = close)
3. **Closed-Loop Execution & Reward**: `calculate_delta_action()` tracks each 10-DoF target for up to 50 simulation steps via bounded 7-DoF `delta_action`. After each turn, the updated RGB image and geometric state are fed back into the conversation for up to `try_max_num` turns.
4. **Online GRPO Update (`src/open_r1/trainer/grpo_trainer_vllm.py`)**: Rollouts run via dedicated **vLLM + SimplerEnv** worker GPUs (`scripts/run_vllm_service.py`), while training GPUs compute masked multi-turn GRPO policy gradients with DeepSpeed ZeRO-3 CPU offload and sync updated weights back to vLLM.

## Repository Structure

```text
ReasoningVLM/
├── configs/
│   ├── zero3_offload.json          # DeepSpeed ZeRO-3 + CPU offload config for 7B VLM GRPO
│   ├── zero3.yaml / zero2.yaml / ddp.yaml
├── scripts/
│   ├── setup_env.sh                # One-shot Conda + PyTorch + vLLM + SimplerEnv setup
│   ├── generate_sft_data.py        # Stage 1: Teacher trajectory generator (Qwen2.5-VL + DeepSeek) for SFT
│   ├── train_sft_simpler.sh        # Stage 2: Multi-GPU DeepSpeed SFT warm-start launcher
│   ├── dist_run_vllm_services.sh   # Stage 3a: Launch distributed vLLM + SimplerEnv rollout workers
│   ├── run_vllm_service.py         # Single worker process (vLLM generation + SimplerEnv env)
│   ├── train_vlm_simpler.sh        # Stage 3b: Multi-GPU DeepSpeed online GRPO training launcher
│   ├── test_vlm_simpler.sh         # Multi-turn evaluation via GRPOTrainer (--is_test true)
│   └── eval_single_scene.py        # Standalone single-GPU vLLM evaluation on SimplerEnv
├── src/open_r1/
│   ├── sft_vlm.py                  # Stage 2 multi-turn Qwen2.5-VL SFT trainer (assistant-only loss)
│   ├── grpo_vllm.py                # Stage 3 main GRPO training/eval entry point
│   ├── reward_simpler.py           # SimplerEnv prompt builder, 10D->7D controller, reward
│   └── trainer/
│       ├── grpo_trainer_vllm.py    # Multi-step online Qwen2VLGRPOTrainer
│       └── utils.py                # Tensor padding and DeepSpeed hook helpers
├── requirements.txt
├── setup.py
└── .env.example
```

## Environment Setup

### Hardware & System Prerequisites
- **Linux** with NVIDIA GPUs (recommended: **8× 80GB GPUs** for 4 training + 4 vLLM worker GPUs on `Qwen2.5-VL-7B`; smaller setups can adjust `TRAIN_GPUS`, `NPROC_PER_NODE`, `GPU_OFFSET`, and `NUM_PROCESSES`).
- **CUDA 12.1+** toolkit and working **Vulkan / EGL** drivers (required by SAPIEN / ManiSkill2 headless rendering).
- **Conda / Miniforge** installed.

### One-Shot Installation

```bash
bash scripts/setup_env.sh
conda activate reasoning_vlm
```

You can override defaults if needed:
```bash
ENV_NAME=reasoning_vlm CUDA_TAG=cu121 bash scripts/setup_env.sh
```

### Manual Installation (Step-by-Step)

```bash
conda create -y -n reasoning_vlm python=3.10
conda activate reasoning_vlm

# 1. PyTorch (CUDA 12.1)
pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu121

# 2. Core VLM / GRPO / vLLM dependencies
pip install -r requirements.txt
pip install flash-attn --no-build-isolation

# 3. SimplerEnv + ManiSkill2_real2sim
git clone --recurse-submodules https://github.com/simpler-env/SimplerEnv.git third_party/SimplerEnv
pip install -e third_party/SimplerEnv/ManiSkill2_real2sim
pip install -e third_party/SimplerEnv

# 4. Install this package in editable mode
pip install --no-deps -e .
```

### Verify Environment

```bash
python -c "import torch, transformers, trl, vllm, simpler_env, open_r1; print('CUDA:', torch.cuda.is_available(), 'OK')"
```

## Usage

### 1. Stage 1 — Generate SFT Warm-Start Data

Configure teacher API keys from `.env.example` (uses Qwen2.5-VL for scene description + DeepSeek for geometric `<think>` / `ACTION: np.array([...])` trajectory generation in SimplerEnv):
```bash
export DASHSCOPE_API_KEY="your_key"
export DEEPSEEK_API_KEY="your_key"

python scripts/generate_sft_data.py \
    --env google_robot_pick_coke_can \
    --num_episodes 20 \
    --save_dir ./outputs/sft_data
```

Each rollout is saved to `./outputs/sft_data/<ep_idx>.json` (multi-turn `system` / `user` / `assistant` messages) with corresponding RGB frames under `./outputs/sft_data/img/`.

Alternatively, you can synthesize **physics-verified successful multi-turn geometric CoT rollouts** directly inside SimplerEnv without external API keys (filtering strictly to `done=True` grasps with perpendicular SVD gripper `binormal` alignment):
```bash
python scripts/collect_simpler_sft_rollouts.py \
    --save_dir ./outputs/sft_data \
    --target_episodes 16 \
    --start_seed 100 \
    --max_seed 119
```

### 2. Stage 2 — Multi-Turn SFT Warm-Start Training

Fine-tune `Qwen2.5-VL-7B-Instruct` on the generated multi-turn trajectories with assistant-only cross-entropy loss (`src/open_r1/sft_vlm.py`), so the policy reliably outputs `<think>...</think><answer>...ACTION: np.array([...])...</answer>` before online RL:

```bash
MODEL_PATH=Qwen/Qwen2.5-VL-7B-Instruct \
DATA_DIR=./outputs/sft_data \
OUTPUT_DIR=./outputs/qwen2.5_vl_7b_sft_simpler \
TRAIN_GPUS=0,1,2,3 NPROC_PER_NODE=4 \
bash scripts/train_sft_simpler.sh
```

Common SFT overrides: `LEARNING_RATE=1e-5`, `NUM_EPOCHS=3`, `GRAD_ACCUM=4`, `MAX_LENGTH=4096`, `ATTN_IMPL=sdpa` (if `flash_attention_2` is unavailable). For single-GPU LoRA SFT with automatic `merge_and_unload()` export to a standalone vLLM-compatible checkpoint, pass `--use_lora true --lora_r 16 --lora_alpha 32 --learning_rate 8e-5 --num_train_epochs 4` to `src/open_r1/sft_vlm.py`.

### 3. Stage 3 — Multi-Step Online GRPO Training (Recommended 8-GPU Split)

Start from the Stage-2 SFT checkpoint (`./outputs/qwen2.5_vl_7b_sft_simpler`).

In **Terminal 1**, start the distributed vLLM + SimplerEnv rollout workers (default: GPUs `4,5,6,7`, 4 workers):
```bash
MODEL_ID=./outputs/qwen2.5_vl_7b_sft_simpler \
SIMPLER_ENV_NAMES="google_robot_move_near_v0" \
GPU_OFFSET=4 NUM_PROCESSES=4 \
bash scripts/dist_run_vllm_services.sh
```

In **Terminal 2**, once all workers print `vLLM + SimplerEnv worker ready`, start DeepSpeed GRPO training (default: GPUs `0,1,2,3`, 4 processes):
```bash
MODEL_PATH=./outputs/qwen2.5_vl_7b_sft_simpler \
OUTPUT_DIR=./outputs/qwen2.5_vl_7b_grpo_move_near \
SIMPLER_ENV_NAMES="google_robot_move_near_v0" \
TRAIN_GPUS=0,1,2,3 NPROC_PER_NODE=4 \
bash scripts/train_vlm_simpler.sh
```

#### Common GRPO Training Overrides
- **Multiple tasks**: `SIMPLER_ENV_NAMES="google_robot_pick_coke_can,google_robot_move_near_v0,google_robot_open_drawer"`
- **Disable W&B**: `DISABLE_WANDB=true` (or `WANDB_MODE=offline`)
- **Rollout turns / group size**: `TRY_MAX_NUM=5 NUM_GENERATIONS=8 GRAD_ACCUM=8 LEARNING_RATE=4e-6`

### 4. Evaluation

**Option A — Standalone Single-GPU Evaluation** (simplest, no worker IPC needed):
```bash
CUDA_VISIBLE_DEVICES=0 python scripts/eval_single_scene.py \
    --model_path ./outputs/qwen2.5_vl_7b_grpo_move_near/checkpoint-100 \
    --env google_robot_move_near_v0 \
    --num_episodes 10
```

**Option B — Distributed Test Rollout via Trainer**:
```bash
# Terminal 1: start 1 worker on GPU 1
MODEL_ID=./outputs/qwen2.5_vl_7b_grpo_move_near/checkpoint-100 GPU_OFFSET=1 NUM_PROCESSES=1 \
bash scripts/dist_run_vllm_services.sh

# Terminal 2: run test mode on GPU 0
MODEL_PATH=./outputs/qwen2.5_vl_7b_grpo_move_near/checkpoint-100 EVAL_GPUS=0 \
bash scripts/test_vlm_simpler.sh
```

## Supported SimplerEnv Tasks

Configured via `SIMPLER_ENV_NAMES` (comma-separated):
- `google_robot_move_near_v0` (default)
- `google_robot_pick_coke_can`
- `google_robot_open_drawer`
- `google_robot_close_drawer`
- `google_robot_place_in_closed_drawer`
- `google_robot_spoon_on_towel`
- `google_robot_stack_cube`
- `google_robot_put_eggplant_in_basket`
- `google_robot_carrot_on_plate`

## Notes & Troubleshooting

- **Headless Vulkan rendering**: On headless servers, ensure `/usr/share/vulkan/icd.d/nvidia_icd.json` is present for SAPIEN / ManiSkill2.
- **Process count matching**: `NPROC_PER_NODE` in `train_vlm_simpler.sh` must equal `NUM_PROCESSES` in `dist_run_vllm_services.sh`, and both must point to the same `COMM_DIR`.
- **License**: Apache-2.0 (see `LICENSE`), adapted from `open-r1` / `R1-Multimodal-Journey`.
