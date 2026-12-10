# Copyright 2025 The HuggingFace Team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Entry point for multi-step online GRPO training / evaluation on SimplerEnv."""

import os
import re
from dataclasses import dataclass, field
from typing import Optional

import numpy as np
import torch
from trl import GRPOConfig, ModelConfig, ScriptArguments, TrlParser, get_peft_config

from open_r1.reward_simpler import get_active_env_names, simpler_reward
from open_r1.trainer.grpo_trainer_vllm import Qwen2VLGRPOTrainer


@dataclass
class GRPOScriptArguments(ScriptArguments):
    """Script arguments for SimplerEnv multi-step GRPO training."""

    reward_funcs: list[str] = field(
        default_factory=lambda: ["simpler"],
        metadata={"help": "List of reward functions: 'simpler', 'format', 'action_density'."},
    )
    max_pixels: Optional[int] = field(
        default=802816,
        metadata={"help": "Maximum number of pixels for Qwen2.5-VL image inputs."},
    )
    min_pixels: Optional[int] = field(
        default=3136,
        metadata={"help": "Minimum number of pixels for Qwen2.5-VL image inputs."},
    )
    is_test: bool = field(
        default=False,
        metadata={"help": "Run evaluation rollouts without gradient updates or weight sync."},
    )
    dataset_size: int = field(
        default=1000,
        metadata={"help": "Number of online environment episodes per epoch."},
    )
    env_names: Optional[str] = field(
        default=None,
        metadata={"help": "Comma-separated SimplerEnv task names (overrides SIMPLER_ENV_NAMES)."},
    )
    try_max_num: int = field(
        default=5,
        metadata={"help": "Maximum VLM reasoning-action turns per SimplerEnv episode."},
    )
    max_token_num: int = field(
        default=10000,
        metadata={"help": "Maximum token length considered in per-token GRPO loss."},
    )
    comm_dir: str = field(
        default=".vllm_comm",
        metadata={"help": "Directory for file-based IPC with distributed vLLM/SimplerEnv workers."},
    )
    distributed_vllm: bool = field(
        default=True,
        metadata={"help": "Use external vLLM worker processes (scripts/run_vllm_service.py)."},
    )
    distributed_env: bool = field(
        default=True,
        metadata={"help": "Run SimplerEnv inside the external worker processes."},
    )
    wandb_project: str = field(
        default="reasoning-vlm-simpler",
        metadata={"help": "Weights & Biases project name."},
    )
    disable_wandb: bool = field(
        default=False,
        metadata={"help": "Disable W&B initialization and image logging."},
    )


def action_density_reward(completions, envs=None, **kwargs):
    completion_contents = [completion[0]["content"] for completion in completions]
    return [len(re.split(r"ACTION:\s*", content)) * 0.1 for content in completion_contents]


def format_reward(completions, **kwargs):
    pattern = r"^<think>[\s\S]*?</think><answer>[\s\S]*?</answer>$"
    completion_contents = [completion[0]["content"] for completion in completions]
    return [1.0 if re.match(pattern, content) else 0.0 for content in completion_contents]


reward_funcs_registry = {
    "format": format_reward,
    "simpler": simpler_reward,
    "action_density": action_density_reward,
}


class RandomDataset(torch.utils.data.Dataset):
    """Generates episode indices and base-pose perturbations for online SimplerEnv rollouts."""

    def __init__(self, size: int, is_test: bool = False):
        super().__init__()
        self.size = size
        self.cnt = 100 if is_test else 1

    def __len__(self) -> int:
        return self.size

    def __getitem__(self, item: int) -> dict:
        self.cnt += 1
        return {
            "delta_x": float(np.random.rand()),
            "delta_y": float(np.random.rand()),
            "env_name_idx": self.cnt,
            "env_idx": self.cnt,
        }


def _maybe_init_wandb(script_args: GRPOScriptArguments, training_args: GRPOConfig) -> None:
    if script_args.disable_wandb or os.getenv("WANDB_DISABLED", "").lower() in ("1", "true"):
        os.environ["WANDB_DISABLED"] = "true"
        training_args.report_to = []
        return
    if int(os.getenv("RANK", "0")) != 0:
        return
    try:
        import wandb

        if wandb.run is None:
            wandb.init(
                project=script_args.wandb_project,
                name=training_args.run_name or "reasoning-vlm-grpo",
            )
    except Exception as exc:
        print(f"Skipping W&B init: {exc}")


def main(script_args: GRPOScriptArguments, training_args: GRPOConfig, model_args: ModelConfig):
    if script_args.env_names:
        os.environ["SIMPLER_ENV_NAMES"] = script_args.env_names
    active_envs = get_active_env_names()
    print(f"Active SimplerEnv tasks: {active_envs}")

    _maybe_init_wandb(script_args, training_args)

    reward_funcs = [reward_funcs_registry[func] for func in script_args.reward_funcs]
    train_dataset = RandomDataset(size=script_args.dataset_size, is_test=script_args.is_test)

    trainer = Qwen2VLGRPOTrainer(
        model=model_args.model_name_or_path,
        reward_funcs=reward_funcs,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=None,
        peft_config=get_peft_config(model_args),
        attn_implementation=model_args.attn_implementation,
        max_pixels=script_args.max_pixels,
        min_pixels=script_args.min_pixels,
        is_test=script_args.is_test,
        try_max_num=script_args.try_max_num,
        max_token_num=script_args.max_token_num,
        comm_dir=script_args.comm_dir,
        distributed_vllm=script_args.distributed_vllm,
        distributed_env=script_args.distributed_env,
        env_names=active_envs,
    )

    trainer.train()

    if not script_args.is_test:
        trainer.save_model(training_args.output_dir)
        if training_args.push_to_hub:
            trainer.push_to_hub(dataset_name=script_args.dataset_name)


if __name__ == "__main__":
    parser = TrlParser((GRPOScriptArguments, GRPOConfig, ModelConfig))
    script_args, training_args, model_args = parser.parse_args_and_config()
    main(script_args, training_args, model_args)
