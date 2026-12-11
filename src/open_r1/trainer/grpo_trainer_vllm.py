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
"""Multi-step online GRPO trainer for Qwen2/Qwen2.5-VL in SimplerEnv."""

import copy
import json
import os
import pickle
import textwrap
import time
from collections import defaultdict
from typing import Any, Callable, Optional, Sequence, Union
from unittest.mock import patch

import cv2
import deepspeed
import numpy as np
import torch
import torch.utils.data
import transformers
from accelerate.utils import broadcast_object_list
from accelerate.utils.other import is_compiled_module
from datasets import Dataset, IterableDataset
from packaging import version
from PIL import Image
from qwen_vl_utils import process_vision_info
from transformers import (
    AriaForConditionalGeneration,
    AutoConfig,
    AutoModelForCausalLM,
    AutoModelForSequenceClassification,
    AutoProcessor,
    AutoTokenizer,
    PreTrainedModel,
    PreTrainedTokenizerBase,
    Qwen2_5_VLForConditionalGeneration,
    Qwen2VLForConditionalGeneration,
    Trainer,
    TrainerCallback,
)
from transformers.integrations.deepspeed import is_deepspeed_zero3_enabled
from transformers.utils import is_peft_available
from trl.data_utils import maybe_apply_chat_template
from trl.models import create_reference_model, prepare_deepspeed
from trl.trainer.grpo_config import GRPOConfig
from trl.trainer.utils import generate_model_card, get_comet_experiment_url
from vllm import LLM, SamplingParams

from open_r1.reward_simpler import (
    get_actions_from_response,
    get_active_env_names,
    get_reward_from_env,
    init_mixed_env_with_variants,
)
from open_r1.trainer.utils import pad

if is_peft_available():
    from peft import PeftConfig

os.environ.setdefault("VLLM_WORKER_MULTIPROC_METHOD", "spawn")

RewardFunc = Union[str, PreTrainedModel, Callable[[list, list], list[float]]]

SYSTEM_PROMPT = (
    "You are a helpful assistant that is good at calculating geometry, "
    "robotic manipulation, coding, mathematics."
)


def set_requires_grad(parameters, requires_grad: bool) -> None:
    for param in parameters:
        param.requires_grad = requires_grad


class Qwen2VLGRPOTrainer(Trainer):
    """Multi-step online GRPO trainer coupling Qwen2.5-VL with vLLM and SimplerEnv."""

    def __init__(
        self,
        model: Union[str, PreTrainedModel],
        reward_funcs: Union[RewardFunc, list[RewardFunc]],
        args: GRPOConfig = None,
        train_dataset: Optional[Union[Dataset, IterableDataset]] = None,
        eval_dataset: Optional[
            Union[Dataset, IterableDataset, dict[str, Union[Dataset, IterableDataset]]]
        ] = None,
        processing_class: Optional[PreTrainedTokenizerBase] = None,
        reward_processing_classes: Optional[
            Union[PreTrainedTokenizerBase, list[PreTrainedTokenizerBase]]
        ] = None,
        callbacks: Optional[list[TrainerCallback]] = None,
        optimizers: tuple[
            Optional[torch.optim.Optimizer], Optional[torch.optim.lr_scheduler.LambdaLR]
        ] = (None, None),
        peft_config: Optional["PeftConfig"] = None,
        max_pixels: Optional[int] = 12845056,
        min_pixels: Optional[int] = 3136,
        attn_implementation: str = "flash_attention_2",
        is_test: bool = False,
        try_max_num: int = 5,
        max_token_num: int = 10000,
        comm_dir: str = ".vllm_comm",
        distributed_vllm: bool = True,
        distributed_env: bool = True,
        env_names: Optional[Sequence[str]] = None,
    ):
        if args is None:
            model_name = model if isinstance(model, str) else model.config._name_or_path
            model_name = model_name.split("/")[-1]
            args = GRPOConfig(f"{model_name}-GRPO")

        self.try_max_num = try_max_num
        self.max_token_num = max_token_num
        self.comm_dir = comm_dir
        self.distributed_vllm = distributed_vllm
        self.distributed_env = distributed_env
        self.env_names = get_active_env_names(env_names)
        self.is_test = is_test

        model_init_kwargs = dict(args.model_init_kwargs or {})
        model_init_kwargs["attn_implementation"] = attn_implementation
        self.model_id = model

        if isinstance(model, str):
            model_id = model
            torch_dtype = model_init_kwargs.get("torch_dtype")
            if isinstance(torch_dtype, torch.dtype) or torch_dtype in ("auto", None):
                pass
            elif isinstance(torch_dtype, str):
                model_init_kwargs["torch_dtype"] = getattr(torch, torch_dtype)
            else:
                raise ValueError(
                    "Invalid `torch_dtype` passed to `GRPOConfig`. Expected 'auto' or a torch.dtype name, "
                    f"got {torch_dtype}."
                )
            model_init_kwargs["use_cache"] = (
                False if args.gradient_checkpointing else model_init_kwargs.get("use_cache")
            )
            model = self._load_model(model_id, model_init_kwargs)
        else:
            model_id = model.config._name_or_path
            if args.model_init_kwargs is not None:
                raise ValueError(
                    "You passed `model_init_kwargs` to `GRPOConfig`, but your model is already instantiated."
                )

        if hasattr(model, "visual"):
            set_requires_grad(model.visual.parameters(), False)
        if args.gradient_checkpointing and hasattr(model, "enable_input_require_grads"):
            model.enable_input_require_grads()

        # Reference model
        if is_deepspeed_zero3_enabled():
            self.ref_model = self._load_model(model_id, model_init_kwargs)
        elif peft_config is None:
            self.ref_model = create_reference_model(model)
        else:
            self.ref_model = None

        # Processing class
        if processing_class is None:
            cfg_type = getattr(model.config, "model_type", "")
            if ("Qwen2.5" in model_id and "VL" in model_id) or cfg_type == "qwen2_5_vl":
                processing_class = AutoProcessor.from_pretrained(
                    model_id, max_pixels=max_pixels, min_pixels=min_pixels
                )
                processing_class.pad_token_id = processing_class.tokenizer.pad_token_id
                processing_class.eos_token_id = processing_class.tokenizer.eos_token_id
                if hasattr(processing_class, "image_processor"):
                    processing_class.image_processor.max_pixels = max_pixels
                    processing_class.image_processor.min_pixels = min_pixels
            else:
                processing_class = AutoTokenizer.from_pretrained(
                    model.config._name_or_path, padding_side="left"
                )

        # Reward functions
        if not isinstance(reward_funcs, list):
            reward_funcs = [reward_funcs]
        for i, reward_func in enumerate(reward_funcs):
            if isinstance(reward_func, str):
                reward_funcs[i] = AutoModelForSequenceClassification.from_pretrained(
                    reward_func, num_labels=1, **model_init_kwargs
                )
        self.reward_funcs = reward_funcs

        if reward_processing_classes is None:
            reward_processing_classes = [None] * len(reward_funcs)
        elif not isinstance(reward_processing_classes, list):
            reward_processing_classes = [reward_processing_classes]
        elif len(reward_processing_classes) != len(reward_funcs):
            raise ValueError(
                "The number of reward processing classes must match the number of reward functions."
            )
        self.reward_processing_classes = reward_processing_classes

        def data_collator(features):
            return features

        self.max_prompt_length = args.max_prompt_length
        self.max_completion_length = args.max_completion_length
        self.num_generations = args.num_generations
        self.beta = args.beta
        model.warnings_issued["estimate_tokens"] = True
        self._metrics = defaultdict(list)

        super().__init__(
            model=model,
            args=args,
            data_collator=data_collator,
            train_dataset=train_dataset,
            eval_dataset=eval_dataset,
            processing_class=processing_class,
            callbacks=callbacks,
            optimizers=optimizers,
        )

        self.model_accepts_loss_kwargs = False

        os.makedirs(self.comm_dir, exist_ok=True)
        self.communication_file = os.path.join(
            self.comm_dir, f"communication{self.accelerator.process_index}.pkl"
        )
        self.communication_lock_file = os.path.join(
            self.comm_dir, f"communication_lock{self.accelerator.process_index}.txt"
        )
        self.image_tmp_dir = os.path.join(self.args.output_dir, "image_tmp")
        os.makedirs(self.image_tmp_dir, exist_ok=True)

        if self.ref_model is not None:
            if self.is_deepspeed_enabled:
                self.ref_model = prepare_deepspeed(self.ref_model, self.accelerator)
            else:
                self.ref_model = self.accelerator.prepare_model(self.ref_model, evaluation_mode=True)

        for i, reward_func in enumerate(self.reward_funcs):
            if isinstance(reward_func, PreTrainedModel):
                self.reward_funcs[i] = self.accelerator.prepare_model(
                    reward_func, evaluation_mode=True
                )

        if self.accelerator.is_main_process and not self.distributed_vllm:
            vllm_device = os.getenv("VLLM_DEVICE", f"cuda:{torch.cuda.device_count() - 1}")
            world_size_patch = patch("torch.distributed.get_world_size", return_value=1)
            profiling_patch = patch(
                "vllm.worker.worker.Worker._assert_memory_footprint_increased_during_profiling",
                return_value=None,
            )
            with world_size_patch, profiling_patch:
                print(f"Starting in-process vLLM on {vllm_device}")
                self.llm = LLM(
                    model=model.name_or_path,
                    device=vllm_device,
                    gpu_memory_utilization=0.7,
                    trust_remote_code=True,
                    enable_prefix_caching=True,
                    limit_mm_per_prompt={"image": 30},
                )
                self.sampling_params = SamplingParams(
                    temperature=0.95,
                    top_p=0.95,
                    max_tokens=self.max_completion_length,
                )

        self._last_loaded_step = 0
        self.accelerator.wait_for_everyone()
        self.inner_cnt = 0
        self.envs_average_rewards = {env_name: [] for env_name in self.env_names}

    @staticmethod
    def _load_model(model_id: str, model_init_kwargs: dict):
        cfg_type = ""
        try:
            cfg_type = getattr(AutoConfig.from_pretrained(model_id, trust_remote_code=True), "model_type", "")
        except Exception:
            pass
        if ("Qwen2.5" in model_id and "VL" in model_id) or cfg_type == "qwen2_5_vl":
            return Qwen2_5_VLForConditionalGeneration.from_pretrained(
                model_id, torch_dtype=torch.bfloat16, **model_init_kwargs
            )
        if "Qwen2.5" in model_id:
            return AutoModelForCausalLM.from_pretrained(
                model_id, torch_dtype=torch.bfloat16, **model_init_kwargs
            )
        if "Qwen2" in model_id:
            return Qwen2VLForConditionalGeneration.from_pretrained(
                model_id, torch_dtype=torch.bfloat16, **model_init_kwargs
            )
        if "Aria" in model_id:
            kwargs = dict(model_init_kwargs)
            kwargs.pop("use_cache", None)
            return AriaForConditionalGeneration.from_pretrained(
                model_id, torch_dtype=torch.bfloat16, **kwargs
            )
        return Qwen2VLForConditionalGeneration.from_pretrained(model_id, **model_init_kwargs)

    def _set_signature_columns_if_needed(self):
        if self._signature_columns is None:
            self._signature_columns = ["prompt"]

    def _prepare_inputs(
        self, inputs: dict[str, Union[torch.Tensor, Any]]
    ) -> dict[str, Union[torch.Tensor, Any]]:
        return inputs

    def _receive(self):
        while True:
            if os.path.exists(self.communication_lock_file):
                with open(self.communication_lock_file, "r", encoding="utf-8") as f:
                    if f.read().strip() == "0":
                        with open(self.communication_file, "rb") as pf:
                            return pickle.load(pf)
            time.sleep(0.01)

    def request_service(self, command: str, params: Any, wait: bool = False):
        payload = {"command": command, "params": params}
        tmp_path = f"{self.communication_file}.tmp"
        with open(tmp_path, "wb") as f:
            pickle.dump(payload, f)
        os.replace(tmp_path, self.communication_file)
        with open(self.communication_lock_file, "w", encoding="utf-8") as f:
            f.write("1")
        return self._receive()

    def _sync_vllm_weights_if_needed(self, model) -> None:
        if self.state.global_step == self._last_loaded_step or self.is_test:
            return
        with deepspeed.zero.GatheredParameters(model.parameters()):
            unwrapped_model = self.accelerator.unwrap_model(model)
            if is_compiled_module(unwrapped_model):
                state_dict = unwrapped_model._orig_mod.state_dict()
            else:
                state_dict = unwrapped_model.state_dict()
            if self.accelerator.is_main_process:
                if self.distributed_vllm:
                    self.request_service("update_weight", state_dict)
                else:
                    llm_model = self.llm.llm_engine.model_executor.driver_worker.model_runner.model
                    llm_model.load_weights(state_dict.items())
        self._last_loaded_step = self.state.global_step
        self.accelerator.wait_for_everyone()

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        torch.cuda.empty_cache()
        if return_outputs:
            raise ValueError("The GRPOTrainer does not support returning outputs")

        if self.distributed_env:
            self.request_service("clear_envs", {}, wait=True)

        def make_conversation_image(image: Image.Image, text: str) -> list:
            image = image.resize((280, 280))
            return [
                {"role": "system", "content": [{"type": "text", "text": SYSTEM_PROMPT}]},
                {
                    "role": "user",
                    "content": [
                        {"type": "image", "image": image},
                        {"type": "text", "text": text},
                    ],
                },
            ]

        self._sync_vllm_weights_if_needed(model)

        device = self.accelerator.device
        local_batch_size = max(1, self.num_generations // self.accelerator.num_processes)
        env_list = [None for _ in range(local_batch_size)]
        latest_images = [None for _ in range(local_batch_size)]
        prompt0 = None
        env_name = self.env_names[0]

        export_dir = os.getenv("GRPO_EXPORT_DIR", "").strip()
        group_seeds_env = os.getenv("GRPO_GROUP_SEEDS", "").strip()
        group_seed_env = os.getenv("GRPO_GROUP_SEED", "").strip()
        if group_seeds_env:
            seed_list = [int(s.strip()) for s in group_seeds_env.split(",") if s.strip()]
            step_idx_for_seed = int(getattr(self, "_export_cnt", 0))
            shared_seed = seed_list[step_idx_for_seed % len(seed_list)]
        elif group_seed_env:
            shared_seed = int(group_seed_env)
        else:
            shared_seed = 42 if export_dir else None

        for i in range(local_batch_size):
            x = inputs[0]
            delta_x, delta_y = x["delta_x"], x["delta_y"]
            init_kwargs = {
                "delta_x": delta_x,
                "delta_y": delta_y,
                "env_idx": x["env_idx"],
                "env_name_idx": x["env_name_idx"],
                "process_index": self.accelerator.process_index,
                "env_names": self.env_names,
            }
            if shared_seed is not None:
                init_kwargs["seed"] = shared_seed
            if not self.distributed_env:
                env, image, instruction, text, env_name = init_mixed_env_with_variants(**init_kwargs)
                env_list[i] = env
            else:
                image, instruction, text, env_name = self.request_service("init_env", init_kwargs)
            print(
                f"env_name:{env_name}, env_name_idx:{x['env_name_idx']}, "
                f"env_idx:{x['env_idx']} at process {self.accelerator.process_index}"
            )
            pil_img = Image.fromarray(image).resize((280, 280))
            latest_images[i] = pil_img
            prompt0 = make_conversation_image(pil_img, text)

        rewards = [0.0 for _ in range(self.num_generations)]
        dones = [False for _ in range(local_batch_size)]
        multiround_messages = [copy.deepcopy(prompt0) for _ in range(local_batch_size)]
        agent_turn_logs = [[] for _ in range(local_batch_size)]

        for try_idx in range(self.try_max_num):
            all_inputs_vllm = []
            for i in range(local_batch_size):
                if dones[i]:
                    continue
                messages = multiround_messages[i]
                prompt = self.processing_class.apply_chat_template(
                    messages, tokenize=False, add_generation_prompt=True
                )
                image_data, video_data = process_vision_info(messages)
                if image_data is not None:
                    all_inputs_vllm.append(
                        {"prompt": prompt, "multi_modal_data": {"image": image_data}}
                    )
                elif video_data is not None:
                    all_inputs_vllm.append(
                        {"prompt": prompt, "multi_modal_data": {"video": video_data}}
                    )
                else:
                    all_inputs_vllm.append({"prompt": prompt})

            if not all_inputs_vllm:
                break

            if not self.distributed_vllm:
                outputs = self.llm.generate(
                    all_inputs_vllm, sampling_params=self.sampling_params, use_tqdm=False
                )
            else:
                outputs = self.request_service("generate", all_inputs_vllm)

            completion_ids = [out.token_ids for comp in outputs for out in comp.outputs]
            completions = self.processing_class.batch_decode(
                completion_ids, skip_special_tokens=True
            )

            self._maybe_log_wandb_images(try_idx, local_batch_size, dones, latest_images, completions)

            idx = 0
            for batch_id in range(local_batch_size):
                global_batch_id = (
                    self.accelerator.process_index + self.accelerator.num_processes * batch_id
                )
                if dones[batch_id]:
                    continue
                completion = completions[idx]
                actions = get_actions_from_response(completion)
                if not self.distributed_env:
                    done, dense_reward, image, updated_prompt = get_reward_from_env(
                        env_list[batch_id], actions
                    )
                else:
                    done, dense_reward, image, updated_prompt = self.request_service(
                        "get_reward_from_env", {"i": batch_id, "actions": actions}
                    )

                latest_images[batch_id] = image
                agent_turn_logs[batch_id].append(
                    {
                        "turn": try_idx + 1,
                        "completion": completion,
                        "actions": [[round(float(v), 4) for v in a] for a in actions],
                        "done": bool(done),
                        "dense_reward": float(dense_reward),
                    }
                )
                pil_img = Image.fromarray(image).resize((280, 280))
                multiround_messages[batch_id].append({"role": "assistant", "content": completion})

                if not done:
                    image_name = os.path.join(
                        self.image_tmp_dir,
                        f"step{self.state.global_step}_try{try_idx}_b{batch_id}_p{self.accelerator.process_index}.png",
                    )
                    pil_img.save(image_name)
                    multiround_messages[batch_id].append(
                        {
                            "role": "user",
                            "content": [
                                {"type": "image", "image": image_name},
                                {
                                    "type": "text",
                                    "text": (
                                        "Please tell me whether unwanted cases happen according to the image, "
                                        "including objects knocked over, object being moved, gripper misalignment, "
                                        "objects being moved in wanted fashion, collision, failure in grasping and so on. "
                                        f"If no, we can safely move on to the next step. updated prompts:{updated_prompt}"
                                    ),
                                },
                            ],
                        }
                    )
                    rewards[global_batch_id] = float(dense_reward)
                else:
                    rewards[global_batch_id] = 1.0
                    dones[batch_id] = True
                    print(f"Success on process {self.accelerator.process_index}")
                    multiround_messages[batch_id].append(
                        {"role": "user", "content": [{"type": "text", "text": "the task succeed!"}]}
                    )
                idx += 1

        if not self.distributed_env:
            for env in env_list:
                if env is not None:
                    env.close()

        if self.is_test:
            return torch.tensor(0.0, dtype=torch.float32, device=device)

        multiround_completions_ids = []
        pixel_values = []
        image_grid_thw = []
        for i in range(local_batch_size):
            messages = multiround_messages[i]
            prompts_text = maybe_apply_chat_template({"prompt": messages}, self.processing_class)[
                "prompt"
            ]
            image_inputs, _ = process_vision_info(messages)
            prompt_inputs = self.processing_class(
                text=prompts_text,
                images=image_inputs,
                return_tensors="pt",
                padding=True,
                padding_side="left",
                add_special_tokens=False,
            )
            prompt_inputs = super()._prepare_inputs(prompt_inputs)
            multiround_completions_ids.append(prompt_inputs["input_ids"])
            pixel_values.append(prompt_inputs["pixel_values"])
            image_grid_thw.append(prompt_inputs["image_grid_thw"])

        multiround_completions_ids = pad(
            multiround_completions_ids, padding_value=self.processing_class.pad_token_id
        )[:, 0, :]

        im_start_id = self.processing_class.tokenizer.added_tokens_encoder["<|im_start|>"]
        completion_mask = []
        attention_mask = []
        for batch_id in range(local_batch_size):
            completions_ids_b = multiround_completions_ids[batch_id]
            round_indices = torch.where(completions_ids_b == im_start_id)[-1]
            messages_b = multiround_messages[batch_id]
            completion_mask_b = torch.zeros(
                (len(completions_ids_b),), dtype=torch.long, device=device
            )
            for round_idx in range(len(messages_b)):
                if messages_b[round_idx]["role"] == "assistant" and round_idx + 1 < len(
                    round_indices
                ):
                    completion_mask_b[
                        round_indices[round_idx] : round_indices[round_idx + 1] + 1
                    ] = 1
            attention_mask_b = torch.ones((len(completions_ids_b),), dtype=torch.long, device=device)
            attention_mask_b[completions_ids_b == self.processing_class.pad_token_id] = 0
            completion_mask.append(completion_mask_b)
            attention_mask.append(attention_mask_b)

        prompt_completion_ids = multiround_completions_ids.to(device)
        pixel_values = torch.cat(pixel_values, dim=0).to(device)
        image_grid_thw = torch.cat(image_grid_thw, dim=0).to(device)
        attention_mask = torch.stack(attention_mask, dim=0).to(device)
        completion_mask = torch.stack(completion_mask, dim=0).to(device)

        def get_per_token_logps(target_model, **batch_inputs):
            logits = target_model(**batch_inputs).logits[:, :-1, :]
            input_ids = batch_inputs["input_ids"][:, 1:]
            per_token_logps = []
            per_token_entropys = []
            len_reward = []
            for logits_row, input_ids_row in zip(logits, input_ids):
                logits_row = logits_row[: self.max_token_num, ...]
                input_ids_row = input_ids_row[: self.max_token_num, ...]
                log_probs = logits_row.log_softmax(dim=-1)
                probs = log_probs.exp()
                token_log_prob = torch.gather(
                    log_probs, dim=1, index=input_ids_row.unsqueeze(1)
                ).squeeze(1)
                per_token_logps.append(token_log_prob)
                per_token_entropys.append((probs * -torch.log2(probs + 1e-7)).sum(-1))
                len_reward.append(-2.0 if len(logits_row) > (self.max_token_num - 200) else 0.0)
            return (
                torch.stack(per_token_logps),
                torch.stack(per_token_entropys),
                torch.tensor(len_reward, dtype=torch.float32, device=device),
            )

        batched_inputs = {
            "input_ids": prompt_completion_ids,
            "attention_mask": attention_mask,
            "pixel_values": pixel_values,
            "image_grid_thw": image_grid_thw,
        }
        per_token_logps, per_token_entropys, len_rewards = get_per_token_logps(
            model, **batched_inputs
        )

        for i in range(local_batch_size):
            global_i = self.accelerator.process_index + self.accelerator.num_processes * i
            rewards[global_i] += float(len_rewards[i].item())

        self.accelerator.wait_for_everyone()
        reward_gather = [0.0 for _ in range(self.num_generations)]
        for process_idx in range(self.accelerator.num_processes):
            reward_process = broadcast_object_list(
                copy.deepcopy(rewards), from_process=process_idx
            )
            for i in range(local_batch_size):
                global_i = process_idx + self.accelerator.num_processes * i
                reward_gather[global_i] = reward_process[global_i]

        rewards_tensor = torch.tensor(reward_gather, dtype=torch.float32, device=device)
        mean_grouped_rewards = (
            rewards_tensor.view(-1, self.num_generations)
            .mean(dim=1)
            .repeat_interleave(self.num_generations, dim=0)
        )
        std_grouped_rewards = (
            rewards_tensor.view(-1, self.num_generations)
            .std(dim=1)
            .repeat_interleave(self.num_generations, dim=0)
        )
        advantages = rewards_tensor - mean_grouped_rewards

        local_advantages = advantages[
            self.accelerator.process_index :: self.accelerator.num_processes
        ].unsqueeze(1)
        per_token_loss = -torch.exp(per_token_logps - per_token_logps.detach()) * local_advantages
        completion_mask = completion_mask[:, 1:][:, : self.max_token_num]
        loss = ((per_token_loss * completion_mask).sum(dim=1) / 1e5).sum()

        completion_length = (
            self.accelerator.gather_for_metrics(completion_mask.sum(1)).float().mean().item()
        )
        self._metrics["completion_length"].append(completion_length)
        self._metrics["reward"].append(rewards_tensor.mean().item())
        self._metrics["reward_std"].append(std_grouped_rewards.mean().item())
        self._metrics["entropy"] = [
            (
                (per_token_entropys * completion_mask).sum(dim=1)
                / (completion_mask.sum(dim=1) + 1e-10)
            )
            .mean()
            .item()
        ]
        if self.accelerator.is_main_process:
            self.envs_average_rewards.setdefault(env_name, []).append(rewards_tensor.mean().item())
            for name, hist in self.envs_average_rewards.items():
                self._metrics[name] = [float(np.mean(hist[-5:])) if hist else 0.0]
            if export_dir and self.distributed_env and self.accelerator.num_processes == 1:
                self._export_cnt = getattr(self, "_export_cnt", 0) + 1
                iter_num = self._export_cnt
                media_meta = self.request_service(
                    "export_group_media", {"export_dir": export_dir, "iter_num": iter_num}
                )
                mean_tok_logps = [
                    float(
                        (
                            (per_token_logps[b] * completion_mask[b]).sum()
                            / (completion_mask[b].sum() + 1e-8)
                        ).item()
                    )
                    for b in range(local_batch_size)
                ]
                lp_arr = np.array(mean_tok_logps, dtype=np.float64)
                lp_exp = np.exp(np.clip(lp_arr - lp_arr.max(), -20.0, 0.0))
                group_probs = (lp_exp / (lp_exp.sum() + 1e-12)).tolist()
                agents_export = []
                for b in range(local_batch_size):
                    m = media_meta[b] if b < len(media_meta) else {}
                    agents_export.append(
                        {
                            "id": f"Agent {b + 1}",
                            "turns": agent_turn_logs[b],
                            "done": bool(dones[b]),
                            "len_reward": float(len_rewards[b].item()),
                            "reward": float(rewards_tensor[b].item()),
                            "advantage": float(advantages[b].item()),
                            "token_count": int(completion_mask[b].sum().item()),
                            "mean_token_logp": round(mean_tok_logps[b], 4),
                            "group_rel_prob": round(float(group_probs[b]), 4),
                            "physics_frames": m.get("physics_frames", 0),
                            "last_info": m.get("last_info", {}),
                            "start_img": m.get("start_img", ""),
                            "exec_video": m.get("exec_video", ""),
                            "end_img": m.get("end_img", ""),
                        }
                    )
                iter_record = {
                    "iter": iter_num,
                    "global_step": int(self.state.global_step),
                    "weight_synced_from_prev_step": bool(self.state.global_step > 0),
                    "env_name": media_meta[0].get("env_name", env_name) if media_meta else env_name,
                    "instruction": media_meta[0].get("instruction", "") if media_meta else "",
                    "seed": shared_seed,
                    "mean_reward": float(rewards_tensor.mean().item()),
                    "std_reward": float(std_grouped_rewards[0].item()) if len(std_grouped_rewards) else 0.0,
                    "loss": float(loss.detach().cpu().item()),
                    "entropy": float(self._metrics["entropy"][-1]),
                    "agents": agents_export,
                }
                os.makedirs(export_dir, exist_ok=True)
                manifest_path = os.path.join(export_dir, "grpo_real_rollouts.json")
                existing = {"model": str(self.model_id), "num_generations": self.num_generations, "try_max_num": self.try_max_num, "iters": []}
                if os.path.exists(manifest_path):
                    try:
                        with open(manifest_path, "r", encoding="utf-8") as mf:
                            existing = json.load(mf)
                    except Exception:
                        pass
                existing["iters"].append(iter_record)
                with open(manifest_path, "w", encoding="utf-8") as mf:
                    json.dump(existing, mf, indent=2, ensure_ascii=False)
                print(f"[GRPO_EXPORT] Saved real 4-agent iteration {iter_num} to {manifest_path}")

        self.inner_cnt += 1
        return loss

    def _maybe_log_wandb_images(
        self, try_idx: int, local_batch_size: int, dones: list, latest_images: list, completions: list
    ) -> None:
        if not self.accelerator.is_main_process:
            return
        try:
            import wandb

            if wandb.run is None:
                return
        except Exception:
            return

        wandb_images_data = []
        idx = 0
        for batch_id in range(local_batch_size):
            if dones[batch_id]:
                continue
            previous_obs = np.asarray(latest_images[batch_id])
            text_image = (np.ones((previous_obs.shape[0], 1000, 3)) * 255).astype(np.uint8)
            wrapped = textwrap.TextWrapper(width=150).fill(text=completions[idx])
            for line_idx, line in enumerate(wrapped.split("\n")):
                text_image = cv2.putText(
                    text_image,
                    line,
                    (30, 30 + 15 * line_idx),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.4,
                    (0, 0, 0),
                    1,
                    cv2.LINE_AA,
                )
            debug_image = cv2.hconcat([previous_obs, text_image])
            if idx == 0:
                wandb_images_data.append(Image.fromarray(debug_image))
            idx += 1

        if wandb_images_data:
            wandb.log(
                {f"reasoning_images_try_{try_idx}": wandb.Image(img) for img in wandb_images_data}
            )

    def log(self, logs: dict[str, float], start_time: Optional[float] = None) -> None:
        metrics = {key: sum(val) / len(val) for key, val in self._metrics.items() if val}
        logs = {**logs, **metrics}
        if version.parse(transformers.__version__) >= version.parse("4.47.0.dev0"):
            super().log(logs, start_time)
        else:
            super().log(logs)
        self._metrics.clear()

    def create_model_card(
        self,
        model_name: Optional[str] = None,
        dataset_name: Optional[str] = None,
        tags: Union[str, list[str], None] = None,
    ):
        if not self.is_world_process_zero():
            return

        base_model = (
            self.model.config._name_or_path
            if hasattr(self.model.config, "_name_or_path")
            and not os.path.isdir(self.model.config._name_or_path)
            else None
        )
        tags = [tags] if isinstance(tags, str) else list(tags or [])
        if hasattr(self.model.config, "unsloth_version"):
            tags.append("unsloth")

        citation = textwrap.dedent(
            """\
            @article{zhihong2024deepseekmath,
                title        = {{DeepSeekMath: Pushing the Limits of Mathematical Reasoning in Open Language Models}},
                author       = {Zhihong Shao and Peiyi Wang and Qihao Zhu and Runxin Xu and Junxiao Song and Mingchuan Zhang and Y. K. Li and Y. Wu and Daya Guo},
                year         = 2024,
                eprint       = {arXiv:2402.03300},
            }
            """
        )

        model_card = generate_model_card(
            base_model=base_model,
            model_name=model_name,
            hub_model_id=self.hub_model_id,
            dataset_name=dataset_name,
            tags=tags,
            wandb_url=None,
            comet_url=get_comet_experiment_url(),
            trainer_name="GRPO",
            trainer_citation=citation,
            paper_title="DeepSeekMath: Pushing the Limits of Mathematical Reasoning in Open Language Models",
            paper_id="2402.03300",
        )
        model_card.save(os.path.join(self.args.output_dir, "README.md"))
