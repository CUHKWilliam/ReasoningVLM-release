"""Standalone single-process evaluation script for a trained Qwen2.5-VL checkpoint on SimplerEnv."""

import argparse
import os

import cv2
import numpy as np
import simpler_env
from PIL import Image
from qwen_vl_utils import process_vision_info
from simpler_env.utils.env.observation_utils import get_image_from_maniskill2_obs_dict
from transformers import AutoProcessor
from vllm import LLM, SamplingParams

from open_r1.reward_simpler import (
    calculate_delta_action,
    encode_image,
    extract_rgb_from_obs,
    get_actions_from_response,
    prepare_prompt,
)

SYSTEM_PROMPT = (
    "You are a helpful assistant that is good at calculating geometry, "
    "robotic manipulation, coding, mathematics."
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate a ReasoningVLM checkpoint on SimplerEnv.")
    parser.add_argument("--model_path", type=str, required=True, help="Path or HF ID of Qwen2.5-VL checkpoint.")
    parser.add_argument("--env", type=str, default="google_robot_move_near_v0")
    parser.add_argument("--num_episodes", type=int, default=10)
    parser.add_argument("--horizon", type=int, default=8)
    parser.add_argument("--max_sim_steps", type=int, default=50)
    parser.add_argument("--temperature", type=float, default=0.9)
    parser.add_argument("--top_p", type=float, default=0.9)
    parser.add_argument("--top_k", type=int, default=5)
    parser.add_argument("--max_tokens", type=int, default=2048)
    parser.add_argument("--save_dir", type=str, default="./outputs/eval_debug")
    return parser.parse_args()


def query_vlm(llm: LLM, processor: AutoProcessor, sampling_params: SamplingParams, messages: list) -> str:
    prompt = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    image_data, _ = process_vision_info(messages)
    if image_data is not None:
        inputs_vllm = [{"prompt": prompt, "multi_modal_data": {"image": image_data}}]
    else:
        inputs_vllm = [{"prompt": prompt}]
    output = llm.generate(inputs_vllm, sampling_params=sampling_params, use_tqdm=False)
    completion_ids = [out.token_ids for comp in output for out in comp.outputs]
    decoded = processor.batch_decode(
        completion_ids, skip_special_tokens=True, clean_up_tokenization_spaces=False
    )
    return decoded[0]


def run_episode(
    env,
    llm: LLM,
    processor: AutoProcessor,
    sampling_params: SamplingParams,
    is_vl_model: bool,
    horizon: int,
    max_sim_steps: int,
    save_dir: str,
    ep_idx: int,
) -> int:
    obs, _ = env.reset()
    env_spec = env.spec.id.lower()
    if not any(k in env_spec for k in ("eggplant", "cube", "carrot", "spoon")):
        robot_base_pose = env.unwrapped.agent.get_state()["robot_root_pose"].p[:2]
        env.unwrapped.agent.set_base_pose(
            np.array([robot_base_pose[0] - 0.2, robot_base_pose[1] - 0.1])
        )
        obs = env.get_obs()

    instruction = env.get_language_instruction()
    print(f"[Episode {ep_idx}] Instruction: {instruction}")

    history_query = None
    for step_idx in range(horizon):
        if step_idx == 0:
            prompt = prepare_prompt(env, instruction, update=False)
            rgb = extract_rgb_from_obs(env, obs)
            img_b64 = encode_image(rgb)
            if is_vl_model:
                history_query = [
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {
                        "role": "user",
                        "content": [
                            {"type": "image", "image": f"data:image/jpeg;base64,{img_b64}"},
                            {"type": "text", "text": prompt},
                        ],
                    },
                ]
            else:
                history_query = [
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": prompt},
                ]
        else:
            update_prompt = prepare_prompt(env, instruction, update=True)
            img_path = os.path.join(save_dir, f"ep{ep_idx}_step{step_idx}.png")
            Image.fromarray(extract_rgb_from_obs(env, obs)).save(img_path)
            history_query.append(
                {
                    "role": "user",
                    "content": [
                        {"type": "image", "image": img_path},
                        {
                            "type": "text",
                            "text": (
                                "Please tell me whether unwanted cases happen according to the image, "
                                "including objects knocked over, objects being moved, gripper misalignment, "
                                f"collisions and so on. If no, we can safely move on to the next step.\n{update_prompt}"
                            ),
                        },
                    ],
                }
            )

        output = query_vlm(llm, processor, sampling_params, history_query)
        history_query.append({"role": "assistant", "content": output})
        actions = get_actions_from_response(output)
        if not actions:
            continue

        target = actions[-1]
        achieved = False
        sim_step = 0
        done = False
        while not achieved and sim_step < max_sim_steps:
            try:
                delta_action, achieved = calculate_delta_action(env, target)
            except Exception as exc:
                print(f"[Episode {ep_idx}] calculate_delta_action failed: {exc}")
                break
            obs, _, done, _, _ = env.step(delta_action)
            sim_step += 1
            if done:
                break

        cv2.imwrite(
            os.path.join(save_dir, f"ep{ep_idx}_after_step{step_idx}.png"),
            extract_rgb_from_obs(env, obs)[:, :, ::-1],
        )
        if done:
            return 1
    return 0


def main() -> None:
    args = parse_args()
    os.makedirs(args.save_dir, exist_ok=True)

    llm = LLM(
        args.model_path,
        tensor_parallel_size=1,
        enable_lora=False,
        trust_remote_code=True,
        limit_mm_per_prompt={"image": 30},
    )
    processor = AutoProcessor.from_pretrained(args.model_path)
    sampling_params = SamplingParams(
        temperature=args.temperature,
        top_p=args.top_p,
        top_k=args.top_k,
        max_tokens=args.max_tokens,
    )

    env = simpler_env.make(args.env)
    success_num = 0
    for ep_idx in range(args.num_episodes):
        success = run_episode(
            env=env,
            llm=llm,
            processor=processor,
            sampling_params=sampling_params,
            is_vl_model=("VL" in args.model_path),
            horizon=args.horizon,
            max_sim_steps=args.max_sim_steps,
            save_dir=args.save_dir,
            ep_idx=ep_idx,
        )
        success_num += success
        print(f"Progress: {success_num}/{ep_idx + 1} succeeded (target total: {args.num_episodes})")

    env.close()
    print(f"Final Success Rate on {args.env}: {success_num}/{args.num_episodes} ({100.0 * success_num / args.num_episodes:.1f}%)")


if __name__ == "__main__":
    main()
