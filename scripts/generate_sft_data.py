"""Generate multi-step CoT + 10-DoF ACTION trajectories in SimplerEnv for SFT warm-start."""

import argparse
import copy
import json
import os

import cv2
import numpy as np
import simpler_env
from openai import OpenAI
from PIL import Image
from simpler_env.utils.env.observation_utils import get_image_from_maniskill2_obs_dict

from open_r1.reward_simpler import (
    calculate_delta_action,
    encode_image,
    get_actions_from_response,
    prepare_prompt,
)

SYSTEM_PROMPT = (
    "You are a helpful assistant that is good at calculating geometry, "
    "robotic manipulation, coding, mathematics."
)


def query_chat_model(client: OpenAI, model: str, messages: list, temperature: float, top_p: float):
    kwargs = {"model": model, "messages": messages, "stream": False}
    if "o1" not in model:
        kwargs["temperature"] = temperature
        kwargs["top_p"] = top_p
    completion = client.chat.completions.create(**kwargs)
    msg = completion.choices[0].message
    if hasattr(msg, "reasoning_content") and msg.reasoning_content:
        return msg.content, msg.reasoning_content
    return msg.content


def describe_scene(vlm_client: OpenAI, vlm_model: str, image: np.ndarray, temperature: float, top_p: float) -> str:
    img_b64 = encode_image(image)
    messages = [
        {
            "role": "system",
            "content": "There is a robot gripper doing a task in this scene. Please describe the scene in detail.",
        },
        {
            "role": "user",
            "content": [
                {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{img_b64}"}}
            ],
        },
    ]
    reply = query_chat_model(vlm_client, vlm_model, messages, temperature, top_p)
    return reply[0] if isinstance(reply, tuple) else reply


def generate_step_actions(
    llm_client: OpenAI,
    llm_model: str,
    image: np.ndarray,
    image_path: str,
    prompt: str,
    history_query: list,
    temperature: float,
    top_p: float,
):
    cv2.imwrite(image_path, image[:, :, ::-1])
    if history_query is None:
        query = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": image_path},
                    {"type": "text", "text": prompt},
                ],
            },
        ]
    else:
        query = copy.deepcopy(history_query)
        query.append({"role": "user", "content": [{"type": "text", "text": prompt}]})

    text_only_query = copy.deepcopy(query)
    for msg in text_only_query:
        if msg["role"] == "user" and isinstance(msg["content"], list):
            msg["content"] = [c for c in msg["content"] if c.get("type") == "text"]

    reply = query_chat_model(llm_client, llm_model, text_only_query, temperature, top_p)
    output = reply[0] if isinstance(reply, tuple) else reply
    actions = get_actions_from_response(output)
    return actions, output, query


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate SFT reasoning-action data in SimplerEnv.")
    parser.add_argument("--env", type=str, default="google_robot_pick_coke_can")
    parser.add_argument("--save_dir", type=str, default="./outputs/sft_data")
    parser.add_argument("--start_idx", type=int, default=0)
    parser.add_argument("--num_episodes", type=int, default=20)
    parser.add_argument("--horizon", type=int, default=12)
    parser.add_argument("--max_sim_steps", type=int, default=200)
    parser.add_argument("--vlm_model", type=str, default=os.getenv("VLM_SCENE_MODEL", "qwen2.5-vl-72b-instruct"))
    parser.add_argument("--llm_model", type=str, default=os.getenv("LLM_PLANNER_MODEL", "deepseek-chat"))
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--top_p", type=float, default=0.4)
    parser.add_argument("--interactive", action="store_true", help="Prompt human feedback after each step.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    vlm_api_key = os.getenv("DASHSCOPE_API_KEY") or os.getenv("OPENAI_API_KEY")
    llm_api_key = os.getenv("DEEPSEEK_API_KEY") or os.getenv("OPENAI_API_KEY")
    if not vlm_api_key or not llm_api_key:
        raise RuntimeError(
            "Missing API keys. Export DASHSCOPE_API_KEY and DEEPSEEK_API_KEY (or OPENAI_API_KEY)."
        )

    vlm_client = OpenAI(
        api_key=vlm_api_key,
        base_url=os.getenv("DASHSCOPE_BASE_URL", "https://dashscope.aliyuncs.com/compatible-mode/v1"),
    )
    llm_client = OpenAI(
        api_key=llm_api_key,
        base_url=os.getenv("DEEPSEEK_BASE_URL", "https://api.deepseek.com"),
    )

    img_dir = os.path.join(args.save_dir, "img")
    os.makedirs(img_dir, exist_ok=True)

    env = simpler_env.make(args.env)
    for _ in range(args.start_idx):
        env.reset()

    for ep_idx in range(args.start_idx, args.start_idx + args.num_episodes):
        obs, reset_info = env.reset()
        robot_base_pose = env.unwrapped.agent.get_state()["robot_root_pose"].p[:2]
        env.unwrapped.agent.set_base_pose(
            np.array([robot_base_pose[0] - 0.1, robot_base_pose[1]])
        )
        obs, _, done, _, _ = env.step(np.zeros(7, dtype=np.float64))

        instruction = env.get_language_instruction()
        image = get_image_from_maniskill2_obs_dict(env, obs)
        print(f"[Episode {ep_idx}] Instruction: {instruction} | Reset: {reset_info}")

        history_query = None
        obss = []
        for horizon_idx in range(args.horizon):
            scene_obs = (
                describe_scene(vlm_client, args.vlm_model, image, args.temperature, args.top_p)
                if horizon_idx == 0
                else ""
            )
            prompt = prepare_prompt(
                env, instruction, update=(horizon_idx > 0), scene_observation=scene_obs
            )
            actions, output, query = generate_step_actions(
                llm_client,
                args.llm_model,
                image,
                os.path.join(img_dir, f"{ep_idx}.png"),
                prompt,
                history_query,
                args.temperature,
                args.top_p,
            )

            for target in actions:
                achieved = False
                step_cnt = 0
                while not achieved and step_cnt < args.max_sim_steps:
                    delta_action, achieved = calculate_delta_action(env, target)
                    obs, _, done, _, _ = env.step(delta_action)
                    step_cnt += 1
                    obss.append(get_image_from_maniskill2_obs_dict(env, obs)[:, :, ::-1])
                    if done:
                        break
                if done:
                    break

            query.append({"role": "assistant", "content": output})
            image = get_image_from_maniskill2_obs_dict(env, obs)

            if done:
                print(f"[Episode {ep_idx}] Success at step {horizon_idx + 1}")
                history_query = query
                break

            img_name = f"{ep_idx}_{horizon_idx}.png"
            img_path = os.path.join(img_dir, img_name)
            if obss:
                cv2.imwrite(img_path, obss[-1])
            else:
                Image.fromarray(image).save(img_path)

            query.append(
                {
                    "role": "user",
                    "content": [
                        {"type": "image", "image": img_name},
                        {
                            "type": "text",
                            "text": (
                                "Please tell me whether unwanted cases happen according to the image, "
                                "including objects knocked over, objects being moved, gripper misalignment, "
                                "collisions and so on. If no, we can safely move on to the next step."
                            ),
                        },
                    ],
                }
            )
            if args.interactive:
                feedback = input(f"Previous output:\n{output}\nEnter feedback: ")
                query.append({"role": "user", "content": [{"type": "text", "text": feedback}]})
            history_query = query

        out_json = os.path.join(args.save_dir, f"{ep_idx}.json")
        with open(out_json, "w", encoding="utf-8") as f:
            json.dump(history_query or [], f, indent=2, ensure_ascii=False)
        cv2.imwrite(os.path.join(args.save_dir, f"{ep_idx}.png"), image[:, :, ::-1])

    env.close()


if __name__ == "__main__":
    main()
