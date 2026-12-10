"""Distributed vLLM + SimplerEnv worker process for online GRPO rollouts."""

import argparse
import os
import pickle
import time

# Use vLLM V0 engine by default so in-process driver_worker.model_runner.model.load_weights() works on vLLM 0.8+/0.9+.
os.environ.setdefault("VLLM_USE_V1", "0")

from vllm import LLM, SamplingParams

from open_r1.reward_simpler import get_reward_from_env, init_mixed_env_with_variants


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run a vLLM + SimplerEnv rollout worker.")
    parser.add_argument("--process_idx", type=int, default=0, help="Worker rank matching trainer rank.")
    parser.add_argument("--model_id", type=str, required=True, help="HuggingFace model ID or local path.")
    parser.add_argument("--comm_dir", type=str, default=".vllm_comm", help="Shared IPC directory.")
    parser.add_argument("--temperature", type=float, default=0.9)
    parser.add_argument("--top_p", type=float, default=0.95)
    parser.add_argument("--max_tokens", type=int, default=2048)
    parser.add_argument("--tensor_parallel_size", type=int, default=1)
    parser.add_argument("--gpu_memory_utilization", type=float, default=0.80)
    parser.add_argument("--max_model_len", type=int, default=16384)
    parser.add_argument("--max_images_per_prompt", type=int, default=8)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    os.makedirs(args.comm_dir, exist_ok=True)

    llm = LLM(
        args.model_id,
        tensor_parallel_size=args.tensor_parallel_size,
        enable_lora=False,
        trust_remote_code=True,
        max_model_len=args.max_model_len,
        gpu_memory_utilization=args.gpu_memory_utilization,
        limit_mm_per_prompt={"image": args.max_images_per_prompt},
    )
    sampling_params = SamplingParams(
        temperature=args.temperature,
        top_p=args.top_p,
        max_tokens=args.max_tokens,
    )

    comm_file = os.path.join(args.comm_dir, f"communication{args.process_idx}.pkl")
    lock_file = os.path.join(args.comm_dir, f"communication_lock{args.process_idx}.txt")
    with open(lock_file, "w", encoding="utf-8") as f:
        f.write("0")

    env_list = []

    def receive():
        while True:
            if os.path.exists(lock_file):
                with open(lock_file, "r", encoding="utf-8") as f:
                    if f.read().strip() == "1":
                        with open(comm_file, "rb") as pf:
                            return pickle.load(pf)
            time.sleep(0.01)

    def send(payload):
        tmp_path = f"{comm_file}.tmp"
        with open(tmp_path, "wb") as f:
            pickle.dump(payload, f)
        os.replace(tmp_path, comm_file)
        with open(lock_file, "w", encoding="utf-8") as f:
            f.write("0")

    def update_weight(state_dict):
        llm_model = llm.llm_engine.model_executor.driver_worker.model_runner.model
        llm_model.load_weights(state_dict)

    print(f"vLLM + SimplerEnv worker ready at process {args.process_idx} (comm_dir={args.comm_dir})")
    while True:
        data = receive()
        command = data["command"]
        params = data["params"]

        if command == "generate":
            outputs = llm.generate(params, sampling_params=sampling_params, use_tqdm=False)
        elif command == "update_weight":
            print(f"[worker {args.process_idx}] Updating vLLM weights")
            update_weight(params.items())
            outputs = "ok"
        elif command == "init_env":
            env, image, instruction, prompt, env_name = init_mixed_env_with_variants(**params)
            env_list.append(env)
            outputs = (image, instruction, prompt, env_name)
        elif command == "get_reward_from_env":
            env = env_list[params["i"]]
            outputs = get_reward_from_env(env, params["actions"])
        elif command == "clear_envs":
            for env in env_list:
                env.close()
            env_list = []
            outputs = "ok"
        else:
            raise ValueError(f"Unknown worker command: {command}")

        send(outputs)


if __name__ == "__main__":
    main()
