"""Distributed vLLM + SimplerEnv worker process for online GRPO rollouts."""

import argparse
import gc
import os
import pickle
import subprocess
import time

import cv2
import torch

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
    parser.add_argument("--gpu_memory_utilization", type=float, default=0.65)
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
    env_pool = []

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

    def encode_bgr_mp4(frames_bgr, out_path, fps=15):
        os.makedirs(os.path.dirname(out_path), exist_ok=True)
        raw_avi = out_path + ".tmp.avi"
        target_w, target_h = 480, 384
        writer = cv2.VideoWriter(
            raw_avi, cv2.VideoWriter_fourcc(*"MJPG"), float(fps), (target_w, target_h)
        )
        seq = frames_bgr if len(frames_bgr) >= 6 else (frames_bgr * 12)[:12]
        for fr in seq:
            writer.write(cv2.resize(fr, (target_w, target_h), interpolation=cv2.INTER_AREA))
        writer.release()
        try:
            import imageio_ffmpeg
            ffmpeg_bin = imageio_ffmpeg.get_ffmpeg_exe()
        except Exception:
            ffmpeg_bin = "ffmpeg"
        subprocess.run(
            [
                ffmpeg_bin, "-y", "-i", raw_avi,
                "-c:v", "libx264", "-pix_fmt", "yuv420p",
                "-crf", "26", "-preset", "fast", "-movflags", "+faststart",
                out_path,
            ],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        if os.path.exists(raw_avi):
            os.remove(raw_avi)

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
            slot_idx = len(env_list)
            cached_env = env_pool[slot_idx] if slot_idx < len(env_pool) else None
            env, image, instruction, prompt, env_name = init_mixed_env_with_variants(
                reuse_env=cached_env, **params
            )
            if slot_idx < len(env_pool):
                env_pool[slot_idx] = env
            else:
                env_pool.append(env)
            env.initial_rgb = image.copy()
            env.final_rgb = image.copy()
            env.initial_prompt = prompt
            env.instruction_text = instruction
            env.episode_frames_bgr = [image[:, :, ::-1].copy()]
            env.last_info = {}
            env_list.append(env)
            outputs = (image, instruction, prompt, env_name)
        elif command == "get_reward_from_env":
            env = env_list[params["i"]]
            outputs = get_reward_from_env(env, params["actions"])
            env.final_rgb = outputs[2].copy()
            if getattr(env, "last_frames", None):
                env.episode_frames_bgr.extend(env.last_frames)
        elif command == "export_group_media":
            export_dir = params["export_dir"]
            iter_num = int(params["iter_num"])
            os.makedirs(export_dir, exist_ok=True)
            meta = []
            for idx_e, env in enumerate(env_list):
                aid = idx_e + 1
                start_rel = f"iter{iter_num}_agent{aid}_start.jpg"
                end_rel = f"iter{iter_num}_agent{aid}_end.jpg"
                vid_rel = f"iter{iter_num}_agent{aid}_exec.mp4"
                cv2.imwrite(
                    os.path.join(export_dir, start_rel),
                    cv2.resize(env.initial_rgb, (480, 384), interpolation=cv2.INTER_AREA)[:, :, ::-1],
                    [int(cv2.IMWRITE_JPEG_QUALITY), 88],
                )
                cv2.imwrite(
                    os.path.join(export_dir, end_rel),
                    cv2.resize(env.final_rgb, (480, 384), interpolation=cv2.INTER_AREA)[:, :, ::-1],
                    [int(cv2.IMWRITE_JPEG_QUALITY), 88],
                )
                encode_bgr_mp4(env.episode_frames_bgr, os.path.join(export_dir, vid_rel), fps=15)
                meta.append(
                    {
                        "agent_idx": aid,
                        "env_name": getattr(env, "env_name", ""),
                        "instruction": getattr(env, "instruction_text", ""),
                        "initial_prompt": getattr(env, "initial_prompt", ""),
                        "physics_frames": max(0, len(env.episode_frames_bgr) - 1),
                        "last_info": getattr(env, "last_info", {}),
                        "start_img": start_rel,
                        "exec_video": vid_rel,
                        "end_img": end_rel,
                    }
                )
            outputs = meta
        elif command == "clear_envs":
            env_list = []
            gc.collect()
            torch.cuda.empty_cache()
            outputs = "ok"
        else:
            raise ValueError(f"Unknown worker command: {command}")

        send(outputs)


if __name__ == "__main__":
    main()
