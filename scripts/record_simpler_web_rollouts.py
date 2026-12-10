"""Record real SimplerEnv multi-turn VLM-style rollouts (RGB + prompt + <think> + ACTION + MP4)."""

import argparse
import json
import os
import subprocess
from typing import Dict, List, Tuple

import cv2
import numpy as np
import simpler_env

from open_r1.reward_simpler import (
    _get_gripper_frame,
    calculate_delta_action,
    extract_rgb_from_obs,
    format_array,
    get_actions_from_response,
    prepare_prompt,
    world_to_base_transform,
)


def encode_mp4(frames_rgb: List[np.ndarray], out_path: str, fps: int = 15) -> None:
    """Write RGB frames to a browser-compatible H.264 MP4 with faststart."""
    if not frames_rgb:
        raise RuntimeError(f"No frames to encode for {out_path}")
    h, w = frames_rgb[0].shape[:2]
    # Resize to 480x384 (even dimensions, crisp & lightweight for web)
    target_w, target_h = 480, 384
    raw_avi = out_path + ".tmp.avi"
    writer = cv2.VideoWriter(
        raw_avi, cv2.VideoWriter_fourcc(*"MJPG"), fps, (target_w, target_h)
    )
    for frame in frames_rgb:
        resized = cv2.resize(frame, (target_w, target_h), interpolation=cv2.INTER_AREA)
        writer.write(resized[:, :, ::-1])
    writer.release()

    try:
        import imageio_ffmpeg
        ffmpeg_bin = imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        ffmpeg_bin = "ffmpeg"
    cmd = [
        ffmpeg_bin,
        "-y",
        "-i",
        raw_avi,
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        "-crf",
        "26",
        "-preset",
        "fast",
        "-movflags",
        "+faststart",
        out_path,
    ]
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    os.remove(raw_avi)


def get_objects_in_base(env) -> List[Dict]:
    """Return objects/handles with 3D center and dimensions in robot base frame."""
    unwrapped = env.unwrapped
    world_to_base = unwrapped.get_articulations()[0].pose.to_transformation_matrix()
    objs = []
    if hasattr(unwrapped, "episode_objs"):
        for o in unwrapped.episode_objs:
            objs.append((o, False, None))
    elif hasattr(unwrapped, "obj"):
        objs.append((unwrapped.obj, False, None))
    if hasattr(unwrapped, "drawer_obj"):
        d_mat = unwrapped.drawer_obj.get_pose().to_transformation_matrix()
        for vb in unwrapped.drawer_obj.get_visual_bodies():
            if "handle" in vb.name.lower():
                objs.append((vb, True, d_mat))

    out = []
    for obj, is_part, d_mat in objs:
        if not is_part:
            obj_mat = obj.get_pose().to_transformation_matrix()
            verts = np.concatenate([cs.geometry.vertices for cs in obj.get_collision_shapes()], axis=0)
        else:
            obj_mat = d_mat
            hl = obj.half_lengths
            local_v = np.linspace(-hl, hl, 30)
            verts = (
                np.concatenate([local_v, np.ones((local_v.shape[0], 1))], axis=-1)
                @ obj.local_pose.to_transformation_matrix().T
            )[:, :3]
        tverts = (
            np.concatenate([verts, np.ones((verts.shape[0], 1))], axis=-1)
            @ obj_mat.T
            @ world_to_base.T
        )[:, :3]
        center = tverts.mean(0)
        dims = tverts.max(0) - tverts.min(0)
        out.append({"name": obj.name, "pos": center, "dims": dims})
    return out


def execute_turn(
    env,
    obs,
    turn_idx: int,
    label: str,
    think: str,
    action_vec: List[float],
    prompt_text: str,
    task_dir: str,
    max_steps: int = 45,
) -> Tuple[dict, dict, bool]:
    """Record pre-turn input, execute 10-DoF action in SimplerEnv, save turn MP4, return metadata."""
    pre_rgb = extract_rgb_from_obs(env, obs)
    input_img_name = f"turn{turn_idx}_input.jpg"
    cv2.imwrite(
        os.path.join(task_dir, input_img_name),
        cv2.resize(pre_rgb, (480, 384), interpolation=cv2.INTER_AREA)[:, :, ::-1],
        [int(cv2.IMWRITE_JPEG_QUALITY), 88],
    )

    action_str = (
        "ACTION: np.array(["
        + ", ".join(f"{v:.3f}" if i < 9 else f"{int(v)}" for i, v in enumerate(action_vec))
        + "])"
    )
    response = f"<think>\n{think}\n</think>\n<answer>\n{action_str}\n</answer>"
    parsed = get_actions_from_response(response)
    assert len(parsed) == 1, f"Failed to parse ACTION: {action_str}"
    target = parsed[0].copy()

    frames = [pre_rgb]
    step_cnt = 0
    achieved = False
    done = False
    first_delta = None
    last_reward = 0.0

    # Hold gripper command for a few steps even if position is already within tolerance
    min_steps = 8 if abs(target[9] - 1.0) < 0.1 or target[9] == 0 else 1

    while (not achieved or step_cnt < min_steps) and step_cnt < max_steps:
        if target[5] > 0:
            target[3:6] *= -1.0
        delta_action, achieved = calculate_delta_action(env, target)
        if first_delta is None:
            first_delta = [round(float(x), 4) for x in delta_action]
        obs, reward, done, _, info = env.step(delta_action)
        rgb = extract_rgb_from_obs(env, obs)
        frames.append(rgb)
        last_reward = float(reward)
        step_cnt += 1
        if done:
            # Append a few trailing frames so completion is clearly visible
            for _ in range(6):
                frames.append(rgb)
            break

    video_name = f"turn{turn_idx}_exec.mp4"
    encode_mp4(frames, os.path.join(task_dir, video_name), fps=15)

    post_rgb = frames[-1]
    post_img_name = f"turn{turn_idx}_after.jpg"
    cv2.imwrite(
        os.path.join(task_dir, post_img_name),
        cv2.resize(post_rgb, (480, 384), interpolation=cv2.INTER_AREA)[:, :, ::-1],
        [int(cv2.IMWRITE_JPEG_QUALITY), 88],
    )

    gripper_after, _, _, _ = _get_gripper_frame(env)
    updated_prompt = prepare_prompt(env, env.get_language_instruction(), update=True)
    feedback = (
        "the task succeed! (SimplerEnv done=True, episode reward=1.00)"
        if done
        else (
            f"Observed post-execution frame after {step_cnt} physics steps. "
            f"Gripper now at {format_array(gripper_after)}. "
            "Check for collision/misalignment and plan next action."
        )
    )

    turn_meta = {
        "turn": turn_idx,
        "label": label,
        "input_image": input_img_name,
        "after_image": post_img_name,
        "exec_video": video_name,
        "input_prompt": prompt_text.strip(),
        "think": f"<think>\n{think}\n</think>",
        "action_line": action_str,
        "action": [round(float(v), 4) for v in action_vec],
        "first_delta_action": first_delta or [0.0] * 7,
        "substeps": step_cnt,
        "achieved": bool(achieved),
        "reward": round(1.0 if done else last_reward, 4),
        "done": bool(done),
        "feedback": feedback,
        "updated_prompt": updated_prompt.strip(),
    }
    return obs, turn_meta, done


def record_pick_coke(out_root: str) -> dict:
    task_id = "pick_coke"
    env_name = "google_robot_pick_coke_can"
    task_dir = os.path.join(out_root, task_id)
    os.makedirs(task_dir, exist_ok=True)

    env = simpler_env.make(env_name)
    obs, _ = env.reset(seed=42)
    robot_base_pose = env.unwrapped.agent.get_state()["robot_root_pose"].p[:2]
    env.unwrapped.agent.set_base_pose(np.array([robot_base_pose[0] - 0.2, robot_base_pose[1] - 0.1]))
    obs, _, _, _, _ = env.step(np.zeros(7, dtype=np.float64))

    instruction = env.get_language_instruction()
    objs = get_objects_in_base(env)
    can = objs[0]
    cx, cy, cz = [float(v) for v in can["pos"]]
    print(f"[pick_coke] instruction={instruction} | can={can['name']} pos={[round(cx,3), round(cy,3), round(cz,3)]}")

    turns = []
    plan = [
        (
            "Turn 1 · Pre-grasp above coke can",
            f"The target {can['name']} is located at [{cx:.3f}, {cy:.3f}, {cz:.3f}] in the robot base frame.\n"
            f"To avoid side collision on approach, I first move the open gripper (0) directly above the can at "
            f"[{cx:.3f}, {cy:.3f}, {cz + 0.12:.3f}] with longitudinal axis [0, 0, -1] (pointing down) and binormal [0, 1, 0].",
            [cx, cy, cz + 0.12, 0.0, 0.0, -1.0, 0.0, 1.0, 0.0, 0],
            35,
        ),
        (
            "Turn 2 · Descend to grasp height",
            f"From the updated observation, the gripper is aligned directly above {can['name']}.\n"
            f"Keep the gripper open (0) and descend vertically to [{cx:.3f}, {cy:.3f}, {cz + 0.015:.3f}] so the fingers straddle the can cleanly.",
            [cx, cy, cz + 0.015, 0.0, 0.0, -1.0, 0.0, 1.0, 0.0, 0],
            30,
        ),
        (
            "Turn 3 · Close gripper (standalone step)",
            f"Gripper opening/closing should be a standalone step. Hold position [{cx:.3f}, {cy:.3f}, {cz + 0.015:.3f}] "
            f"and command gripper=1 to securely grasp {can['name']}.",
            [cx, cy, cz + 0.015, 0.0, 0.0, -1.0, 0.0, 1.0, 0.0, 1],
            16,
        ),
        (
            "Turn 4 · Lift coke can above table",
            f"With {can['name']} firmly grasped (gripper=1), lift straight up along +z to [{cx:.3f}, {cy:.3f}, {cz + 0.24:.3f}] "
            f"to satisfy the lifting height criterion.",
            [cx, cy, cz + 0.24, 0.0, 0.0, -1.0, 0.0, 1.0, 0.0, 1],
            35,
        ),
    ]

    for idx, (label, think, act, max_s) in enumerate(plan, start=1):
        prompt = prepare_prompt(env, instruction, update=(idx > 1))
        obs, tmeta, done = execute_turn(env, obs, idx, label, think, act, prompt, task_dir, max_steps=max_s)
        turns.append(tmeta)
        if done:
            break

    env.close()
    return {
        "id": task_id,
        "env_name": env_name,
        "title": f"{env_name} · {instruction}",
        "instruction": instruction,
        "succeeded": any(t["done"] for t in turns),
        "turns": turns,
    }


def record_move_near(out_root: str) -> dict:
    task_id = "move_near"
    env_name = "google_robot_move_near_v0"
    task_dir = os.path.join(out_root, task_id)
    os.makedirs(task_dir, exist_ok=True)

    env = simpler_env.make(env_name)
    obs, _ = env.reset(seed=7)
    robot_base_pose = env.unwrapped.agent.get_state()["robot_root_pose"].p[:2]
    env.unwrapped.agent.set_base_pose(np.array([robot_base_pose[0] - 0.2, robot_base_pose[1] - 0.1]))
    obs, _, _, _, _ = env.step(np.zeros(7, dtype=np.float64))

    instruction = env.get_language_instruction()
    objs = get_objects_in_base(env)
    # Match source and target objects from unwrapped env attributes if available
    src_obj = getattr(env.unwrapped, "episode_source_obj", None)
    tgt_obj = getattr(env.unwrapped, "episode_target_obj", None)
    src = next((o for o in objs if src_obj is not None and o["name"] == src_obj.name), objs[0])
    tgt = next((o for o in objs if tgt_obj is not None and o["name"] == tgt_obj.name), objs[-1])

    sx, sy, sz = [float(v) for v in src["pos"]]
    tx, ty, tz = [float(v) for v in tgt["pos"]]
    # Place 0.08m beside target along direction from target toward source
    vec_xy = np.array([sx - tx, sy - ty])
    norm = float(np.linalg.norm(vec_xy)) + 1e-6
    px, py = tx + 0.085 * (vec_xy[0] / norm), ty + 0.085 * (vec_xy[1] / norm)
    print(f"[move_near] instruction={instruction} | src={src['name']} -> near {tgt['name']}")

    turns = []
    plan = [
        (
            "Turn 1 · Pre-grasp above source object",
            f"Task: '{instruction}'. Source object '{src['name']}' is at [{sx:.3f}, {sy:.3f}, {sz:.3f}]; "
            f"target '{tgt['name']}' is at [{tx:.3f}, {ty:.3f}, {tz:.3f}].\n"
            f"Move the open gripper (0) above '{src['name']}' at [{sx:.3f}, {sy:.3f}, {sz + 0.13:.3f}] with downward longitudinal axis [0, 0, -1].",
            [sx, sy, sz + 0.13, 0.0, 0.0, -1.0, 0.0, 1.0, 0.0, 0],
            35,
        ),
        (
            "Turn 2 · Descend & close gripper",
            f"The gripper is centered above '{src['name']}'. Descend to [{sx:.3f}, {sy:.3f}, {sz + 0.015:.3f}] "
            f"and close the fingers (1) to grasp '{src['name']}'.",
            [sx, sy, sz + 0.015, 0.0, 0.0, -1.0, 0.0, 1.0, 0.0, 1],
            32,
        ),
        (
            "Turn 3 · Lift & transport near target",
            f"With '{src['name']}' grasped (1), lift clear of neighboring objects and translate to [{px:.3f}, {py:.3f}, {max(sz, tz) + 0.13:.3f}], "
            f"positioned 0.085m beside '{tgt['name']}'.",
            [px, py, max(sz, tz) + 0.13, 0.0, 0.0, -1.0, 0.0, 1.0, 0.0, 1],
            40,
        ),
        (
            "Turn 4 · Lower & release near target",
            f"Lower '{src['name']}' to [{px:.3f}, {py:.3f}, {sz + 0.025:.3f}] beside '{tgt['name']}' and open the gripper (0).",
            [px, py, sz + 0.025, 0.0, 0.0, -1.0, 0.0, 1.0, 0.0, 0],
            25,
        ),
    ]

    for idx, (label, think, act, max_s) in enumerate(plan, start=1):
        prompt = prepare_prompt(env, instruction, update=(idx > 1))
        obs, tmeta, done = execute_turn(env, obs, idx, label, think, act, prompt, task_dir, max_steps=max_s)
        turns.append(tmeta)
        if done:
            break

    env.close()
    return {
        "id": task_id,
        "env_name": env_name,
        "title": f"{env_name} · {instruction}",
        "instruction": instruction,
        "succeeded": any(t["done"] for t in turns),
        "turns": turns,
    }


def record_open_drawer(out_root: str) -> dict:
    task_id = "open_drawer"
    env_name = "google_robot_open_drawer"
    task_dir = os.path.join(out_root, task_id)
    os.makedirs(task_dir, exist_ok=True)

    env = simpler_env.make(env_name)
    obs, _ = env.reset(seed=3)
    robot_base_pose = env.unwrapped.agent.get_state()["robot_root_pose"].p[:2]
    env.unwrapped.agent.set_base_pose(np.array([robot_base_pose[0] - 0.2, robot_base_pose[1] - 0.1]))
    obs, _, _, _, _ = env.step(np.zeros(7, dtype=np.float64))

    instruction = env.get_language_instruction()
    objs = get_objects_in_base(env)
    handles = [o for o in objs if "handle" in o["name"].lower()]
    handles.sort(key=lambda o: o["pos"][2])  # bottom, middle, top
    if "bottom" in instruction.lower() and handles:
        h = handles[0]
    elif "top" in instruction.lower() and handles:
        h = handles[-1]
    elif handles:
        h = handles[len(handles) // 2]
    else:
        h = {"name": "drawer_handle", "pos": np.array([0.55, 0.0, 0.22])}
    hx, hy, hz = [float(v) for v in h["pos"]]
    print(f"[open_drawer] instruction={instruction} | handle={h['name']} pos={[round(hx,3), round(hy,3), round(hz,3)]}")

    turns = []
    plan = [
        (
            "Turn 1 · Approach drawer handle horizontally",
            f"Task: '{instruction}'. Target handle '{h['name']}' is at [{hx:.3f}, {hy:.3f}, {hz:.3f}].\n"
            f"Approach horizontally along +x with longitudinal axis [1, 0, 0] and binormal [0, 0, 1] to pre-grasp pose "
            f"[{hx - 0.07:.3f}, {hy:.3f}, {hz:.3f}] with gripper open (0).",
            [hx - 0.07, hy, hz, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0],
            35,
        ),
        (
            "Turn 2 · Slip open gripper over handle",
            f"Move straight forward along +x to [{hx + 0.01:.3f}, {hy:.3f}, {hz:.3f}] while keeping the gripper open (0) so the fingers straddle '{h['name']}'.",
            [hx + 0.01, hy, hz, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0],
            20,
        ),
        (
            "Turn 3 · Close gripper on handle",
            f"Hold pose at [{hx + 0.01:.3f}, {hy:.3f}, {hz:.3f}] and close the gripper (1) firmly around '{h['name']}'.",
            [hx + 0.01, hy, hz, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 1],
            15,
        ),
        (
            "Turn 4 · Pull drawer open along -x",
            f"Keep the gripper closed (1) and pull straight back along -x to [{hx - 0.25:.3f}, {hy:.3f}, {hz:.3f}] to slide the drawer open.",
            [hx - 0.25, hy, hz, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 1],
            45,
        ),
    ]

    for idx, (label, think, act, max_s) in enumerate(plan, start=1):
        prompt = prepare_prompt(env, instruction, update=(idx > 1))
        obs, tmeta, done = execute_turn(env, obs, idx, label, think, act, prompt, task_dir, max_steps=max_s)
        turns.append(tmeta)
        if done:
            break

    env.close()
    return {
        "id": task_id,
        "env_name": env_name,
        "title": f"{env_name} · {instruction}",
        "instruction": instruction,
        "succeeded": any(t["done"] for t in turns),
        "turns": turns,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out_dir", type=str, required=True)
    args = parser.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    manifest = {
        "tasks": [
            record_pick_coke(args.out_dir),
            record_move_near(args.out_dir),
            record_open_drawer(args.out_dir),
        ]
    }
    out_json = os.path.join(args.out_dir, "simpler_rollouts.json")
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2, ensure_ascii=False)
    print(f"Saved manifest to {out_json}")
    for t in manifest["tasks"]:
        print(f"  - {t['id']} ({t['env_name']}): {len(t['turns'])} turns | succeeded={t['succeeded']}")


if __name__ == "__main__":
    main()
