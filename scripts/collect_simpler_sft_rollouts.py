"""Collect verified-success multi-turn SFT trajectories in SimplerEnv matching Qwen2VLGRPOTrainer's exact chat format.

Each saved episode ``<save_dir>/<ep_idx:04d>.json`` is a multi-turn ``system / user / assistant`` conversation
with ``280x280`` RGB frames under ``<save_dir>/img/`` and exact ``updated prompts:...`` feedback turns,
keeping only episodes that physically achieve ``done=True`` (reward=1.0) in SimplerEnv.
"""

from __future__ import annotations

import argparse
import json
import os
from typing import Dict, List, Tuple

import numpy as np
from PIL import Image

from open_r1.reward_simpler import (
    _get_gripper_frame,
    get_reward_from_env,
    init_mixed_env_with_variants,
)

SYSTEM_PROMPT = (
    "You are a helpful assistant that is good at calculating geometry, "
    "robotic manipulation, coding, mathematics."
)

FEEDBACK_PREFIX = (
    "Please tell me whether unwanted cases happen according to the image, "
    "including objects knocked over, object being moved, gripper misalignment, "
    "objects being moved in wanted fashion, collision, failure in grasping and so on. "
    "If no, we can safely move on to the next step. updated prompts:"
)


def get_objects_with_axes(env) -> List[Dict]:
    """Extract object 3D center, dimensions, and SVD longitudinal axis in robot base frame."""
    unwrapped = env.unwrapped
    world_to_base = unwrapped.get_articulations()[0].pose.to_transformation_matrix()
    objs = []
    if hasattr(unwrapped, "episode_objs"):
        for o in unwrapped.episode_objs:
            objs.append(o)
    elif hasattr(unwrapped, "obj"):
        objs.append(unwrapped.obj)

    out = []
    for obj in objs:
        obj_mat = obj.get_pose().to_transformation_matrix()
        verts = np.concatenate([cs.geometry.vertices for cs in obj.get_collision_shapes()], axis=0)
        tverts = (
            np.concatenate([verts, np.ones((verts.shape[0], 1))], axis=-1)
            @ obj_mat.T
            @ world_to_base.T
        )[:, :3]
        center = tverts.mean(0)
        dims = tverts.max(0) - tverts.min(0)
        _, _, vh = np.linalg.svd(tverts - center, full_matrices=False)
        la = vh[0] / (np.linalg.norm(vh[0]) + 1e-8)
        out.append({"name": obj.name, "pos": center, "dims": dims, "long_axis": la})
    return out


def compute_perp_binormal(long_axis: np.ndarray) -> Tuple[List[float], str]:
    """Compute horizontal gripper binormal perpendicular to a lying object's longitudinal axis."""
    la = np.asarray(long_axis, dtype=np.float64)
    if abs(float(la[2])) < 0.5:
        b = np.cross(np.array([0.0, 0.0, 1.0]), la)
        b[2] = 0.0
        n = float(np.linalg.norm(b))
        if n > 1e-6:
            b = b / n
            if b[0] < 0:
                b = -b
            return (
                [round(float(b[0]), 3), round(float(b[1]), 3), 0.0],
                f"perpendicular to horizontal longitudinal axis [{la[0]:.3f}, {la[1]:.3f}, {la[2]:.3f}]",
            )
    return (
        [0.0, 1.0, 0.0],
        f"horizontal across upright object (longitudinal axis [{la[0]:.3f}, {la[1]:.3f}, {la[2]:.3f}])",
    )


def fmt_action_line(vec: List[float]) -> str:
    vals = ", ".join(f"{float(v):.3f}" if i < 9 else f"{int(round(v))}" for i, v in enumerate(vec))
    return f"ACTION: np.array([{vals}])"


def collect_pick_coke_episode(seed: int, save_dir: str, ep_idx: int) -> bool:
    img_dir = os.path.join(save_dir, "img")
    os.makedirs(img_dir, exist_ok=True)

    env, rgb0, instruction, prompt0, _ = init_mixed_env_with_variants(
        scene="google_robot_pick_coke_can", seed=seed
    )
    img0_rel = os.path.join("img", f"ep{ep_idx:04d}_t0.png")
    Image.fromarray(rgb0).resize((280, 280)).save(os.path.join(save_dir, img0_rel))

    messages = [
        {"role": "system", "content": [{"type": "text", "text": SYSTEM_PROMPT}]},
        {
            "role": "user",
            "content": [
                {"type": "image", "image": img0_rel},
                {"type": "text", "text": prompt0},
            ],
        },
    ]

    done = False
    for turn_idx in range(4):
        objs = get_objects_with_axes(env)
        can = objs[0]
        cx, cy, cz = [float(v) for v in can["pos"]]
        (bx, by, bz), reason = compute_perp_binormal(can["long_axis"])
        gpos, _, _, _ = _get_gripper_frame(env)
        gx, gy, gz = [float(v) for v in gpos]

        if turn_idx == 0:
            act = [cx, cy, cz + 0.12, 0.0, 0.0, -1.0, bx, by, bz, 0]
            think = (
                f"The target {can['name']} is at [{cx:.3f}, {cy:.3f}, {cz:.3f}] and the gripper is at [{gx:.3f}, {gy:.3f}, {gz:.3f}]. "
                f"For a table-top grasp without collision, I set gripper longitudinal=[0.000, 0.000, -1.000] (pointing down) "
                f"and binormal=[{bx:.3f}, {by:.3f}, {bz:.3f}] ({reason}). "
                f"Step 1: move open gripper (0) to pre-grasp pose [{cx:.3f}, {cy:.3f}, {cz + 0.12:.3f}] above the can."
            )
            ans = f"Move the open gripper to the pre-grasp position above {can['name']}:\n{fmt_action_line(act)}"
        elif turn_idx == 1:
            act = [cx, cy, cz + 0.015, 0.0, 0.0, -1.0, bx, by, bz, 0]
            think = (
                f"No unwanted collision or knocking occurred. The gripper is now at [{gx:.3f}, {gy:.3f}, {gz:.3f}] aligned above "
                f"{can['name']} at [{cx:.3f}, {cy:.3f}, {cz:.3f}]. "
                f"Step 2: keep the gripper open (0) with binormal=[{bx:.3f}, {by:.3f}, {bz:.3f}] and descend vertically to grasp height [{cx:.3f}, {cy:.3f}, {cz + 0.015:.3f}]."
            )
            ans = f"Descend vertically with open fingers to straddle {can['name']}:\n{fmt_action_line(act)}"
        elif turn_idx == 2:
            act = [cx, cy, cz + 0.015, 0.0, 0.0, -1.0, bx, by, bz, 1]
            think = (
                f"No misalignment or collision occurred; the open fingers now straddle {can['name']} at [{cx:.3f}, {cy:.3f}, {cz:.3f}] "
                f"(gripper at [{gx:.3f}, {gy:.3f}, {gz:.3f}]). "
                f"Step 3: gripper closing is a standalone step — hold [{cx:.3f}, {cy:.3f}, {cz + 0.015:.3f}] and set gripper=1."
            )
            ans = f"Close the gripper firmly around {can['name']}:\n{fmt_action_line(act)}"
        else:
            act = [cx, cy, cz + 0.24, 0.0, 0.0, -1.0, bx, by, bz, 1]
            think = (
                f"The gripper is closed around {can['name']} at [{gx:.3f}, {gy:.3f}, {gz:.3f}] with no slippage. "
                f"Step 4: keep gripper=1 and lift straight up along +z to [{cx:.3f}, {cy:.3f}, {cz + 0.24:.3f}] to complete the pick task."
            )
            ans = f"Lift the grasped {can['name']} straight up:\n{fmt_action_line(act)}"

        assistant_text = f"<think>{think}</think><answer>\n{ans}\n</answer>"
        messages.append({"role": "assistant", "content": assistant_text})

        done, _, next_rgb, updated_prompt = get_reward_from_env(
            env, [np.array(act, dtype=np.float64)]
        )
        if done:
            break

        img_rel = os.path.join("img", f"ep{ep_idx:04d}_t{turn_idx + 1}.png")
        Image.fromarray(next_rgb).resize((280, 280)).save(os.path.join(save_dir, img_rel))
        messages.append(
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": img_rel},
                    {"type": "text", "text": f"{FEEDBACK_PREFIX}{updated_prompt}"},
                ],
            }
        )

    env.close()
    if not done:
        return False

    out_json = os.path.join(save_dir, f"{ep_idx:04d}.json")
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(messages, f, indent=2, ensure_ascii=False)
    return True


def main() -> None:
    parser = argparse.ArgumentParser(description="Collect verified SimplerEnv SFT episodes.")
    parser.add_argument("--save_dir", type=str, required=True)
    parser.add_argument("--target_episodes", type=int, default=16)
    parser.add_argument("--start_seed", type=int, default=100)
    parser.add_argument("--max_seed", type=int, default=119)
    args = parser.parse_args()

    os.makedirs(args.save_dir, exist_ok=True)
    collected = 0
    seed = args.start_seed
    attempts = 0

    while collected < args.target_episodes and seed <= args.max_seed:
        attempts += 1
        ok = collect_pick_coke_episode(seed=seed, save_dir=args.save_dir, ep_idx=collected)
        print(f"[SFT_COLLECT] seed={seed} -> success={ok} ({collected + (1 if ok else 0)}/{args.target_episodes})")
        if ok:
            collected += 1
        seed += 1

    if collected < 6:
        raise RuntimeError(f"Only collected {collected} verified SFT episodes out of {attempts} attempts.")
    print(f"=== SFT COLLECTION COMPLETE: {collected} verified episodes saved to {args.save_dir} ===")


if __name__ == "__main__":
    main()
