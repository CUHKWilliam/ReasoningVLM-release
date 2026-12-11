"""SimplerEnv prompt builder, 10-DoF gripper controller, and online reward interface."""

import base64
import os
import re
from io import BytesIO
from typing import Any, List, Optional, Sequence, Tuple

import cv2
import numpy as np
import simpler_env
from PIL import Image
from scipy.spatial.transform import Rotation as R
from simpler_env.utils.env.observation_utils import get_image_from_maniskill2_obs_dict

DEFAULT_SIMPLER_ENVS = ["google_robot_move_near_v0"]

SUPPORTED_SIMPLER_ENVS = [
    "google_robot_pick_coke_can",
    "google_robot_move_near_v0",
    "google_robot_open_drawer",
    "google_robot_close_drawer",
    "google_robot_place_in_closed_drawer",
    "google_robot_spoon_on_towel",
    "google_robot_stack_cube",
    "google_robot_put_eggplant_in_basket",
    "google_robot_carrot_on_plate",
]


def get_active_env_names(env_names: Optional[Sequence[str]] = None) -> List[str]:
    """Resolve active SimplerEnv task names from argument, env var, or defaults."""
    if env_names:
        return list(env_names)
    raw = os.getenv("SIMPLER_ENV_NAMES", "").strip()
    if raw:
        parsed = [name.strip() for name in raw.split(",") if name.strip()]
        if parsed:
            return parsed
    return list(DEFAULT_SIMPLER_ENVS)


def format_array(arr: np.ndarray) -> str:
    return "[" + ",".join(f"{float(ele):.3f}" for ele in arr) + "]"


def world_to_base_transform(env, points: np.ndarray) -> np.ndarray:
    world_to_base_mat = env.unwrapped.get_articulations()[0].pose.to_transformation_matrix()
    homog = np.concatenate([points, np.ones((points.shape[0], 1))], axis=-1)
    return (homog @ world_to_base_mat.T)[:, :3]


def _get_robot_uid(env) -> str:
    cur = env
    for _ in range(10):
        if hasattr(cur, "robot_uid"):
            return str(cur.robot_uid)
        if hasattr(cur, "env"):
            cur = cur.env
        else:
            break
    return str(getattr(env.unwrapped, "robot_uid", ""))


def revert_axis_if_necessary(axis: np.ndarray) -> np.ndarray:
    axis = axis.copy()
    max_idx = int(np.argmax(np.abs(axis)))
    if max_idx == 2 and axis[2] > 0:
        axis = -axis
    elif max_idx == 1 and axis[1] < 0:
        axis = -axis
    elif max_idx == 0 and axis[0] < 0:
        axis = -axis
    return axis


def query_vlm_model(messages: list, model: Optional[str] = None, stream: bool = False):
    """Optional external VLM scene-description helper using environment variables."""
    from openai import OpenAI

    api_key = os.getenv("DASHSCOPE_API_KEY") or os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise RuntimeError(
            "Missing API key: set DASHSCOPE_API_KEY (or OPENAI_API_KEY) in your environment."
        )
    base_url = os.getenv(
        "DASHSCOPE_BASE_URL", "https://dashscope.aliyuncs.com/compatible-mode/v1"
    )
    vlm_model = model or os.getenv("VLM_SCENE_MODEL", "qwen2.5-vl-72b-instruct")
    client = OpenAI(api_key=api_key, base_url=base_url)

    kwargs = {"model": vlm_model, "messages": messages, "stream": stream}
    if "o1" not in vlm_model:
        kwargs["temperature"] = 0.9
        kwargs["top_p"] = 0.6

    completion = client.chat.completions.create(**kwargs)
    if stream:
        return completion
    return completion.choices[0].message.content


def encode_image(image) -> str:
    """Resize an image (path, ndarray, or PIL.Image) to 280x280 and base64-encode as JPEG."""
    if isinstance(image, str):
        pil_img = Image.open(image).convert("RGB").resize((280, 280))
    elif isinstance(image, np.ndarray):
        pil_img = Image.fromarray(image).convert("RGB").resize((280, 280))
    elif isinstance(image, Image.Image):
        pil_img = image.convert("RGB").resize((280, 280))
    else:
        raise TypeError(f"Unsupported image type: {type(image)}")

    buffered = BytesIO()
    pil_img.save(buffered, format="JPEG")
    return base64.b64encode(buffered.getvalue()).decode("utf-8")


def _get_gripper_frame(env) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    robot_links = env.unwrapped.get_articulations()[0].get_links()
    left_pos = right_pos = wrist_pos = None
    for robot_link in robot_links:
        if robot_link.name in ("link_finger_tip_left", "left_finger_link"):
            left_pos = robot_link.get_pose().p
        elif robot_link.name in ("link_finger_tip_right", "right_finger_link"):
            right_pos = robot_link.get_pose().p
        elif robot_link.name in ("link_gripper", "gripper_bar_link", "gripper_link"):
            wrist_pos = robot_link.get_pose().to_transformation_matrix()[:-1, -1]

    if left_pos is None or right_pos is None or wrist_pos is None:
        raise RuntimeError(
            "Could not locate gripper finger/wrist links in robot articulation."
        )

    left_pos, right_pos, wrist_pos = world_to_base_transform(
        env, np.stack([left_pos, right_pos, wrist_pos], axis=0)
    )
    gripper_pos = (left_pos + right_pos) / 2.0
    longitudinal = gripper_pos - wrist_pos
    longitudinal = longitudinal / (np.linalg.norm(longitudinal) + 1e-8)
    binormal = right_pos - left_pos
    binormal = binormal / (np.linalg.norm(binormal) + 1e-8)
    normal = np.cross(longitudinal, binormal)
    return gripper_pos, longitudinal, binormal, normal


def prepare_prompt(
    env,
    instruction: str,
    update: bool = False,
    scene_observation: str = "",
) -> str:
    """Build geometric scene prompt for SimplerEnv multi-step VLM reasoning."""
    object_infos = []
    obj_mats = []
    is_part = []
    objs = []
    unwrapped = env.unwrapped

    if hasattr(unwrapped, "episode_objs"):
        objs = list(unwrapped.episode_objs)
        obj_mats = [None for _ in objs]
        is_part = [False for _ in objs]
    elif hasattr(unwrapped, "obj"):
        objs = [unwrapped.obj]
        obj_mats = [None]
        is_part = [False]

    if hasattr(unwrapped, "drawer_obj"):
        for visual_body in unwrapped.drawer_obj.get_visual_bodies():
            if "handle1" in visual_body.name or "handle2" in visual_body.name:
                continue
            objs.append(visual_body)
            obj_mats.append(unwrapped.drawer_obj.get_pose().to_transformation_matrix())
            is_part.append(True)

    world_to_base_mat = unwrapped.get_articulations()[0].pose.to_transformation_matrix()
    obj_poses, obj_locations, obj_dimensions = [], [], []

    for idx, obj in enumerate(objs):
        if not is_part[idx]:
            obj_mat = obj.get_pose().to_transformation_matrix()
            vertices = [cs.geometry.vertices for cs in obj.get_collision_shapes()]
        else:
            obj_mat = obj_mats[idx]
            hl = obj.half_lengths
            local_vertices = np.linspace(-hl, hl, 30)
            local_vertices = (
                np.concatenate([local_vertices, np.ones((local_vertices.shape[0], 1))], axis=-1)
                @ obj.local_pose.to_transformation_matrix().T
            )[:, :3]
            vertices = [local_vertices]

        vertices = np.concatenate(vertices, axis=0)
        transformed_vertices = (
            np.concatenate([vertices, np.ones((vertices.shape[0], 1))], axis=-1)
            @ obj_mat.T
            @ world_to_base_mat.T
        )[:, :3]

        cov = np.cov(transformed_vertices.T)
        values, vectors = np.linalg.eigh(cov)
        order = np.flip(values.argsort())
        longitudinal_axis, binormal, normal = vectors[:, order].copy()
        obj_poses.append(np.stack([longitudinal_axis, binormal, normal], axis=-1))

        height = transformed_vertices[:, 2].max() - transformed_vertices[:, 2].min()
        vertices_xy = transformed_vertices[:, :2]
        cov_xy = np.cov(vertices_xy.T)
        values_xy, vectors_xy = np.linalg.eigh(cov_xy)
        proj_long = vertices_xy @ vectors_xy[:, values_xy.argmax()]
        proj_short = vertices_xy @ vectors_xy[:, values_xy.argmin()]
        length = proj_long.max() - proj_long.min()
        width = proj_short.max() - proj_short.min()

        obj_dimensions.append(np.stack([length, width, height]))
        obj_locations.append(transformed_vertices.mean(0))

    for idx, obj in enumerate(objs):
        obj_pose = obj_poses[idx]
        obj_pose[0] = revert_axis_if_necessary(obj_pose[0])
        obj_pose[1] = revert_axis_if_necessary(obj_pose[1])
        obj_pose[2] = revert_axis_if_necessary(obj_pose[2])
        object_info = (
            f"object:{obj.name}. 3D positions (x,y,z):{format_array(obj_locations[idx])}. "
            f"dimensions (length, width, height): {format_array(obj_dimensions[idx])}. "
            f"Longitudinal axis (longest axis of the object): {format_array(obj_pose[0])}. "
            f"Normal(shortest axis of the object): {format_array(obj_pose[2])}. "
            f"Lateral axis/Binormal: {format_array(obj_pose[1])}."
        )
        object_infos.append(object_info)

    object_infos_str = "\n".join(object_infos)
    gripper_pos, gripper_long, gripper_binormal, gripper_normal = _get_gripper_frame(env)

    scene_info = (
        f"{object_infos_str}\n"
        f"Robot gripper. 3D coordinate (x,y,z): {format_array(gripper_pos)}. "
        f"Longitudinal axis(gripper approaching / pointing direction): {format_array(gripper_long)}. "
        f"Binormal(or lateral axis, the gripper closing/opening direction. Max opening distance: 0.1, "
        f"can only grasp object with the side less than 0.1): {format_array(gripper_binormal)}. "
        f"Normal: {format_array(gripper_normal)}."
    )

    if not update:
        return (
            f"Scene information:\n{scene_info}\n"
            f"Scene observation:\n{scene_observation}\n"
            "moving forward: +x direction\n"
            "moving up: +z direction\n"
            "moving left: +y coordinate\n\n"
            f"The task: {instruction}.\n"
            "Please, 1. Figure out the following steps to achieve the task. "
            "2. For each step, solve for the gripper longitudinal axis, binormal, normal, and gripper locations "
            "for achieving the task. Notice that once grasped, the robot gripper is rigidly attached to the object, "
            "meaning the robot gripper rotation and the grasped item's rotation is the same.\n"
            "You should reason step by step in a chain-of-thought fashion. You can start your reasoning from analyzing "
            "the scenes. You should pay attention to potential collision between gripper and objects. Add proper offset "
            "if appropriate. Please explain your answer in details.\n"
            "You should output a numpy array as the gripper target to move. It should be a standalone line and start "
            "this line strictly with `ACTION:`. It is in shape of 10: np.array([gripper x location, gripper y location, "
            "gripper z location, 3 dimension for gripper longitudinal axis, 3 dimension for gripper lateral(binormal) "
            "axis, gripper opening/close (0 for opening, 1 for closing)]).\n"
            "Since we don't know what will happen after the next move, you only need to predict the next action, "
            "and discuss the future action given different situations after the next move.\n"
            "To grasp something, the gripper lateral axis should be perpendicular to object's longitudinal axis. "
            "For grasping table-top object, the gripper longitudinal should be np.array([0, 0, -1]) (pointing downwards).\n"
            "Gripper opening/closing should be a standalone step.\n\n"
            "Please not only output your answer but also output your reasoning process: "
            "<think>Your thinking process here</think><answer>Your answer here</answer>"
        )

    return (
        f"Updated scene info: {scene_info},\n"
        "Please move on to the next action. "
        "<think>Your thinking process here</think><answer>Your answer here</answer>"
    )


_FLOAT_RE = re.compile(r"[-+]?(?:\d*\.\d+|\d+\.?)(?:[eE][-+]?\d+)?")


def get_actions_from_response(response: str) -> List[np.ndarray]:
    """Safely parse 10-DoF target action vectors from lines starting with `ACTION:`."""
    action_list: List[np.ndarray] = []
    for raw_line in response.splitlines():
        line = raw_line.strip()
        if not line.startswith("ACTION:"):
            continue
        payload = line.split("ACTION:", 1)[1].strip()
        numbers = _FLOAT_RE.findall(payload)
        if len(numbers) == 10:
            try:
                action = np.array([float(v) for v in numbers], dtype=np.float64)
                action_list.append(action)
            except ValueError:
                continue
    return action_list


def calculate_transformation_from_two_pair_of_directions(
    directions1: np.ndarray, directions2: np.ndarray
) -> np.ndarray:
    source_points = np.stack([directions1[0], directions1[1], np.zeros(3)], axis=0)
    target_points = np.stack([directions2[0], directions2[1], np.zeros(3)], axis=0)
    transform_mat = cv2.estimateAffine3D(source_points, target_points, force_rotation=True)[0][:3, :3]
    return transform_mat


def calculate_delta_action(env, target: np.ndarray) -> Tuple[np.ndarray, bool]:
    """Convert a 10-DoF gripper target pose into a bounded 7-DoF SimplerEnv delta action."""
    tolerance = 0.005
    max_delta_loc = 0.03
    max_delta_rot = 0.09

    current_pos, current_long, current_binormal, _ = _get_gripper_frame(env)

    delta_pos = target[:3] - current_pos
    action_pos = np.clip(delta_pos, a_min=-max_delta_loc, a_max=max_delta_loc)

    target_dirs = np.stack([target[3:6], target[6:9]], axis=0)
    current_dirs = np.stack([current_long, current_binormal], axis=0)
    trans_mat = calculate_transformation_from_two_pair_of_directions(current_dirs, target_dirs)
    delta_rot = R.from_matrix(trans_mat).as_euler("xyz")
    action_rot = np.clip(delta_rot, a_min=-max_delta_rot, a_max=max_delta_rot)

    target_gripper_state = float(target[9])
    if _get_robot_uid(env) == "widowx":
        action_rot *= 0.0
        target_gripper_state = 1.0 if target_gripper_state == 0 else -1.0
    else:
        if target_gripper_state == 0:
            target_gripper_state = -1.0

    action = np.concatenate([action_pos, action_rot, np.array([target_gripper_state])], axis=0)
    achieved = bool(np.linalg.norm(action[:6]) < tolerance)
    return action, achieved


def extract_rgb_from_obs(env, obs=None) -> np.ndarray:
    """Extract HxWx3 uint8 RGB image from either wrapped SimplerEnv obs or raw ManiSkill2 obs."""
    if obs is None:
        obs = env.unwrapped.get_obs()
    if isinstance(obs, dict):
        if "rgb" in obs:
            arr = np.asarray(obs["rgb"])
            return arr[..., :3].astype(np.uint8) if arr.dtype != np.uint8 else arr[..., :3]
        try:
            return get_image_from_maniskill2_obs_dict(env, obs)
        except KeyError:
            pass
        image_dict = obs.get("image", {})
        if isinstance(image_dict, dict) and image_dict:
            preferred = ["overhead_camera", "3rd_view_camera", "base_camera"]
            cam_keys = [k for k in preferred if k in image_dict] + [
                k for k in image_dict.keys() if k not in preferred
            ]
            for cam in cam_keys:
                cam_obs = image_dict[cam]
                if not isinstance(cam_obs, dict):
                    continue
                if "rgb" in cam_obs:
                    arr = np.asarray(cam_obs["rgb"])[..., :3]
                    return (np.clip(arr, 0, 1) * 255).astype(np.uint8) if arr.dtype != np.uint8 else arr
                if "Color" in cam_obs:
                    arr = np.asarray(cam_obs["Color"])[..., :3]
                    if np.issubdtype(arr.dtype, np.floating):
                        arr = (np.clip(arr, 0.0, 1.0) * 255.0).astype(np.uint8)
                    else:
                        arr = arr.astype(np.uint8)
                    return arr
    raise KeyError(f"Could not extract RGB image from obs keys: {list(obs.keys()) if isinstance(obs, dict) else type(obs)}")


def get_reward_from_env(env, action_list: Sequence[np.ndarray], max_step_cnt: int = 50):
    """Execute parsed 10-DoF target actions in SimplerEnv and return reward & updated prompt."""
    final_reward = 0.0
    done = False
    frames = []
    info = {}
    obs, _, _, _, info = env.step(np.zeros(7, dtype=np.float64))

    for raw_target in action_list:
        target = np.array(raw_target, dtype=np.float64).copy()
        step_cnt = 0
        achieved = False
        while not achieved and step_cnt < max_step_cnt:
            try:
                if target[5] > 0:
                    target[3:6] *= -1.0
                delta_action, achieved = calculate_delta_action(env, target)
                obs, dense_reward, done, truncated, info = env.step(delta_action)
                step_cnt += 1
                final_reward = float(dense_reward)
            except Exception as exc:
                print(f"Error in calculate_delta_action: {exc}")
                final_reward = max(-1.0, final_reward - 1.0)
                done = False
                break
            frames.append(extract_rgb_from_obs(env, obs)[:, :, ::-1])
            if done:
                break

    env.last_frames = frames
    env.last_info = {
        k: (bool(v) if isinstance(v, (bool, np.bool_)) else float(v) if isinstance(v, (int, float, np.number)) else str(v))
        for k, v in (info or {}).items()
        if k != "episode_stats"
    }
    updated_prompt = prepare_prompt(env, env.get_language_instruction(), update=True)
    return done, final_reward, extract_rgb_from_obs(env, obs), updated_prompt


def init_mixed_env_with_variants(
    scene: Optional[str] = None,
    delta_x: float = 0.0,
    delta_y: float = 0.0,
    env_idx: int = 0,
    env_name_idx: int = 0,
    process_index: int = 0,
    env_names: Optional[Sequence[str]] = None,
    seed: Optional[int] = None,
    reuse_env: Optional[Any] = None,
):
    """Create (or reuse) and reset a SimplerEnv task instance and return initial RGB and prompt."""
    if scene is not None:
        env_name = scene
    else:
        env_name_list = sorted(get_active_env_names(env_names))
        env_name = env_name_list[env_name_idx % len(env_name_list)]

    if reuse_env is not None and getattr(reuse_env, "env_name", None) == env_name:
        env = reuse_env
        print(f"Reusing SimplerEnv '{env_name}' on process {process_index} (seed={seed})")
    else:
        if reuse_env is not None:
            try:
                reuse_env.close()
            except Exception:
                pass
        env = simpler_env.make(env_name)
        env.env_name = env_name
        print(f"Created SimplerEnv '{env_name}' on process {process_index} (seed={seed})")

    obs = None
    if seed is not None:
        obs, _ = env.reset(seed=int(seed))
    else:
        num_resets = max(1, int(env_idx))
        for _ in range(num_resets):
            obs, _ = env.reset()

    env_spec = env.spec.id.lower()
    if not any(k in env_spec for k in ("eggplant", "cube", "carrot", "spoon")):
        robot_base_pose = env.unwrapped.agent.get_state()["robot_root_pose"].p[:2]
        env.unwrapped.agent.set_base_pose(
            np.array([robot_base_pose[0] - 0.2, robot_base_pose[1] - 0.1])
        )
        obs, _, _, _, _ = env.step(np.zeros(7, dtype=np.float64))

    instruction = env.get_language_instruction()
    rgb = extract_rgb_from_obs(env, obs)
    prompt = prepare_prompt(env, instruction, update=False)
    return env, rgb, instruction, prompt, env_name


def simpler_reward(completions, envs, **kwargs):
    completion_contents = [completion[-1]["content"] for completion in completions]
    return [
        get_reward_from_env(envs[idx], get_actions_from_response(content))
        for idx, content in enumerate(completion_contents)
    ]
