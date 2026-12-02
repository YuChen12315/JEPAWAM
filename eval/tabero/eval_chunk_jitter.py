"""Measure action-chunk jitter from live Tabero simulation rollouts.

Aligned with ``run_task_evaluations.py`` / ``inference_client.py`` defaults:
Hybrid-Tactile env + full 13D force-position actions (not IK/7D).

  python eval/tabero/eval_chunk_jitter.py \
    --config config/A2AWM_tabero.yaml \
    --baseline-config /home/yu/yu_workspace/Omega-Touch/config/DACO_WM_tabero.yaml \
    --a2a-ckpt /path/to/a2awm.pth \
    --baseline-ckpt /path/to/deco_wm.pth \
    --baseline-name DECO_WM \
    --task-id 0 --replan-k 4 --num-experiments 3 --headless

``replan_k`` must be in ``[1, chunk_size-1]`` so overlap metrics are defined.
Default horizon is long enough for libero_object task0 (~180+ steps).
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import sys
import traceback
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
TABERO_ROOT = REPO_ROOT / "eval" / "tabero"
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(TABERO_ROOT))

# LiberoTaskConfig resolves config/USD via LIBERO_* env or CWD-relative abspath.
# Running from A2A (not Tabero) would otherwise look for A2A/benchmarks/... and fail.
_LIBERO_ROOT = TABERO_ROOT / "benchmarks" / "datasets" / "libero"
os.environ.setdefault("LIBERO_CONFIG_DIR", str(_LIBERO_ROOT / "config"))
os.environ.setdefault("LIBERO_ASSETS_DATA_DIR", str(_LIBERO_ROOT / "USD"))

from models import create_model  # noqa: E402
from benchmarks.mymodel.inference import (  # noqa: E402
    load_task_latent,
    postprocess,
    prepare_tabero_config,
    preprocess,
    resolve_task_index,
)


def _jerk(actions: torch.Tensor) -> torch.Tensor:
    """Mean L2 of second differences along time. actions: [T, D]."""
    if actions.shape[0] < 3:
        return actions.new_zeros(())
    d2 = actions[2:] - 2 * actions[1:-1] + actions[:-2]
    return d2.norm(dim=-1).mean()


def _compare_chunks(previous: torch.Tensor, current: torch.Tensor, k: int) -> dict[str, float]:
    """Compare two live predictions at a boundary after ``k`` executed actions."""
    if not 0 < k < previous.shape[0]:
        raise ValueError(f"boundary index k={k} must be in [1, {previous.shape[0] - 1}]")
    overlap = previous[k:] - current[: previous.shape[0] - k]
    splice = torch.cat((previous[: k + 1], current[:1]), dim=0)
    return {
        "boundary_l2": float((previous[k] - current[0]).norm().item()),
        "overlap_rmse": float(overlap.square().mean().sqrt().item()),
        "jerk_ratio": float((_jerk(splice) / _jerk(previous).clamp_min(1e-6)).item()),
    }


def _load_task_instruction(task_config_path: Path, task_id: int) -> str:
    with task_config_path.open("r", encoding="utf-8") as f:
        task_config = json.load(f)
    for task in task_config["tasks"]:
        if int(task["task_id"]) == task_id:
            return str(task["language_instruction"])
    raise KeyError(f"task_id={task_id} was not found in {task_config_path}")


def _build_prompt(instruction: str, adverb: str) -> str:
    instruction = instruction.strip()
    adverb = adverb.strip()
    if not adverb or adverb.lower() in instruction.lower().split():
        return instruction
    return f"{adverb} {instruction}"


def _axisangle2quat(axisangle: np.ndarray) -> np.ndarray:
    angle = float(np.linalg.norm(axisangle))
    if math.isclose(angle, 0.0):
        return np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
    xyz = axisangle / angle * math.sin(angle / 2.0)
    return np.asarray([math.cos(angle / 2.0), *xyz], dtype=np.float32)


def _quat2axisangle(quat: np.ndarray) -> np.ndarray:
    q = np.asarray(quat, dtype=np.float32).copy()
    q[0] = np.clip(q[0], -1.0, 1.0)
    denom = np.sqrt(max(0.0, 1.0 - float(q[0] * q[0])))
    if math.isclose(float(denom), 0.0):
        return np.zeros(3, dtype=np.float32)
    return q[1:] * (2.0 * math.acos(float(q[0])) / denom)


def _camera_image(env, camera_name: str, target_size: tuple[int, int, int]) -> np.ndarray:
    frames = env.unwrapped.scene[camera_name].data.output["rgb"].detach().cpu().numpy()
    height, width = frames.shape[1:3]
    pad = max(0, (width - height) // 2)
    if pad:
        frames = np.pad(
            frames,
            ((0, 0), (pad, pad), (0, 0), (0, 0)),
            mode="constant",
            constant_values=0,
        )
    image = cv2.resize(frames[0], target_size[:2])
    if image.dtype != np.uint8:
        if np.issubdtype(image.dtype, np.floating) and image.size and image.max() <= 1.0:
            image = image * 255.0
        image = np.clip(image, 0, 255).astype(np.uint8)
    return image


def _task_state(obs: dict) -> np.ndarray:
    pose = obs["policy"]["eef_pose"][0].detach().cpu().numpy().astype(np.float32)
    gripper = obs["policy"]["gripper_pos"][0].detach().cpu().numpy().reshape(-1)
    return np.concatenate((pose[:3], _quat2axisangle(pose[3:7]), gripper[:1])).astype(np.float32)


def _load_model(model_name: str, model_cfg: dict, checkpoint_path: str, device: torch.device):
    cfg = dict(model_cfg)
    for drop_key in ("series_name", "name", "model_name"):
        cfg.pop(drop_key, None)
    print(f"[{model_name}] building model...", flush=True)
    net = create_model(model_name, **cfg)
    print(f"[{model_name}] loading checkpoint: {checkpoint_path}", flush=True)
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    if isinstance(checkpoint, dict) and isinstance(checkpoint.get("model"), dict):
        checkpoint = checkpoint["model"]
    missing, unexpected = net.load_state_dict(checkpoint, strict=False)
    if missing:
        print(f"[{model_name}] missing checkpoint keys: {len(missing)}", flush=True)
    if unexpected:
        print(f"[{model_name}] unexpected checkpoint keys: {len(unexpected)}", flush=True)
    print(f"[{model_name}] moving to {device}...", flush=True)
    return net.to(device).eval()


@torch.no_grad()
def _predict(
    net,
    *,
    mode: str,
    cfg: dict,
    device: torch.device,
    image: np.ndarray,
    wrist_image: np.ndarray,
    state: np.ndarray,
    prompt_tokens: torch.Tensor,
    prompt_mask: torch.Tensor,
    act_hist: torch.Tensor | None,
) -> tuple[torch.Tensor, torch.Tensor]:
    img1, img2, obs, _, _ = preprocess(
        image, wrist_image, state, None, None, cfg, device=device
    )
    imgs = torch.stack((img1, img2), dim=1)
    # T5 latents are stored as bf16; match training / inference_client autocast.
    with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
        if mode == "a2a":
            assert act_hist is not None
            prediction = net(
                imgs,
                None,
                prompt=prompt_tokens,
                act=None,
                obs=obs,
                attn_mask=prompt_mask,
                training=False,
                act_hist=act_hist,
            )
        else:
            prediction = net(
                imgs,
                None,
                prompt=prompt_tokens,
                act=None,
                obs=obs,
                attn_mask=prompt_mask,
                training=False,
            )

    normalized = prediction.squeeze(0).detach().float()
    physical = postprocess(normalized.cpu(), cfg)
    if physical.ndim != 2 or physical.shape[1] < 7:
        raise ValueError(f"Expected predicted action chunks with >=7 dims, got {tuple(physical.shape)}")
    return normalized, physical.cpu()


_CONTROL_MODE_TO_ENV = {
    "diffik": "Isaac-Libero-Franka-IK-v0",
    "osc": "Isaac-Libero-Franka-OscPose-v0",
    "hybrid": "Isaac-Libero-Franka-Hybrid-ContactForce-v0",
    "tactile": "Isaac-Libero-Franka-Hybrid-Tactile-v0",
}

_DEFAULT_BASELINE_CONFIG = Path("/home/yu/yu_workspace/Omega-Touch/config/DACO_WM_tabero.yaml")


def _env_command(command: np.ndarray, control_mode: str) -> np.ndarray:
    """Match ``inference_client.py`` action slicing for each control mode."""
    command = np.asarray(command, dtype=np.float32).reshape(-1)
    if control_mode in ("hybrid", "tactile"):
        if command.shape[0] < 13:
            raise ValueError(
                f"{control_mode} expects >=13D actions, got shape {command.shape}. "
                "Use the Tabero Hybrid action head, not a 7D IK ablation."
            )
        return command[:13]
    if control_mode == "diffik":
        if command.shape[0] < 7:
            raise ValueError(f"diffik expects >=7D actions, got shape {command.shape}")
        return np.concatenate((command[:3], _axisangle2quat(command[3:6]), command[6:7]))
    if control_mode == "osc":
        if command.shape[0] < 7:
            raise ValueError(f"osc expects >=7D actions, got shape {command.shape}")
        return command[:7]
    raise ValueError(f"Unsupported control mode: {control_mode}")


def _action_compare_dim(control_mode: str, action_dim: int) -> int:
    if control_mode in ("hybrid", "tactile"):
        return min(13, action_dim)
    return min(7, action_dim)


def _model_configs(
    a2a_config: dict | None, baseline_config: dict | None, args
) -> list[tuple[str, str, dict, str, dict]]:
    entries = []
    if args.a2a_ckpt:
        if a2a_config is None:
            raise ValueError("--a2a-ckpt requires --config")
        entries.append(("A2AWM", args.a2a_ckpt, dict(a2a_config["model"]), "a2a", a2a_config))
    if args.baseline_ckpt:
        if baseline_config is None:
            raise ValueError("--baseline-ckpt requires --baseline-config")
        baseline_cfg = dict(baseline_config["model"])
        for key in (
            "hist_len",
            "latent_dim",
            "hist_noise_std",
            "lambda_fm",
            "lambda_ae",
            "lambda_ic",
            "lambda_ic0",
            "lambda_img",
            "series_name",
        ):
            baseline_cfg.pop(key, None)
        entries.append(
            (args.baseline_name, args.baseline_ckpt, baseline_cfg, "baseline", baseline_config)
        )
    if not entries:
        raise ValueError("Provide at least one of --a2a-ckpt or --baseline-ckpt")
    return entries


def _format_metric(value: float | None) -> str:
    return f"{value:.6f}" if value is not None else "n/a"


def _normalize_action(action: torch.Tensor, cfg: dict) -> torch.Tensor:
    """Match ``TaberoLeRobotDataset._normalize_action`` / inverse of ``postprocess``."""
    data_cfg = cfg["data"]
    norm_type = data_cfg.get("norm_type", "mean_std")
    if norm_type in ("min_max", "minmax"):
        action_min = torch.tensor(data_cfg["action_min"], dtype=torch.float32)
        action_max = torch.tensor(data_cfg["action_max"], dtype=torch.float32)
        return (action - action_min) / (action_max - action_min + 1e-8)
    action_mean = torch.tensor(data_cfg["action_mean"], dtype=torch.float32)
    action_std = torch.tensor(data_cfg["action_std"], dtype=torch.float32).clamp_min(1e-8)
    return (action - action_mean) / action_std


def _init_act_hist_from_state(
    state_7d: np.ndarray,
    *,
    action_dim: int,
    hist_len: int,
    cfg: dict,
    device: torch.device,
) -> torch.Tensor:
    """Cold-start history aligned with dataset episode-start front-fill.

    Training pads missing past actions by repeating the first future action, not
    zeros. Normalized zeros == dataset action mean and yank the arm toward the
    mean pose/force. Here we seed with current eef state and zero contact forces.
    """
    phys = torch.zeros(action_dim, dtype=torch.float32)
    state = torch.as_tensor(state_7d, dtype=torch.float32).flatten()
    phys[: min(7, state.numel(), action_dim)] = state[: min(7, state.numel(), action_dim)]
    norm = _normalize_action(phys, cfg)
    return norm.view(1, 1, action_dim).expand(1, hist_len, action_dim).clone().to(device)


def _episode_names(handler) -> list[str]:
    names = handler.get_episode_names()

    def episode_index(name) -> int:
        match = re.search(r"\d+", str(name))
        if match is None:
            raise ValueError(f"Unrecognized HDF5 episode name: {name!r}")
        return int(match.group())

    return sorted(names, key=episode_index)


def _run_model(
    *,
    model_name: str,
    mode: str,
    net,
    cfg: dict,
    env,
    success_term,
    args,
    instruction: str,
    prompt: str,
    prompt_tokens: torch.Tensor,
    prompt_mask: torch.Tensor,
    device: torch.device,
    episode_handler,
    episode_names: list[str],
) -> dict:
    chunk_size = int(cfg["model"]["chunk_size"])
    hist_len = int(cfg["model"].get("hist_len", chunk_size))
    action_dim = int(cfg["model"]["action_dim"])
    compare_dim = _action_compare_dim(args.control_mode, action_dim)
    if not 0 < args.replan_k < chunk_size:
        raise ValueError(f"--replan-k must be between 1 and chunk_size-1 ({chunk_size - 1})")
    metrics: list[dict[str, float]] = []
    rollouts = []

    for exp_idx in range(args.num_experiments):
        print(
            f"[{model_name}] experiment {exp_idx + 1}/{args.num_experiments}: reset...",
            flush=True,
        )
        if getattr(net, "reset", None) is not None:
            net.reset()
        if episode_handler is not None and episode_names:
            episode_name = episode_names[exp_idx % len(episode_names)]
            episode_data = episode_handler.load_episode(episode_name, env.unwrapped.device)
            obs, _ = env.reset()
            if "initial_state" in episode_data.data:
                initial_state = episode_data.get_initial_state()
                obs, _ = env.reset_to(
                    initial_state,
                    torch.arange(1, device=env.unwrapped.device),
                    is_relative=True,
                )
        else:
            obs, _ = env.reset()

        records: list[dict] = []
        pair_records: list[dict] = []
        previous_prediction: torch.Tensor | None = None
        total_steps = 0
        success_steps = 0
        succeeded = False
        terminated_episode = False
        history: torch.Tensor | None = None
        if mode == "a2a":
            # Seed after reset_to so state matches the demo initial pose.
            history = _init_act_hist_from_state(
                _task_state(obs),
                action_dim=action_dim,
                hist_len=hist_len,
                cfg=cfg,
                device=device,
            )

        for inference_idx in range(args.max_inference_steps):
            image = _camera_image(env, args.camera_names[0], args.target_image_size)
            wrist_image = _camera_image(env, args.camera_names[1], args.target_image_size)
            state = _task_state(obs)
            normalized, prediction = _predict(
                net,
                mode=mode,
                cfg=cfg,
                device=device,
                image=image,
                wrist_image=wrist_image,
                state=state,
                prompt_tokens=prompt_tokens,
                prompt_mask=prompt_mask,
                act_hist=history if mode == "a2a" else None,
            )
            # Match dataset episode-start: front-fill hist with the first future action.
            if mode == "a2a" and inference_idx == 0:
                history = (
                    normalized[0]
                    .detach()
                    .to(device=device, dtype=torch.float32)
                    .view(1, 1, action_dim)
                    .expand(1, hist_len, action_dim)
                    .clone()
                )
                normalized, prediction = _predict(
                    net,
                    mode=mode,
                    cfg=cfg,
                    device=device,
                    image=image,
                    wrist_image=wrist_image,
                    state=state,
                    prompt_tokens=prompt_tokens,
                    prompt_mask=prompt_mask,
                    act_hist=history,
                )
            if prediction.shape[0] != chunk_size:
                raise ValueError(
                    f"{model_name} predicted {prediction.shape[0]} actions, expected chunk_size={chunk_size}"
                )
            if prediction.shape[1] < compare_dim:
                raise ValueError(
                    f"{model_name} predicted action_dim={prediction.shape[1]}, "
                    f"need >= {compare_dim} for control_mode={args.control_mode}"
                )
            compare_pred = prediction[:, :compare_dim]

            if previous_prediction is not None:
                pair_metric = _compare_chunks(
                    previous_prediction, compare_pred, args.replan_k
                )
                pair_metric.update({"boundary_step": total_steps, "inference_idx": inference_idx})
                metrics.append(pair_metric)
                pair_records.append(pair_metric)

            execute_count = args.replan_k
            record = {
                "inference_idx": inference_idx,
                "start_step": total_steps,
                "executed_steps": 0,
                "state_7d": state.tolist(),
                "predicted_actions": compare_pred.tolist(),
            }
            records.append(record)

            for action_idx in range(execute_count):
                env_command = _env_command(prediction[action_idx].numpy(), args.control_mode)
                obs, _, terminated, truncated, _ = env.step(
                    torch.as_tensor(env_command, dtype=torch.float32, device=env.unwrapped.device)
                    .reshape(1, -1)
                )
                total_steps += 1
                record["executed_steps"] += 1
                if mode == "a2a":
                    history = torch.cat((history[:, 1:], normalized[action_idx : action_idx + 1].unsqueeze(0)), dim=1)

                if bool(terminated[0]) or bool(truncated[0]):
                    terminated_episode = True
                    break
                if success_term is not None:
                    if bool(success_term.func(env, **success_term.params)[0]):
                        success_steps += 1
                        if success_steps >= args.num_success_steps:
                            succeeded = True
                            break
                    else:
                        success_steps = 0

            previous_prediction = compare_pred
            if terminated_episode or succeeded:
                break

        rollouts.append(
            {
                "experiment": exp_idx,
                "prompt": prompt,
                "instruction": instruction,
                "success": succeeded,
                "terminated": terminated_episode,
                "simulation_steps": total_steps,
                "chunks": records,
                "chunk_pairs": pair_records,
            }
        )
        print(
            f"[{model_name}] experiment {exp_idx + 1}/{args.num_experiments}: "
            f"steps={total_steps}, replans={len(records)}, pairs={len(pair_records)}, "
            f"success={succeeded}"
        )

    return {
        "n_pairs": len(metrics),
        "boundary_l2": float(np.mean([m["boundary_l2"] for m in metrics])) if metrics else None,
        "overlap_rmse": float(np.mean([m["overlap_rmse"] for m in metrics])) if metrics else None,
        "jerk_ratio": float(np.mean([m["jerk_ratio"] for m in metrics])) if metrics else None,
        "rollouts": rollouts,
    }


def _parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=REPO_ROOT / "config/A2AWM_tabero.yaml")
    parser.add_argument(
        "--baseline-config",
        type=Path,
        default=_DEFAULT_BASELINE_CONFIG,
        help="DECO/DACO yaml (inf_step/action_dim). Default: Omega-Touch DACO_WM_tabero.yaml",
    )
    parser.add_argument("--a2a-ckpt", type=str)
    parser.add_argument("--baseline-ckpt", type=str)
    parser.add_argument("--baseline-name", type=str, default="DECO_WM")
    parser.add_argument("--task-suite", type=str, default="libero_object")
    parser.add_argument("--task-id", type=int, default=0)
    parser.add_argument("--language-instruction", type=str, default="")
    parser.add_argument("--prompt-adverb", type=str, default="firmly")
    parser.add_argument(
        "--control-mode",
        choices=tuple(_CONTROL_MODE_TO_ENV),
        default="tactile",
        help="Must match run_task_evaluations (default: tactile / Hybrid-Tactile + 13D).",
    )
    parser.add_argument("--task", type=str, default="")
    parser.add_argument("--hdf5-folder", type=Path, default=None)
    parser.add_argument(
        "--replan-k",
        type=int,
        default=4,
        help="Executed steps per chunk; must be < chunk_size for overlap metrics.",
    )
    parser.add_argument("--num-experiments", type=int, default=1)
    parser.add_argument(
        "--max-inference-steps",
        type=int,
        default=120,
        help="Max replans. Default 120 keeps env steps >= task0 success horizon at replan_k=1.",
    )
    parser.add_argument("--num-success-steps", type=int, default=8)
    parser.add_argument("--seed", type=int, default=11)
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--headless", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--camera-names", nargs=2, default=("agentview_cam", "eye_in_hand_cam"))
    parser.add_argument("--target-image-size", nargs=3, type=int, default=(224, 224, 3))
    parser.add_argument(
        "--output",
        type=Path,
        default=REPO_ROOT / "eval/tabero/eval_result/chunk_jitter",
    )
    return parser.parse_args()


def main():
    args = _parse_args()
    if args.num_experiments < 1:
        raise ValueError("--num-experiments must be positive")
    if args.max_inference_steps < 2:
        raise ValueError("--max-inference-steps must be at least 2 to form a chunk pair")
    if args.num_success_steps < 1:
        raise ValueError("--num-success-steps must be positive")

    a2a_config = prepare_tabero_config(args.config) if args.a2a_ckpt else None
    baseline_config = (
        prepare_tabero_config(args.baseline_config) if args.baseline_ckpt else None
    )
    model_entries = _model_configs(a2a_config, baseline_config, args)
    primary_config = a2a_config or baseline_config
    assert primary_config is not None
    chunk_size = int(primary_config["model"]["chunk_size"])
    if not 0 < args.replan_k < chunk_size:
        raise ValueError(f"--replan-k must be between 1 and chunk_size-1 ({chunk_size - 1})")
    env_steps_budget = args.max_inference_steps * args.replan_k
    if env_steps_budget < 200:
        print(
            f"[warn] env step budget={env_steps_budget} "
            f"(max_inference_steps={args.max_inference_steps} * replan_k={args.replan_k}); "
            "libero_object task0 usually needs ~180+ steps for success.",
            flush=True,
        )

    instruction = args.language_instruction.strip()
    if not instruction:
        task_config_path = TABERO_ROOT / "benchmarks/datasets/libero/config" / f"{args.task_suite}.json"
        instruction = _load_task_instruction(task_config_path, args.task_id)
    prompt = _build_prompt(instruction, args.prompt_adverb)
    data_cfg = primary_config["data"]
    task_index = resolve_task_index(prompt, data_cfg["data_dir"])
    # Keep latents on CPU until after AppLauncher — CUDA before Kit init can abort silently.
    prompt_tokens, prompt_mask = load_task_latent(
        task_index,
        data_cfg.get("t5_latent_dir") or Path(data_cfg["data_dir"]) / "t5_latent",
        torch.device("cpu"),
    )

    os.environ.setdefault("USE_RELATIVE_MODE", "False")
    if args.hdf5_folder is None:
        hdf5_env = os.environ.get("HDF5_TRAJ_SOURCE_DIR", "").strip()
        args.hdf5_folder = Path(hdf5_env) if hdf5_env else None
    if args.hdf5_folder is not None:
        os.environ["HDF5_TRAJ_SOURCE_DIR"] = str(args.hdf5_folder)

    from isaaclab.app import AppLauncher

    app_launcher = AppLauncher(headless=args.headless, enable_cameras=True, num_envs=1)
    simulation_app = app_launcher.app

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    prompt_tokens = prompt_tokens.to(device)
    prompt_mask = prompt_mask.to(device=device, dtype=torch.bool)

    from isaaclab.utils.datasets import HDF5DatasetFileHandler
    from isaaclab_tasks.utils import import_packages
    from benchmarks.common.closedloop_policy_inference import (
        ClosedLoopArguments,
        ClosedLoopPolicyInference,
    )

    from tac_manip.utils.task_configs import setup_task_objects

    setup_task_objects(args.task_suite, args.task_id)
    import_packages("isaaclab_tasks", ["utils", ".mdp", "pick_place"])
    if not args.task:
        args.task = _CONTROL_MODE_TO_ENV[args.control_mode]
    print(f"Using task environment: {args.task} for control mode: {args.control_mode}", flush=True)
    inference_args = ClosedLoopArguments(
        task=args.task,
        num_envs=1,
        seed=args.seed,
        device=str(device),
    )
    inferencer = ClosedLoopPolicyInference(inference_args)
    env, _, success_term = inferencer.create_sim_environment()

    episode_handler = None
    episode_names: list[str] = []
    if args.hdf5_folder is not None:
        hdf5_path = args.hdf5_folder / f"{args.task_suite}_task{args.task_id}_demo.hdf5"
        candidates = sorted(args.hdf5_folder.glob(f"{args.task_suite}_task{args.task_id}_*_demo.hdf5"))
        if not candidates and hdf5_path.exists():
            candidates = [hdf5_path]
        if candidates:
            episode_handler = HDF5DatasetFileHandler()
            episode_handler.open(str(candidates[0]))
            episode_names = _episode_names(episode_handler)
            print(f"Using HDF5 initial states from {candidates[0]}", flush=True)
        else:
            raise FileNotFoundError(f"No initial-state HDF5 found for task: {args.hdf5_folder}")

    results = {}
    output_path = None
    try:
        for model_name, checkpoint_path, model_cfg, mode, run_cfg in model_entries:
            net = _load_model(model_name, model_cfg, checkpoint_path, device)
            print(f"[{model_name}] starting rollouts...", flush=True)
            result = _run_model(
                model_name=model_name,
                mode=mode,
                net=net,
                cfg=run_cfg,
                env=env,
                success_term=success_term,
                args=args,
                instruction=instruction,
                prompt=prompt,
                prompt_tokens=prompt_tokens,
                prompt_mask=prompt_mask,
                device=device,
                episode_handler=episode_handler,
                episode_names=episode_names,
            )
            result["checkpoint"] = checkpoint_path
            results[model_name] = result
            del net
            if device.type == "cuda":
                torch.cuda.empty_cache()

        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        args.output.mkdir(parents=True, exist_ok=True)
        output_path = args.output / f"chunk_jitter_{args.task_suite}_task{args.task_id}_{timestamp}.json"
        payload = {
            "task_suite": args.task_suite,
            "task_id": args.task_id,
            "control_mode": args.control_mode,
            "task": args.task,
            "prompt": prompt,
            "replan_k": args.replan_k,
            "num_experiments": args.num_experiments,
            "max_inference_steps": args.max_inference_steps,
            "seed": args.seed,
            "camera_names": args.camera_names,
            "initial_action_history": (
                "A2A: state-based seed then front-fill with first predicted action; "
                "baseline: unused"
            ),
            "hdf5_folder": str(args.hdf5_folder) if args.hdf5_folder is not None else None,
            "models": results,
        }
        with output_path.open("w", encoding="utf-8") as f:
            json.dump(payload, f, ensure_ascii=False, indent=2)

        # Print before Kit teardown — env.close() can abort the process on tactile cameras.
        print(f"\nSaved raw chunks and jitter metrics to {output_path}")
        print(f"replan_k={args.replan_k}  control_mode={args.control_mode}  task={args.task}")
        for model_name, result in results.items():
            rolls = result.get("rollouts") or []
            n_ok = sum(1 for r in rolls if r.get("success"))
            print(
                f"{model_name}: success={n_ok}/{len(rolls)}  pairs={result['n_pairs']}  "
                f"boundary_l2={_format_metric(result['boundary_l2'])}  "
                f"overlap_rmse={_format_metric(result['overlap_rmse'])}  "
                f"jerk_ratio={_format_metric(result['jerk_ratio'])}"
            )
        sys.stdout.flush()
    except Exception:
        # SimulationApp.close() tears down the framework and can swallow the traceback.
        traceback.print_exc()
        sys.stdout.flush()
        sys.stderr.flush()
        raise
    finally:
        # Hybrid-Tactile tiled cameras often segfault in env.close(); close the app directly.
        try:
            env.close()
        except Exception as exc:
            print(f"[warn] env.close() failed (ignored): {exc}", flush=True)
        try:
            simulation_app.close()
        except Exception as exc:
            print(f"[warn] simulation_app.close() failed (ignored): {exc}", flush=True)


if __name__ == "__main__":
    main()
