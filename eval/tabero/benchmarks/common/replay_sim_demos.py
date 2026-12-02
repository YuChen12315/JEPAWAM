#!/usr/bin/env python3
"""Replay LeRobot parquet actions in Isaac Lab (verify dataset content).

Actions always come from parquet ``actions`` (13D). HDF5 is used only to recover
``initial_state`` by matching the episode's first ``state`` eef pose to a demo.

Example:
  conda activate tabero
  source /home/yu/yu_workspace/Tabero/scripts/tools/set_replay_env.sh tabero_force_firm

  # GUI window by default (omit --headless)
  python eval/tabero/benchmarks/common/replay_sim_demos.py \\
    --task-suite libero_object --task-index 18

  python eval/tabero/benchmarks/common/replay_sim_demos.py \\
    --task-suite libero_object --task-index 18 --start-episode 192 --viz-force
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
from pathlib import Path

import numpy as np

_COMMON_DIR = Path(__file__).resolve().parent
_EVAL_TABERO = _COMMON_DIR.parents[1]  # eval/tabero
_OMEGA_ROOT = _COMMON_DIR.parents[3]
_DEFAULT_TABERO_ROOT = Path("/home/yu/yu_workspace/Tabero")
_DEFAULT_DATA_DIR = Path("/home/yu/yu_workspace/datasets/Tabero_Lerobot/tabero_libero_object")
_DEFAULT_REPLAYED = Path("/home/yu/yu_workspace/datasets/Isaaclab_Libero/replayed_demos")
_DEFAULT_ASSEMBLED = Path("/home/yu/yu_workspace/datasets/Isaaclab_Libero/assembled_hdf5")
_TABERO_FIRM_REPLAYED = Path(
    "/home/yu/yu_workspace/Tabero/benchmarks/datasets/tabero/firm_force/replayed_demos"
)
_TABERO_GENTLE_REPLAYED = Path(
    "/home/yu/yu_workspace/Tabero/benchmarks/datasets/tabero/gentle_force/replayed_demos"
)

CONTROL_MODE_TO_TASK = {
    "hybrid": "Isaac-Libero-Franka-Hybrid-ContactForce-v0",
    "tactile": "Isaac-Libero-Franka-Hybrid-Tactile-v0",
}
_ADVERBS = ("firmly", "tightly", "gently", "softly", "forcefully", "lightly", "delicately")


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Replay LeRobot parquet episodes in Isaac Lab (GUI by default)."
    )
    parser.add_argument("--task-suite", type=str, required=True, help="e.g. libero_object")
    parser.add_argument("--task-index", type=int, required=True, help="LeRobot task_index, e.g. 18")
    parser.add_argument(
        "--start-episode",
        type=int,
        default=None,
        help="LeRobot episode_index lower bound (inclusive). Default: all of this task_index.",
    )
    parser.add_argument("--data-dir", type=Path, default=_DEFAULT_DATA_DIR)
    parser.add_argument(
        "--control-mode",
        type=str,
        default="tactile",
        choices=sorted(CONTROL_MODE_TO_TASK.keys()),
        help="Replay env. Data was recorded with Replay-Camera-Tactile+7dpf; "
        "policy-style closed-loop replay uses Hybrid-Tactile (default).",
    )
    parser.add_argument("--task", type=str, default=None, help="Override gym env id.")
    parser.add_argument("--tabero-root", type=Path, default=_DEFAULT_TABERO_ROOT)
    parser.add_argument(
        "--hdf5-folder",
        type=Path,
        default=None,
        help="HDF5 dir for initial_state matching only (default: REPLAYED_DEMOS_DIR).",
    )
    parser.add_argument(
        "--action-source",
        type=str,
        default="auto",
        choices=("auto", "parquet", "hdf5"),
        help="auto: if parquet is a truncated prefix of HDF5 demo, use full HDF5 actions "
        "(and warn). parquet: always parquet. hdf5: always matched HDF5 demo actions.",
    )
    parser.add_argument("--viz-force", action="store_true")
    parser.add_argument(
        "--init-match-tol",
        type=float,
        default=1e-3,
        help="Max eef position distance to accept an HDF5 demo as initial_state source.",
    )
    from isaaclab.app import AppLauncher

    # Adds --headless / --device / --enable_cameras / etc. Do not redefine those flags.
    AppLauncher.add_app_launcher_args(parser)
    return parser


def _strip_adverb(prompt: str) -> str:
    text = " ".join((prompt or "").strip().lower().split())
    toks = text.split()
    if not toks:
        return text
    if toks[0] in _ADVERBS:
        toks = toks[1:]
    elif toks[-1] in _ADVERBS:
        toks = toks[:-1]
    return " ".join(toks)


def infer_task_id(task_suite: str, prompt: str, tabero_root: Path) -> int:
    """Map prompt → LIBERO physical task_id via suite config language_instruction."""
    cfg_path = tabero_root / "benchmarks" / "datasets" / "libero" / "config" / f"{task_suite}.json"
    if not cfg_path.exists():
        alt = _EVAL_TABERO / "benchmarks" / "datasets" / "libero" / "config" / f"{task_suite}.json"
        cfg_path = alt if alt.exists() else cfg_path
    if not cfg_path.exists():
        raise FileNotFoundError(f"Suite config not found: {cfg_path}")
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    base = _strip_adverb(prompt)
    for task in cfg.get("tasks", []):
        inst = " ".join(str(task.get("language_instruction", "")).strip().lower().split())
        if inst == base:
            return int(task["task_id"])
    raise RuntimeError(
        f"Cannot map prompt to task_id.\n  prompt={prompt!r}\n  base={base!r}\n  config={cfg_path}"
    )


def _hdf5_action_dim(path: Path) -> int | None:
    """Return actions.shape[-1] of the first demo, or None if unreadable."""
    import h5py

    try:
        with h5py.File(path, "r") as f:
            demos = [k for k in f["data"].keys() if str(k).startswith("demo_")]
            if not demos:
                return None
            return int(np.asarray(f["data"][demos[0]]["actions"]).shape[-1])
    except Exception:
        return None


def find_hdf5_for_task(
    hdf5_folders: Path | list[Path],
    task_suite: str,
    task_id: int,
    *,
    prefer_13d: bool = True,
) -> Path:
    """Resolve per-task HDF5 used only for initial_state.

    Prefers ``*_replayed_demo.hdf5`` with 13D actions (Tabero force demos) over
    legacy 8D ``*_demo.hdf5`` under Isaaclab_Libero/replayed_demos — the latter
    can match eef pose by coincidence but is the wrong corpus for parquet replay.
    """
    pattern = f"{task_suite}_task{int(task_id)}_*_demo.hdf5"
    folders = [hdf5_folders] if isinstance(hdf5_folders, Path) else list(hdf5_folders)
    tried: list[str] = []
    candidates: list[Path] = []
    for folder in folders:
        folder = Path(folder).expanduser().resolve()
        tried.append(str(folder))
        if not folder.is_dir():
            continue
        candidates.extend(sorted(folder.glob(pattern)))

    if not candidates:
        raise FileNotFoundError(
            f"No HDF5 matched {pattern}. Searched:\n  - " + "\n  - ".join(tried)
        )

    # Rank: 13D actions first, then filename containing 'replayed', then path order.
    scored: list[tuple[tuple, Path]] = []
    for p in candidates:
        dim = _hdf5_action_dim(p)
        score = (
            0 if (prefer_13d and dim == 13) else 1,
            0 if "replayed" in p.name else 1,
            str(p),
        )
        scored.append((score, p))
    scored.sort(key=lambda x: x[0])
    chosen = scored[0][1]
    dim = _hdf5_action_dim(chosen)
    print(
        f"[replay_sim] resolved HDF5 ({len(candidates)} candidates, action_dim={dim}): {chosen}"
    )
    if prefer_13d and dim is not None and dim != 13:
        print(
            "[replay_sim] WARNING: chosen HDF5 is not 13D; parquet actions are 13D. "
            "Prefer firm_force/gentle_force *replayed_demo.hdf5 for initial_state."
        )
    return chosen


def _axisangle_to_quat(aa: np.ndarray) -> np.ndarray:
    angle = float(np.linalg.norm(aa))
    if math.isclose(angle, 0.0):
        return np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
    axis = aa / angle
    half = angle / 2.0
    w = math.cos(half)
    xyz = axis * math.sin(half)
    return np.array([w, xyz[0], xyz[1], xyz[2]], dtype=np.float64)


def match_hdf5_demo_by_state0(
    hdf5_file: Path,
    state0: np.ndarray,
    *,
    tol: float,
    actions: np.ndarray | None = None,
) -> tuple[str | None, str]:
    """Return (demo_name, match_kind).

    match_kind: 'exact' | 'prefix' | 'pose' | 'none'
    """
    import h5py

    state0 = np.asarray(state0, dtype=np.float64).reshape(-1)
    if state0.size < 6:
        return None, "none"
    pos = state0[:3]
    quat = _axisangle_to_quat(state0[3:6])
    actions_np = None if actions is None else np.asarray(actions, dtype=np.float32)

    best_name: str | None = None
    best_score = float("inf")
    best_dpos = float("inf")
    exact_name: str | None = None
    prefix_name: str | None = None

    with h5py.File(hdf5_file, "r") as f:
        data = f["data"]
        demos = sorted(
            [k for k in data.keys() if str(k).startswith("demo_")],
            key=lambda x: int(str(x).split("_")[1]),
        )
        for name in demos:
            if actions_np is not None and "actions" in data[name]:
                a = np.asarray(data[name]["actions"], dtype=np.float32)
                if a.shape == actions_np.shape and np.allclose(a, actions_np, atol=1e-5):
                    exact_name = str(name)
                    break
                n = min(len(a), len(actions_np))
                if (
                    n > 0
                    and len(actions_np) < len(a)
                    and np.allclose(a[:n], actions_np[:n], atol=1e-5)
                ):
                    # Prefer longest matching prefix demo later via pose score if multiple;
                    # keep first prefix candidate tied to pose match below.
                    if prefix_name is None:
                        prefix_name = str(name)
            obs = data[name].get("obs", None)
            if obs is None or "eef_pose" not in obs:
                continue
            eef = np.asarray(obs["eef_pose"][0], dtype=np.float64)
            dpos = float(np.linalg.norm(eef[:3] - pos))
            dq = float(np.linalg.norm(eef[3:7] - quat))
            score = dpos + 0.1 * dq
            if score < best_score:
                best_score = score
                best_dpos = dpos
                best_name = str(name)
                # If this pose-best is also a prefix match, remember it.
                if actions_np is not None and "actions" in data[name]:
                    a = np.asarray(data[name]["actions"], dtype=np.float32)
                    n = min(len(a), len(actions_np))
                    if (
                        n > 0
                        and len(actions_np) < len(a)
                        and np.allclose(a[:n], actions_np[:n], atol=1e-5)
                    ):
                        prefix_name = str(name)

    if exact_name is not None:
        print(f"[replay_sim] matched HDF5 {exact_name} (exact 13D actions)")
        return exact_name, "exact"

    if prefix_name is not None and best_dpos <= float(tol):
        print(
            f"[replay_sim] matched HDF5 {prefix_name} (parquet is TRUNCATED prefix of HDF5 actions)"
        )
        return prefix_name, "prefix"

    if best_name is None:
        return None, "none"
    if best_dpos > float(tol):
        print(
            f"[replay_sim] best demo {best_name} dpos={best_dpos:.3e} > tol={tol}; "
            "will env.reset() without matched initial_state"
        )
        return None, "none"
    print(f"[replay_sim] matched HDF5 {best_name} (dpos={best_dpos:.3e})")
    return best_name, "pose"


def _load_hdf5_actions(hdf5_file: Path, demo_name: str) -> np.ndarray:
    import h5py

    with h5py.File(hdf5_file, "r") as f:
        return np.asarray(f["data"][demo_name]["actions"], dtype=np.float32)


def _read_hdf5_env_name(hdf5_file: Path) -> str | None:
    import h5py

    try:
        with h5py.File(hdf5_file, "r") as f:
            raw = f["data"].attrs.get("env_args", None)
            if raw is None:
                return None
            if isinstance(raw, bytes):
                raw = raw.decode("utf-8")
            info = json.loads(str(raw))
            return str(info.get("env_name")) if isinstance(info, dict) else None
    except Exception:
        return None


def main() -> None:
    parser = _build_parser()
    args = parser.parse_args()
    args.enable_cameras = True

    tabero_root = args.tabero_root.resolve()
    # Later insert(0) wins: put Tabero first, then Omega eval/tabero last so it
    # shadows Tabero's `benchmarks` package for viz_dataset_force imports.
    for p in (
        tabero_root / "scripts" / "tools",
        tabero_root,
        _OMEGA_ROOT,
        _COMMON_DIR,
        _EVAL_TABERO,
    ):
        sp = str(p)
        if sp in sys.path:
            sys.path.remove(sp)
        sys.path.insert(0, sp)
    os.chdir(tabero_root)

    if not os.environ.get("REPLAYED_DEMOS_DIR", "").strip() and _DEFAULT_REPLAYED.is_dir():
        # Do not force Isaaclab 8D corpus as REPLAYED_DEMOS_DIR; keep as fallback only.
        pass

    data_dir = args.data_dir.resolve()
    if not data_dir.exists():
        raise FileNotFoundError(data_dir)

    # Load by file path: Tabero also has package name `benchmarks.common`.
    import importlib.util

    _viz_path = _COMMON_DIR / "viz_dataset_force.py"
    _spec = importlib.util.spec_from_file_location("viz_dataset_force", _viz_path)
    if _spec is None or _spec.loader is None:
        raise ImportError(f"Cannot load {_viz_path}")
    _viz = importlib.util.module_from_spec(_spec)
    _spec.loader.exec_module(_viz)
    list_episodes_for_task_index = _viz.list_episodes_for_task_index
    load_episode_frames = _viz.load_episode_frames
    load_prompt_for_task_index = _viz.load_prompt_for_task_index

    task_index = int(args.task_index)
    prompt = load_prompt_for_task_index(data_dir, task_index)
    task_id = infer_task_id(args.task_suite, prompt, tabero_root)
    episodes = list_episodes_for_task_index(data_dir, task_index)
    if args.start_episode is not None:
        start = int(args.start_episode)
        episodes = [e for e in episodes if e >= start]
    if not episodes:
        raise RuntimeError(f"No episodes to replay for task_index={task_index} after --start-episode")

    print(f"[replay_sim] prompt: {prompt}")
    print(f"[replay_sim] task_suite={args.task_suite} task_index={task_index} -> task_id={task_id}")
    print(f"[replay_sim] episodes ({len(episodes)}): {episodes}")

    # Prefer Tabero firm/gentle 13D *replayed_demo.hdf5 (same source as LeRobot conversion).
    soft_adverbs = {"gently", "softly", "lightly", "delicately"}
    is_soft = bool(set(prompt.lower().split()) & soft_adverbs)
    preferred = (
        [_TABERO_GENTLE_REPLAYED]
        if is_soft
        else [_TABERO_FIRM_REPLAYED]
    )
    hdf5_candidates: list[Path] = []
    if args.hdf5_folder is not None:
        hdf5_candidates.append(Path(args.hdf5_folder))
    hdf5_candidates.extend(preferred)
    for env_key in ("REPLAYED_DEMOS_DIR", "HDF5_TRAJ_SOURCE_DIR"):
        raw = (os.environ.get(env_key) or "").strip()
        if raw:
            hdf5_candidates.append(Path(raw))
    hdf5_candidates.extend([_DEFAULT_REPLAYED, _DEFAULT_ASSEMBLED])
    seen: set[str] = set()
    hdf5_folders: list[Path] = []
    for p in hdf5_candidates:
        key = str(p.expanduser().resolve()) if p.exists() else str(p)
        if key in seen:
            continue
        seen.add(key)
        hdf5_folders.append(p)

    hdf5_file = find_hdf5_for_task(hdf5_folders, args.task_suite, task_id)
    print(f"[replay_sim] HDF5 (initial_state only): {hdf5_file}")
    recorded_env = _read_hdf5_env_name(hdf5_file)
    if recorded_env:
        print(f"[replay_sim] HDF5 recorded env_name: {recorded_env}")

    task_env = args.task or CONTROL_MODE_TO_TASK[args.control_mode]
    print(f"[replay_sim] env={task_env} headless={bool(getattr(args, 'headless', False))}")
    if recorded_env and recorded_env != task_env:
        print(
            "[replay_sim] WARNING: recording env != replay env.\n"
            f"  recorded success means joint/open-loop replay succeeded under:\n"
            f"    {recorded_env}\n"
            f"  while 7dpf actions are absolute EEF+force dumps; replaying them under:\n"
            f"    {task_env}\n"
            "  is a different controller and is NOT guaranteed to reproduce success.\n"
            "  Video 'looks successful' reflects the recording env, not Hybrid closed-loop."
        )

    from isaaclab.app import AppLauncher

    app_launcher = AppLauncher(args)
    simulation_app = app_launcher.app

    import gymnasium as gym
    import torch
    from isaaclab.utils.datasets import HDF5DatasetFileHandler
    from isaaclab_tasks.utils.parse_cfg import parse_env_cfg
    from tac_manip.utils.task_configs import setup_task_objects

    setup_task_objects(args.task_suite, task_id)

    env_cfg = parse_env_cfg(task_env, device=args.device, num_envs=1)
    env_cfg.env_name = task_env
    success_term = None
    if hasattr(env_cfg.terminations, "success"):
        success_term = env_cfg.terminations.success
        env_cfg.terminations.success = None
    # Disable ALL other terminations so mid-episode drops don't abort physics mid-replay.
    for term_name in list(vars(env_cfg.terminations).keys()):
        if term_name.startswith("_"):
            continue
        setattr(env_cfg.terminations, term_name, None)
    env_cfg.observations.policy.concatenate_terms = False
    env_cfg.sim.physx.enable_ccd = True

    env = gym.make(task_env, cfg=env_cfg).unwrapped

    force_viz = None
    if args.viz_force and "Isaac-Libero-Franka-Hybrid-" in task_env:
        from common.force_position_debug_viz import ForcePositionDebugVisualizer

        force_viz = ForcePositionDebugVisualizer()

    dataset_file_handler = HDF5DatasetFileHandler()
    dataset_file_handler.open(str(hdf5_file))
    episode_name_set = set(map(str, dataset_file_handler.get_episode_names()))

    trajs: list[tuple[int, np.ndarray, np.ndarray, list]] = []
    for ep in episodes:
        actions, _tgf, states, paths = load_episode_frames(  # type: ignore[misc]
            data_dir, ep, task_index=task_index, with_state=True, with_paths=True
        )
        trajs.append((ep, actions.astype(np.float32), states.astype(np.float32), list(paths)))

    idle = torch.zeros(env.action_space.shape, device=env.device)
    success_count = 0
    n_trunc = 0

    try:
        with torch.inference_mode():
            for ep_i, (ep_idx, actions_np, states_np, parquet_paths) in enumerate(trajs):
                if not simulation_app.is_running() or simulation_app.is_exiting():
                    break
                print(f"\n[replay_sim] ({ep_i + 1}/{len(trajs)}) episode_index={ep_idx} T={len(actions_np)}")
                for p in parquet_paths:
                    print(f"[replay_sim] parquet: {p}")
                if force_viz is not None:
                    try:
                        force_viz.reset()
                    except Exception:
                        pass

                demo_name, match_kind = match_hdf5_demo_by_state0(
                    hdf5_file,
                    states_np[0],
                    tol=float(args.init_match_tol),
                    actions=actions_np,
                )
                if demo_name is not None:
                    print(f"[replay_sim] hdf5 init: {hdf5_file} ({demo_name}, kind={match_kind})")

                # Choose which actions to step.
                step_actions_np = actions_np
                if demo_name is not None and args.action_source in ("auto", "hdf5"):
                    try:
                        hdf5_actions = _load_hdf5_actions(hdf5_file, demo_name)
                    except Exception as e:
                        hdf5_actions = None
                        print(f"[replay_sim] could not load HDF5 actions: {e}")
                    if hdf5_actions is not None:
                        if args.action_source == "hdf5":
                            step_actions_np = hdf5_actions
                            print(
                                f"[replay_sim] action_source=hdf5 T={len(step_actions_np)} "
                                f"(parquet T={len(actions_np)})"
                            )
                        elif match_kind == "prefix" or (
                            len(actions_np) < len(hdf5_actions)
                            and np.allclose(
                                hdf5_actions[: len(actions_np)], actions_np, atol=1e-5
                            )
                        ):
                            n_trunc += 1
                            step_actions_np = hdf5_actions
                            print(
                                f"[replay_sim] WARNING: parquet truncated "
                                f"{len(actions_np)}/{len(hdf5_actions)}; "
                                f"auto-using full HDF5 actions for fair replay"
                            )

                if demo_name is not None and demo_name in episode_name_set:
                    ep_data = dataset_file_handler.load_episode(demo_name, env.device)
                    if "initial_state" in ep_data.data:
                        initial_state = ep_data.get_initial_state()
                        env.reset_to(
                            initial_state,
                            torch.arange(1, device=env.device),
                            is_relative=True,
                        )
                    else:
                        print(f"[replay_sim] {demo_name} has no initial_state; env.reset()")
                        env.reset()
                else:
                    if demo_name is not None:
                        print(
                            f"[replay_sim] matched {demo_name} but not in handler names "
                            f"{sorted(episode_name_set)[:5]}...; env.reset()"
                        )
                    env.reset()

                for t in range(step_actions_np.shape[0]):
                    if not simulation_app.is_running() or simulation_app.is_exiting():
                        break
                    act = torch.as_tensor(step_actions_np[t], device=env.device, dtype=torch.float32)
                    if act.numel() != idle.shape[-1]:
                        raise RuntimeError(
                            f"Action dim mismatch: actions {act.numel()} vs env {idle.shape[-1]}"
                        )
                    batch = idle.clone()
                    batch[0] = act
                    env.step(batch)

                    if force_viz is not None:
                        try:
                            term = env.action_manager.get_term("arm_action")
                            debug = getattr(term, "debug_info", None)
                            if debug:
                                force_viz.update(debug)
                        except Exception:
                            pass

                if success_term is not None:
                    try:
                        ok = bool(success_term.func(env, **success_term.params)[0])
                    except Exception:
                        ok = False
                    if ok:
                        success_count += 1
                        print(f"[replay_sim] episode_index={ep_idx} SUCCESS")
                    else:
                        print(f"[replay_sim] episode_index={ep_idx} fail")
    finally:
        try:
            dataset_file_handler.close()
        except Exception:
            pass
        env.close()
        simulation_app.close()

    print(
        f"\n[replay_sim] done. success={success_count}/{len(trajs)} "
        f"(task_index={task_index}, truncated_parquet_fixed={n_trunc}, "
        f"action_source={args.action_source})"
    )


if __name__ == "__main__":
    main()
