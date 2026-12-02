#!/usr/bin/env python3
"""Replay one firm and one gentle training episode per object as a force baseline.

Actions are the 13D training actions. They are executed in the same Hybrid-Tactile
env as policy eval, so the low-level force loop is closed. Per episode this writes
the same files as inference ``debug_mode=5``:

  <debug_path>/<suite>/task_<id>/<adverb>/<timestamp>/exp_000_force.json
  <debug_path>/<suite>/task_<id>/<adverb>/<timestamp>/exp_000_force.png

``squeeze_pred`` is the squeeze decoded from the replayed action.
``squeeze_meas`` is the contact-sensor squeeze used by the controller (EMA).

Selection is deterministic: for each LIBERO object, the earliest episode of the
prefix prompt ``firmly <instruction>`` and ``gently <instruction>``.

Example:
  conda activate tabero
  source /home/yu/yu_workspace/Tabero/scripts/tools/set_replay_env.sh inference
  python eval/tabero/benchmarks/common/replay_train_force_baseline.py --headless
  python eval/tabero/benchmarks/common/replay_train_force_baseline.py --list-only
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import subprocess
import sys
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import numpy as np

_COMMON_DIR = Path(__file__).resolve().parent
_EVAL_TABERO = _COMMON_DIR.parents[1]
_OMEGA_ROOT = _COMMON_DIR.parents[3]
_DEFAULT_TABERO_ROOT = Path("/home/yu/yu_workspace/Tabero")
_DEFAULT_DATA_DIR = Path("/home/yu/yu_workspace/datasets/Tabero_Lerobot/tabero_libero_object")
_DEFAULT_OUT = _EVAL_TABERO / "eval_result" / "replay_baseline"

# Same objects as run_task_evaluations.py (task 4 ketchup is not in the force set).
_DEFAULT_TASK_IDS = (0, 1, 2, 3, 5, 6, 7, 8, 9)
_FIRM_PREFER = ("firmly", "tightly")
_GENTLE_PREFER = ("gently", "softly")
_ADVERBS = ("firmly", "tightly", "gently", "softly", "forcefully", "lightly", "delicately")


@dataclass(frozen=True)
class ReplayJob:
    task_id: int
    task_name: str
    group: str
    adverb: str
    prompt: str
    task_index: int
    episode_index: int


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


def _adverb_of(prompt: str) -> str:
    toks = set((prompt or "").lower().split())
    for adverb in ("firmly", "tightly", "gently", "softly"):
        if adverb in toks:
            return adverb
    return ""


def _load_suite_tasks(tabero_root: Path, task_suite: str) -> list[dict]:
    cfg_path = tabero_root / "benchmarks" / "datasets" / "libero" / "config" / f"{task_suite}.json"
    if not cfg_path.exists():
        alt = _EVAL_TABERO / "benchmarks" / "datasets" / "libero" / "config" / f"{task_suite}.json"
        cfg_path = alt if alt.exists() else cfg_path
    if not cfg_path.exists():
        raise FileNotFoundError(cfg_path)
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    return list(cfg.get("tasks", []))


def _index_episodes(data_dir: Path) -> dict[int, list[int]]:
    import pyarrow.parquet as pq

    found: dict[int, set[int]] = {}
    files = sorted((data_dir / "data").rglob("*.parquet"))
    if not files:
        raise FileNotFoundError(f"No parquet under {data_dir / 'data'}")
    for fp in files:
        table = pq.read_table(fp, columns=["episode_index", "task_index"])
        for ep, ti in zip(table["episode_index"].to_pylist(), table["task_index"].to_pylist()):
            found.setdefault(int(ti), set()).add(int(ep))
    return {ti: sorted(eps) for ti, eps in found.items()}


def select_jobs(
    data_dir: Path,
    tabero_root: Path,
    task_suite: str,
    task_ids: list[int],
) -> list[ReplayJob]:
    """One firm episode and one gentle episode for each requested object."""
    name_to_idx_path = data_dir / "task_name_to_idx.json"
    if not name_to_idx_path.exists():
        raise FileNotFoundError(name_to_idx_path)
    name_to_idx = json.loads(name_to_idx_path.read_text(encoding="utf-8"))
    episodes_by_task = _index_episodes(data_dir)

    by_instruction: dict[str, list[tuple[str, int, str]]] = {}
    for prompt, task_index in name_to_idx.items():
        adverb = _adverb_of(prompt)
        if not adverb:
            continue
        base = _strip_adverb(prompt)
        by_instruction.setdefault(base, []).append((str(prompt), int(task_index), adverb))

    jobs: list[ReplayJob] = []
    for task in _load_suite_tasks(tabero_root, task_suite):
        task_id = int(task["task_id"])
        if task_id not in task_ids:
            continue
        instruction = " ".join(str(task.get("language_instruction", "")).strip().lower().split())
        candidates = by_instruction.get(instruction, [])
        if not candidates:
            raise RuntimeError(f"No training prompt for task_id={task_id}: {instruction!r}")
        for group, prefer in (("firm", _FIRM_PREFER), ("gentle", _GENTLE_PREFER)):
            chosen = _pick_prompt(candidates, prefer)
            if chosen is None:
                raise RuntimeError(f"No {group} prompt for task_id={task_id}: {instruction!r}")
            prompt, task_index, adverb = chosen
            eps = episodes_by_task.get(task_index, [])
            if not eps:
                raise RuntimeError(f"No episode for task_index={task_index} prompt={prompt!r}")
            jobs.append(
                ReplayJob(
                    task_id=task_id,
                    task_name=str(task.get("task_name", f"task_{task_id}")),
                    group=group,
                    adverb=adverb,
                    prompt=prompt,
                    task_index=task_index,
                    episode_index=int(eps[0]),
                )
            )
    if not jobs:
        raise RuntimeError(f"No jobs for task_ids={task_ids}")
    return jobs


def _pick_prompt(
    candidates: list[tuple[str, int, str]],
    prefer: tuple[str, ...],
) -> tuple[str, int, str] | None:
    """Prefer the prefix wording (``firmly pick up ...``) then the smallest task_index."""
    for adverb in prefer:
        prefixed = [c for c in candidates if c[2] == adverb and c[0].lower().startswith(adverb + " ")]
        pool = prefixed or [c for c in candidates if c[2] == adverb]
        if pool:
            return sorted(pool, key=lambda c: c[1])[0]
    return None


def _print_jobs(jobs: list[ReplayJob]) -> None:
    print(f"[replay_baseline] {len(jobs)} episodes ({len(jobs) // 2} objects x firm/gentle)")
    for job in jobs:
        print(
            f"  task_id={job.task_id} {job.group:6s} adverb={job.adverb:7s} "
            f"task_index={job.task_index:3d} episode={job.episode_index:4d} | {job.prompt}"
        )


def _as_float(value) -> float:
    if value is None:
        return float("nan")
    if hasattr(value, "detach"):
        value = value.detach().cpu().numpy()
    arr = np.asarray(value, dtype=np.float64).reshape(-1)
    if arr.size == 0 or not np.isfinite(arr[0]):
        return float("nan")
    return float(arr[0])


def _finger_mags_from_obs(obs) -> tuple[float, float]:
    """|fL|, |fR| from policy gripper_net_force, matching inference debug_mode=5."""
    try:
        policy = obs.get("policy", {}) if isinstance(obs, dict) else {}
        gnf = policy.get("gripper_net_force", None)
        if gnf is None:
            return float("nan"), float("nan")
        if hasattr(gnf, "detach"):
            gnf = gnf.detach().cpu().numpy()
        f = np.asarray(gnf, dtype=np.float32)[0]
        while f.ndim > 2:
            f = f[-1]
        return float(np.linalg.norm(f[0])), float(np.linalg.norm(f[1]))
    except Exception:
        return float("nan"), float("nan")


def _save_force_record(
    out_dir: Path,
    *,
    task_suite: str,
    task_id: int,
    adverb: str,
    prompt: str,
    success: bool,
    squeeze_pred: list[float],
    squeeze_meas: list[float],
    ap_pred: list[float],
    ap_meas: list[float],
    fL_mag_pred: list[float],
    fR_mag_pred: list[float],
    fL_mag_meas: list[float],
    fR_mag_meas: list[float],
    extra: dict,
) -> Path:
    """Same JSON/PNG layout as inference_client.save_experiment_force_record."""
    out_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "task_suite": task_suite,
        "task_id": int(task_id),
        "exp_idx": 0,
        "adverb_used": adverb,
        "prompt": prompt,
        "success": bool(success),
        "terminated": False,
        "truncated": False,
        "num_frames": int(len(squeeze_pred)),
        "squeeze_pred": [float(x) for x in squeeze_pred],
        "squeeze_meas": [float(x) for x in squeeze_meas],
        "ap_pred": [float(x) for x in ap_pred],
        "ap_meas": [float(x) for x in ap_meas],
        "fL_mag_pred": [float(x) for x in fL_mag_pred],
        "fR_mag_pred": [float(x) for x in fR_mag_pred],
        "fL_mag_meas": [float(x) for x in fL_mag_meas],
        "fR_mag_meas": [float(x) for x in fR_mag_meas],
        "baseline": "train_action_replay",
    }
    payload.update(extra)
    json_path = out_dir / "exp_000_force.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False)

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    n = len(squeeze_pred)
    if n == 0:
        return json_path
    t = np.arange(n)
    fig, axs = plt.subplots(4, 1, figsize=(10, 10.4), sharex=True)
    status = "SUCCESS" if success else "FAIL"
    fig.suptitle(
        f"[{status}] train-replay {task_suite} task{task_id} | adverb={adverb}\n{prompt}",
        fontsize=10,
    )
    axs[0].plot(t, squeeze_pred, label="squeeze_pred", color="tab:red", linewidth=1.2)
    axs[0].plot(t, squeeze_meas, label="squeeze_meas", color="tab:blue", linewidth=1.2)
    axs[0].set_ylabel("squeeze")
    axs[0].legend(loc="upper right", fontsize=8)
    axs[0].grid(True, alpha=0.3)
    axs[1].plot(t, ap_pred, label="ap_pred", color="tab:orange", linewidth=1.2)
    axs[1].plot(t, ap_meas, label="ap_meas", color="tab:green", linewidth=1.2)
    axs[1].set_ylabel("applied |F|")
    axs[1].legend(loc="upper right", fontsize=8)
    axs[1].grid(True, alpha=0.3)
    axs[2].plot(t, fL_mag_pred, label="|fL| pred", color="tab:purple", linewidth=1.2)
    axs[2].plot(t, fR_mag_pred, label="|fR| pred", color="tab:brown", linewidth=1.2)
    axs[2].set_ylabel("finger force pred")
    axs[2].legend(loc="upper right", fontsize=8)
    axs[2].grid(True, alpha=0.3)
    axs[3].plot(t, fL_mag_meas, label="|fL| meas", color="tab:cyan", linewidth=1.2)
    axs[3].plot(t, fR_mag_meas, label="|fR| meas", color="tab:pink", linewidth=1.2)
    axs[3].set_ylabel("finger force meas")
    axs[3].set_xlabel("step")
    axs[3].legend(loc="upper right", fontsize=8)
    axs[3].grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_dir / "exp_000_force.png", dpi=120)
    plt.close(fig)
    return json_path


def _mean(values: list[float]) -> float | None:
    arr = np.asarray(values, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    if arr.size == 0:
        return None
    return float(arr.mean())


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Replay one firm + one gentle training episode per object and save debug_mode=5 forces."
    )
    parser.add_argument("--task-suite", type=str, default="libero_object")
    parser.add_argument(
        "--task-ids",
        type=int,
        nargs="+",
        default=list(_DEFAULT_TASK_IDS),
        help="LIBERO object ids. Default skips task 4 (not in the force training set).",
    )
    parser.add_argument("--data-dir", type=Path, default=_DEFAULT_DATA_DIR)
    parser.add_argument("--tabero-root", type=Path, default=_DEFAULT_TABERO_ROOT)
    parser.add_argument("--debug-path", type=Path, default=_DEFAULT_OUT)
    parser.add_argument(
        "--control-mode",
        type=str,
        default="tactile",
        choices=("tactile", "hybrid"),
    )
    parser.add_argument(
        "--action-source",
        type=str,
        default="parquet",
        choices=("parquet", "auto", "hdf5"),
        help="parquet: LeRobot training actions. auto: full HDF5 actions when parquet is a truncated prefix.",
    )
    parser.add_argument("--init-match-tol", type=float, default=1e-3)
    parser.add_argument(
        "--list-only",
        action="store_true",
        help="Print the selected episodes and exit before starting Isaac.",
    )
    parser.add_argument(
        "--stamp",
        type=str,
        default="",
        help="Output timestamp. The parent process passes one stamp to every per-object child.",
    )
    return parser


def _child_argv(task_id: int, stamp: str) -> list[str]:
    """Re-invoke this script for one object, preserving Isaac / headless flags."""
    argv = [sys.executable, str(Path(__file__).resolve())]
    args = sys.argv[1:]
    i = 0
    while i < len(args):
        flag = args[i]
        if flag in ("--task-ids", "--stamp"):
            i += 1
            while i < len(args) and not args[i].startswith("--"):
                i += 1
            continue
        argv.append(flag)
        i += 1
    argv.extend(["--task-ids", str(task_id), "--stamp", stamp])
    return argv


def _run_objects_in_subprocesses(jobs: list[ReplayJob], stamp: str, out_root: Path) -> None:
    """One process per object.

    Closing a camera env aborts the Isaac process (exit 134). Keeping each object
    in its own process lets the next object start after that abort.
    """
    task_ids: list[int] = []
    for job in jobs:
        if job.task_id not in task_ids:
            task_ids.append(job.task_id)
    env = os.environ.copy()
    env["REPLAY_BASELINE_CHILD"] = "1"
    env["PYTHONUNBUFFERED"] = "1"
    failures: list[int] = []
    for task_id in task_ids:
        cmd = _child_argv(task_id, stamp)
        print(f"\n[replay_baseline] object task_id={task_id}", flush=True)
        completed = subprocess.run(cmd, env=env)
        if completed.returncode not in (0, 134):
            failures.append(task_id)
            print(
                f"[replay_baseline] task_id={task_id} exit={completed.returncode}",
                flush=True,
            )
        elif completed.returncode == 134:
            print(
                f"[replay_baseline] task_id={task_id} saved, then Isaac aborted on env teardown",
                flush=True,
            )
    merged: list[dict] = []
    for task_id in task_ids:
        part = out_root / f"summary_{stamp}_task{task_id}.json"
        if part.is_file():
            merged.extend(json.loads(part.read_text(encoding="utf-8")))
    summary_path = out_root / f"summary_{stamp}.json"
    summary_path.write_text(json.dumps(merged, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[replay_baseline] objects finished: {task_ids}", flush=True)
    print(f"[replay_baseline] summary: {summary_path} ({len(merged)} episodes)", flush=True)
    if failures:
        raise SystemExit(f"[replay_baseline] failed task_ids={failures}")


def _prepare_imports(tabero_root: Path) -> None:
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


def _load_viz():
    viz_path = _COMMON_DIR / "viz_dataset_force.py"
    spec = importlib.util.spec_from_file_location("viz_dataset_force", viz_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load {viz_path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _replay_job(env, idle, simulation_app, job_ctx: dict) -> dict:
    import torch

    from replay_sim_demos import (  # noqa: WPS433
        _load_hdf5_actions,
        match_hdf5_demo_by_state0,
    )

    job: ReplayJob = job_ctx["job"]
    actions_np: np.ndarray = job_ctx["actions"]
    states_np: np.ndarray = job_ctx["states"]
    hdf5_file: Path = job_ctx["hdf5_file"]
    handler = job_ctx["handler"]
    episode_names: set[str] = job_ctx["episode_names"]
    success_term = job_ctx["success_term"]
    action_source: str = job_ctx["action_source"]
    tol: float = job_ctx["tol"]

    demo_name, match_kind = match_hdf5_demo_by_state0(
        hdf5_file,
        states_np[0],
        tol=tol,
        actions=actions_np,
    )
    step_actions = actions_np
    if demo_name is not None and action_source in ("auto", "hdf5"):
        try:
            hdf5_actions = _load_hdf5_actions(hdf5_file, demo_name)
        except Exception as exc:
            hdf5_actions = None
            print(f"[replay_baseline] could not load HDF5 actions: {exc}")
        if hdf5_actions is not None:
            if action_source == "hdf5" or match_kind == "prefix" or (
                len(actions_np) < len(hdf5_actions)
                and np.allclose(hdf5_actions[: len(actions_np)], actions_np, atol=1e-5)
            ):
                step_actions = hdf5_actions
                print(
                    f"[replay_baseline] using HDF5 actions T={len(step_actions)} "
                    f"(parquet T={len(actions_np)}, kind={match_kind})"
                )

    if demo_name is not None and demo_name in episode_names:
        ep_data = handler.load_episode(demo_name, env.device)
        if "initial_state" in ep_data.data:
            env.reset_to(ep_data.get_initial_state(), torch.arange(1, device=env.device), is_relative=True)
            print(f"[replay_baseline] reset_to {hdf5_file.name} {demo_name} ({match_kind})")
        else:
            print(f"[replay_baseline] {demo_name} has no initial_state; env.reset()")
            env.reset()
            demo_name = None
    else:
        print(f"[replay_baseline] no matched initial_state (demo={demo_name}); env.reset()")
        env.reset()
        demo_name = None

    squeeze_pred: list[float] = []
    squeeze_meas: list[float] = []
    ap_pred: list[float] = []
    ap_meas: list[float] = []
    fL_pred: list[float] = []
    fR_pred: list[float] = []
    fL_meas: list[float] = []
    fR_meas: list[float] = []

    for t in range(step_actions.shape[0]):
        if not simulation_app.is_running() or simulation_app.is_exiting():
            break
        act = torch.as_tensor(step_actions[t], device=env.device, dtype=torch.float32)
        if act.numel() != idle.shape[-1]:
            raise RuntimeError(f"Action dim {act.numel()} != env {idle.shape[-1]} at step {t}")
        batch = idle.clone()
        batch[0] = act
        obs, _reward, _terminated, _truncated, _info = env.step(batch)

        a = step_actions[t].reshape(-1)
        fL_pred.append(float(np.linalg.norm(a[7:10])))
        fR_pred.append(float(np.linalg.norm(a[10:13])))
        fl_m, fr_m = _finger_mags_from_obs(obs)
        fL_meas.append(fl_m)
        fR_meas.append(fr_m)
        try:
            term = env.action_manager.get_term("arm_action")
            debug = getattr(term, "debug_info", None) or {}
        except Exception:
            debug = {}
        squeeze_pred.append(_as_float(debug.get("f_sq_pred")))
        squeeze_meas.append(_as_float(debug.get("f_sq_meas")))
        ap_pred.append(_as_float(debug.get("F_app_norm_pred")))
        ap_meas.append(_as_float(debug.get("F_app_norm_meas")))

    success = False
    if success_term is not None and simulation_app.is_running():
        try:
            success = bool(success_term.func(env, **success_term.params)[0])
        except Exception:
            success = False
    print(
        f"[replay_baseline] task_id={job.task_id} {job.adverb} episode={job.episode_index} "
        f"{'SUCCESS' if success else 'FAIL'} steps={len(squeeze_pred)} "
        f"squeeze_pred_mean={_mean(squeeze_pred)} squeeze_meas_mean={_mean(squeeze_meas)}"
    )
    return {
        "demo_name": demo_name,
        "match_kind": match_kind,
        "num_actions": int(len(step_actions)),
        "success": success,
        "squeeze_pred": squeeze_pred,
        "squeeze_meas": squeeze_meas,
        "ap_pred": ap_pred,
        "ap_meas": ap_meas,
        "fL_mag_pred": fL_pred,
        "fR_mag_pred": fR_pred,
        "fL_mag_meas": fL_meas,
        "fR_mag_meas": fR_meas,
    }


def main() -> None:
    parser = _build_parser()
    pre_args, _unknown = parser.parse_known_args()
    tabero_root = pre_args.tabero_root.resolve()
    data_dir = pre_args.data_dir.resolve()
    if not data_dir.exists():
        raise FileNotFoundError(data_dir)

    jobs = select_jobs(data_dir, tabero_root, pre_args.task_suite, [int(x) for x in pre_args.task_ids])
    _print_jobs(jobs)
    if pre_args.list_only:
        return

    task_ids = []
    for job in jobs:
        if job.task_id not in task_ids:
            task_ids.append(job.task_id)
    stamp = pre_args.stamp or datetime.now().strftime("%Y%m%d_%H%M%S")
    if len(task_ids) > 1 and os.environ.get("REPLAY_BASELINE_CHILD") != "1":
        _run_objects_in_subprocesses(jobs, stamp, pre_args.debug_path.resolve())
        return

    from isaaclab.app import AppLauncher

    AppLauncher.add_app_launcher_args(parser)
    args = parser.parse_args()
    args.enable_cameras = True

    _prepare_imports(tabero_root)
    viz = _load_viz()
    load_episode_frames = viz.load_episode_frames

    from replay_sim_demos import (  # noqa: WPS433
        CONTROL_MODE_TO_TASK,
        _TABERO_FIRM_REPLAYED,
        _TABERO_GENTLE_REPLAYED,
        find_hdf5_for_task,
    )

    app_launcher = AppLauncher(args)
    simulation_app = app_launcher.app

    import gymnasium as gym
    import torch
    from isaaclab.utils.datasets import HDF5DatasetFileHandler
    from isaaclab_tasks.utils.parse_cfg import parse_env_cfg
    from tac_manip.utils.task_configs import setup_task_objects

    task_env = CONTROL_MODE_TO_TASK[args.control_mode]
    stamp = args.stamp or datetime.now().strftime("%Y%m%d_%H%M%S")
    out_root = args.debug_path.resolve()
    out_root.mkdir(parents=True, exist_ok=True)
    plan_path = out_root / f"selection_{stamp}.json"
    plan_path.write_text(
        json.dumps([job.__dict__ for job in jobs], ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(f"[replay_baseline] env={task_env}")
    print(f"[replay_baseline] selection: {plan_path}")

    handlers: dict[str, tuple] = {}
    results: list[dict] = []
    exit_code = 0
    try:
        with torch.inference_mode():
            task_ids = []
            for job in jobs:
                if job.task_id not in task_ids:
                    task_ids.append(job.task_id)
            for task_id in task_ids:
                if not simulation_app.is_running() or simulation_app.is_exiting():
                    break
                setup_task_objects(args.task_suite, task_id)
                env_cfg = parse_env_cfg(task_env, device=args.device, num_envs=1)
                env_cfg.env_name = task_env
                success_term = None
                if hasattr(env_cfg.terminations, "success"):
                    success_term = env_cfg.terminations.success
                    env_cfg.terminations.success = None
                for term_name in list(vars(env_cfg.terminations).keys()):
                    if not term_name.startswith("_"):
                        setattr(env_cfg.terminations, term_name, None)
                env_cfg.observations.policy.concatenate_terms = False
                env_cfg.sim.physx.enable_ccd = True
                env = gym.make(task_env, cfg=env_cfg).unwrapped
                idle = torch.zeros(env.action_space.shape, device=env.device)
                try:
                    for job in [j for j in jobs if j.task_id == task_id]:
                        if not simulation_app.is_running():
                            print("[replay_baseline] simulation app stopped; skip remaining episodes")
                            break
                        hdf5_dir = _TABERO_GENTLE_REPLAYED if job.group == "gentle" else _TABERO_FIRM_REPLAYED
                        hdf5_file = find_hdf5_for_task(hdf5_dir, args.task_suite, job.task_id)
                        key = str(hdf5_file)
                        if key not in handlers:
                            handler = HDF5DatasetFileHandler()
                            handler.open(key)
                            names = set(map(str, handler.get_episode_names()))
                            handlers[key] = (handler, names)
                        handler, names = handlers[key]
                        actions, _forces, states, _paths = load_episode_frames(
                            data_dir,
                            job.episode_index,
                            task_index=job.task_index,
                            with_state=True,
                            with_paths=True,
                        )
                        print(
                            f"\n[replay_baseline] task_id={job.task_id} {job.group} "
                            f"episode={job.episode_index} T={len(actions)} | {job.prompt}"
                        )
                        record = _replay_job(
                            env,
                            idle,
                            simulation_app,
                            {
                                "job": job,
                                "actions": actions.astype(np.float32),
                                "states": states.astype(np.float32),
                                "hdf5_file": hdf5_file,
                                "handler": handler,
                                "episode_names": names,
                                "success_term": success_term,
                                "action_source": args.action_source,
                                "tol": float(args.init_match_tol),
                            },
                        )
                        out_dir = (
                            out_root
                            / args.task_suite
                            / f"task_{job.task_id}"
                            / job.adverb
                            / stamp
                        )
                        json_path = _save_force_record(
                            out_dir,
                            task_suite=args.task_suite,
                            task_id=job.task_id,
                            adverb=job.adverb,
                            prompt=job.prompt,
                            success=bool(record["success"]),
                            squeeze_pred=record["squeeze_pred"],
                            squeeze_meas=record["squeeze_meas"],
                            ap_pred=record["ap_pred"],
                            ap_meas=record["ap_meas"],
                            fL_mag_pred=record["fL_mag_pred"],
                            fR_mag_pred=record["fR_mag_pred"],
                            fL_mag_meas=record["fL_mag_meas"],
                            fR_mag_meas=record["fR_mag_meas"],
                            extra={
                                "task_name": job.task_name,
                                "task_index": job.task_index,
                                "episode_index": job.episode_index,
                                "group": job.group,
                                "hdf5": str(hdf5_file),
                                "hdf5_demo": record["demo_name"],
                                "action_source": args.action_source,
                            },
                        )
                        results.append(
                            {
                                "task_id": job.task_id,
                                "group": job.group,
                                "adverb": job.adverb,
                                "prompt": job.prompt,
                                "task_index": job.task_index,
                                "episode_index": job.episode_index,
                                "success": record["success"],
                                "squeeze_pred_mean": _mean(record["squeeze_pred"]),
                                "squeeze_meas_mean": _mean(record["squeeze_meas"]),
                                "force_json": str(json_path),
                            }
                        )
                        print(f"[replay_baseline] wrote {json_path}")
                finally:
                    # Do not call env.close(). Destroying tiled cameras aborts
                    # the process with pybind11 ReferenceError (exit 134) and
                    # simulation_app.close() then hangs in the renderer.
                    pass
    except Exception:
        import traceback

        traceback.print_exc()
        exit_code = 1
    finally:
        summary_path = out_root / f"summary_{stamp}_task{task_ids[0]}.json"
        summary_path.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
        n_ok = sum(1 for row in results if row["success"])
        print(f"\n[replay_baseline] done. success={n_ok}/{len(results)}", flush=True)
        print(f"[replay_baseline] summary: {summary_path}", flush=True)
        sys.stdout.flush()
        sys.stderr.flush()
        # Force files are already on disk. Exit without tearing Isaac down,
        # otherwise this child never returns and the next object never starts.
        os._exit(exit_code)


if __name__ == "__main__":
    main()
