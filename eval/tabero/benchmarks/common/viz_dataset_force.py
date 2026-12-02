#!/usr/bin/env python3
"""Plot dataset force time-series (similar to inference --save-force-plots / debug_mode=5).

Reads Tabero LeRobot frames:
  - actions[7:13]           -> predicted fL / fR  (and squeeze_pred / ap_pred)
  - tactile_gripper_force   -> measured force history (H, 6); current = last row

Example:
  python eval/tabero/benchmarks/common/viz_dataset_force.py \\
    --task-suite libero_object --task-index 18

  python eval/tabero/benchmarks/common/viz_dataset_force.py \\
    --task-suite libero_object --task-index 18 --episode 42
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from datetime import datetime
from pathlib import Path

import numpy as np

_COMMON_DIR = Path(__file__).resolve().parent
_TABERO_ROOT = _COMMON_DIR.parents[1]  # eval/tabero
_OMEGA_ROOT = _COMMON_DIR.parents[3]  # Omega-Touch
for _p in (_TABERO_ROOT, _OMEGA_ROOT, _COMMON_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from benchmarks.common.metrics import (  # noqa: E402
    compute_contact_force_series_from_13d,
    compute_contact_force_series_from_lr_forces,
)

_SAFE_DIR_RE = re.compile(r"[^a-zA-Z0-9._-]+")
_ADVERBS = ("firmly", "tightly", "gently", "softly")

DEFAULT_DATA_DIR = Path("/home/yu/yu_workspace/datasets/Tabero_Lerobot/tabero_libero_object")
DEFAULT_OUTPUT_ROOT = _TABERO_ROOT / "eval_result" / "deco_wm" / "full_record"


def _sanitize_dirname(s: str) -> str:
    s = (s or "none").strip() or "none"
    return _SAFE_DIR_RE.sub("_", s)


def _detect_adverb(text: str) -> str:
    toks = set(text.lower().split())
    for a in _ADVERBS:
        if a in toks:
            return a
    return "dataset"


def _as_np(x) -> np.ndarray:
    if hasattr(x, "detach"):
        x = x.detach().cpu().numpy()
    return np.asarray(x)


def load_prompt_for_task_index(data_dir: Path, task_index: int) -> str:
    """Look up prompt string from task_name_to_idx.json for plot title / task_id mapping."""
    path = data_dir / "task_name_to_idx.json"
    if not path.exists():
        return f"task_index={task_index}"
    mapping = json.loads(path.read_text(encoding="utf-8"))
    for name, idx in mapping.items():
        if int(idx) == int(task_index):
            return str(name)
    return f"task_index={task_index}"


def list_episodes_for_task_index(data_dir: Path, task_index: int) -> list[int]:
    """Sorted unique episode_index values that contain this task_index."""
    data_files = sorted((data_dir / "data").rglob("*.parquet"))
    if not data_files:
        raise FileNotFoundError(f"No data parquet under {data_dir / 'data'}")

    try:
        import pyarrow.parquet as pq
    except ImportError as e:
        raise ImportError("pyarrow is required") from e

    eps: set[int] = set()
    ti_want = int(task_index)
    for fp in data_files:
        table = pq.read_table(fp, columns=["episode_index", "task_index"])
        for ep, ti in zip(table["episode_index"].to_pylist(), table["task_index"].to_pylist()):
            if int(ti) == ti_want:
                eps.add(int(ep))
    if not eps:
        raise RuntimeError(f"No episode found for task_index={task_index}")
    return sorted(eps)


def find_first_episode(data_dir: Path, task_index: int) -> int:
    """Earliest episode_index that contains this task_index."""
    return list_episodes_for_task_index(data_dir, task_index)[0]


def load_episode_frames(
    data_dir: Path,
    episode_index: int,
    task_index: int | None = None,
    *,
    with_state: bool = False,
    with_paths: bool = False,
):
    """Load actions (T,13) and tactile_gripper_force (T,H,6) for one episode.

    If task_index is set, only keep frames of that task_index within the episode.
    If with_state=True, also return state (T,7).
    If with_paths=True, also return sorted list of source parquet Paths.
    """
    try:
        import pyarrow.parquet as pq
    except ImportError as e:
        raise ImportError("pyarrow is required for parquet episode loading") from e

    data_files = sorted((data_dir / "data").rglob("*.parquet"))
    if not data_files:
        raise FileNotFoundError(f"No data parquet under {data_dir / 'data'}")

    columns = ["episode_index", "frame_index", "task_index", "actions", "tactile_gripper_force"]
    if with_state:
        columns.append("state")

    actions_rows: list[np.ndarray] = []
    force_rows: list[np.ndarray] = []
    state_rows: list[np.ndarray] = []
    frame_ids: list[int] = []
    source_files: set[Path] = set()

    for fp in data_files:
        table = pq.read_table(fp, columns=columns)
        hit = False
        for i, ep in enumerate(table["episode_index"].to_pylist()):
            if int(ep) != int(episode_index):
                continue
            ti = int(table["task_index"][i].as_py())
            if task_index is not None and ti != int(task_index):
                continue
            act = np.asarray(table["actions"][i].as_py(), dtype=np.float32).reshape(-1)
            tgf = np.asarray(table["tactile_gripper_force"][i].as_py(), dtype=np.float32)
            if act.size != 13:
                raise ValueError(f"Expected 13D actions, got {act.shape} in {fp}")
            if tgf.ndim != 2 or tgf.shape[-1] != 6:
                raise ValueError(f"Expected tactile_gripper_force (H,6), got {tgf.shape} in {fp}")
            actions_rows.append(act)
            force_rows.append(tgf)
            frame_ids.append(int(table["frame_index"][i].as_py()))
            hit = True
            if with_state:
                st = np.asarray(table["state"][i].as_py(), dtype=np.float32).reshape(-1)
                if st.size != 7:
                    raise ValueError(f"Expected 7D state, got {st.shape} in {fp}")
                state_rows.append(st)
        if hit:
            source_files.add(fp.resolve())

    if not actions_rows:
        raise RuntimeError(
            f"No frames for episode_index={episode_index}"
            + (f" task_index={task_index}" if task_index is not None else "")
        )

    order = np.argsort(np.asarray(frame_ids))
    actions = np.stack([actions_rows[i] for i in order], axis=0)
    forces = np.stack([force_rows[i] for i in order], axis=0)
    paths = sorted(source_files)

    if with_state and with_paths:
        states = np.stack([state_rows[i] for i in order], axis=0)
        return actions, forces, states, paths
    if with_state:
        states = np.stack([state_rows[i] for i in order], axis=0)
        return actions, forces, states
    if with_paths:
        return actions, forces, paths
    return actions, forces


def series_from_episode(
    actions: np.ndarray,
    tactile_gripper_force: np.ndarray,
) -> dict[str, np.ndarray]:
    """Build pred/meas squeeze, ap, and finger |F| series."""
    pred = compute_contact_force_series_from_13d(actions)
    cur = tactile_gripper_force[:, -1, :]  # (T,6); last hist row = current
    fL = cur[:, 0:3]
    fR = cur[:, 3:6]
    meas = compute_contact_force_series_from_lr_forces(fL, fR)

    fL_pred = actions[:, 7:10]
    fR_pred = actions[:, 10:13]
    return {
        "squeeze_pred": pred.squeeze,
        "squeeze_meas": meas.squeeze,
        "ap_pred": pred.external_norm,
        "ap_meas": meas.external_norm,
        "fL_mag_pred": np.linalg.norm(fL_pred, axis=-1),
        "fR_mag_pred": np.linalg.norm(fR_pred, axis=-1),
        "fL_mag_meas": np.linalg.norm(fL, axis=-1),
        "fR_mag_meas": np.linalg.norm(fR, axis=-1),
    }


def save_force_plot(
    out_dir: Path,
    *,
    task_suite: str,
    task_index: int,
    episode_index: int,
    adverb: str,
    prompt: str,
    series: dict[str, np.ndarray],
) -> Path:
    """Save JSON + PNG matching inference force-record layout (4 panels)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    n = len(series["squeeze_meas"])
    t = np.arange(n)
    fig, axs = plt.subplots(4, 1, figsize=(10, 10.4), sharex=True)
    fig.suptitle(
        f"[DATASET] {task_suite} task_index={task_index} ep{episode_index} "
        f"| adverb={adverb}\n{prompt}",
        fontsize=10,
    )

    axs[0].plot(t, series["squeeze_pred"], label="squeeze_pred", color="tab:red", linewidth=1.2)
    axs[0].plot(t, series["squeeze_meas"], label="squeeze_meas", color="tab:blue", linewidth=1.2)
    axs[0].set_ylabel("squeeze")
    axs[0].legend(loc="upper right", fontsize=8)
    axs[0].grid(True, alpha=0.3)

    axs[1].plot(t, series["ap_pred"], label="ap_pred", color="tab:orange", linewidth=1.2)
    axs[1].plot(t, series["ap_meas"], label="ap_meas", color="tab:green", linewidth=1.2)
    axs[1].set_ylabel("applied |F|")
    axs[1].legend(loc="upper right", fontsize=8)
    axs[1].grid(True, alpha=0.3)

    axs[2].plot(t, series["fL_mag_pred"], label="|fL| pred", color="tab:purple", linewidth=1.2)
    axs[2].plot(t, series["fR_mag_pred"], label="|fR| pred", color="tab:brown", linewidth=1.2)
    axs[2].set_ylabel("finger force pred")
    axs[2].legend(loc="upper right", fontsize=8)
    axs[2].grid(True, alpha=0.3)

    axs[3].plot(t, series["fL_mag_meas"], label="|fL| meas", color="tab:cyan", linewidth=1.2)
    axs[3].plot(t, series["fR_mag_meas"], label="|fR| meas", color="tab:pink", linewidth=1.2)
    axs[3].set_ylabel("finger force meas")
    axs[3].legend(loc="upper right", fontsize=8)
    axs[3].grid(True, alpha=0.3)
    axs[3].set_xlabel("step")

    fig.tight_layout()
    plot_path = out_dir / "exp_000_force.png"
    fig.savefig(plot_path, dpi=120)
    plt.close(fig)
    return plot_path


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Visualize Tabero LeRobot force series for one task_index episode."
    )
    parser.add_argument("--task-suite", type=str, required=True, help="e.g. libero_object (for output path)")
    parser.add_argument("--task-index", type=int, required=True, help="Dataset task_index, e.g. 18")
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument(
        "--episode",
        type=int,
        default=None,
        help="LeRobot episode_index. Default: first episode of this task_index.",
    )
    args = parser.parse_args()

    data_dir = args.data_dir.resolve()
    if not data_dir.exists():
        raise FileNotFoundError(data_dir)

    task_index = int(args.task_index)
    prompt = load_prompt_for_task_index(data_dir, task_index)
    adverb = _detect_adverb(prompt)

    if args.episode is None:
        episode_index = find_first_episode(data_dir, task_index)
        print(f"[viz] task_index={task_index} -> first episode_index={episode_index}")
    else:
        episode_index = int(args.episode)
        print(f"[viz] task_index={task_index} episode_index={episode_index}")

    print(f"[viz] prompt: {prompt}")

    actions, tgf = load_episode_frames(data_dir, episode_index, task_index=task_index)
    series = series_from_episode(actions, tgf)

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S") + "_replay"
    out_dir = (
        args.output_root.resolve()
        / _sanitize_dirname(args.task_suite)
        / f"task_index_{task_index}"
        / _sanitize_dirname(adverb)
        / stamp
    )
    plot_path = save_force_plot(
        out_dir,
        task_suite=args.task_suite,
        task_index=task_index,
        episode_index=episode_index,
        adverb=adverb,
        prompt=prompt,
        series=series,
    )
    print(f"[viz] saved under: {out_dir}")
    print(f"[viz] plot: {plot_path}")
    print(
        f"[viz] frames={len(series['squeeze_meas'])} "
        f"squeeze_meas max={float(np.max(series['squeeze_meas'])):.4f} "
        f"ap_meas max={float(np.max(series['ap_meas'])):.4f}"
    )


if __name__ == "__main__":
    main()
