#!/usr/bin/env python3
"""Filter firm/gentle Tabero demos by Hybrid closed-loop replay success.

Motivation:
  Demos marked success under Replay-Camera-Tactile (joint open-loop + 7dpf dump)
  are NOT guaranteed to succeed when the same 13D actions are replayed under
  Hybrid-Tactile/ContactForce (policy eval stack). This script re-replays each
  HDF5 demo under Hybrid and writes a blacklist consumed by
  ``convert_all_libero_to_tabero.py``.

Example:
  conda activate tabero
  cd /home/yu/yu_workspace/Tabero

  python /home/yu/yu_workspace/Omega-Touch/eval/tabero/benchmarks/common/filter_demos_by_hybrid_replay.py \\
    --force-roots \\
      /home/yu/yu_workspace/Tabero/benchmarks/datasets/tabero/firm_force \\
      /home/yu/yu_workspace/Tabero/benchmarks/datasets/tabero/gentle_force \\
    --control-mode tactile \\
    --headless

  # Then convert; convert auto-reads hybrid_replay_blacklist.json under each force root.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path

_DEFAULT_TABERO_ROOT = Path("/home/yu/yu_workspace/Tabero")
_DEFAULT_FIRM = Path("/home/yu/yu_workspace/Tabero/benchmarks/datasets/tabero/firm_force")
_DEFAULT_GENTLE = Path("/home/yu/yu_workspace/Tabero/benchmarks/datasets/tabero/gentle_force")
_BLACKLIST_NAME = "hybrid_replay_blacklist.json"

CONTROL_MODE_TO_TASK = {
    "hybrid": "Isaac-Libero-Franka-Hybrid-ContactForce-v0",
    "tactile": "Isaac-Libero-Franka-Hybrid-Tactile-v0",
}

_HDF5_RE = re.compile(
    r"^(?P<suite>.+)_task(?P<tid>\d+)_.*(?:replayed_)?demo\.hdf5$"
)


def _parse_hdf5_name(path: Path) -> tuple[str, int] | None:
    m = _HDF5_RE.match(path.name)
    if not m:
        return None
    return m.group("suite"), int(m.group("tid"))


def _load_blacklist(path: Path) -> dict[str, list[int]]:
    if not path.exists():
        return {}
    data = json.loads(path.read_text(encoding="utf-8"))
    out: dict[str, list[int]] = {}
    for k, v in data.items():
        if k.startswith("_"):
            continue
        if isinstance(v, list):
            out[k] = [int(x) for x in v]
    return out


def _save_blacklist(path: Path, mapping: dict[str, list[int]], meta: dict) -> None:
    payload = {"_meta": meta, **{k: sorted(set(v)) for k, v in mapping.items()}}
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"[filter] wrote blacklist: {path}")


def _parse_failure_jsonl(path: Path) -> dict[str, list[int]]:
    """Parse Tabero write_failure_jsonl output."""
    out: dict[str, list[int]] = {}
    if not path.exists():
        return out
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        data = json.loads(line)
        for k, v in data.items():
            out.setdefault(k, [])
            out[k].extend(int(x) for x in v)
    return {k: sorted(set(v)) for k, v in out.items()}


def _mark_hdf5_failed(hdf5_path: Path, failed_ids: list[int]) -> int:
    """Set success=False on failed demos. Returns number of demos updated."""
    import h5py

    failed_set = set(int(x) for x in failed_ids)
    n = 0
    with h5py.File(hdf5_path, "a") as f:
        data = f["data"]
        for name in list(data.keys()):
            if not str(name).startswith("demo_"):
                continue
            did = int(str(name).split("_")[1])
            if did not in failed_set:
                continue
            data[name].attrs["success"] = False
            n += 1
    return n


def _run_one_hdf5(
    *,
    tabero_root: Path,
    replay_script: Path,
    task_env: str,
    hdf5_path: Path,
    suite: str,
    task_id: int,
    headless: bool,
    start_demo_id: int | None,
    extra_args: list[str],
) -> list[int]:
    """Replay one task HDF5 under Hybrid; return failed demo ids."""
    with tempfile.TemporaryDirectory(prefix="hybrid_filter_") as td:
        fail_path = Path(td) / "failure.jsonl"
        cmd = [
            sys.executable,
            str(replay_script),
            "--task",
            task_env,
            "--task_suite",
            suite,
            "--task_id",
            str(task_id),
            "--dataset_file",
            str(hdf5_path),
            "--num_envs",
            "1",
            "--enable_cameras",
            "--output_failure_record_file",
            str(fail_path),
        ]
        if headless:
            cmd.append("--headless")
        if start_demo_id is not None:
            cmd.extend(["--start_demo_id", str(int(start_demo_id))])
        cmd.extend(extra_args)

        print(f"\n[filter] {' '.join(cmd)}")
        env = os.environ.copy()
        # Avoid picking a different REPLAYED_DEMOS_DIR over --dataset_file.
        r = subprocess.run(cmd, cwd=str(tabero_root), env=env)
        if r.returncode != 0:
            print(
                f"[filter] WARNING: replay_demos exit={r.returncode} for {hdf5_path.name}; "
                f"still reading failure file if present."
            )
        parsed = _parse_failure_jsonl(fail_path)
        key = f"{suite}_task{task_id}"
        # Also accept any key that ends with taskN
        failed = list(parsed.get(key, []))
        if not failed:
            for k, v in parsed.items():
                if k.endswith(f"_task{task_id}") or k == key:
                    failed.extend(v)
        return sorted(set(failed))


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Blacklist demos that fail Hybrid closed-loop replay (pre-LeRobot filter)."
    )
    parser.add_argument(
        "--force-roots",
        type=Path,
        nargs="+",
        default=[_DEFAULT_FIRM, _DEFAULT_GENTLE],
        help="Roots containing replayed_demos/ (firm_force, gentle_force).",
    )
    parser.add_argument("--tabero-root", type=Path, default=_DEFAULT_TABERO_ROOT)
    parser.add_argument(
        "--control-mode",
        type=str,
        default="tactile",
        choices=sorted(CONTROL_MODE_TO_TASK.keys()),
    )
    parser.add_argument("--task", type=str, default=None, help="Override gym env id.")
    parser.add_argument("--task-suite", type=str, default=None, help="Only this suite (e.g. libero_object).")
    parser.add_argument("--task-id", type=int, default=None, help="Only this task_id.")
    parser.add_argument("--start-demo-id", type=int, default=None)
    parser.add_argument("--headless", action="store_true")
    parser.add_argument(
        "--mark-hdf5",
        action="store_true",
        help="Also set HDF5 demo attrs success=False for failed ids.",
    )
    parser.add_argument(
        "--blacklist-name",
        type=str,
        default=_BLACKLIST_NAME,
        help="Filename written under each force root.",
    )
    parser.add_argument(
        "extra",
        nargs=argparse.REMAINDER,
        help="Extra args after -- forwarded to replay_demos.py.",
    )
    args = parser.parse_args()

    tabero_root = args.tabero_root.resolve()
    replay_script = tabero_root / "scripts" / "tools" / "replay_demos.py"
    if not replay_script.is_file():
        raise FileNotFoundError(replay_script)

    task_env = args.task or CONTROL_MODE_TO_TASK[args.control_mode]
    extra = list(args.extra)
    if extra and extra[0] == "--":
        extra = extra[1:]

    meta = {
        "replay_env": task_env,
        "control_mode": args.control_mode,
        "note": (
            "Failed under Hybrid closed-loop replay of 13D actions. "
            "Recording-time success (Replay-Camera) is not sufficient."
        ),
    }

    for root in args.force_roots:
        root = root.expanduser().resolve()
        hdf5_dir = root / "replayed_demos"
        if not hdf5_dir.is_dir():
            print(f"[filter] skip missing: {hdf5_dir}")
            continue

        blacklist_path = root / args.blacklist_name
        mapping = _load_blacklist(blacklist_path)

        hdf5_files = sorted(hdf5_dir.glob("*_demo.hdf5"))
        print(f"\n[filter] root={root}  hdf5_count={len(hdf5_files)}  env={task_env}")

        for hdf5_path in hdf5_files:
            parsed = _parse_hdf5_name(hdf5_path)
            if parsed is None:
                print(f"[filter] skip unparsable name: {hdf5_path.name}")
                continue
            suite, tid = parsed
            if args.task_suite is not None and suite != args.task_suite:
                continue
            if args.task_id is not None and tid != int(args.task_id):
                continue

            key = f"{suite}_task{tid}"
            failed = _run_one_hdf5(
                tabero_root=tabero_root,
                replay_script=replay_script,
                task_env=task_env,
                hdf5_path=hdf5_path,
                suite=suite,
                task_id=tid,
                headless=bool(args.headless),
                start_demo_id=args.start_demo_id,
                extra_args=extra,
            )
            mapping[key] = sorted(set(mapping.get(key, []) + failed))
            print(f"[filter] {key}: failed_ids={mapping[key]}")

            if args.mark_hdf5 and failed:
                n = _mark_hdf5_failed(hdf5_path, failed)
                print(f"[filter] marked success=False on {n} demos in {hdf5_path.name}")

            # Checkpoint after each task so long runs are resumable.
            _save_blacklist(blacklist_path, mapping, meta)

        _save_blacklist(blacklist_path, mapping, meta)
        total_fail = sum(len(v) for v in mapping.values())
        print(f"[filter] done root={root} tasks={len(mapping)} failed_demo_ids={total_fail}")


if __name__ == "__main__":
    main()
