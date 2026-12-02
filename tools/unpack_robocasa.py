#!/usr/bin/env python3
"""Unpack RoboCasa ``lerobot.tar`` archives in place.

Expected download layout::

    <root>/target|pretrain/<atomic|composite>/<Task>/<date>/lerobot.tar

After unpacking each archive becomes::

    <Task>/<date>/lerobot/{meta,data,videos,...}

Usage::

    python tools/unpack_robocasa.py \\
      --root /root/.cache/modelscope/datasets/nv-community--robocasa365-datasets/snapshots/master/target \\
      --jobs 8
"""

from __future__ import annotations

import argparse
import tarfile
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path


def _unpack_one(tar_path: str, overwrite: bool) -> tuple[str, str]:
    src = Path(tar_path)
    out_dir = src.parent / "lerobot"
    marker = out_dir / "meta" / "info.json"
    if marker.is_file() and not overwrite:
        return "skip", str(src)
    out_dir.mkdir(parents=True, exist_ok=True)
    try:
        with tarfile.open(src, "r") as tf:
            # Archives store members under ``lerobot/...``; extract into parent
            # so the final root is ``<date>/lerobot``.
            tf.extractall(path=src.parent)
        if not marker.is_file():
            return "fail", f"{src}: missing {marker} after extract"
        return "ok", str(src)
    except Exception as exc:  # noqa: BLE001
        return "fail", f"{src}: {exc}"


def main() -> None:
    parser = argparse.ArgumentParser(description="Unpack RoboCasa lerobot.tar files.")
    parser.add_argument(
        "--root",
        type=str,
        required=True,
        help="Dataset root (e.g. .../snapshots/master or .../target/atomic).",
    )
    parser.add_argument("--jobs", type=int, default=4, help="Parallel workers.")
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Re-extract even if lerobot/meta/info.json already exists.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=0,
        help="Only unpack the first N archives (0 = all). Useful for smoke tests.",
    )
    args = parser.parse_args()

    root = Path(args.root)
    if not root.is_dir():
        raise FileNotFoundError(root)

    tars = sorted(root.rglob("lerobot.tar"))
    if args.limit > 0:
        tars = tars[: args.limit]
    if not tars:
        raise FileNotFoundError(f"No lerobot.tar under {root}")

    print(f"Found {len(tars)} archives under {root}")
    counts = {"ok": 0, "skip": 0, "fail": 0}
    with ProcessPoolExecutor(max_workers=max(1, args.jobs)) as pool:
        futures = {
            pool.submit(_unpack_one, str(path), args.overwrite): path for path in tars
        }
        for fut in as_completed(futures):
            status, msg = fut.result()
            counts[status] = counts.get(status, 0) + 1
            if status != "skip":
                print(f"[{status}] {msg}")
    print(
        f"Done. ok={counts.get('ok', 0)} skip={counts.get('skip', 0)} "
        f"fail={counts.get('fail', 0)}"
    )


if __name__ == "__main__":
    main()
