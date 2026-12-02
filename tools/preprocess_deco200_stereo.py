#!/usr/bin/env python3
"""Resize deco200 stereo videos to Hx(2W) so each eye matches train img_size.

Default target: 192x640 (left/right halves -> 192x320), matching
config/A2AWM_deco200.yaml img_size [192, 320].

Only rewrites ``head_camera.obs.stereo`` mp4s. Uses PyAV (no ffmpeg CLI).
Also patches meta/info.json shape + video.info for that key.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import sys
import tempfile
from pathlib import Path

import av


STEREO_KEY = "head_camera.obs.stereo"


def _probe_wh(path: Path) -> tuple[int, int] | None:
    try:
        with av.open(str(path)) as container:
            stream = container.streams.video[0]
            return int(stream.width), int(stream.height)
    except Exception:  # noqa: BLE001
        return None


def _convert_one(src: Path, height: int, width: int, crf: int) -> tuple[str, str]:
    probed = _probe_wh(src)
    if probed == (width, height):
        return "skip", str(src)

    tmp_fd, tmp_name = tempfile.mkstemp(suffix=".mp4", dir=str(src.parent))
    os.close(tmp_fd)
    tmp = Path(tmp_name)
    try:
        with av.open(str(src)) as inp:
            in_stream = inp.streams.video[0]
            fps = in_stream.average_rate or in_stream.base_rate
            if fps is None:
                fps = 30

            with av.open(str(tmp), mode="w") as out:
                out_stream = out.add_stream("libx264", rate=fps)
                out_stream.width = width
                out_stream.height = height
                out_stream.pix_fmt = "yuv420p"
                out_stream.options = {"crf": str(crf), "preset": "veryfast"}

                for frame in inp.decode(video=0):
                    # Resize via reformat (bilinear).
                    frame = frame.reformat(width=width, height=height, format="yuv420p")
                    for packet in out_stream.encode(frame):
                        out.mux(packet)
                for packet in out_stream.encode():
                    out.mux(packet)

        tmp.replace(src)
        return "ok", str(src)
    except Exception as exc:  # noqa: BLE001
        if tmp.exists():
            tmp.unlink(missing_ok=True)
        return "fail", f"{src}: {exc}"


def _patch_info(root: Path, height: int, width: int) -> None:
    info_path = root / "meta" / "info.json"
    if not info_path.is_file():
        return
    info = json.loads(info_path.read_text())
    feat = info.get("features", {}).get(STEREO_KEY)
    if not isinstance(feat, dict):
        return
    feat["shape"] = [height, width, 3]
    meta = feat.setdefault("info", {})
    meta["video.height"] = height
    meta["video.width"] = width
    meta["video.codec"] = "h264"
    meta["video.pix_fmt"] = "yuv420p"
    info_path.write_text(json.dumps(info, indent=4) + "\n")
    print(f"[meta] patched {info_path}")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", type=str, default="/root/dataset_yu/deco200")
    parser.add_argument("--height", type=int, default=192)
    parser.add_argument("--width", type=int, default=640, help="Full stereo width (2 * eye_w)")
    parser.add_argument("--workers", type=int, default=32)
    parser.add_argument("--crf", type=int, default=23)
    parser.add_argument("--subsets", nargs="*", default=None)
    args = parser.parse_args()

    root = Path(args.data_root)
    if (root / "meta" / "info.json").is_file():
        roots = [root]
    else:
        roots = sorted(
            p for p in root.iterdir() if p.is_dir() and (p / "meta" / "info.json").is_file()
        )
        if args.subsets:
            wanted = set(args.subsets)
            roots = [p for p in roots if p.name in wanted]

    if not roots:
        print(f"No LeRobot roots under {root}", file=sys.stderr)
        return 1

    videos: list[Path] = []
    for subset in roots:
        found = sorted((subset / "videos").rglob(f"{STEREO_KEY}/*.mp4"))
        print(f"[{subset.name}] stereo videos: {len(found)}")
        videos.extend(found)
        _patch_info(subset, args.height, args.width)

    if not videos:
        print("No stereo videos found", file=sys.stderr)
        return 1

    ok = skip = fail = 0
    fails: list[str] = []
    with concurrent.futures.ProcessPoolExecutor(max_workers=args.workers) as pool:
        futs = [
            pool.submit(_convert_one, path, args.height, args.width, args.crf)
            for path in videos
        ]
        total = len(futs)
        for i, fut in enumerate(concurrent.futures.as_completed(futs), 1):
            status, msg = fut.result()
            if status == "ok":
                ok += 1
            elif status == "skip":
                skip += 1
            else:
                fail += 1
                fails.append(msg)
            if i % 20 == 0 or i == total:
                print(f"progress {i}/{total} ok={ok} skip={skip} fail={fail}", flush=True)

    print(f"DONE ok={ok} skip={skip} fail={fail}")
    for line in fails[:20]:
        print("FAIL", line, file=sys.stderr)
    return 0 if fail == 0 else 2


if __name__ == "__main__":
    raise SystemExit(main())
