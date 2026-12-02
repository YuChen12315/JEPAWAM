"""评测脚本把成功率写到调用方指定的文件，供批量脚本直接读取。"""

from __future__ import annotations

import json
from pathlib import Path


def dump_sr(path: str | Path, succ_num: int, test_num: int) -> None:
    sr = None if test_num <= 0 else succ_num / test_num * 100.0
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(
        json.dumps({"succ_num": succ_num, "test_num": test_num, "sr": sr}),
        encoding="utf-8",
    )


def load_sr(path: str | Path) -> tuple[int, int, float] | None:
    file = Path(path)
    if not file.is_file():
        return None
    try:
        data = json.loads(file.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    if not isinstance(data, dict):
        return None
    if data.get("sr") is None:
        return None
    try:
        return int(data["succ_num"]), int(data["test_num"]), float(data["sr"])
    except (KeyError, TypeError, ValueError):
        return None
