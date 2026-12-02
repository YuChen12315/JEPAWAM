"""给 T-Rex（LeRobot v3）补左右腕末端位姿。

公开数据集的 ``observation.state`` / ``action`` 只有 58 维关节角
``[左臂 7 | 左手 22 | 右臂 7 | 右手 22]``，没有末端位姿。本脚本用 Dexmate
Vega-1 的 URDF（``pip install dexmate_urdf``，模型是 ``vega_1.urdf``）做正运动学，
把 ``L_ee`` / ``R_ee`` 的位姿写回 parquet。FK 先在 URDF ``base``（地面）系下计算，
再把左右 ``z`` 减去骨盆高度（默认 1.03882 m），对齐当前以骨盆关节为原点的 IK。

采集时躯干锁死，数值来自 T-Rex ``hardware_code/config/default.yaml``：

    torso_j1, torso_j2, torso_j3 = 0.9, 1.57, 0.1

头和轮子不在手臂运动链上。Sharpa Wave 的 22 个手指关节也不改变 ``L_ee`` /
``R_ee``：T-Rex 的臂 IK 目标就是这两个坐标系，手是后挂上去的。

5.4e6 帧不适合逐帧调用 Pinocchio 或 PyBullet。这里把 URDF 运动链折成
「常量变换 + 7 个转动关节」，用 numpy 按帧向量化。

写出的列（已有关节列保留）：

    observation.eef_pose  (14,)  由 observation.state 的手臂关节得到
    action.eef_pose       (14,)  由 action 的手臂目标关节得到

布局：左 xyz + 左四元数 wxyz + 右 xyz + 右四元数 wxyz。
同一 episode 内四元数做符号连续化，使相邻帧点积 >= 0。
同时更新 ``meta/info.json``、``meta/stats.json`` 和 ``meta/episodes`` 里这两列的统计。

用法::
    python utils/trex_eef_fk.py --dataset-root /path/to/trex_dataset --dry-run
    python utils/trex_eef_fk.py --dataset-root /path/to/trex_dataset --workers 8
    python utils/trex_eef_fk.py --dataset-root /path/to/trex_dataset --pelvis-height 0
"""

from __future__ import annotations

import argparse
import json
import os
import tempfile
import time
import xml.etree.ElementTree as ET
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from scipy.spatial.transform import Rotation

try:
    from tqdm import tqdm
except ImportError:  # pragma: no cover
    def tqdm(iterable, **_kwargs):
        return iterable


STATE_DIM = 58
ARM_DOF = 7
LEFT_ARM = slice(0, 7)
RIGHT_ARM = slice(29, 36)  # 7 arm + 22 hand
EEF_DIM = 14

OBS_STATE = "observation.state"
OBS_EEF = "observation.eef_pose"
ACT_JOINT = "action"
ACT_EEF = "action.eef_pose"

# 与本仓库 Tabero 的 eef 四元数一致：wxyz。
EEF_NAMES = [
    "left_ee_x",
    "left_ee_y",
    "left_ee_z",
    "left_ee_qw",
    "left_ee_qx",
    "left_ee_qy",
    "left_ee_qz",
    "right_ee_x",
    "right_ee_y",
    "right_ee_z",
    "right_ee_qw",
    "right_ee_qx",
    "right_ee_qy",
    "right_ee_qz",
]

LEFT_ARM_JOINTS = [f"L_arm_j{i}" for i in range(1, 8)]
RIGHT_ARM_JOINTS = [f"R_arm_j{i}" for i in range(1, 8)]
# T-Rex hardware_code/config/default.yaml 以及 dataset_quickstart 里的锁死姿态。
DEFAULT_TORSO = {
    "torso_j1": 0.9,
    "torso_j2": 1.57,
    "torso_j3": 0.1,
}
# 骨盆关节相对地面的高度。IK 以骨盆为原点，数据集 ee 的 z 要减掉它。
PELVIS_HEIGHT = 1.03882

STAT_QS = (0.01, 0.10, 0.50, 0.90, 0.99)
STAT_Q_NAMES = ("q01", "q10", "q50", "q90", "q99")
_FK_CACHE: dict[tuple, "VegaBimanualFK"] = {}


def default_urdf_path() -> str:
    from dexmate_urdf import robots

    return str(robots.humanoid.vega_1.vega_1.urdf)


def _parse_vec(text: str | None, n: int) -> np.ndarray:
    if text is None or not text.strip():
        return np.zeros(n, dtype=np.float64)
    values = np.fromstring(text, sep=" ", dtype=np.float64)
    if values.size != n:
        raise ValueError(f"expected {n} numbers, got {text!r}")
    return values


def _rpy_matrix(roll: float, pitch: float, yaw: float) -> np.ndarray:
    """URDF 固定轴 rpy：R = Rz(yaw) @ Ry(pitch) @ Rx(roll)。"""
    cr, sr = np.cos(roll), np.sin(roll)
    cp, sp = np.cos(pitch), np.sin(pitch)
    cy, sy = np.cos(yaw), np.sin(yaw)
    rx = np.array([[1.0, 0.0, 0.0], [0.0, cr, -sr], [0.0, sr, cr]], dtype=np.float64)
    ry = np.array([[cp, 0.0, sp], [0.0, 1.0, 0.0], [-sp, 0.0, cp]], dtype=np.float64)
    rz = np.array([[cy, -sy, 0.0], [sy, cy, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    return rz @ ry @ rx


def _origin(xyz: np.ndarray, rpy: np.ndarray) -> np.ndarray:
    transform = np.eye(4, dtype=np.float64)
    transform[:3, :3] = _rpy_matrix(float(rpy[0]), float(rpy[1]), float(rpy[2]))
    transform[:3, 3] = xyz
    return transform


def _rodrigues(axis: np.ndarray, theta: float) -> np.ndarray:
    transform = _rodrigues_batch(axis, np.asarray([theta], dtype=np.float64))
    return transform[0]


def _rodrigues_batch(axis: np.ndarray, theta: np.ndarray) -> np.ndarray:
    x, y, z = (float(v) for v in axis)
    c = np.cos(theta)
    s = np.sin(theta)
    one_minus_c = 1.0 - c
    xs, ys, zs = x * s, y * s, z * s
    x_c, y_c, z_c = x * one_minus_c, y * one_minus_c, z * one_minus_c
    n = theta.shape[0]
    transform = np.zeros((n, 4, 4), dtype=np.float64)
    transform[:, 0, 0] = c + x * x_c
    transform[:, 0, 1] = x * y_c - zs
    transform[:, 0, 2] = x * z_c + ys
    transform[:, 1, 0] = y * x_c + zs
    transform[:, 1, 1] = c + y * y_c
    transform[:, 1, 2] = y * z_c - xs
    transform[:, 2, 0] = z * x_c - ys
    transform[:, 2, 1] = z * y_c + xs
    transform[:, 2, 2] = c + z * z_c
    transform[:, 3, 3] = 1.0
    return transform


def _joints_by_child(urdf_path: str) -> dict[str, dict]:
    root = ET.parse(urdf_path).getroot()
    joints: dict[str, dict] = {}
    for joint in root.findall("joint"):
        origin = joint.find("origin")
        axis_el = joint.find("axis")
        axis = _parse_vec(None if axis_el is None else axis_el.get("xyz"), 3)
        joint_type = joint.get("type")
        if joint_type in ("revolute", "continuous", "prismatic"):
            norm = float(np.linalg.norm(axis))
            if norm == 0.0:
                raise ValueError(f"joint {joint.get('name')} has a zero axis")
            axis = axis / norm
        child = joint.find("child").get("link")
        joints[child] = {
            "name": joint.get("name"),
            "type": joint_type,
            "parent": joint.find("parent").get("link"),
            "xyz": _parse_vec(None if origin is None else origin.get("xyz"), 3),
            "rpy": _parse_vec(None if origin is None else origin.get("rpy"), 3),
            "axis": axis,
        }
    return joints


def _chain_to(joints: dict[str, dict], link: str) -> list[dict]:
    chain = []
    seen: set[str] = set()
    while link in joints:
        if link in seen:
            raise RuntimeError(f"kinematic cycle at link {link}")
        seen.add(link)
        chain.append(joints[link])
        link = joints[link]["parent"]
    chain.reverse()
    return chain


def _fold_chain(chain: list[dict], variable_names: list[str], locked_q: dict[str, float]):
    """把固定关节和锁死关节乘进常量变换，只留下手臂转动关节。"""
    variable = set(variable_names)
    segments: list[tuple[np.ndarray, np.ndarray | None]] = []
    pending = np.eye(4, dtype=np.float64)
    seen: list[str] = []
    for joint in chain:
        pending = pending @ _origin(joint["xyz"], joint["rpy"])
        if joint["type"] == "fixed":
            continue
        if joint["type"] not in ("revolute", "continuous"):
            raise ValueError(f"unsupported joint {joint['name']} type {joint['type']}")
        if joint["name"] in variable:
            segments.append((pending, joint["axis"].copy()))
            pending = np.eye(4, dtype=np.float64)
            seen.append(joint["name"])
        else:
            pending = pending @ _rodrigues(joint["axis"], float(locked_q.get(joint["name"], 0.0)))
    segments.append((pending, None))
    if seen != list(variable_names):
        raise RuntimeError(f"URDF joint order {seen} != expected {list(variable_names)}")
    return segments


class ArmChain:
    def __init__(self, urdf_path: str, ee_link: str, joint_names: list[str], locked_q: dict[str, float]):
        chain = _chain_to(_joints_by_child(urdf_path), ee_link)
        if not chain:
            raise RuntimeError(f"link {ee_link} not found in {urdf_path}")
        self.ee_link = ee_link
        self.joint_names = list(joint_names)
        self.segments = _fold_chain(chain, self.joint_names, locked_q)

    def fk_matrices(self, q: np.ndarray) -> np.ndarray:
        q = np.asarray(q, dtype=np.float64)
        if q.ndim == 1:
            q = q[None, :]
        if q.shape[1] != ARM_DOF:
            raise ValueError(f"{self.ee_link} expects q (N, {ARM_DOF}), got {q.shape}")
        n = q.shape[0]
        pose = np.broadcast_to(np.eye(4, dtype=np.float64), (n, 4, 4)).copy()
        dof = 0
        for const, axis in self.segments:
            pose = np.matmul(pose, const)
            if axis is not None:
                pose = np.matmul(pose, _rodrigues_batch(axis, q[:, dof]))
                dof += 1
        if dof != ARM_DOF:
            raise RuntimeError(f"{self.ee_link} consumed {dof} joints, expected {ARM_DOF}")
        return pose

    def fk_pose(self, q: np.ndarray, chunk: int = 65536) -> np.ndarray:
        """返回 (N, 7)：xyz + 四元数 wxyz。"""
        q = np.asarray(q, dtype=np.float64)
        single = q.ndim == 1
        if single:
            q = q[None, :]
        if q.shape[0] == 0:
            out = np.zeros((0, 7), dtype=np.float64)
        else:
            parts = [_pose_from_matrix(self.fk_matrices(q[start : start + chunk])) for start in range(0, q.shape[0], chunk)]
            out = np.concatenate(parts, axis=0)
        return out[0] if single else out


class VegaBimanualFK:
    def __init__(self, urdf_path: str, torso_q: dict[str, float] | None = None):
        locked = dict(DEFAULT_TORSO if torso_q is None else torso_q)
        self.urdf_path = str(urdf_path)
        self.torso_q = locked
        self.left = ArmChain(self.urdf_path, "L_ee", LEFT_ARM_JOINTS, locked)
        self.right = ArmChain(self.urdf_path, "R_ee", RIGHT_ARM_JOINTS, locked)

    def pose_from_arms(self, left_q: np.ndarray, right_q: np.ndarray) -> np.ndarray:
        left = self.left.fk_pose(left_q)
        right = self.right.fk_pose(right_q)
        if left.ndim == 1:
            return np.concatenate([left, right], axis=0)
        return np.concatenate([left, right], axis=1)

    def pose_from_state(self, state: np.ndarray, episode_index: np.ndarray | None = None) -> np.ndarray:
        state = np.asarray(state, dtype=np.float64)
        if state.ndim != 2 or state.shape[1] != STATE_DIM:
            raise ValueError(f"expected state (N, {STATE_DIM}), got {state.shape}")
        pose = self.pose_from_arms(state[:, LEFT_ARM], state[:, RIGHT_ARM])
        pose = np.asarray(pose, dtype=np.float64)
        pose[:, 3:7] = continuous_quaternions(pose[:, 3:7], episode_index)
        pose[:, 10:14] = continuous_quaternions(pose[:, 10:14], episode_index)
        return pose


def get_fk(urdf_path: str, torso: tuple[float, float, float]) -> VegaBimanualFK:
    key = (str(urdf_path), tuple(float(v) for v in torso))
    fk = _FK_CACHE.get(key)
    if fk is None:
        torso_q = {
            "torso_j1": key[1][0],
            "torso_j2": key[1][1],
            "torso_j3": key[1][2],
        }
        fk = VegaBimanualFK(key[0], torso_q)
        _FK_CACHE[key] = fk
    return fk


def to_pelvis_frame(pose: np.ndarray, pelvis_height: float) -> np.ndarray:
    """把 base 系末端位姿的 z 平移到骨盆系。左右各减一次高度，姿态不变。"""
    if pelvis_height == 0.0:
        return pose
    pose = np.array(pose, dtype=np.float64, copy=True)
    pose[..., 2] -= pelvis_height
    pose[..., 9] -= pelvis_height
    return pose


def _pose_from_matrix(transform: np.ndarray) -> np.ndarray:
    if transform.shape[0] == 0:
        return np.zeros((0, 7), dtype=np.float64)
    quat_xyzw = Rotation.from_matrix(transform[:, :3, :3]).as_quat()
    quat_wxyz = quat_xyzw[:, [3, 0, 1, 2]]
    quat_wxyz /= np.linalg.norm(quat_wxyz, axis=1, keepdims=True)
    return np.concatenate([transform[:, :3, 3], quat_wxyz], axis=1)


def _continuous_block(quat: np.ndarray) -> np.ndarray:
    """让一块时间有序的四元数落在同一半球，并强制首帧 qw >= 0。"""
    if len(quat) == 0:
        return quat
    step = np.ones(len(quat), dtype=np.float64)
    step[0] = -1.0 if quat[0, 0] < 0.0 else 1.0
    if len(quat) > 1:
        dots = np.sum(quat[1:] * quat[:-1], axis=1)
        step[1:] = np.where(dots >= 0.0, 1.0, -1.0)
    return quat * np.cumprod(step)[:, None]


def continuous_quaternions(quat: np.ndarray, episode_index: np.ndarray | None) -> np.ndarray:
    out = np.array(quat, dtype=np.float64, copy=True)
    if len(out) == 0:
        return out
    if episode_index is None:
        return _continuous_block(out)
    episode_index = np.asarray(episode_index).reshape(-1)
    order = np.argsort(episode_index, kind="stable")
    sorted_ep = episode_index[order]
    cuts = np.flatnonzero(np.diff(sorted_ep)) + 1
    bounds = np.concatenate(([0], cuts, [len(out)]))
    for start, end in zip(bounds[:-1], bounds[1:]):
        idx = order[start:end]
        out[idx] = _continuous_block(out[idx])
    return out


def _arrow_to_numpy(column: pa.ChunkedArray) -> np.ndarray:
    column = column.combine_chunks()
    typ = column.type
    if pa.types.is_fixed_size_list(typ):
        flat = column.values.to_numpy(zero_copy_only=False)
        return np.asarray(flat, dtype=np.float64).reshape(-1, typ.list_size)
    if pa.types.is_list(typ) or pa.types.is_large_list(typ):
        flat = np.asarray(column.flatten().to_numpy(zero_copy_only=False), dtype=np.float64)
        n = len(column)
        if n == 0:
            return np.zeros((0, 0), dtype=np.float64)
        if flat.size % n != 0:
            raise ValueError(f"ragged list column cannot be stacked: {typ}")
        return flat.reshape(n, flat.size // n)
    values = column.to_numpy(zero_copy_only=False)
    if values.dtype == object:
        return np.stack([np.asarray(item, dtype=np.float64) for item in values], axis=0)
    return np.asarray(values, dtype=np.float64)


def _numpy_like(array: np.ndarray, like_type: pa.DataType) -> pa.Array:
    array = np.ascontiguousarray(array, dtype=np.float32)
    n, width = array.shape
    flat = pa.array(array.reshape(-1), type=pa.float32())
    if pa.types.is_fixed_size_list(like_type):
        return pa.FixedSizeListArray.from_arrays(flat, width)
    if pa.types.is_large_list(like_type):
        offsets = pa.array(np.arange(0, n * width + 1, width, dtype=np.int64))
        return pa.LargeListArray.from_arrays(offsets, flat)
    offsets = pa.array(np.arange(0, n * width + 1, width, dtype=np.int32))
    return pa.ListArray.from_arrays(offsets, flat)


def _scalar_column(column: pa.ChunkedArray) -> np.ndarray:
    values = column.combine_chunks().to_numpy(zero_copy_only=False)
    if values.dtype == object:
        values = np.asarray([np.asarray(item).reshape(-1)[0] for item in values])
    return np.asarray(values).reshape(-1)


def _set_column(table: pa.Table, name: str, array: pa.Array) -> pa.Table:
    field = pa.field(name, array.type)
    index = table.schema.get_field_index(name)
    if index < 0:
        return table.append_column(field, array)
    return table.set_column(index, field, array)


def _feature_stats(array: np.ndarray) -> dict:
    array = np.asarray(array, dtype=np.float64)
    quantiles = np.empty((len(STAT_QS), array.shape[1]), dtype=np.float64)
    for dim in range(array.shape[1]):
        quantiles[:, dim] = np.quantile(array[:, dim], STAT_QS)
    stats = {
        "min": array.min(axis=0),
        "max": array.max(axis=0),
        "mean": array.mean(axis=0),
        "std": array.std(axis=0),
        "count": int(array.shape[0]),
    }
    for name, row in zip(STAT_Q_NAMES, quantiles):
        stats[name] = row
    return stats


def _stats_to_json(stats: dict) -> dict:
    payload = {
        "min": stats["min"].tolist(),
        "max": stats["max"].tolist(),
        "mean": stats["mean"].tolist(),
        "std": stats["std"].tolist(),
        "count": [int(stats["count"])],
    }
    for name in STAT_Q_NAMES:
        payload[name] = stats[name].tolist()
    return payload


def _episode_groups(episode_index: np.ndarray) -> list[tuple[int, np.ndarray]]:
    order = np.argsort(episode_index, kind="stable")
    sorted_ep = episode_index[order]
    cuts = np.flatnonzero(np.diff(sorted_ep)) + 1
    bounds = np.concatenate(([0], cuts, [len(episode_index)]))
    return [(int(sorted_ep[start]), order[start:end]) for start, end in zip(bounds[:-1], bounds[1:])]


def iter_data_files(root: Path) -> list[Path]:
    files = sorted((root / "data").glob("chunk-*/file-*.parquet"))
    if not files:
        files = sorted(path for path in (root / "data").glob("**/*.parquet") if path.is_file())
    return files


def process_parquet(
    path: str,
    urdf_path: str,
    torso: tuple[float, float, float],
    dry_run: bool = False,
    pelvis_height: float = PELVIS_HEIGHT,
) -> dict:
    path = Path(path)
    fk = get_fk(urdf_path, torso)
    parquet = pq.ParquetFile(path)
    table = parquet.read()
    for name in (OBS_STATE, ACT_JOINT, "episode_index"):
        if name not in table.column_names:
            raise KeyError(f"{path} is missing column {name}")
    state = _arrow_to_numpy(table.column(OBS_STATE))
    action = _arrow_to_numpy(table.column(ACT_JOINT))
    if state.shape != action.shape or state.shape[1] != STATE_DIM:
        raise ValueError(f"{path} state/action shape {state.shape} {action.shape}, expected (*, {STATE_DIM})")
    episode_index = _scalar_column(table.column("episode_index")).astype(np.int64)
    if episode_index.shape[0] != state.shape[0]:
        raise ValueError(f"{path} episode_index length {episode_index.shape[0]} != {state.shape[0]}")

    obs_pose = to_pelvis_frame(fk.pose_from_state(state, episode_index), pelvis_height).astype(np.float32)
    act_pose = to_pelvis_frame(fk.pose_from_state(action, episode_index), pelvis_height).astype(np.float32)
    episodes = {}
    for episode_id, index in _episode_groups(episode_index):
        episodes[episode_id] = {
            OBS_EEF: _feature_stats(obs_pose[index]),
            ACT_EEF: _feature_stats(act_pose[index]),
        }

    if not dry_run:
        like = table.schema.field(OBS_STATE).type
        table = _set_column(table, OBS_EEF, _numpy_like(obs_pose, like))
        table = _set_column(table, ACT_EEF, _numpy_like(act_pose, like))
        compression = parquet.metadata.row_group(0).column(0).compression
        tmp = path.with_suffix(path.suffix + ".tmp")
        try:
            pq.write_table(table, tmp, compression=compression)
            os.replace(tmp, path)
        finally:
            if tmp.exists():
                tmp.unlink()

    # 位姿本体留在 parquet 里。不要把整列塞回主进程，5e6 帧会多占一份内存。
    return {
        "path": str(path),
        "rows": int(state.shape[0]),
        "episodes": episodes,
        "preview_obs": None if len(obs_pose) == 0 else obs_pose[0].copy(),
        "preview_act": None if len(act_pose) == 0 else act_pose[0].copy(),
    }


def _json_indent(path: Path) -> int:
    for line in path.read_text().splitlines():
        if line.startswith(" "):
            return len(line) - len(line.lstrip(" "))
    return 4


def _write_json(path: Path, payload: dict) -> None:
    indent = _json_indent(path) if path.exists() else 4
    text = json.dumps(payload, indent=indent, ensure_ascii=True)
    path.write_text(text + "\n")


def _insert_after(mapping: dict, after_key: str, key: str, value) -> dict:
    if key in mapping:
        mapping.pop(key)
    out = {}
    inserted = False
    for name, item in mapping.items():
        out[name] = item
        if name == after_key:
            out[key] = value
            inserted = True
    if not inserted:
        out[key] = value
    return out


def update_info(root: Path) -> None:
    path = root / "meta" / "info.json"
    info = json.loads(path.read_text())
    feature = {"dtype": "float32", "shape": [EEF_DIM], "names": list(EEF_NAMES)}
    features = info.setdefault("features", {})
    features = _insert_after(features, OBS_STATE, OBS_EEF, feature)
    features = _insert_after(features, ACT_JOINT, ACT_EEF, dict(feature))
    info["features"] = features
    _write_json(path, info)


def _read_eef_columns(files: list[Path]) -> tuple[np.ndarray, np.ndarray]:
    """第二遍只读末端位姿列，避免把整列经进程间队列传回。"""
    obs_parts = []
    act_parts = []
    for path in files:
        table = pq.read_table(path, columns=[OBS_EEF, ACT_EEF])
        obs_parts.append(_arrow_to_numpy(table.column(OBS_EEF)).astype(np.float32, copy=False))
        act_parts.append(_arrow_to_numpy(table.column(ACT_EEF)).astype(np.float32, copy=False))
    return np.concatenate(obs_parts, axis=0), np.concatenate(act_parts, axis=0)


def update_stats(root: Path, obs: np.ndarray, act: np.ndarray) -> None:
    path = root / "meta" / "stats.json"
    stats = json.loads(path.read_text()) if path.exists() else {}
    stats = _insert_after(stats, OBS_STATE, OBS_EEF, _stats_to_json(_feature_stats(obs)))
    stats = _insert_after(stats, ACT_JOINT, ACT_EEF, _stats_to_json(_feature_stats(act)))
    _write_json(path, stats)


def _list_column(rows: list[np.ndarray], pa_type: pa.DataType) -> pa.Array:
    width = int(np.asarray(rows[0]).reshape(-1).shape[0])
    flat = np.concatenate([np.asarray(row, dtype=np.float64).reshape(-1) for row in rows])
    if pa.types.is_integer(pa_type):
        flat = np.rint(flat).astype(np.int64)
    offsets = np.arange(0, (len(rows) + 1) * width, width, dtype=np.int32)
    return pa.ListArray.from_arrays(pa.array(offsets), pa.array(flat, type=pa_type))


def update_episodes(root: Path, episode_stats: dict[int, dict]) -> None:
    files = sorted((root / "meta" / "episodes").glob("**/*.parquet"))
    if not files:
        print("meta/episodes 下没有 parquet，跳过逐 episode 统计")
        return
    stat_names = ("min", "max", "mean", "std", "count", *STAT_Q_NAMES)
    seen: set[int] = set()
    for path in files:
        table = pq.read_table(path)
        episode_ids = _scalar_column(table.column("episode_index")).astype(np.int64)
        columns: dict[str, list[np.ndarray | None]] = {
            f"stats/{feature}/{name}": []
            for feature in (OBS_EEF, ACT_EEF)
            for name in stat_names
        }
        missing = 0
        for episode_id in episode_ids.tolist():
            record = episode_stats.get(int(episode_id))
            if record is None:
                missing += 1
                for key in columns:
                    columns[key].append(None)
                continue
            seen.add(int(episode_id))
            for feature in (OBS_EEF, ACT_EEF):
                for name in stat_names:
                    value = record[feature][name]
                    if name == "count":
                        columns[f"stats/{feature}/{name}"].append(np.asarray([value], dtype=np.int64))
                    else:
                        columns[f"stats/{feature}/{name}"].append(np.asarray(value, dtype=np.float64))
        if missing:
            raise RuntimeError(f"{path} has {missing} episodes without computed eef stats; refuse to write nulls")
        for feature in (OBS_EEF, ACT_EEF):
            for name in stat_names:
                key = f"stats/{feature}/{name}"
                pa_type = pa.int64() if name == "count" else pa.float64()
                table = _set_column(table, key, _list_column(columns[key], pa_type))
        tmp = path.with_suffix(path.suffix + ".tmp")
        try:
            pq.write_table(table, tmp, compression="snappy")
            os.replace(tmp, path)
        finally:
            if tmp.exists():
                tmp.unlink()
    unknown = sorted(set(episode_stats) - seen)
    if unknown:
        print(f"警告：{len(unknown)} 个 episode 算出了位姿，但 meta/episodes 里没有对应行")


def augment_dataset(
    root: Path,
    urdf_path: str,
    torso: tuple[float, float, float],
    workers: int,
    limit_files: int | None = None,
    dry_run: bool = False,
    pelvis_height: float = PELVIS_HEIGHT,
) -> dict:
    files = iter_data_files(root)
    if not files:
        raise FileNotFoundError(f"no parquet under {root / 'data'}")
    if limit_files is not None:
        files = files[:limit_files]
    print(f"FK {len(files)} parquet files, workers={workers}, dry_run={dry_run}")
    print(f"URDF {urdf_path}")
    print("torso_j1,j2,j3 =", torso)
    print(f"pelvis height = {pelvis_height} m (subtracted from left/right ee z)")

    def _run(path: Path) -> dict:
        return process_parquet(str(path), urdf_path, torso, dry_run=dry_run, pelvis_height=pelvis_height)

    started = time.perf_counter()
    if workers <= 1:
        results = [_run(path) for path in tqdm(files, desc="eef fk")]
    else:
        results = []
        with ProcessPoolExecutor(max_workers=workers) as pool:
            futures = [
                pool.submit(process_parquet, str(path), urdf_path, torso, dry_run, pelvis_height)
                for path in files
            ]
            for future in tqdm(as_completed(futures), total=len(futures), desc="eef fk"):
                results.append(future.result())
    elapsed = time.perf_counter() - started
    rows = sum(item["rows"] for item in results)
    print(f"poses {rows} frames in {elapsed:.1f}s ({rows / max(elapsed, 1e-6):.0f} frames/s)")

    if dry_run or limit_files is not None:
        sample = results[0]
        print(f"dry/partial file {sample['path']} rows {sample['rows']}")
        print("observation.eef_pose[0]", np.array2string(sample["preview_obs"], precision=5))
        print("action.eef_pose[0]", np.array2string(sample["preview_act"], precision=5))
        print("未改 meta：去掉 --dry-run / --limit-files 才会写 info、stats、episodes")
        return {"rows": rows, "files": len(files), "wrote_meta": False}

    episode_stats: dict[int, dict] = {}
    for item in results:
        overlap = set(episode_stats).intersection(item["episodes"])
        if overlap:
            raise RuntimeError(f"episode {sorted(overlap)[:5]} spans more than one data parquet")
        episode_stats.update(item["episodes"])
    obs, act = _read_eef_columns(files)
    update_info(root)
    update_stats(root, obs, act)
    update_episodes(root, episode_stats)
    print(f"wrote {OBS_EEF} and {ACT_EEF} into data parquet, info.json, stats.json, episodes")
    return {"rows": rows, "files": len(files), "wrote_meta": True}

def _parse_torso(values: list[float]) -> tuple[float, float, float]:
    if len(values) != 3:
        raise argparse.ArgumentTypeError("torso needs 3 joint values")
    return (float(values[0]), float(values[1]), float(values[2]))


def main() -> None:
    parser = argparse.ArgumentParser(description="用 Vega-1 FK 给 T-Rex 数据集补左右腕末端位姿。")
    parser.add_argument("--dataset-root", type=Path, default=None, help="本地 LeRobot v3 数据集根目录")
    parser.add_argument("--urdf", type=str, default=None, help="默认用 dexmate_urdf 的 vega_1.urdf")
    parser.add_argument(
        "--torso",
        type=float,
        nargs=3,
        default=(DEFAULT_TORSO["torso_j1"], DEFAULT_TORSO["torso_j2"], DEFAULT_TORSO["torso_j3"]),
        metavar=("J1", "J2", "J3"),
        help="锁死的 torso_j1 torso_j2 torso_j3，默认是采集姿态 0.9 1.57 0.1",
    )
    parser.add_argument(
        "--pelvis-height",
        type=float,
        default=PELVIS_HEIGHT,
        help="骨盆相对地面的高度（米）。写出的左右 ee z 会减去该值，对齐骨盆系 IK。默认 1.03882，传 0 保持 base 系",
    )
    parser.add_argument("--workers", type=int, default=min(8, os.cpu_count() or 1))
    parser.add_argument("--limit-files", type=int, default=None, help="只处理前 N 个 parquet，不改 meta")
    parser.add_argument("--dry-run", action="store_true", help="只算第一个文件并打印，不写盘")
    args = parser.parse_args()
    urdf_path = args.urdf or default_urdf_path()
    torso = _parse_torso(list(args.torso))
    if args.dataset_root is None:
        parser.error("需要 --dataset-root")
        return
    root = args.dataset_root.expanduser().resolve()
    if not (root / "meta" / "info.json").is_file():
        raise FileNotFoundError(f"expected LeRobot meta at {root / 'meta' / 'info.json'}")
    augment_dataset(
        root,
        urdf_path,
        torso,
        workers=max(1, args.workers),
        limit_files=1 if args.dry_run else args.limit_files,
        dry_run=args.dry_run,
        pelvis_height=float(args.pelvis_height),
    )


if __name__ == "__main__":
    main()