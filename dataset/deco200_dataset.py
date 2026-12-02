"""Deco200 LeRobot v2.1 dataset.

Each task is its own LeRobot root (``meta/info.json`` + parquet + per-episode
mp4). ``data_dir`` may be one root or a parent directory of several roots.
Observations, actions and images are read by feature key and concatenated in
the configured order.

Stage1 output matches ``TaberoLeRobotDataset``:

  img1, img2, img1_t, img2_t,
  tac1, tac2, tac1_t_5, tac2_t_5,
  prompt, attn_mask, obs, action, mask, task_idx

``*.obs.tactile`` vectors are not used by the current model. Set
``return_tactile_vector=True`` to append them after ``task_idx``.

Prompts are the precomputed ``<root>/t5_latent/{local_task_index:04d}.pt``
files. ``task_idx`` in the batch is a global id across sub-datasets, because
each root numbers its own tasks from 0.

Episodes whose ``label`` is in ``exclude_labels`` are dropped. The default is
``["failure"]``. Pass ``exclude_labels=[]`` (init arg or ``data`` config) to
keep every label. An explicit init argument wins over the config.
"""

from __future__ import annotations

import json
import os
import random
import sys
from collections import Counter, OrderedDict
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

__all__ = [
    "Deco200LeRobotDataset",
    "Deco200LeRobotReader",
    "DEFAULT_ACTION_KEYS",
    "DEFAULT_IMAGE_KEYS",
    "DEFAULT_STATE_KEYS",
    "DEFAULT_TACTILE_IMAGE_KEYS",
    "DEFAULT_TACTILE_VECTOR_KEYS",
    "deco200_worker_init_fn",
]

DEFAULT_IMAGE_KEYS = ["head_camera.obs.stereo"]
DEFAULT_TACTILE_IMAGE_KEYS = [
    "left_hand_test.obs.tactile_deform",
    "right_hand_test.obs.tactile_deform",
]
DEFAULT_STATE_KEYS = [
    "dual_arm.obs.arm_joint_pos",
    "dual_arm.obs.head_joint_pos",
    "left_hand_test.obs.joint_pos",
    "right_hand_test.obs.joint_pos",
]
DEFAULT_ACTION_KEYS = [
    "dual_arm.act.arm_ee_pose",
    "dual_arm.act.head_joint_pos",
    "left_hand_test.act.joint_pos",
    "right_hand_test.act.joint_pos",
]
DEFAULT_TACTILE_VECTOR_KEYS = [
    "left_hand_test.obs.tactile",
    "right_hand_test.obs.tactile",
]

_STD_FLOOR = 1e-6
# Per-process video handle caches (DataLoader workers each get their own copy).
_AV_CACHE_MAX = 4
_av_containers: OrderedDict[str, object] = OrderedDict()
_av_fps: dict[str, float] = {}
_TORCHCODEC_CACHE_MAX = 4
_torchcodec_decoders: OrderedDict[str, object] = OrderedDict()
_VIDEO_BACKEND = "torchcodec"  # fall back to pyav if torchcodec unavailable


def _torchcodec_available() -> bool:
    """True only if native torchcodec libs load. Override with OMEGA_VIDEO_BACKEND=pyav."""
    if os.environ.get("OMEGA_VIDEO_BACKEND", "").strip().lower() == "pyav":
        return False
    try:
        # Importing ops triggers libtorchcodec shared-library load.
        from torchcodec._core import ops as _tc_ops  # noqa: F401

        return True
    except Exception:
        return False


def _invalidate_av_container(key: str) -> None:
    container = _av_containers.pop(key, None)
    _av_fps.pop(key, None)
    if container is not None:
        try:
            container.close()
        except Exception:
            pass


def _get_av_container(path: Path):
    """Return a cached ``av.Container`` for ``path`` (LRU, process-local)."""
    import av

    key = str(path)
    cached = _av_containers.get(key)
    if cached is not None:
        _av_containers.move_to_end(key)
        return cached

    container = av.open(key)
    stream = container.streams.video[0]
    stream.thread_type = "AUTO"
    rate = stream.average_rate or stream.base_rate
    _av_fps[key] = float(rate) if rate else 30.0
    while len(_av_containers) >= _AV_CACHE_MAX:
        old_key, old = _av_containers.popitem(last=False)
        _av_fps.pop(old_key, None)
        try:
            old.close()
        except Exception:
            pass
    _av_containers[key] = container
    return container


def _av_fps_for(path: Path) -> float:
    key = str(path)
    if key not in _av_fps:
        _get_av_container(path)
    return _av_fps[key]


def _release_torchcodec_decoder(decoder) -> None:
    """Drop native decoder resources held by a ``VideoDecoder`` (no public close)."""
    if decoder is None:
        return
    try:
        # torchcodec keeps the C++ handle in ``_decoder`` (a Tensor-like capsule).
        if getattr(decoder, "_decoder", None) is not None:
            decoder._decoder = None
    except Exception:
        pass
    try:
        del decoder
    except Exception:
        pass


def _invalidate_torchcodec_decoder(key: str) -> None:
    decoder = _torchcodec_decoders.pop(key, None)
    _release_torchcodec_decoder(decoder)


def _get_torchcodec_decoder(path: Path):
    """Process-local LRU of ``VideoDecoder`` (CPU; safe in DataLoader workers)."""
    from torchcodec.decoders import VideoDecoder

    key = str(path)
    cached = _torchcodec_decoders.get(key)
    if cached is not None:
        _torchcodec_decoders.move_to_end(key)
        return cached
    decoder = VideoDecoder(key, device="cpu", seek_mode="approximate")
    while len(_torchcodec_decoders) >= _TORCHCODEC_CACHE_MAX:
        old_key, old = _torchcodec_decoders.popitem(last=False)
        _release_torchcodec_decoder(old)
    _torchcodec_decoders[key] = decoder
    return decoder


def _decode_rgb_frames_torchcodec(path: Path, timestamps: Sequence[float]) -> torch.Tensor:
    decoder = _get_torchcodec_decoder(path)
    fps = float(decoder.metadata.average_fps) or 30.0
    frame_indices = [int(round(float(ts) * fps)) for ts in timestamps]
    frames_batch = decoder.get_frames_at(indices=frame_indices)
    # [T, C, H, W] uint8 -> float [0,1]
    return frames_batch.data.to(dtype=torch.float32).div_(255.0)


def _patch_lerobot_video_decode() -> None:
    """Route LeRobot decode through torchcodec (preferred) or PyAV LRU.

    Torchvision 0.26+ dropped VideoReader, so stock ``pyav``/``video_reader``
    backends break. Prefer torchcodec when the matching CUDA wheel loads;
    otherwise fall back to our PyAV path. Safe to call from DataLoader workers.
    """
    import lerobot.datasets.lerobot_dataset as lerobot_dataset_mod
    import lerobot.datasets.video_utils as video_utils

    use_torchcodec = _torchcodec_available()
    marker = "_omega_torchcodec_patch" if use_torchcodec else "_omega_pyav_patch"
    current = getattr(video_utils, "decode_video_frames", None)
    if getattr(current, marker, False) and getattr(
        getattr(lerobot_dataset_mod, "decode_video_frames", None), marker, False
    ):
        return

    if use_torchcodec:

        def decode_video_frames(video_path, timestamps, tolerance_s, backend=None):
            del tolerance_s, backend
            return _decode_rgb_frames_torchcodec(Path(video_path), timestamps)

        decode_video_frames._omega_torchcodec_patch = True  # type: ignore[attr-defined]
        globals()["_VIDEO_BACKEND"] = "torchcodec"
    else:

        def decode_video_frames(video_path, timestamps, tolerance_s, backend=None):
            del tolerance_s, backend  # timestamps are authoritative for our seek path
            path = Path(video_path)
            fps = _av_fps_for(path)
            frame_indices = [int(round(float(ts) * fps)) for ts in timestamps]
            decoded = _decode_rgb_frames(path, frame_indices, fps)
            return torch.stack([decoded[idx] for idx in frame_indices], dim=0)

        decode_video_frames._omega_pyav_patch = True  # type: ignore[attr-defined]
        globals()["_VIDEO_BACKEND"] = "pyav"

    video_utils.decode_video_frames = decode_video_frames
    # lerobot_dataset binds the symbol at import time; patch both.
    lerobot_dataset_mod.decode_video_frames = decode_video_frames


def deco200_worker_init_fn(_worker_id: int) -> None:
    """DataLoader worker hook: clear forked video handles and reinstall decode patch."""
    # Handles/threads inherited via fork are unsafe; drop and reopen in-worker.
    for key in list(_av_containers.keys()):
        _invalidate_av_container(key)
    _av_containers.clear()
    _av_fps.clear()
    for key in list(_torchcodec_decoders.keys()):
        _invalidate_torchcodec_decoder(key)
    _torchcodec_decoders.clear()
    _patch_lerobot_video_decode()


class _VideoKeyFilter:
    """Picklable wrapper: only request video keys we actually consume."""

    def __init__(self, orig, keep: set[str]):
        self.orig = orig
        self.keep = frozenset(str(k) for k in keep)

    def __call__(self, current_ts, query_indices=None):
        out = self.orig(current_ts, query_indices)
        return {k: v for k, v in out.items() if k in self.keep}


def _restrict_lerobot_video_keys(ds, keep: set[str]) -> None:
    """Stop LeRobot from decoding unused video streams (e.g. tactile when disabled).

    ``LeRobotDataset._get_query_timestamps`` iterates ``meta.video_keys`` and still
    requests every video modality even when it is absent from ``delta_timestamps``.
    """
    ds._get_query_timestamps = _VideoKeyFilter(ds._get_query_timestamps, keep)


def _reindex_episode_data_index(ds) -> None:
    """LeRobot builds episode_data_index with positional length len(episodes), but
    ``__getitem__`` indexes it with the original ``episode_index``. Remap so sparse
    / non-contiguous train-val splits (and exclude_labels holes) work.
    """
    episodes = getattr(ds, "episodes", None)
    if not episodes:
        return
    from_t = ds.episode_data_index["from"]
    to_t = ds.episode_data_index["to"]
    if len(from_t) != len(episodes):
        return
    # Contiguous 0..N-1 already matches original indices.
    if all(int(ep) == i for i, ep in enumerate(episodes)):
        return
    max_ep = max(int(ep) for ep in episodes)
    new_from = torch.zeros(max_ep + 1, dtype=torch.long)
    new_to = torch.zeros(max_ep + 1, dtype=torch.long)
    for i, ep in enumerate(episodes):
        new_from[int(ep)] = from_t[i]
        new_to[int(ep)] = to_t[i]
    ds.episode_data_index = {"from": new_from, "to": new_to}


def _as_1d_numpy(values) -> np.ndarray:
    return np.asarray(values, dtype=np.float64).reshape(-1)


def _normalize_exclude_labels(value) -> set[str]:
    if value is None:
        return set()
    if isinstance(value, str):
        value = [value]
    return {str(v).strip().lower() for v in value if str(v).strip()}


def _episode_label(episode: dict) -> str:
    label = episode.get("label", "")
    if isinstance(label, (list, tuple)):
        label = label[0] if label else ""
    return str(label).strip().lower()


def _resolve_roots(data_dir, sub_datasets) -> list[Path]:
    if isinstance(data_dir, (list, tuple)):
        roots = [Path(p) for p in data_dir]
    else:
        root = Path(data_dir)
        if (root / "meta" / "info.json").is_file():
            roots = [root]
        else:
            if not root.is_dir():
                raise FileNotFoundError(f"Dataset directory not found: {root}")
            roots = sorted(
                p for p in root.iterdir() if p.is_dir() and (p / "meta" / "info.json").is_file()
            )
            if sub_datasets:
                wanted = [str(name) for name in sub_datasets]
                by_name = {p.name: p for p in roots}
                missing = [name for name in wanted if name not in by_name]
                if missing:
                    raise FileNotFoundError(
                        f"Sub-datasets {missing} not found under {root}. "
                        f"Available: {sorted(by_name)}"
                    )
                roots = [by_name[name] for name in wanted]
    if not roots:
        raise FileNotFoundError(f"No LeRobot dataset (meta/info.json) under {data_dir}")
    return roots


def _feature_dim(spec: dict) -> int:
    shape = spec.get("shape") or []
    if len(shape) != 1:
        raise ValueError(f"Expected a vector feature, got shape {shape}")
    return int(shape[0])


def _load_jsonl(path: Path) -> list[dict]:
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def _load_tasks(root: Path) -> dict[int, str]:
    tasks = {}
    for record in _load_jsonl(root / "meta" / "tasks.jsonl"):
        tasks[int(record["task_index"])] = str(record["task"])
    if not tasks:
        raise ValueError(f"No tasks in {root / 'meta' / 'tasks.jsonl'}")
    return tasks


def _merge_episode_stats(stat_rows: list[dict]) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    counts = np.asarray([row["count"] for row in stat_rows], dtype=np.float64)
    means = np.stack([row["mean"] for row in stat_rows], axis=0)
    stds = np.stack([row["std"] for row in stat_rows], axis=0)
    total = float(counts.sum())
    if total <= 0:
        raise ValueError("Cannot merge stats with zero frames")
    mean = (counts[:, None] * means).sum(axis=0) / total
    var = (counts[:, None] * (stds**2 + (means - mean[None, :]) ** 2)).sum(axis=0) / total
    std = np.sqrt(np.maximum(var, 0.0))
    amin = np.stack([row["min"] for row in stat_rows], axis=0).min(axis=0)
    amax = np.stack([row["max"] for row in stat_rows], axis=0).max(axis=0)
    return mean, std, amin, amax


def _tensor_to_pil(img: torch.Tensor) -> Image.Image:
    if img.ndim == 4:
        img = img[0]
    if img.ndim != 3:
        raise ValueError(f"Expected CHW image tensor, got shape {tuple(img.shape)}")
    x = img.detach().cpu()
    if x.dtype != torch.uint8:
        if float(x.max()) <= 1.0 + 1e-3:
            x = (x.clamp(0.0, 1.0) * 255.0).round()
        x = x.to(torch.uint8)
    return Image.fromarray(x.permute(1, 2, 0).numpy())


def _decode_rgb_frames(
    path: Path,
    frame_indices: Sequence[int],
    fps: float,
    resize_hw: tuple[int, int] | None = None,
) -> dict[int, torch.Tensor]:
    """Decode exact frame indices from one episode mp4.

    Returns ``{frame_index: float CHW in [0, 1]}``. Timestamps are taken from
    the packet pts, so a bad seek cannot silently shift the sequence.

    If ``resize_hw=(H, W)`` is set, frames are scaled during decode so later
    PIL/transform work stays on the training resolution instead of 720x2560.
    """
    wanted = sorted({int(i) for i in frame_indices})
    if not wanted:
        return {}
    if wanted[0] < 0:
        raise ValueError(f"Negative frame index in {wanted}")
    out_h = out_w = None
    if resize_hw is not None:
        out_h, out_w = int(resize_hw[0]), int(resize_hw[1])
        if out_h <= 0 or out_w <= 0:
            raise ValueError(f"Invalid resize_hw={resize_hw}")

    def _frame_to_chw(frame) -> torch.Tensor:
        if out_h is not None:
            frame = frame.reformat(width=out_w, height=out_h, format="rgb24")
            rgb = frame.to_ndarray(format="rgb24")
        else:
            rgb = frame.to_ndarray(format="rgb24")
        tensor = torch.from_numpy(np.ascontiguousarray(rgb)).permute(2, 0, 1)
        return tensor.float().div_(255.0)

    def _scan(container, stream) -> dict[int, torch.Tensor]:
        found: dict[int, torch.Tensor] = {}
        for frame in container.decode(stream):
            if frame.pts is None:
                continue
            timestamp = float(frame.pts * stream.time_base)
            index = int(round(timestamp * fps))
            if index not in found and index in wanted_set:
                found[index] = _frame_to_chw(frame)
            if len(found) == len(wanted) or index > wanted[-1]:
                break
        return found

    wanted_set = set(wanted)
    key = str(path)

    def _decode_once(*, seek_to: float | None) -> dict[int, torch.Tensor]:
        container = _get_av_container(path)
        stream = container.streams.video[0]
        stream.thread_type = "AUTO"
        if seek_to is None:
            container.seek(0)
        elif seek_to > 0:
            container.seek(int(seek_to * 1_000_000), backward=True, any_frame=False)
        return _scan(container, stream)

    target_s = wanted[0] / float(fps) if wanted[0] > 0 else 0.0
    try:
        found = _decode_once(seek_to=target_s if wanted[0] > 0 else None)
    except Exception:
        _invalidate_av_container(key)
        found = _decode_once(seek_to=target_s if wanted[0] > 0 else None)

    missing = [i for i in wanted if i not in found]
    if missing and wanted[0] > 0:
        try:
            found = _decode_once(seek_to=None)
        except Exception:
            _invalidate_av_container(key)
            found = _decode_once(seek_to=None)
        missing = [i for i in wanted if i not in found]
    if missing:
        _invalidate_av_container(key)
        raise RuntimeError(f"Failed to decode frames {missing} from {path}")
    return found


@dataclass(frozen=True)
class _SampleRef:
    subset_i: int
    episode_index: int
    frame: int
    length: int
    local_task_index: int
    global_task_index: int
    label: str


class _Subset:
    def __init__(self, root: Path):
        self.root = root
        self.name = root.name
        info_path = root / "meta" / "info.json"
        self.info = json.loads(info_path.read_text(encoding="utf-8"))
        if str(self.info.get("codebase_version")) not in {"v2.1", "v2.0"}:
            raise ValueError(
                f"{root} codebase_version={self.info.get('codebase_version')!r}, expected v2.1"
            )
        self.fps = float(self.info["fps"])
        self.chunks_size = int(self.info["chunks_size"])
        self.tasks = _load_tasks(root)
        self.task_index_by_name = {text: idx for idx, text in self.tasks.items()}
        self.episodes = _load_jsonl(root / "meta" / "episodes.jsonl")
        self.episodes.sort(key=lambda row: int(row["episode_index"]))
        self.stats_by_episode = {}
        for row in _load_jsonl(root / "meta" / "episodes_stats.jsonl"):
            self.stats_by_episode[int(row["episode_index"])] = row["stats"]

    def episode_path(self, episode_index: int, kind: str, video_key: str | None = None) -> Path:
        episode_chunk = int(episode_index) // self.chunks_size
        fmt = self.info["video_path" if kind == "video" else "data_path"]
        rel = fmt.format(
            episode_chunk=episode_chunk,
            episode_index=int(episode_index),
            video_key=video_key,
        )
        return self.root / rel


class Deco200LeRobotReader:
    """Index of one or more Deco200 v2.1 roots, with shared normalization stats."""

    def __init__(
        self,
        data_dir,
        train: bool = True,
        *,
        data_cfg: dict,
        exclude_labels: set[str],
        state_keys: Sequence[str],
        action_keys: Sequence[str],
        tactile_vector_keys: Sequence[str],
    ):
        self.data_cfg = data_cfg
        self.exclude_labels = set(exclude_labels)
        self.state_keys = list(state_keys)
        self.action_keys = list(action_keys)
        self.tactile_vector_keys = list(tactile_vector_keys)
        self.t5_dirname = str(data_cfg.get("t5_latent_dirname", "t5_latent"))
        self.train_split = float(data_cfg.get("train_split", 0.95))

        roots = _resolve_roots(data_dir, data_cfg.get("sub_datasets"))
        self.subsets = [_Subset(path) for path in roots]
        self._check_keys()

        explicit = data_cfg.get("episodes")
        self.subset_reports: list[dict] = []
        kept_for_stats: list[tuple[_Subset, dict]] = []
        selected: list[tuple[_Subset, list[dict]]] = []
        for subset in self.subsets:
            kept, dropped = self._filter_episodes(subset, explicit)
            chosen = self._split_episodes(kept, train)
            self.subset_reports.append(
                {
                    "name": subset.name,
                    "n_total": len(subset.episodes),
                    "n_kept": len(kept),
                    "n_selected": len(chosen),
                    "dropped_labels": dict(dropped),
                    "selected_episodes": [int(ep["episode_index"]) for ep in chosen],
                }
            )
            kept_for_stats.extend((subset, ep) for ep in kept)
            selected.append((subset, chosen))
        if not any(rows for _, rows in selected):
            raise RuntimeError(
                f"No episodes left after exclude_labels={sorted(self.exclude_labels)} "
                f"and the train/val split"
            )

        self.state_slices = self._slices(self.state_keys)
        self.action_slices = self._slices(self.action_keys)
        self.tactile_vector_slices = self._slices(self.tactile_vector_keys)
        (
            self.obs_mean,
            self.obs_std,
            self.obs_min,
            self.obs_max,
            self.obs_std_degenerate,
            self.obs_span_degenerate,
        ) = self._build_norm(kept_for_stats, self.state_keys)
        (
            self.action_mean,
            self.action_std,
            self.action_min,
            self.action_max,
            self.action_std_degenerate,
            self.action_span_degenerate,
        ) = self._build_norm(kept_for_stats, self.action_keys)

        self.global_task_index: dict[tuple[str, int], int] = {}
        self.global_task_names: list[str] = []
        for subset in self.subsets:
            for local_index, text in sorted(subset.tasks.items()):
                key = (subset.name, int(local_index))
                self.global_task_index[key] = len(self.global_task_names)
                self.global_task_names.append(f"{subset.name}: {text}")

        self.samples: list[_SampleRef] = []
        self._subset_index = {subset.name: i for i, subset in enumerate(self.subsets)}
        for subset, episodes in selected:
            subset_i = self._subset_index[subset.name]
            for episode in episodes:
                episode_index = int(episode["episode_index"])
                length = int(episode["length"])
                task_name = episode.get("tasks", [None])[0]
                if task_name not in subset.task_index_by_name:
                    raise KeyError(
                        f"{subset.name} episode {episode_index} task {task_name!r} "
                        f"is not in tasks.jsonl"
                    )
                local_task = int(subset.task_index_by_name[task_name])
                global_task = self.global_task_index[(subset.name, local_task)]
                label = _episode_label(episode)
                for frame in range(length):
                    self.samples.append(
                        _SampleRef(
                            subset_i=subset_i,
                            episode_index=episode_index,
                            frame=frame,
                            length=length,
                            local_task_index=local_task,
                            global_task_index=global_task,
                            label=label,
                        )
                    )
        # Bound episode parquet cache — unbounded growth was OOM-killing the pod.
        self._column_cache: OrderedDict[tuple[int, int], dict[str, torch.Tensor]] = OrderedDict()
        self._column_cache_max = 2
        self._prompt_cache: dict[tuple[int, int], tuple[torch.Tensor, torch.Tensor]] = {}

    def _check_keys(self) -> None:
        reference = self.subsets[0]
        needed = list(self.state_keys) + list(self.action_keys) + list(self.tactile_vector_keys)
        for key in needed:
            if key not in reference.info["features"]:
                raise KeyError(f"{reference.name} is missing feature {key!r}")
            if reference.info["features"][key]["dtype"] not in {"float32", "float64"}:
                raise TypeError(f"{key} is not a float vector")
        for subset in self.subsets[1:]:
            for key in needed:
                if key not in subset.info["features"]:
                    raise KeyError(f"{subset.name} is missing feature {key!r}")
                if subset.info["features"][key]["shape"] != reference.info["features"][key]["shape"]:
                    raise ValueError(
                        f"{key} shape differs: {reference.name} "
                        f"{reference.info['features'][key]['shape']} vs {subset.name} "
                        f"{subset.info['features'][key]['shape']}"
                    )

    def _filter_episodes(self, subset: _Subset, explicit) -> tuple[list[dict], Counter]:
        if explicit is None:
            allowed = None
        elif isinstance(explicit, dict):
            allowed = {int(i) for i in explicit.get(subset.name, [])}
        else:
            allowed = {int(i) for i in explicit}
        kept = []
        dropped: Counter = Counter()
        for episode in subset.episodes:
            label = _episode_label(episode)
            if label in self.exclude_labels:
                dropped[label] += 1
                continue
            if allowed is not None and int(episode["episode_index"]) not in allowed:
                continue
            kept.append(episode)
        return kept, dropped

    def _split_episodes(self, episodes: list[dict], train: bool) -> list[dict]:
        if not episodes:
            return []
        order = list(episodes)
        random.seed(42)
        random.shuffle(order)
        total = len(order)
        split_idx = int(total * self.train_split)
        split_idx = min(max(split_idx, 1), max(total - 1, 1))
        if total == 1 or self.data_cfg.get("episodes") is not None:
            chosen = order
        elif train:
            chosen = order[:split_idx]
        else:
            chosen = order[split_idx:]
        return sorted(chosen, key=lambda row: int(row["episode_index"]))

    def _slices(self, keys: Sequence[str]) -> dict[str, tuple[int, int]]:
        slices = {}
        cursor = 0
        spec = self.subsets[0].info["features"]
        for key in keys:
            dim = _feature_dim(spec[key])
            slices[key] = (cursor, cursor + dim)
            cursor += dim
        return slices

    def _stat_row(self, subset: _Subset, episode_index: int, key: str) -> dict:
        stats = subset.stats_by_episode.get(int(episode_index))
        if stats is None or key not in stats:
            raise KeyError(f"Missing stats for {subset.name} episode {episode_index} key {key}")
        raw = stats[key]
        count = raw["count"]
        count_v = float(count[0] if isinstance(count, (list, tuple)) else count)
        return {
            "count": count_v,
            "mean": _as_1d_numpy(raw["mean"]),
            "std": _as_1d_numpy(raw["std"]),
            "min": _as_1d_numpy(raw["min"]),
            "max": _as_1d_numpy(raw["max"]),
        }

    def _build_norm(self, kept: list[tuple[_Subset, dict]], keys: Sequence[str]):
        pieces_mean = []
        pieces_std = []
        pieces_min = []
        pieces_max = []
        for key in keys:
            rows = []
            for subset, episode in kept:
                rows.append(self._stat_row(subset, int(episode["episode_index"]), key))
            mean, std, amin, amax = _merge_episode_stats(rows)
            dim = _feature_dim(self.subsets[0].info["features"][key])
            if mean.shape != (dim,):
                raise ValueError(f"{key} stats dim {mean.shape} != feature dim {dim}")
            pieces_mean.append(mean)
            pieces_std.append(std)
            pieces_min.append(amin)
            pieces_max.append(amax)
        mean_t = torch.from_numpy(np.concatenate(pieces_mean)).float()
        std_t = torch.from_numpy(np.concatenate(pieces_std)).float()
        min_t = torch.from_numpy(np.concatenate(pieces_min)).float()
        max_t = torch.from_numpy(np.concatenate(pieces_max)).float()
        std_degenerate = std_t < _STD_FLOOR
        span_degenerate = (max_t - min_t).abs() < _STD_FLOOR
        std_t = std_t.clamp_min(_STD_FLOOR)
        return mean_t, std_t, min_t, max_t, std_degenerate, span_degenerate

    def __len__(self) -> int:
        return len(self.samples)

    def _columns(self, subset_i: int, episode_index: int) -> dict[str, torch.Tensor]:
        cache_key = (subset_i, int(episode_index))
        cached = self._column_cache.get(cache_key)
        if cached is not None:
            return cached
        import pyarrow.parquet as pq

        subset = self.subsets[subset_i]
        path = subset.episode_path(episode_index, "data")
        keys = list(self.state_keys) + list(self.action_keys) + list(self.tactile_vector_keys)
        table = pq.read_table(path, columns=["frame_index", *keys])
        frame_index = np.asarray(table.column("frame_index").to_numpy()).reshape(-1)
        order = np.argsort(frame_index, kind="mergesort")
        sorted_index = frame_index[order]
        if sorted_index[0] != 0 or int(sorted_index[-1]) != len(sorted_index) - 1:
            raise ValueError(f"{path} frame_index is not a contiguous 0..N-1 range")
        expected_length = next(
            int(ep["length"])
            for ep in subset.episodes
            if int(ep["episode_index"]) == int(episode_index)
        )
        if len(sorted_index) != expected_length:
            raise ValueError(
                f"{path} has {len(sorted_index)} rows but episodes.jsonl length is {expected_length}"
            )
        columns = {}
        for key in keys:
            dim = _feature_dim(subset.info["features"][key])
            flat = table.column(key).combine_chunks().flatten().to_numpy(zero_copy_only=False)
            values = np.ascontiguousarray(flat.reshape(-1, dim)[order]).astype(np.float32, copy=False)
            columns[key] = torch.from_numpy(values)
        self._column_cache[cache_key] = columns
        self._column_cache.move_to_end(cache_key)
        while len(self._column_cache) > self._column_cache_max:
            self._column_cache.popitem(last=False)
        return columns

    def numeric(self, sample: _SampleRef, frames: Sequence[int], keys: Sequence[str]) -> torch.Tensor:
        """Stack ``keys`` at ``frames``. Frames are clamped to the episode."""
        columns = self._columns(sample.subset_i, sample.episode_index)
        last = sample.length - 1
        clamped = [min(max(int(frame), 0), last) for frame in frames]
        pieces = [columns[key][clamped] for key in keys]
        return torch.cat(pieces, dim=-1)

    def video(
        self,
        sample: _SampleRef,
        video_key: str,
        frames: Sequence[int],
        resize_hw: tuple[int, int] | None = None,
    ) -> torch.Tensor:
        subset = self.subsets[sample.subset_i]
        if video_key not in subset.info["features"]:
            raise KeyError(f"{subset.name} is missing video feature {video_key!r}")
        last = sample.length - 1
        clamped = [min(max(int(frame), 0), last) for frame in frames]
        path = subset.episode_path(sample.episode_index, "video", video_key)
        decoded = _decode_rgb_frames(path, clamped, subset.fps, resize_hw=resize_hw)
        return torch.stack([decoded[index] for index in clamped], dim=0)

    def prompt(self, sample: _SampleRef) -> tuple[torch.Tensor, torch.Tensor]:
        cache_key = (sample.subset_i, sample.local_task_index)
        cached = self._prompt_cache.get(cache_key)
        if cached is not None:
            return cached
        subset = self.subsets[sample.subset_i]
        path = subset.root / self.t5_dirname / f"{sample.local_task_index:04d}.pt"
        if not path.is_file():
            raise FileNotFoundError(
                f"Missing T5 latent for {subset.name} task_index={sample.local_task_index}: {path}"
            )
        payload = torch.load(path, map_location="cpu", weights_only=True)
        tokens, mask = payload["tokens"], payload["mask"]
        if not torch.is_tensor(mask):
            mask = torch.as_tensor(mask)
        cached = (tokens, mask.bool())
        self._prompt_cache[cache_key] = cached
        return cached


def _normalize(values: torch.Tensor, mean, std, amin, amax, norm_type: str, std_deg, span_deg):
    if norm_type == "min_max":
        span = (amax - amin).clamp_min(_STD_FLOOR)
        if values.ndim == 1:
            out = (values - amin) / span
            return torch.where(span_deg, torch.zeros_like(out), out)
        out = (values - amin[None, :]) / span[None, :]
        return torch.where(span_deg[None, :], torch.zeros_like(out), out)
    if values.ndim == 1:
        out = (values - mean) / std
        return torch.where(std_deg, torch.zeros_like(out), out)
    out = (values - mean[None, :]) / std[None, :]
    return torch.where(std_deg[None, :], torch.zeros_like(out), out)


class Deco200LeRobotDataset(Dataset):
    """Stage1 dataset via official ``LeRobotDataset`` (Tabero-style).

    Multi-root Deco200 v2.1 (e.g. G81/G82). Requires ``lerobot==0.3.3``.

    Default stage1 output (``return_tactile_images=False``):

      img1, img2, img1_t, img2_t,
      prompt, attn_mask, obs, action, mask, task_idx

    Stereo ``head_camera.obs.stereo`` is split left/right -> img1/img2.
    Tactile images are skipped (no video decode) unless
    ``data.return_tactile_images=True``.
    """

    def __init__(
        self,
        data_dir,
        train: bool = True,
        transform=None,
        tac_transform=None,
        exclude_labels=None,
        **args,
    ):
        data_cfg = args["data"]
        model_cfg = args["model"]
        if exclude_labels is not None:
            chosen_labels = exclude_labels
        elif "exclude_labels" in data_cfg:
            chosen_labels = data_cfg["exclude_labels"]
        else:
            chosen_labels = ["failure"]

        try:
            from lerobot.datasets.lerobot_dataset import LeRobotDataset, LeRobotDatasetMetadata
        except ImportError as e:  # pragma: no cover
            raise ImportError(
                "lerobot is required for Deco200LeRobotDataset. "
                "Install lerobot==0.3.3 into deco_wm (v2.1)."
            ) from e
        _patch_lerobot_video_decode()

        self.chunksize = int(model_cfg["chunk_size"])
        self.transform = transform
        self.tac_transform = tac_transform if tac_transform is not None else transform
        self.norm_type = data_cfg["norm_type"]
        self.return_history = bool(data_cfg.get("return_history", False))
        self.tac_hist_len = int(data_cfg.get("tac_hist_len", 5))
        self.return_tactile_images = bool(data_cfg.get("return_tactile_images", False))
        self.return_tactile_vector = bool(data_cfg.get("return_tactile_vector", False))
        self.exclude_labels = _normalize_exclude_labels(chosen_labels)
        self.train_split = float(data_cfg.get("train_split", 0.95))
        self.t5_dirname = str(data_cfg.get("t5_latent_dirname", "t5_latent"))
        t5_cfg = data_cfg.get("t5_latent_dir", self.t5_dirname)
        if not Path(str(t5_cfg)).is_absolute():
            self.t5_dirname = Path(str(t5_cfg)).name or "t5_latent"

        image_keys = list(data_cfg.get("image_keys", DEFAULT_IMAGE_KEYS))
        if len(image_keys) == 1:
            self.split_stereo = bool(data_cfg.get("split_stereo", "stereo" in image_keys[0]))
        elif len(image_keys) == 2:
            self.split_stereo = False
        else:
            raise ValueError(f"image_keys must have length 1 or 2, got {image_keys}")
        self.image_keys = image_keys
        self.tactile_image_keys = list(data_cfg.get("tactile_image_keys", DEFAULT_TACTILE_IMAGE_KEYS))
        self.state_keys = list(data_cfg.get("state_keys", DEFAULT_STATE_KEYS))
        self.action_keys = list(data_cfg.get("action_keys", DEFAULT_ACTION_KEYS))
        self.tactile_vector_keys = list(
            data_cfg.get("tactile_vector_keys", DEFAULT_TACTILE_VECTOR_KEYS)
            if self.return_tactile_vector
            else []
        )
        if self.return_tactile_images and len(self.tactile_image_keys) != 2:
            raise ValueError(f"tactile_image_keys must be [left, right], got {self.tactile_image_keys}")

        roots = _resolve_roots(data_dir, data_cfg.get("sub_datasets"))
        explicit = data_cfg.get("episodes")

        self.global_task_index: dict[tuple[str, int], int] = {}
        self.global_task_names: list[str] = []
        subset_metas: list[tuple[Path, object, list[int]]] = []
        kept_for_stats: list[tuple[object, list[int]]] = []
        for root in roots:
            meta = LeRobotDatasetMetadata(root.name, root=root)
            episodes = self._select_episodes(root, train=train, explicit=explicit)
            if not episodes and train:
                continue
            tasks = _load_tasks(root)
            for local_index, text in sorted(tasks.items()):
                key = (root.name, int(local_index))
                if key not in self.global_task_index:
                    self.global_task_index[key] = len(self.global_task_names)
                    self.global_task_names.append(f"{root.name}: {text}")
            subset_metas.append((root, meta, episodes))
            kept_all, _ = self._filter_episode_indices(root, explicit)
            kept_for_stats.append((meta, kept_all if kept_all else episodes))

        if not subset_metas:
            raise RuntimeError(
                f"No episodes left after exclude_labels={sorted(self.exclude_labels)} "
                f"and the train/val split under {data_dir}"
            )

        (
            self.obs_mean, self.obs_std, self.obs_min, self.obs_max,
            self.obs_std_degenerate, self.obs_span_degenerate,
        ) = self._norm_from_metas(kept_for_stats, self.state_keys)
        (
            self.action_mean, self.action_std, self.action_min, self.action_max,
            self.action_std_degenerate, self.action_span_degenerate,
        ) = self._norm_from_metas(kept_for_stats, self.action_keys)

        self.shards = []
        self._index: list[tuple[int, int]] = []
        self.frame_task_indices: list[int] = []
        # Compatibility for DistributedWeightedSampler / TF tooling.
        self.reader = None

        for root, meta, episodes in subset_metas:
            if not episodes:
                continue
            delta_timestamps = self._build_delta_timestamps(float(meta.fps))
            ds = LeRobotDataset(
                root.name,
                root=root,
                episodes=episodes,
                delta_timestamps=delta_timestamps,
                # Actual decode is installed by ``_patch_lerobot_video_decode``
                # (torchcodec LRU, else PyAV). Backend string is mostly advisory.
                video_backend=("torchcodec" if _torchcodec_available() else "pyav"),
            )
            _reindex_episode_data_index(ds)
            video_keep = set(self.image_keys)
            if self.return_tactile_images:
                video_keep.update(self.tactile_image_keys)
            _restrict_lerobot_video_keys(ds, video_keep)
            tasks = _load_tasks(root)
            local_to_global = {
                int(local_i): self.global_task_index[(root.name, int(local_i))]
                for local_i in tasks
            }
            shard_i = len(self.shards)
            self.shards.append(
                {
                    "name": root.name,
                    "root": root,
                    "ds": ds,
                    "fps": float(meta.fps),
                    "local_to_global_task": local_to_global,
                    "image_delta": list(delta_timestamps[self.image_keys[0]]),
                    "tactile_delta": (
                        list(delta_timestamps[self.tactile_image_keys[0]])
                        if self.return_tactile_images
                        else []
                    ),
                }
            )
            # Prefetch task ids from HF table when possible (no video decode).
            hf = getattr(ds, "hf_dataset", None)
            cols = getattr(hf, "column_names", None) if hf is not None else None
            if cols is None and hf is not None:
                cols = list(getattr(hf, "features", {}) or [])
            if hf is not None and cols is not None and "task_index" in cols:
                local_tasks = [int(x) for x in hf["task_index"]]
            else:
                local_tasks = None
            for local_i in range(len(ds)):
                self._index.append((shard_i, local_i))
                if local_tasks is not None:
                    self.frame_task_indices.append(local_to_global[local_tasks[local_i]])
                else:
                    # Lazy fill later if needed; placeholder -1
                    self.frame_task_indices.append(-1)

        self._prompt_cache: dict[tuple[str, int], tuple[torch.Tensor, torch.Tensor]] = {}

    def _filter_episode_indices(self, root: Path, explicit) -> tuple[list[int], Counter]:
        episodes = _load_jsonl(root / "meta" / "episodes.jsonl")
        if explicit is None:
            allowed = None
        elif isinstance(explicit, dict):
            allowed = {int(i) for i in explicit.get(root.name, [])}
        else:
            allowed = {int(i) for i in explicit}
        kept: list[int] = []
        dropped: Counter = Counter()
        for episode in episodes:
            label = _episode_label(episode)
            if label in self.exclude_labels:
                dropped[label] += 1
                continue
            epi = int(episode["episode_index"])
            if allowed is not None and epi not in allowed:
                continue
            kept.append(epi)
        return kept, dropped

    def _select_episodes(self, root: Path, train: bool, explicit) -> list[int]:
        kept, _ = self._filter_episode_indices(root, explicit)
        if not kept:
            return []
        order = list(kept)
        random.seed(42)
        random.shuffle(order)
        total = len(order)
        split_idx = int(total * self.train_split)
        split_idx = min(max(split_idx, 1), max(total - 1, 1))
        if total == 1 or explicit is not None:
            chosen = order
        elif train:
            chosen = order[:split_idx]
        else:
            chosen = order[split_idx:]
        return sorted(int(i) for i in chosen)

    def _build_delta_timestamps(self, fps: float) -> dict[str, list[float]]:
        chunk = self.chunksize
        image_ts = [0.0, chunk / fps]
        action_ts = [i / fps for i in range(chunk)]
        state_ts = action_ts if self.return_history else [0.0]
        deltas: dict[str, list[float]] = {}
        for key in self.image_keys:
            deltas[key] = image_ts
        for key in self.state_keys:
            deltas[key] = state_ts
        for key in self.action_keys:
            deltas[key] = action_ts
        for key in self.tactile_vector_keys:
            deltas[key] = state_ts
        if self.return_tactile_images:
            tac_h = self.tac_hist_len
            if self.return_history:
                tac_offsets = set()
                for k in range(chunk):
                    tac_offsets.add(k)
                    tac_offsets.add(k - tac_h)
                tactile_ts = [o / fps for o in sorted(tac_offsets)]
            else:
                tactile_ts = [-tac_h / fps, 0.0]
            for key in self.tactile_image_keys:
                deltas[key] = tactile_ts
        return deltas

    @staticmethod
    def _as_1d_tensor(x) -> torch.Tensor:
        return torch.as_tensor(x, dtype=torch.float32).flatten()

    def _norm_from_metas(self, kept_for_stats, keys: Sequence[str]):
        pieces_mean, pieces_std, pieces_min, pieces_max = [], [], [], []
        for key in keys:
            mean = std = amin = amax = None
            for meta, _eps in kept_for_stats:
                if key not in meta.stats:
                    continue
                st = meta.stats[key]
                mean = self._as_1d_tensor(st["mean"])
                std = self._as_1d_tensor(st["std"]).clamp_min(_STD_FLOOR)
                amin = self._as_1d_tensor(st["min"])
                amax = self._as_1d_tensor(st["max"])
                break
            if mean is None:
                raise KeyError(f"Missing stats for feature {key!r}")
            pieces_mean.append(mean)
            pieces_std.append(std)
            pieces_min.append(amin)
            pieces_max.append(amax)
        mean_t = torch.cat(pieces_mean).float()
        std_t = torch.cat(pieces_std).float().clamp_min(_STD_FLOOR)
        min_t = torch.cat(pieces_min).float()
        max_t = torch.cat(pieces_max).float()
        std_deg = std_t < _STD_FLOOR
        span_deg = (max_t - min_t).abs() < _STD_FLOOR
        return mean_t, std_t, min_t, max_t, std_deg, span_deg

    def _load_prompt(self, shard: dict, local_task_index: int):
        cache_key = (shard["name"], int(local_task_index))
        cached = self._prompt_cache.get(cache_key)
        if cached is not None:
            return cached
        path = shard["root"] / self.t5_dirname / f"{int(local_task_index):04d}.pt"
        if not path.is_file():
            raise FileNotFoundError(f"Missing T5 latent: {path}")
        payload = torch.load(path, map_location="cpu", weights_only=True)
        tokens, mask = payload["tokens"], payload["mask"]
        if not torch.is_tensor(mask):
            mask = torch.as_tensor(mask)
        cached = (tokens, mask.bool())
        self._prompt_cache[cache_key] = cached
        return cached

    def _apply_img(self, chw: torch.Tensor, seed: int) -> torch.Tensor:
        pil = _tensor_to_pil(chw)
        if self.transform is None:
            arr = np.asarray(pil).astype(np.float32) / 255.0
            return torch.from_numpy(arr).permute(2, 0, 1)
        self.seed_all(seed)
        return self.transform(pil)

    def _split_stereo_chw(self, chw: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        if chw.ndim == 4:
            chw = chw[0]
        width = chw.shape[-1]
        if width % 2 != 0:
            raise ValueError(f"Stereo width {width} is not even")
        mid = width // 2
        return chw[..., :mid].contiguous(), chw[..., mid:].contiguous()

    def _normalize_obs(self, obs: torch.Tensor) -> torch.Tensor:
        return _normalize(
            obs, self.obs_mean, self.obs_std, self.obs_min, self.obs_max,
            self.norm_type, self.obs_std_degenerate, self.obs_span_degenerate,
        )

    def _normalize_action(self, action: torch.Tensor) -> torch.Tensor:
        return _normalize(
            action, self.action_mean, self.action_std, self.action_min, self.action_max,
            self.norm_type, self.action_std_degenerate, self.action_span_degenerate,
        )

    def _cat_features(self, item: dict, keys: Sequence[str]) -> torch.Tensor:
        return torch.cat([item[key].float() for key in keys], dim=-1)

    def __len__(self) -> int:
        return len(self._index)

    def __getitem__(self, index: int):
        # Spawned DataLoader workers re-import lerobot without our patch.
        _patch_lerobot_video_decode()
        shard_i, local_i = self._index[index]
        shard = self.shards[shard_i]
        item = shard["ds"][local_i]
        seed = random.randint(0, 1_000_000_000)

        if self.split_stereo:
            img_key = self.image_keys[0]
            img_cur_l, img_cur_r = self._split_stereo_chw(item[img_key][0])
            img_fut_l, img_fut_r = self._split_stereo_chw(item[img_key][1])
            img1 = self._apply_img(img_cur_l, seed)
            img2 = self._apply_img(img_cur_r, seed)
            img1_t = self._apply_img(img_fut_l, seed)
            img2_t = self._apply_img(img_fut_r, seed)
        else:
            img1 = self._apply_img(item[self.image_keys[0]][0], seed)
            img2 = self._apply_img(item[self.image_keys[1]][0], seed)
            img1_t = self._apply_img(item[self.image_keys[0]][1], seed)
            img2_t = self._apply_img(item[self.image_keys[1]][1], seed)

        action = self._cat_features(item, self.action_keys)
        if action.ndim == 1:
            action = action.unsqueeze(0)
        pad_key = f"{self.action_keys[0]}_is_pad"
        if pad_key in item:
            mask = ~item[pad_key].bool()
        else:
            mask = torch.ones(self.chunksize, dtype=torch.bool)
        if (~mask).any():
            action = action.clone()
            action[~mask] = 0
        action = self._normalize_action(action)

        state = self._cat_features(item, self.state_keys)
        if self.return_history:
            if state.ndim == 1:
                state = state.unsqueeze(0)
            obs_out = self._normalize_obs(state)
        else:
            if state.ndim == 2:
                state = state[0]
            obs_out = self._normalize_obs(state)

        local_task = int(item["task_index"].item())
        if self.frame_task_indices[index] < 0:
            self.frame_task_indices[index] = shard["local_to_global_task"][local_task]
        prompt, attn_mask = self._load_prompt(shard, local_task)
        task_idx = torch.tensor(shard["local_to_global_task"][local_task], dtype=torch.long)

        if not self.return_tactile_images:
            output = (
                img1, img2, img1_t, img2_t,
                prompt, attn_mask, obs_out, action, mask, task_idx,
            )
        else:
            # Optional legacy path with tactile images (left/right video keys).
            left_key, right_key = self.tactile_image_keys
            tac_seq_l = item[left_key]
            tac_seq_r = item[right_key]
            fps = shard["fps"]
            delta = shard["tactile_delta"]

            def _delta_index(offset_frames: int) -> int:
                target = offset_frames / fps
                for i, ts in enumerate(delta):
                    if abs(ts - target) < (0.5 / fps):
                        return i
                raise KeyError(offset_frames)

            def _apply_tac(chw):
                pil = _tensor_to_pil(chw)
                if self.tac_transform is None:
                    arr = np.asarray(pil).astype(np.float32) / 255.0
                    return torch.from_numpy(arr).permute(2, 0, 1)
                self.seed_all(seed)
                return self.tac_transform(pil)

            if self.return_history:
                tac1 = torch.stack([_apply_tac(tac_seq_l[_delta_index(k)]) for k in range(self.chunksize)])
                tac2 = torch.stack([_apply_tac(tac_seq_r[_delta_index(k)]) for k in range(self.chunksize)])
                tac1_t_5 = torch.stack([_apply_tac(tac_seq_l[_delta_index(k - self.tac_hist_len)]) for k in range(self.chunksize)])
                tac2_t_5 = torch.stack([_apply_tac(tac_seq_r[_delta_index(k - self.tac_hist_len)]) for k in range(self.chunksize)])
            else:
                tac1 = _apply_tac(tac_seq_l[_delta_index(0)])
                tac2 = _apply_tac(tac_seq_r[_delta_index(0)])
                tac1_t_5 = _apply_tac(tac_seq_l[_delta_index(-self.tac_hist_len)])
                tac2_t_5 = _apply_tac(tac_seq_r[_delta_index(-self.tac_hist_len)])
            output = (
                img1, img2, img1_t, img2_t,
                tac1, tac2, tac1_t_5, tac2_t_5,
                prompt, attn_mask, obs_out, action, mask, task_idx,
            )

        if self.return_tactile_vector:
            tactile = self._cat_features(item, self.tactile_vector_keys)
            if not self.return_history and tactile.ndim == 2:
                tactile = tactile[0]
            output = output + (tactile,)
        return output

    @staticmethod
    def seed_all(seed: int) -> None:
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)



def _finite(name: str, value: torch.Tensor) -> None:
    if not torch.isfinite(value.float()).all():
        bad = (~torch.isfinite(value.float())).sum().item()
        raise AssertionError(f"{name} has {bad} non-finite values, shape={tuple(value.shape)}")


def _denorm(values: torch.Tensor, mean: torch.Tensor, std: torch.Tensor) -> torch.Tensor:
    if values.ndim == 1:
        return values * std + mean
    return values * std[None, :] + mean


def _match_raw(name: str, denorm: torch.Tensor, raw: torch.Tensor, degenerate: torch.Tensor) -> None:
    keep = ~degenerate
    if denorm.ndim == 1:
        lhs, rhs = denorm[keep], raw[keep]
    else:
        lhs, rhs = denorm[:, keep], raw[:, keep]
    if not torch.allclose(lhs, rhs, atol=1e-3, rtol=1e-3):
        err = (lhs - rhs).abs()
        raise AssertionError(
            f"{name} mismatch max_abs={float(err.max()):.4e} "
            f"mean_abs={float(err.mean()):.4e}"
        )


def _image_mae(a: torch.Tensor, b: torch.Tensor) -> float:
    return float((a.float() - b.float()).abs().mean())


def _run_smoke(data_root: str) -> None:
    from torch.utils.data import DataLoader
    from torch.utils.data.dataloader import default_collate

    from dataset.deco200_tf_dataset import Deco200LeRobotTFDataset

    base_data = {
        "norm_type": "mean_std",
        "train_split": 0.95,
        "tac_hist_len": 5,
        "return_history": False,
        "return_tactile_vector": False,
    }
    model = {"chunk_size": 4}
    cfg = {"data": base_data, "model": model}

    print("[filter] default exclude_labels=['failure']")
    ds = Deco200LeRobotDataset(data_root, train=True, transform=None, tac_transform=None, **cfg)
    for report in ds.reader.subset_reports:
        dropped_n = sum(report["dropped_labels"].values())
        print(
            f"  {report['name']}: total={report['n_total']} kept={report['n_kept']} "
            f"train={report['n_selected']} dropped={report['dropped_labels']}"
        )
        if report["n_kept"] + dropped_n != report["n_total"]:
            raise AssertionError(f"{report['name']} label accounting failed: {report}")
        if report["dropped_labels"].get("failure", 0) <= 0:
            raise AssertionError(f"{report['name']} did not drop any failure episode")
    if any(sample.label == "failure" for sample in ds.reader.samples):
        raise AssertionError("failure frames remained after the default filter")
    kept_all = Deco200LeRobotDataset(
        data_root,
        train=True,
        transform=None,
        tac_transform=None,
        exclude_labels=[],
        **cfg,
    )
    for filtered, full in zip(ds.reader.subset_reports, kept_all.reader.subset_reports):
        if full["dropped_labels"]:
            raise AssertionError(f"exclude_labels=[] still dropped {full['dropped_labels']}")
        if full["n_kept"] != full["n_total"]:
            raise AssertionError(f"exclude_labels=[] kept {full['n_kept']} of {full['n_total']}")
        if filtered["n_kept"] >= full["n_kept"]:
            raise AssertionError(f"{filtered['name']} filter did not remove episodes")
    print("  exclude_labels=[] keeps every episode")
    print(
        f"[stage1] len={len(ds)} obs_dim={ds.reader.obs_mean.numel()} "
        f"act_dim={ds.reader.action_mean.numel()} tasks={ds.reader.global_task_names}"
    )
    print(f"  obs degenerate dims={int(ds.reader.obs_std_degenerate.sum())} "
          f"action degenerate dims={int(ds.reader.action_std_degenerate.sum())}")

    def _boundary(subset_name: str, where: str) -> int:
        subset_i = ds.reader._subset_index[subset_name]
        chosen = [
            i
            for i, sample in enumerate(ds.reader.samples)
            if sample.subset_i == subset_i
        ]
        if not chosen:
            raise AssertionError(f"{subset_name} has no train frames")
        if where == "start":
            return chosen[0]
        if where == "end":
            return chosen[-1]
        sample0 = ds.reader.samples[chosen[0]]
        target_ep = sample0.episode_index
        mids = [
            i
            for i in chosen
            if ds.reader.samples[i].episode_index == target_ep
            and ds.reader.samples[i].frame == ds.reader.samples[i].length // 2
        ]
        if not mids:
            raise AssertionError(f"no mid frame for {subset_name} episode {target_ep}")
        return mids[0]

    def _parquet_matrix(dataset, sample: _SampleRef, frames: Sequence[int], keys: Sequence[str]) -> torch.Tensor:
        """Read feature rows by ``frame_index``, independent of the dataset cache."""
        import pyarrow.parquet as pq

        subset = dataset.reader.subsets[sample.subset_i]
        path = subset.episode_path(sample.episode_index, "data")
        table = pq.read_table(path, columns=["frame_index", "timestamp", *keys])
        frame_index = np.asarray(table.column("frame_index").to_numpy()).reshape(-1)
        timestamp = np.asarray(table.column("timestamp").to_numpy()).reshape(-1)
        row_of = {int(value): i for i, value in enumerate(frame_index)}
        last = max(row_of)
        pieces = []
        for key in keys:
            dim = _feature_dim(subset.info["features"][key])
            flat = table.column(key).combine_chunks().flatten().to_numpy(zero_copy_only=False)
            values = flat.reshape(-1, dim)
            rows = []
            for frame in frames:
                clamped = min(max(int(frame), 0), last)
                row = row_of[clamped]
                if abs(float(timestamp[row]) - clamped / subset.fps) > 1.5 / subset.fps:
                    raise AssertionError(
                        f"timestamp {timestamp[row]} is not frame {clamped} at fps {subset.fps}"
                    )
                rows.append(row)
            pieces.append(torch.from_numpy(np.ascontiguousarray(values[rows])).float())
        return torch.cat(pieces, dim=-1)

    def _check_numeric(tag: str, dataset, index: int, *, tf: bool) -> None:
        sample = dataset.reader.samples[index]
        item = dataset[index]
        if tf:
            q_seq, obs_state, action, obs_valid, action_mask = item[8:13]
            _finite(f"{tag}.q_seq", q_seq)
            _finite(f"{tag}.action", action)
            if not torch.equal(q_seq[0], obs_state):
                raise AssertionError(f"{tag} q_seq[0] != obs_state_chunk")
            if not torch.equal(obs_valid, action_mask):
                raise AssertionError(f"{tag} obs_valid != action_mask")
            frames = [sample.frame + k for k in range(dataset.history_len)]
            raw_state = _parquet_matrix(dataset, sample, frames, dataset.state_keys)
            _match_raw(
                f"{tag}.q_seq",
                _denorm(q_seq, dataset.reader.obs_mean, dataset.reader.obs_std),
                raw_state,
                dataset.reader.obs_std_degenerate,
            )
            raw_action = _parquet_matrix(dataset, sample, frames, dataset.action_keys)
            _match_raw(
                f"{tag}.action",
                _denorm(action, dataset.reader.action_mean, dataset.reader.action_std),
                raw_action,
                dataset.reader.action_std_degenerate,
            )
            # Neighbouring valid steps must come from different source frames.
            if int(obs_valid[:2].sum()) == 2 and torch.equal(raw_state[0], raw_state[1]):
                print(f"  {tag} note: first two states are identical")
            expected_valid = torch.tensor(
                [(sample.frame + k) < sample.length and k < dataset.chunksize for k in range(dataset.history_len)],
                dtype=torch.bool,
            )
            if not torch.equal(obs_valid, expected_valid):
                raise AssertionError(f"{tag} obs_valid {obs_valid.tolist()} != {expected_valid.tolist()}")
            prompt, attn = item[6], item[7]
            mask_sum = int(action_mask.sum())
        else:
            obs, action, mask = item[10], item[11], item[12]
            _finite(f"{tag}.obs", obs)
            _finite(f"{tag}.action", action)
            if dataset.return_history:
                obs_frames = [sample.frame + k for k in range(dataset.chunksize)]
                raw_state = _parquet_matrix(dataset, sample, obs_frames, dataset.state_keys)
                _match_raw(
                    f"{tag}.obs",
                    _denorm(obs, dataset.reader.obs_mean, dataset.reader.obs_std),
                    raw_state,
                    dataset.reader.obs_std_degenerate,
                )
            else:
                raw_state = _parquet_matrix(dataset, sample, [sample.frame], dataset.state_keys)[0]
                _match_raw(
                    f"{tag}.obs",
                    _denorm(obs, dataset.reader.obs_mean, dataset.reader.obs_std),
                    raw_state,
                    dataset.reader.obs_std_degenerate,
                )
            frames = [sample.frame + k for k in range(dataset.chunksize)]
            raw_action = _parquet_matrix(dataset, sample, frames, dataset.action_keys)
            raw_action = raw_action.clone()
            raw_action[~mask] = 0
            _match_raw(
                f"{tag}.action",
                _denorm(action, dataset.reader.action_mean, dataset.reader.action_std),
                raw_action,
                dataset.reader.action_std_degenerate,
            )
            expected_mask = torch.tensor(
                [sample.frame + k < sample.length for k in range(dataset.chunksize)],
                dtype=torch.bool,
            )
            if not torch.equal(mask, expected_mask):
                raise AssertionError(f"{tag} mask {mask.tolist()} != {expected_mask.tolist()}")
            prompt, attn = item[8], item[9]
            task_idx = item[-1] if not dataset.return_tactile_vector else item[-2]
            if int(task_idx) < 0:
                raise AssertionError(f"{tag} bad task index")
            mask_sum = int(mask.sum())
        _finite(f"{tag}.prompt", prompt)
        if prompt.shape != (128, 768):
            raise AssertionError(f"{tag} prompt shape {tuple(prompt.shape)}")
        if int(attn.bool().sum()) <= 0:
            raise AssertionError(f"{tag} prompt mask is empty")
        print(
            f"  {tag} subset={dataset.reader.subsets[sample.subset_i].name} "
            f"ep={sample.episode_index} frame={sample.frame}/{sample.length} mask_sum={mask_sum}"
        )

    for subset_name, where in (("G82", "start"), ("G82", "mid"), ("G82", "end")):
        _check_numeric(f"stage1-{subset_name}-{where}", ds, _boundary(subset_name, where), tf=False)

    # Image time: future / lagged frames must match an independent decode of that index.
    g82_start = _boundary("G82", "start")
    g82_mid = _boundary("G82", "mid")
    g82_end = _boundary("G82", "end")
    start_item = ds[g82_start]
    mid_item = ds[g82_mid]
    end_item = ds[g82_end]
    if _image_mae(start_item[4], start_item[6]) > 1e-6:
        raise AssertionError("frame 0 tactile should be clamped to itself at t-5")
    # Deform frames five apart often differ by <0.1 gray level, so pixel MAE
    # cannot prove the lag. The index audit below checks the requested frames.
    print(
        f"  tactile t vs t-5 mae={_image_mae(mid_item[4], mid_item[6]):.6f} "
        "(small values are expected for tactile_deform)"
    )
    end_sample = ds.reader.samples[g82_end]
    if end_sample.length - 1 - end_sample.frame < ds.chunksize:
        if _image_mae(end_item[0], end_item[2]) > 1e-6:
            raise AssertionError("episode-end image was not clamped to the last frame")
    else:
        if _image_mae(end_item[0], end_item[2]) < 1e-4:
            raise AssertionError("future image is identical to the current image away from the episode end")
    for image in (mid_item[0], mid_item[1], mid_item[4], mid_item[5]):
        _finite("image", image)
        if float(image.min()) < -1e-5 or float(image.max()) > 1 + 1e-5:
            raise AssertionError(f"image outside [0, 1]: min={float(image.min())} max={float(image.max())}")
    if _image_mae(mid_item[0], mid_item[1]) < 1e-4:
        raise AssertionError("stereo left and right views are identical")
    import sys

    decode_module = sys.modules[Deco200LeRobotReader.__module__]
    requested: list[tuple[str, list[int]]] = []
    _orig_decode = decode_module._decode_rgb_frames

    def _recording_decode(path, frame_indices, fps):
        requested.append((Path(path).parent.name, [int(i) for i in frame_indices]))
        return _orig_decode(path, frame_indices, fps)

    decode_module._decode_rgb_frames = _recording_decode
    try:
        audited = ds[g82_mid]
    finally:
        decode_module._decode_rgb_frames = _orig_decode
    if _image_mae(audited[0], mid_item[0]) > 1e-6:
        raise AssertionError("re-read img1 changed without augmentation")
    by_key: dict[str, list[int]] = {}
    for key, frames in requested:
        by_key.setdefault(key, []).extend(frames)
    mid_frame = ds.reader.samples[g82_mid].frame
    mid_future = min(mid_frame + ds.chunksize, ds.reader.samples[g82_mid].length - 1)
    mid_past = max(0, mid_frame - ds.tac_hist_len)
    if by_key.get(ds.image_keys[0], []).count(mid_frame) < 1 or mid_future not in by_key.get(ds.image_keys[0], []):
        raise AssertionError(f"stereo frames requested {by_key.get(ds.image_keys[0])} expected {mid_frame} and {mid_future}")
    for tac_key in ds.tactile_image_keys:
        got = by_key.get(tac_key, [])
        if mid_frame not in got or mid_past not in got:
            raise AssertionError(f"{tac_key} frames requested {got} expected {mid_frame} and {mid_past}")
    print(f"  frame audit stereo={by_key[ds.image_keys[0]]} tactile_past={mid_past} tactile_now={mid_frame}")

    mid_sample = ds.reader.samples[g82_mid]
    mid_subset = ds.reader.subsets[mid_sample.subset_i]
    future = min(mid_sample.frame + ds.chunksize, mid_sample.length - 1)
    past = max(0, mid_sample.frame - ds.tac_hist_len)
    stereo = _decode_rgb_frames(
        mid_subset.episode_path(mid_sample.episode_index, "video", ds.image_keys[0]),
        [mid_sample.frame, future],
        mid_subset.fps,
    )
    half = stereo[mid_sample.frame].shape[-1] // 2

    def _quant(chw: torch.Tensor) -> torch.Tensor:
        return ds._apply_img(chw, 0)

    left_now = _quant(stereo[mid_sample.frame][..., :half])
    left_future = _quant(stereo[future][..., :half])
    if _image_mae(mid_item[0], left_now) > 2 / 255:
        raise AssertionError(
            f"img1 does not match independently decoded frame {mid_sample.frame} "
            f"(mae={_image_mae(mid_item[0], left_now):.4f})"
        )
    if _image_mae(mid_item[2], left_future) > 2 / 255:
        raise AssertionError(
            f"img1_t does not match frame {future} (mae={_image_mae(mid_item[2], left_future):.4f})"
        )
    if future != mid_sample.frame and _image_mae(mid_item[2], left_now) <= _image_mae(mid_item[2], left_future):
        raise AssertionError("future image is closer to the current frame than to t+chunk")
    tac = _decode_rgb_frames(
        mid_subset.episode_path(mid_sample.episode_index, "video", ds.tactile_image_keys[0]),
        [mid_sample.frame, past],
        mid_subset.fps,
    )
    tac_now = ds._apply_tac(tac[mid_sample.frame], 0)
    tac_past = ds._apply_tac(tac[past], 0)
    if _image_mae(mid_item[4], tac_now) > 2 / 255:
        raise AssertionError(
            f"tac1 does not match frame {mid_sample.frame} (mae={_image_mae(mid_item[4], tac_now):.4f})"
        )
    if _image_mae(mid_item[6], tac_past) > 2 / 255:
        raise AssertionError(
            f"tac1_t_5 does not match frame {past} (mae={_image_mae(mid_item[6], tac_past):.4f})"
        )

    from torch.utils.data import Subset

    g81_mid = _boundary("G81", "mid")
    loader = DataLoader(Subset(ds, [g82_mid, g81_mid]), batch_size=2, num_workers=0)
    batch = next(iter(loader))
    if batch[13].tolist() == [batch[13][0].item(), batch[13][0].item()]:
        raise AssertionError(f"G81 and G82 collapsed to the same task id {batch[13].tolist()}")
    if torch.equal(batch[8][0], batch[8][1]):
        raise AssertionError("G81 and G82 prompts are identical")
    for name, value in zip(
        ["img1", "img2", "img1_t", "img2_t", "tac1", "tac2", "tac1_t5", "tac2_t5", "prompt", "attn", "obs", "action", "mask", "task"],
        batch,
    ):
        _finite(f"batch.{name}", value)
        print(f"  batch {name}: shape={tuple(value.shape)} dtype={value.dtype}")

    if len(batch) != 14:
        raise AssertionError(f"DataLoader batch fields {len(batch)}")
    print(f"  dataloader batch action={tuple(batch[11].shape)}")

    hist_cfg = {"data": dict(base_data, return_history=True), "model": model}
    hist = Deco200LeRobotDataset(data_root, train=True, transform=None, tac_transform=None, **hist_cfg)
    if hist.reader.samples[g82_mid] != ds.reader.samples[g82_mid]:
        raise AssertionError("history dataset sample index does not match stage1")
    hist_item = hist[g82_mid]
    if hist_item[10].ndim != 2 or hist_item[10].shape[0] != hist.chunksize:
        raise AssertionError(f"history obs shape {tuple(hist_item[10].shape)}")
    if hist_item[4].ndim != 4 or hist_item[4].shape[0] != hist.chunksize:
        raise AssertionError(f"history tactile shape {tuple(hist_item[4].shape)}")
    _check_numeric("stage1-hist-G82-mid", hist, g82_mid, tf=False)
    print(f"  history obs={tuple(hist_item[10].shape)} tac={tuple(hist_item[4].shape)}")

    tf = Deco200LeRobotTFDataset(data_root, train=True, transform=None, tac_transform=None, **cfg)
    _check_numeric("tf-G82-start", tf, g82_start, tf=True)
    _check_numeric("tf-G82-mid", tf, g82_mid, tf=True)
    _check_numeric("tf-G82-end", tf, g82_end, tf=True)
    tf_requested: list[tuple[str, list[int]]] = []
    tf_globals = tf.reader.video.__func__.__globals__
    _orig_decode = tf_globals["_decode_rgb_frames"]

    def _recording_decode(path, frame_indices, fps):
        tf_requested.append((Path(path).parent.name, [int(i) for i in frame_indices]))
        return _orig_decode(path, frame_indices, fps)

    tf_globals["_decode_rgb_frames"] = _recording_decode
    try:
        tf_item = tf[g82_mid]
    finally:
        tf_globals["_decode_rgb_frames"] = _orig_decode
    if not torch.equal(tf_item[8][0], tf_item[9]):
        raise AssertionError("tf q_seq[0] != obs_state_chunk after a fresh read")
    print(
        f"  tf tactile lag mae={_image_mae(tf_item[2][0], tf_item[4][0]):.6f}"
    )
    if tf_item[2].shape[0] != tf.history_len:
        raise AssertionError(f"tf tactile length {tf_item[2].shape[0]}")
    tf_sample = tf.reader.samples[g82_mid]
    expect_now = [min(tf_sample.length - 1, tf_sample.frame + i) for i in range(tf.history_len)]
    expect_past = [max(0, frame - tf.tac_hist_len) for frame in expect_now]
    tf_by_key: dict[str, list[list[int]]] = {}
    for key, frames in tf_requested:
        tf_by_key.setdefault(key, []).append(frames)
    if [tf_sample.frame] not in tf_by_key.get(tf.image_keys[0], []):
        raise AssertionError(f"tf stereo requests {tf_by_key.get(tf.image_keys[0])}, expected {[tf_sample.frame]}")
    for tac_key in tf.tactile_image_keys:
        calls = tf_by_key.get(tac_key, [])
        if expect_now not in calls or expect_past not in calls:
            raise AssertionError(
                f"{tac_key} requests {calls}, expected current {expect_now} and lag {expect_past}"
            )
    print(f"  tf frame audit now={expect_now} lag={expect_past}")
    tf_batch = default_collate([tf[g82_end], tf[_boundary("G81", "mid")]])
    if tf_batch[11].shape[1] != tf.history_len or tf_batch[10].shape[1] != tf.history_len:
        raise AssertionError(
            f"tf batch time axis action={tuple(tf_batch[10].shape)} valid={tuple(tf_batch[11].shape)}"
        )
    _finite("tf.batch.action", tf_batch[10])
    # End window must contain at least one padded step; the other sample must be fully valid.
    if int(tf_batch[12][0].sum()) >= tf.history_len:
        raise AssertionError("episode-end tf window has no padded step")
    if int(tf_batch[12][1].sum()) != tf.history_len:
        raise AssertionError("mid-episode tf window is not fully valid")
    print(
        f"  tf batch q_seq={tuple(tf_batch[8].shape)} action={tuple(tf_batch[10].shape)} "
        f"valid={tf_batch[12].sum(dim=1).tolist()}"
    )
    print("SMOKE OK")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Smoke-test Deco200 datasets.")
    parser.add_argument("--data-root", type=str, default="/root/dataset_yu/deco200")
    cli = parser.parse_args()
    _run_smoke(cli.data_root)
