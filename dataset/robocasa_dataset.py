"""RoboCasa365 LeRobot v2.1 dataset (no tactile).

Layout after unpacking ``lerobot.tar``::

    <data_dir>/
      OpenCabinet/20250813/lerobot/meta|data|videos/
      ...

``data_dir`` may be one LeRobot root, a task folder, or a parent that contains
many nested roots (e.g. ``target/atomic``). Roots are discovered by finding
``meta/info.json``.

Stage1 output (``return_act_hist=False``)::

    img1, img2, img1_t, img2_t,
    prompt, attn_mask, obs, action, mask, task_idx

With ``return_act_hist=True`` (A2AWM), ``act_hist`` is inserted before ``mask``.

Default cameras: agentview_left + eye_in_hand. State/action are the packed
vectors ``observation.state`` (16) and ``action`` (12).
"""

from __future__ import annotations

import json
import os
import random
import sys
from pathlib import Path
from typing import Sequence

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import numpy as np
import torch
from torch.utils.data import Dataset

from dataset.deco200_dataset import (
    _patch_lerobot_video_decode,
    _reindex_episode_data_index,
    _restrict_lerobot_video_keys,
    _tensor_to_pil,
    _torchcodec_available,
    deco200_worker_init_fn,
)

__all__ = [
    "RoboCasaLeRobotDataset",
    "DEFAULT_IMAGE_KEYS",
    "DEFAULT_STATE_KEY",
    "DEFAULT_ACTION_KEY",
    "robocasa_worker_init_fn",
    "resolve_robocasa_roots",
]

DEFAULT_IMAGE_KEYS = [
    "observation.images.robot0_agentview_left",
    "observation.images.robot0_eye_in_hand",
]
DEFAULT_STATE_KEY = "observation.state"
DEFAULT_ACTION_KEY = "action"

_STD_FLOOR = 1e-6
robocasa_worker_init_fn = deco200_worker_init_fn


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


def _as_1d_tensor(x) -> torch.Tensor:
    return torch.as_tensor(x, dtype=torch.float32).flatten()


def resolve_robocasa_roots(data_dir, include_tasks=None) -> list[Path]:
    """Find LeRobot roots under ``data_dir`` (supports RoboCasa nesting)."""
    if isinstance(data_dir, (list, tuple)):
        roots = [Path(p) for p in data_dir]
        missing = [str(p) for p in roots if not (p / "meta" / "info.json").is_file()]
        if missing:
            raise FileNotFoundError(f"Missing meta/info.json under: {missing}")
        return roots

    root = Path(data_dir)
    if (root / "meta" / "info.json").is_file():
        return [root]
    if not root.is_dir():
        raise FileNotFoundError(f"Dataset directory not found: {root}")

    # ``.../lerobot/meta/info.json`` -> LeRobot root is ``.../lerobot``.
    roots = sorted(
        {
            p.parent.parent
            for p in root.rglob("info.json")
            if p.parent.name == "meta" and (p.parent.parent / "meta" / "info.json").is_file()
        }
    )
    if include_tasks:
        wanted = {str(name) for name in include_tasks}
        roots = [p for p in roots if any(part in wanted for part in p.parts)]
    if not roots:
        raise FileNotFoundError(
            f"No LeRobot dataset (meta/info.json) under {data_dir}. "
            "Unpack lerobot.tar first (tools/unpack_robocasa.py)."
        )
    return roots


def _root_label(root: Path, base: Path) -> str:
    try:
        return str(root.relative_to(base)).replace(os.sep, "/")
    except ValueError:
        return str(root)


class RoboCasaLeRobotDataset(Dataset):
    """Multi-root RoboCasa LeRobot dataset without tactile modalities."""

    def __init__(self, data_dir, train: bool = True, transform=None, **args):
        data_cfg = args["data"]
        model_cfg = args["model"]

        try:
            from lerobot.datasets.lerobot_dataset import LeRobotDataset, LeRobotDatasetMetadata
        except ImportError as e:  # pragma: no cover
            raise ImportError(
                "lerobot is required for RoboCasaLeRobotDataset. "
                "Install lerobot==0.3.3 into the training env."
            ) from e
        _patch_lerobot_video_decode()

        self.chunksize = int(model_cfg["chunk_size"])
        self.transform = transform
        self.norm_type = data_cfg["norm_type"]
        self.return_history = bool(data_cfg.get("return_history", False))
        self.return_act_hist = bool(data_cfg.get("return_act_hist", False))
        self.hist_len = int(
            data_cfg.get("hist_len", model_cfg.get("hist_len", self.chunksize))
        )
        self.train_split = float(data_cfg.get("train_split", 0.95))
        self.t5_dirname = str(data_cfg.get("t5_latent_dirname", "t5_latent"))
        t5_cfg = data_cfg.get("t5_latent_dir", self.t5_dirname)
        if not Path(str(t5_cfg)).is_absolute():
            self.t5_dirname = Path(str(t5_cfg)).name or "t5_latent"

        image_keys = list(data_cfg.get("image_keys", DEFAULT_IMAGE_KEYS))
        if len(image_keys) != 2:
            raise ValueError(f"image_keys must be [view1, view2], got {image_keys}")
        self.image_keys = image_keys
        self.state_key = str(data_cfg.get("state_key", DEFAULT_STATE_KEY))
        self.action_key = str(data_cfg.get("action_key", DEFAULT_ACTION_KEY))

        base = Path(data_dir) if not isinstance(data_dir, (list, tuple)) else Path(".")
        roots = resolve_robocasa_roots(data_dir, data_cfg.get("include_tasks"))
        explicit = data_cfg.get("episodes")

        self.global_task_index: dict[tuple[str, int], int] = {}
        self.global_task_names: list[str] = []
        subset_metas: list[tuple[Path, str, object, list[int]]] = []
        kept_for_stats: list[object] = []

        for root in roots:
            label = _root_label(root, base)
            meta = LeRobotDatasetMetadata(root.name, root=root)
            episodes = self._select_episodes(root, train=train, explicit=explicit)
            if not episodes and train:
                continue
            tasks = _load_tasks(root)
            for local_index, text in sorted(tasks.items()):
                key = (label, int(local_index))
                if key not in self.global_task_index:
                    self.global_task_index[key] = len(self.global_task_names)
                    self.global_task_names.append(f"{label}: {text}")
            subset_metas.append((root, label, meta, episodes))
            kept_for_stats.append(meta)

        if not subset_metas:
            raise RuntimeError(f"No episodes left under {data_dir}")

        self.obs_mean, self.obs_std, self.obs_min, self.obs_max = self._norm_from_metas(
            kept_for_stats, self.state_key
        )
        self.action_mean, self.action_std, self.action_min, self.action_max = self._norm_from_metas(
            kept_for_stats, self.action_key
        )

        self.shards = []
        self._index: list[tuple[int, int]] = []
        self.frame_task_indices: list[int] = []
        self.reader = None  # sampler compatibility

        video_backend = data_cfg.get("video_backend")
        if video_backend is None:
            video_backend = "torchcodec" if _torchcodec_available() else "pyav"

        for root, label, meta, episodes in subset_metas:
            if not episodes:
                continue
            delta_timestamps = self._build_delta_timestamps(float(meta.fps))
            ds = LeRobotDataset(
                root.name,
                root=root,
                episodes=episodes,
                delta_timestamps=delta_timestamps,
                video_backend=video_backend,
            )
            _reindex_episode_data_index(ds)
            _restrict_lerobot_video_keys(ds, set(self.image_keys))

            tasks = _load_tasks(root)
            local_to_global = {
                int(local_i): self.global_task_index[(label, int(local_i))]
                for local_i in tasks
            }
            shard_i = len(self.shards)
            self.shards.append(
                {
                    "name": label,
                    "root": root,
                    "ds": ds,
                    "fps": float(meta.fps),
                    "local_to_global_task": local_to_global,
                }
            )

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
                    self.frame_task_indices.append(-1)

        self._prompt_cache: dict[tuple[str, int], tuple[torch.Tensor, torch.Tensor]] = {}

    def _select_episodes(self, root: Path, train: bool, explicit) -> list[int]:
        episodes = _load_jsonl(root / "meta" / "episodes.jsonl")
        if explicit is None:
            kept = [int(ep["episode_index"]) for ep in episodes]
        elif isinstance(explicit, dict):
            label = _root_label(root, Path("."))
            allowed = {int(i) for i in explicit.get(label, explicit.get(root.name, []))}
            kept = [int(ep["episode_index"]) for ep in episodes if int(ep["episode_index"]) in allowed]
        else:
            allowed = {int(i) for i in explicit}
            kept = [int(ep["episode_index"]) for ep in episodes if int(ep["episode_index"]) in allowed]
        if not kept:
            return []

        order = list(kept)
        random.seed(42)
        random.shuffle(order)
        total = len(order)
        if total == 1 or explicit is not None:
            chosen = order
        elif self.train_split >= 1.0:
            chosen = order if train else []
        elif self.train_split <= 0.0:
            chosen = [] if train else order
        else:
            split_idx = int(total * self.train_split)
            split_idx = min(max(split_idx, 1), total - 1)
            chosen = order[:split_idx] if train else order[split_idx:]
        return sorted(int(i) for i in chosen)

    def _build_delta_timestamps(self, fps: float) -> dict[str, list[float]]:
        chunk = self.chunksize
        image_ts = [0.0, chunk / fps]
        if self.return_act_hist:
            action_offsets = list(range(-self.hist_len, 0)) + list(range(chunk))
        else:
            action_offsets = list(range(chunk))
        self._action_offsets = action_offsets
        action_ts = [o / fps for o in action_offsets]
        state_ts = [i / fps for i in range(chunk)] if self.return_history else [0.0]
        deltas = {
            self.state_key: state_ts,
            self.action_key: action_ts,
        }
        for key in self.image_keys:
            deltas[key] = image_ts
        return deltas

    @staticmethod
    def _norm_from_metas(metas: Sequence[object], key: str):
        """Merge mean/std/min/max across roots (frame-count weighted when available)."""
        means, stds, mins, maxs, counts = [], [], [], [], []
        for meta in metas:
            if key not in meta.stats:
                continue
            st = meta.stats[key]
            means.append(_as_1d_tensor(st["mean"]))
            stds.append(_as_1d_tensor(st["std"]).clamp_min(_STD_FLOOR))
            mins.append(_as_1d_tensor(st["min"]))
            maxs.append(_as_1d_tensor(st["max"]))
            # info.total_frames if present; else equal weight
            n = float(getattr(meta, "total_frames", 0) or 0)
            counts.append(n if n > 0 else 1.0)
        if not means:
            raise KeyError(f"Missing stats for feature {key!r}")
        w = torch.tensor(counts, dtype=torch.float64)
        w = w / w.sum()
        stacked_mean = torch.stack([m.double() for m in means], dim=0)
        stacked_std = torch.stack([s.double() for s in stds], dim=0)
        mean = (w[:, None] * stacked_mean).sum(dim=0)
        var = (w[:, None] * (stacked_std**2 + (stacked_mean - mean[None, :]) ** 2)).sum(dim=0)
        std = var.clamp_min(0.0).sqrt().float().clamp_min(_STD_FLOOR)
        amin = torch.stack(mins, dim=0).min(dim=0).values.float()
        amax = torch.stack(maxs, dim=0).max(dim=0).values.float()
        return mean.float(), std, amin, amax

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

    def _normalize_obs(self, obs: torch.Tensor) -> torch.Tensor:
        if self.norm_type == "min_max":
            if obs.ndim == 1:
                return (obs - self.obs_min) / (self.obs_max - self.obs_min + 1e-8)
            return (obs - self.obs_min[None, :]) / (
                self.obs_max[None, :] - self.obs_min[None, :] + 1e-8
            )
        if obs.ndim == 1:
            return (obs - self.obs_mean) / self.obs_std
        return (obs - self.obs_mean[None, :]) / self.obs_std[None, :]

    def _normalize_action(self, action: torch.Tensor) -> torch.Tensor:
        if self.norm_type == "min_max":
            return (action - self.action_min[None, :]) / (
                self.action_max[None, :] - self.action_min[None, :] + 1e-8
            )
        return (action - self.action_mean[None, :]) / self.action_std[None, :]

    def __len__(self) -> int:
        return len(self._index)

    def __getitem__(self, index: int):
        _patch_lerobot_video_decode()
        shard_i, local_i = self._index[index]
        shard = self.shards[shard_i]
        item = shard["ds"][local_i]
        seed = random.randint(0, 1_000_000_000)

        img1 = self._apply_img(item[self.image_keys[0]][0], seed)
        img2 = self._apply_img(item[self.image_keys[1]][0], seed)
        img1_t = self._apply_img(item[self.image_keys[0]][1], seed)
        img2_t = self._apply_img(item[self.image_keys[1]][1], seed)

        action_all = item[self.action_key].float()
        if action_all.ndim == 1:
            action_all = action_all.unsqueeze(0)
        pad_key = f"{self.action_key}_is_pad"
        if pad_key in item:
            pad_all = item[pad_key].bool()
        else:
            pad_all = torch.zeros(action_all.shape[0], dtype=torch.bool)

        act_hist = None
        if self.return_act_hist:
            expected = self.hist_len + self.chunksize
            if action_all.shape[0] != expected:
                raise ValueError(f"expected action length {expected}, got {action_all.shape[0]}")
            act_hist_raw = action_all[: self.hist_len]
            action = action_all[self.hist_len :]
            hist_pad = pad_all[: self.hist_len]
            fut_pad = pad_all[self.hist_len :]
            if hist_pad.any():
                valid_h = int((~hist_pad).sum().item())
                if valid_h == 0:
                    fill = action[0] if action.shape[0] > 0 else torch.zeros_like(act_hist_raw[0])
                    act_hist_raw = fill.unsqueeze(0).expand_as(act_hist_raw).clone()
                else:
                    first_valid = int((~hist_pad).nonzero(as_tuple=False)[0].item())
                    act_hist_raw = act_hist_raw.clone()
                    act_hist_raw[:first_valid] = act_hist_raw[first_valid]
            act_hist = self._normalize_action(act_hist_raw)
            mask = ~fut_pad
        else:
            action = action_all
            mask = ~pad_all

        if (~mask).any():
            action = action.clone()
            action[~mask] = 0
        action = self._normalize_action(action)

        state = item[self.state_key].float()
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

        out = [img1, img2, img1_t, img2_t, prompt, attn_mask, obs_out, action]
        if self.return_act_hist:
            out.append(act_hist)
        out.extend([mask, task_idx])
        return tuple(out)

    @staticmethod
    def seed_all(seed: int) -> None:
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)


if __name__ == "__main__":
    import yaml
    from torch.utils.data import DataLoader
    from torchvision.transforms import v2 as transforms

    cfg_path = _REPO_ROOT / "config" / "A2AWM_robocasa.yaml"
    config = yaml.safe_load(open(cfg_path, "r"))
    config["data"]["episodes"] = [0, 1]
    img_size = config["data"]["img_size"]
    transform = transforms.Compose(
        [
            transforms.Resize(img_size),
            transforms.ToImage(),
            transforms.ToDtype(torch.float32, scale=True),
            transforms.Normalize(
                mean=config["data"]["img_mean"], std=config["data"]["img_std"]
            ),
        ]
    )
    ds = RoboCasaLeRobotDataset(
        config["data"]["data_dir"], train=True, transform=transform, **config
    )
    print(f"len={len(ds)} shards={len(ds.shards)} act={tuple(ds.action_mean.shape)}")
    batch = next(iter(DataLoader(ds, batch_size=2, num_workers=0)))
    for i, v in enumerate(batch):
        print(f"  [{i}] {tuple(v.shape)} {v.dtype}")
