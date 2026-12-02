"""Tabero LeRobot dataset wrapper compatible with UniVTACDataset / train_univtac."""

from __future__ import annotations

import json
import logging
import os
import random
import sys
from pathlib import Path
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

try:
    from lerobot.datasets.lerobot_dataset import LeRobotDataset, LeRobotDatasetMetadata
except ImportError as e:  # pragma: no cover
    raise ImportError(
        "lerobot is required for TaberoLeRobotDataset. "
        "Install/activate an environment that provides `lerobot`."
    ) from e


__all__ = [
    "TaberoLeRobotDataset"
]

_LOG = logging.getLogger(__name__)
_VIDEO_DECODE_PATCHED = False

def strip_task_idx(batch):
    """Split optional trailing task_idx from a JEPAWM batch."""
    if len(batch) == 14:
        return batch[:13], batch[13]
    return batch, None

def decode_video_frames_av(
    video_path: Path | str,
    timestamps: list[float],
    tolerance_s: float,
    log_loaded_timestamps: bool = False,
) -> torch.Tensor:
    """Decode frames with PyAV. Returns float32 CHW in [0, 1], shape [T, C, H, W].

    Used as a fallback when LeRobot's default ``torchcodec`` backend cannot load
    (broken FFmpeg / torch ABI) and torchvision ``VideoReader`` is unavailable.
    """
    try:
        import av
    except ImportError as e:  # pragma: no cover
        raise ImportError(
            "PyAV (`av`) is required for video decoding fallback. "
            "Install with: pip install av"
        ) from e

    video_path = str(video_path)
    if not timestamps:
        raise ValueError("timestamps must be non-empty")

    container = av.open(video_path)
    stream = container.streams.video[0]
    # Seek near the earliest requested time (keyframes only; PyAV limitation).
    first_ts = float(min(timestamps))
    last_ts = float(max(timestamps))
    # time_base is a Fraction; convert seek target to stream time_base units.
    seek_tb = int(max(first_ts, 0.0) / stream.time_base) if stream.time_base else 0
    try:
        container.seek(seek_tb, any_frame=False, backward=True, stream=stream)
    except av.AVError:
        container.seek(0, stream=stream)

    loaded_frames: list[torch.Tensor] = []
    loaded_ts: list[float] = []
    for frame in container.decode(stream):
        pts = float(frame.pts * stream.time_base) if frame.pts is not None else 0.0
        if log_loaded_timestamps:
            _LOG.info("frame loaded at timestamp=%s", pts)
        # Keep a little headroom before first_ts for nearest-neighbor selection.
        if pts < first_ts - max(tolerance_s, 0.5):
            continue
        arr = frame.to_ndarray(format="rgb24")  # HWC uint8
        tensor = torch.from_numpy(np.ascontiguousarray(arr)).permute(2, 0, 1).contiguous()
        loaded_frames.append(tensor)
        loaded_ts.append(pts)
        if pts >= last_ts:
            break
    container.close()

    if not loaded_frames:
        raise RuntimeError(f"No frames decoded from video: {video_path}")

    query_ts = torch.tensor(timestamps, dtype=torch.float32)
    loaded_ts_t = torch.tensor(loaded_ts, dtype=torch.float32)
    dist = torch.cdist(query_ts[:, None], loaded_ts_t[:, None], p=1)
    min_dist, argmin = dist.min(dim=1)
    if not bool((min_dist < tolerance_s).all()):
        raise RuntimeError(
            f"Frame timestamps exceed tolerance ({tolerance_s}s) for {video_path}. "
            f"query={timestamps}, loaded={loaded_ts[:16]}..."
        )

    closest = torch.stack([loaded_frames[int(i)] for i in argmin.tolist()], dim=0)
    return closest.to(dtype=torch.float32) / 255.0


def _probe_torchcodec_available() -> bool:
    try:
        import torchcodec  # noqa: F401
        from torchcodec.decoders import VideoDecoder  # noqa: F401

        return True
    except Exception:
        return False


def _ensure_lerobot_pyav_fallback() -> None:
    """Monkeypatch LeRobot decode to native PyAV when torchcodec is unusable."""
    global _VIDEO_DECODE_PATCHED
    if _VIDEO_DECODE_PATCHED:
        return
    if _probe_torchcodec_available():
        _VIDEO_DECODE_PATCHED = True
        return

    import lerobot.datasets.lerobot_dataset as lds
    import lerobot.datasets.video_utils as vu

    def _decode(video_path, timestamps, tolerance_s, backend=None):
        # Always use native av when torchcodec is broken; torchvision VideoReader
        # may also be missing on newer torchvision builds.
        return decode_video_frames_av(video_path, timestamps, tolerance_s)

    # Patch both the defining module and already-bound imports.
    vu.decode_video_frames = _decode
    lds.decode_video_frames = _decode
    _VIDEO_DECODE_PATCHED = True
    _LOG.warning(
        "torchcodec unavailable/broken; TaberoLeRobotDataset uses PyAV video decode fallback."
    )


def _as_1d_tensor(x: Any) -> torch.Tensor:
    t = torch.as_tensor(x, dtype=torch.float32).flatten()
    return t


def _tensor_to_pil(img: torch.Tensor) -> Image.Image:
    """Convert CHW float/uint tensor in [0,1] or [0,255] to PIL RGB."""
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


def _split_tactile_mosaic(tac: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Split Tabero 4x4 mosaic (left | right) into two CHW halves."""
    if tac.ndim == 4:
        tac = tac[0]
    w = tac.shape[-1]
    mid = w // 2
    return tac[..., :mid].contiguous(), tac[..., mid:].contiguous()


class TaberoLeRobotDataset(Dataset):
    """
    Torch Dataset wrapping LeRobotDataset, matching UniVTACDataset outputs:

      img1, img2, img1_t, img2_t,
      tac1, tac2, tac1_t_5, tac2_t_5,
      prompt, attn_mask, obs, action, mask, task_idx

    Mapping (Tabero):
      img1 <- image, img2 <- wrist_image
      tac1/tac2 <- left/right halves of tactile_image mosaic (optional duplicate)
      tac*_t_5 <- tactile at current_frame - up to 5 frames
      img*_t <- images at current_frame + chunk_size (episode-clamped)

    Set data.return_history=True for stage2 teacher-forcing (chunk-length
    sequences for obs / tactile / tactile_t_5).

    Set data.return_act_hist=True for A2AWM: returns act_hist [hist_len, act_dim]
    (offsets [-hist_len, ..., -1]) inserted before mask in the sample tuple.
    """

    def __init__(self, data_dir, train=True, transform=None, tac_transform=None, **args):
        data_cfg = args["data"]
        model_cfg = args["model"]

        self.root = Path(data_dir)
        self.chunksize = int(model_cfg["chunk_size"])
        self.transform = transform
        self.tac_transform = tac_transform if tac_transform is not None else transform

        self.norm_type = data_cfg["norm_type"]
        self.train_split = float(data_cfg.get("train_split", 0.95))
        self.return_history = bool(data_cfg.get("return_history", False))
        self.return_act_hist = bool(data_cfg.get("return_act_hist", False))
        self.hist_len = int(
            data_cfg.get("hist_len", model_cfg.get("hist_len", self.chunksize))
        )
        self.tac_hist_len = int(data_cfg.get("tac_hist_len", 5))
        self.split_tactile = bool(data_cfg.get("split_tactile", True))

        self.image_key = data_cfg.get("image_key", "image")
        self.wrist_key = data_cfg.get("wrist_key", "wrist_image")
        self.tactile_key = data_cfg.get("tactile_key", "tactile_image")
        self.state_key = data_cfg.get("state_key", "state")
        self.action_key = data_cfg.get("action_key", "actions")

        self.repo_id = data_cfg.get("repo_id", self.root.name)
        self.t5_latent_dir = data_cfg.get(
            "t5_latent_dir", str(self.root / "t5_latent")
        )

        # Episode split (same seed as UniVTACDataset).
        meta = LeRobotDatasetMetadata(self.repo_id, root=self.root)
        total_episodes = int(meta.total_episodes)
        if data_cfg.get("episodes") is not None:
            selected_episodes = sorted(int(e) for e in data_cfg["episodes"])
        else:
            episode_list = list(range(total_episodes))
            random.seed(42)
            random.shuffle(episode_list)

            split_idx = int(total_episodes * self.train_split)
            split_idx = min(max(split_idx, 1), max(total_episodes - 1, 1))
            if total_episodes == 1:
                selected_episodes = episode_list
            elif train:
                selected_episodes = episode_list[:split_idx]
            else:
                selected_episodes = episode_list[split_idx:]
            selected_episodes = sorted(selected_episodes)

        self.fps = float(meta.fps)
        delta_timestamps = self._build_delta_timestamps()
        # Prefer explicit backend from config; default pyav path is patched to
        # native `av` when torchcodec cannot load in this environment.
        video_backend = data_cfg.get("video_backend", None)
        _ensure_lerobot_pyav_fallback()
        ds_kwargs = dict(
            repo_id=self.repo_id,
            root=self.root,
            episodes=selected_episodes,
            delta_timestamps=delta_timestamps,
        )
        if video_backend is not None:
            ds_kwargs["video_backend"] = video_backend
        elif not _probe_torchcodec_available():
            # Anything other than torchcodec; our monkeypatch handles decode.
            ds_kwargs["video_backend"] = "pyav"
        self.ds = LeRobotDataset(**ds_kwargs)
        self._tactile_delta_list = list(delta_timestamps[self.tactile_key])
        self._image_delta_list = list(delta_timestamps[self.image_key])

        # Normalization stats (prefer config; fall back to LeRobot meta.stats).
        self.obs_mean, self.obs_std, self.obs_min, self.obs_max = self._load_norm_stats(
            meta.stats, self.state_key
        )
        self.action_mean, self.action_std, self.action_min, self.action_max = self._load_norm_stats(
            meta.stats, self.action_key
        )

        mapping_file = self.root / "task_name_to_idx.json"
        self.task_name_to_idx = {}
        if mapping_file.exists():
            with open(mapping_file, "r", encoding="utf-8") as f:
                loaded = json.load(f)
            self.task_name_to_idx = {k: int(v) for k, v in loaded.items()}

        # Cache dummy / loaded prompts lightly.
        self._prompt_cache: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}

    def _build_delta_timestamps(self) -> dict[str, list[float]]:
        fps = self.fps
        chunk = self.chunksize
        tac_h = self.tac_hist_len
        hist = self.hist_len

        image_ts = [0.0, chunk / fps]
        # Future actions a>t (or including t): [0 .. chunk-1]
        fut_offsets = list(range(chunk))
        if self.return_act_hist:
            # Historical actions a<=t: [-hist .. -1]
            hist_offsets = list(range(-hist, 0))
            action_offsets = hist_offsets + fut_offsets
        else:
            action_offsets = fut_offsets
        action_ts = [o / fps for o in action_offsets]
        self._action_offsets = action_offsets

        if self.return_history:
            tac_offsets = set()
            for k in range(chunk):
                tac_offsets.add(k)
                tac_offsets.add(k - tac_h)
            tactile_ts = [o / fps for o in sorted(tac_offsets)]
            state_ts = [i / fps for i in range(chunk)]
        else:
            tactile_ts = [-tac_h / fps, 0.0]
            state_ts = [0.0]

        return {
            self.image_key: image_ts,
            self.wrist_key: image_ts,
            self.tactile_key: tactile_ts,
            self.state_key: state_ts,
            self.action_key: action_ts,
        }

    @staticmethod
    def _load_norm_stats(meta_stats, feature_key):
        st = meta_stats[feature_key]
        mean = _as_1d_tensor(st["mean"])
        std = _as_1d_tensor(st["std"])
        amin = _as_1d_tensor(st["min"])
        amax = _as_1d_tensor(st["max"])
        return mean, std.clamp_min(1e-8), amin, amax

    def _delta_index(self, delta_list: list[float], offset_frames: int) -> int:
        target = offset_frames / self.fps
        for i, ts in enumerate(delta_list):
            if abs(ts - target) < (0.5 / self.fps):
                return i
        raise KeyError(f"offset {offset_frames} frames not in delta list {delta_list}")

    def _load_prompt(self, task_index: int) -> tuple[torch.Tensor, torch.Tensor]:
        if task_index in self._prompt_cache:
            return self._prompt_cache[task_index]

        prompt_path = os.path.join(self.t5_latent_dir, f"{str(task_index).zfill(4)}.pt")
        if os.path.exists(prompt_path):
            prompt_file = torch.load(prompt_path, map_location="cpu", weights_only=True)
            prompt, attn_mask = prompt_file["tokens"], prompt_file["mask"]
        else:
            raise FileNotFoundError(
                f"Missing T5 latent for task_index={task_index}: {prompt_path}. "
            )

        if not torch.is_tensor(attn_mask):
            attn_mask = torch.as_tensor(attn_mask)
        attn_mask = attn_mask.bool()
        self._prompt_cache[task_index] = (prompt, attn_mask)
        return prompt, attn_mask

    def _apply_img_transform(self, pil_img: Image.Image, seed: int) -> torch.Tensor:
        if self.transform is None:
            arr = np.asarray(pil_img).astype(np.float32) / 255.0
            return torch.from_numpy(arr).permute(2, 0, 1)
        self.seed_all(seed)
        out = self.transform(pil_img)
        return out

    def _apply_tac_transform(self, pil_img: Image.Image, seed: int) -> torch.Tensor:
        if self.tac_transform is None:
            arr = np.asarray(pil_img).astype(np.float32) / 255.0
            return torch.from_numpy(arr).permute(2, 0, 1)
        self.seed_all(seed)
        out = self.tac_transform(pil_img)
        return out

    def _tac_pair_from_tensor(self, tac_chw: torch.Tensor) -> tuple[Image.Image, Image.Image]:
        if self.split_tactile:
            left, right = _split_tactile_mosaic(tac_chw)
            return _tensor_to_pil(left), _tensor_to_pil(right)
        pil = _tensor_to_pil(tac_chw)
        return pil, pil.copy()

    def _normalize_obs(self, obs: torch.Tensor) -> torch.Tensor:
        if self.norm_type == "min_max":
            if obs.ndim == 1:
                return (obs - self.obs_min) / (self.obs_max - self.obs_min + 1e-8)
            return (obs - self.obs_min[None, :]) / (self.obs_max[None, :] - self.obs_min[None, :] + 1e-8)
        if obs.ndim == 1:
            return (obs - self.obs_mean) / self.obs_std
        return (obs - self.obs_mean[None, :]) / self.obs_std[None, :]

    def _normalize_action(self, action: torch.Tensor) -> torch.Tensor:
        if self.norm_type == "min_max":
            return (action - self.action_min[None, :]) / (
                self.action_max[None, :] - self.action_min[None, :] + 1e-8
            )
        return (action - self.action_mean[None, :]) / self.action_std[None, :]

    def __len__(self):
        return len(self.ds)

    def __getitem__(self, index):
        item = self.ds[index]
        seed = random.randint(0, 1_000_000_000)

        # Images: delta order is [current, future]
        img_cur = item[self.image_key][0]
        img_fut = item[self.image_key][1]
        wrist_cur = item[self.wrist_key][0]
        wrist_fut = item[self.wrist_key][1]

        img1 = self._apply_img_transform(_tensor_to_pil(img_cur), seed)
        img2 = self._apply_img_transform(_tensor_to_pil(wrist_cur), seed)
        img1_t = self._apply_img_transform(_tensor_to_pil(img_fut), seed)
        img2_t = self._apply_img_transform(_tensor_to_pil(wrist_fut), seed)

        # Actions / mask (optional leading history chunk for A2A)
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
            if action_all.shape[0] != self.hist_len + self.chunksize:
                raise ValueError(
                    f"expected action length {self.hist_len + self.chunksize}, "
                    f"got {action_all.shape[0]}"
                )
            act_hist_raw = action_all[: self.hist_len]
            action = action_all[self.hist_len :]
            hist_pad = pad_all[: self.hist_len]
            fut_pad = pad_all[self.hist_len :]
            # History padding: clamp to nearest valid (episode start).
            if hist_pad.any():
                valid_h = int((~hist_pad).sum().item())
                if valid_h == 0:
                    # All padded: fall back to first future frame / zeros.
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
            mask = ~pad_all if pad_key in item else torch.ones(self.chunksize, dtype=torch.bool)

        # Match UniVTAC padding: zero invalid future steps, keep last gripper dim.
        if (~mask).any():
            valid = int(mask.sum().item())
            if valid > 0:
                pad_action = torch.zeros_like(action)
                pad_action[:valid] = action[:valid]
                pad_action[valid:, -1] = action[valid - 1, -1]
                action = pad_action

        action = self._normalize_action(action)

        # State
        state = item[self.state_key].float()
        if self.return_history:
            if state.ndim == 1:
                state = state.unsqueeze(0)
            obs_out = self._normalize_obs(state)
        else:
            if state.ndim == 2:
                state = state[0]
            obs_out = self._normalize_obs(state)

        # Tactile current / t-5 (and optional history sequences)
        tac_seq = item[self.tactile_key]
        if self.return_history:
            tac1_list, tac2_list = [], []
            tac1_5_list, tac2_5_list = [], []
            for k in range(self.chunksize):
                cur_i = self._delta_index(self._tactile_delta_list, k)
                past_i = self._delta_index(self._tactile_delta_list, k - self.tac_hist_len)
                t1, t2 = self._tac_pair_from_tensor(tac_seq[cur_i])
                p1, p2 = self._tac_pair_from_tensor(tac_seq[past_i])
                tac1_list.append(self._apply_tac_transform(t1, seed))
                tac2_list.append(self._apply_tac_transform(t2, seed))
                tac1_5_list.append(self._apply_tac_transform(p1, seed))
                tac2_5_list.append(self._apply_tac_transform(p2, seed))
            tac1_out = torch.stack(tac1_list, dim=0)
            tac2_out = torch.stack(tac2_list, dim=0)
            tac1_t_5_out = torch.stack(tac1_5_list, dim=0)
            tac2_t_5_out = torch.stack(tac2_5_list, dim=0)
        else:
            cur_i = self._delta_index(self._tactile_delta_list, 0)
            past_i = self._delta_index(self._tactile_delta_list, -self.tac_hist_len)
            t1, t2 = self._tac_pair_from_tensor(tac_seq[cur_i])
            p1, p2 = self._tac_pair_from_tensor(tac_seq[past_i])
            tac1_out = self._apply_tac_transform(t1, seed)
            tac2_out = self._apply_tac_transform(t2, seed)
            tac1_t_5_out = self._apply_tac_transform(p1, seed)
            tac2_t_5_out = self._apply_tac_transform(p2, seed)

        task_index = int(item["task_index"].item())
        prompt, attn_mask = self._load_prompt(task_index)

        out = [
            img1,
            img2,
            img1_t,
            img2_t,
            tac1_out,
            tac2_out,
            tac1_t_5_out,
            tac2_t_5_out,
            prompt,
            attn_mask,
            obs_out,
            action,
        ]
        if self.return_act_hist:
            out.append(act_hist)
        out.extend([mask, torch.tensor(task_index, dtype=torch.long)])
        return tuple(out)

    @staticmethod
    def seed_all(seed: int):
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)

if __name__ == "__main__":
    import yaml
    from torch.utils.data import DataLoader
    from torchvision.transforms import v2 as transforms

    _CFG_PATH = _REPO_ROOT / "config" / "DACO_WM_tabero.yaml"

    config = yaml.safe_load(open(_CFG_PATH, "r"))
    config["data"]["episodes"] = [0, 1, 2]  # few-episode smoke test

    img_size = config["data"]["img_size"]
    tac_size = config["data"]["tac_size"]
    img_mean, img_std = config["data"]["img_mean"], config["data"]["img_std"]

    train_transform = transforms.Compose(
        [
            transforms.Resize(img_size),
            transforms.ToImage(),
            transforms.ToDtype(torch.float32, scale=True),
            transforms.Normalize(mean=img_mean, std=img_std),
        ]
    )
    tac_transform = transforms.Compose(
        [
            transforms.Resize(tac_size),
            transforms.ToImage(),
            transforms.ToDtype(torch.float32, scale=True),
        ]
    )

    def _print_batch(title: str, batch):
        core, task_idx = strip_task_idx(batch)
        print(f"\n=== {title} ===")
        print(f"collate fields={len(batch)} core={len(core)} task={tuple(task_idx.shape)}")
        for i, v in enumerate(batch):
            print(f"  [{i}]: shape={tuple(v.shape)} dtype={v.dtype}")

    for return_history, return_act_hist in ((False, False), (False, True)):
        config["data"]["return_history"] = return_history
        config["data"]["return_act_hist"] = return_act_hist
        config["data"]["hist_len"] = int(config["model"]["chunk_size"])
        ds = TaberoLeRobotDataset(
            config["data"]["data_dir"],
            train=True,
            transform=train_transform,
            tac_transform=tac_transform,
            **config,
        )
        print(
            f"\n[dataset] return_history={return_history} return_act_hist={return_act_hist} "
            f"len={len(ds)} obs={tuple(ds.obs_mean.shape)} act={tuple(ds.action_mean.shape)}"
        )
        loader = DataLoader(ds, batch_size=2, num_workers=0)
        batch = next(iter(loader))
        _print_batch("DataLoader batch", batch)

    print("\nOK")
