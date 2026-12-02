"""Deco200 dataset variant that returns action history for A2AWM.

Same layout as ``Deco200LeRobotDataset``, with ``act_hist`` inserted before
``mask`` (tabero-style ``data.return_act_hist``).
"""

from __future__ import annotations

import random

import numpy as np
import torch

from dataset.deco200_dataset import Deco200LeRobotDataset, _tensor_to_pil


class Deco200ActHistLeRobotDataset(Deco200LeRobotDataset):
    """Deco200 stage1 samples plus previous action chunk ``act_hist``.

    Config knobs (under ``data`` / ``model``):
      - ``hist_len``: history length (default ``model.hist_len`` or ``chunk_size``)
      - ``return_act_hist``: kept for compatibility; this class always returns act_hist

    Output (``return_tactile_images=False``):

      img1, img2, img1_t, img2_t,
      prompt, attn_mask, obs, action, act_hist, mask, task_idx

    With tactile images, ``act_hist`` is likewise inserted before ``mask``.
    ``act_hist`` shape is ``[hist_len, act_dim]`` from offsets
    ``[-hist_len, ..., -1]``; ``action`` remains the future chunk
    ``[0, ..., chunk_size-1]``.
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
        chunk = int(model_cfg["chunk_size"])
        # Must be set before super().__init__: shard construction calls
        # self._build_delta_timestamps() which reads these attributes.
        self.return_act_hist = True
        self.hist_len = int(
            data_cfg.get("hist_len", model_cfg.get("hist_len", chunk))
        )
        if self.hist_len <= 0:
            raise ValueError(f"hist_len must be positive, got {self.hist_len}")
        super().__init__(
            data_dir,
            train=train,
            transform=transform,
            tac_transform=tac_transform,
            exclude_labels=exclude_labels,
            **args,
        )

    def _build_delta_timestamps(self, fps: float) -> dict[str, list[float]]:
        chunk = self.chunksize
        image_ts = [0.0, chunk / fps]
        hist_offsets = list(range(-self.hist_len, 0))
        fut_offsets = list(range(chunk))
        action_offsets = hist_offsets + fut_offsets
        action_ts = [o / fps for o in action_offsets]
        self._action_offsets = action_offsets
        state_ts = [i / fps for i in range(chunk)] if self.return_history else [0.0]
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

    def __getitem__(self, index: int):
        from dataset.deco200_dataset import _patch_lerobot_video_decode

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

        action_all = self._cat_features(item, self.action_keys)
        if action_all.ndim == 1:
            action_all = action_all.unsqueeze(0)
        pad_key = f"{self.action_keys[0]}_is_pad"
        if pad_key in item:
            pad_all = item[pad_key].bool()
        else:
            pad_all = torch.zeros(action_all.shape[0], dtype=torch.bool)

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
                fill = action[0] if action.shape[0] > 0 else torch.zeros_like(act_hist_raw[0])
                act_hist_raw = fill.unsqueeze(0).expand_as(act_hist_raw).clone()
            else:
                first_valid = int((~hist_pad).nonzero(as_tuple=False)[0].item())
                act_hist_raw = act_hist_raw.clone()
                act_hist_raw[:first_valid] = act_hist_raw[first_valid]
        act_hist = self._normalize_action(act_hist_raw)
        mask = ~fut_pad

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
            out = [
                img1, img2, img1_t, img2_t,
                prompt, attn_mask, obs_out, action,
            ]
        else:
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
                tac1 = torch.stack(
                    [_apply_tac(tac_seq_l[_delta_index(k)]) for k in range(self.chunksize)]
                )
                tac2 = torch.stack(
                    [_apply_tac(tac_seq_r[_delta_index(k)]) for k in range(self.chunksize)]
                )
                tac1_t_5 = torch.stack(
                    [
                        _apply_tac(tac_seq_l[_delta_index(k - self.tac_hist_len)])
                        for k in range(self.chunksize)
                    ]
                )
                tac2_t_5 = torch.stack(
                    [
                        _apply_tac(tac_seq_r[_delta_index(k - self.tac_hist_len)])
                        for k in range(self.chunksize)
                    ]
                )
            else:
                tac1 = _apply_tac(tac_seq_l[_delta_index(0)])
                tac2 = _apply_tac(tac_seq_r[_delta_index(0)])
                tac1_t_5 = _apply_tac(tac_seq_l[_delta_index(-self.tac_hist_len)])
                tac2_t_5 = _apply_tac(tac_seq_r[_delta_index(-self.tac_hist_len)])
            out = [
                img1, img2, img1_t, img2_t,
                tac1, tac2, tac1_t_5, tac2_t_5,
                prompt, attn_mask, obs_out, action,
            ]

        out.extend([act_hist, mask, task_idx])
        if self.return_tactile_vector:
            tactile = self._cat_features(item, self.tactile_vector_keys)
            if not self.return_history and tactile.ndim == 2:
                tactile = tactile[0]
            out.append(tactile)
        return tuple(out)
