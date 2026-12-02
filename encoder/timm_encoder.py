"""Offline-first timm encoder loading from a local HuggingFace-style cache."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Optional

import timm
import torch
from torch import nn


def _default_dinov3_cache_dir() -> str:
    project_root = Path(__file__).resolve().parents[2]
    return str(project_root / "encoder" / "dinov3_s")


def find_cached_timm_weight(cache_dir: str, model_name: str) -> Optional[str]:
    """Return a local checkpoint path if it exists under the HF hub cache layout."""
    repo_dir = Path(cache_dir) / f"models--timm--{model_name}"
    snapshots = repo_dir / "snapshots"
    if not snapshots.is_dir():
        return None

    candidates: list[Path] = []
    for snap in snapshots.iterdir():
        if not snap.is_dir():
            continue
        for fname in ("model.safetensors", "pytorch_model.bin", "model.pth"):
            path = snap / fname
            if path.exists():
                candidates.append(path)

    if not candidates:
        return None
    return str(max(candidates, key=lambda p: p.stat().st_mtime))


def _load_checkpoint_into_model(model: nn.Module, checkpoint_path: str) -> None:
    try:
        from timm.models import load_checkpoint

        load_checkpoint(model, checkpoint_path, strict=False)
        return
    except Exception:
        pass

    if checkpoint_path.endswith(".safetensors"):
        from safetensors.torch import load_file

        state_dict = load_file(checkpoint_path)
    else:
        state_dict = torch.load(checkpoint_path, map_location="cpu", weights_only=True)

    model.load_state_dict(state_dict, strict=False)


def create_timm_features_model(
    model_name: str,
    cache_dir: Optional[str] = None,
    *,
    features_only: bool = True,
    allow_download: bool = True,
    **model_kwargs,
) -> nn.Module:
    """
    Create a timm model, preferring weights already present in ``cache_dir``.

    When a cached checkpoint exists, the model is built with ``pretrained=False``
    and weights are loaded locally (no network access). Otherwise falls back to
    timm's online ``pretrained=True`` download if ``allow_download`` is set.

    Extra ``model_kwargs`` (e.g. ``out_indices``) are forwarded to ``timm.create_model``.
    """
    if cache_dir is None:
        cache_dir = _default_dinov3_cache_dir()
    cache_dir = os.path.abspath(cache_dir)

    weight_path = find_cached_timm_weight(cache_dir, model_name)
    if weight_path is not None:
        print(f"[timm] loading cached weights for '{model_name}': {weight_path}")
        model = timm.create_model(
            model_name, pretrained=False, features_only=features_only, **model_kwargs
        )
        _load_checkpoint_into_model(model, weight_path)
        return model

    if not allow_download:
        raise FileNotFoundError(
            f"No cached weights for '{model_name}' under {cache_dir}. "
            "Download once online or set allow_download=True."
        )

    print(f"[timm] cache miss for '{model_name}', downloading to {cache_dir}")
    return timm.create_model(
        model_name,
        pretrained=True,
        features_only=features_only,
        cache_dir=cache_dir,
        **model_kwargs,
    )
