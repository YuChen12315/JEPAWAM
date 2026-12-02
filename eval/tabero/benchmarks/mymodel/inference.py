"""Tabero / DECO_WM local inference helpers.

Preprocess / postprocess follow ``eval/univtac/inference.py``.
Normalization stats are NOT taken from YAML: they are loaded from the dataset
``meta/stats.json`` (same numbers as ``TaberoLeRobotDataset`` / meta.stats),
without importing the heavy ``lerobot`` package:

  data_cfg["data_dir"]
    -> <data_dir>/meta/stats.json
    -> state   -> observation_mean/std/min/max
    -> actions -> action_mean/std/min/max
"""

from __future__ import annotations

import json
import sys
import types
from collections import deque
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml
from PIL import Image
from torchvision.transforms import v2 as transforms

_MYMODEL_DIR = Path(__file__).resolve().parent
_TABERO_ROOT = _MYMODEL_DIR.parents[1]  # eval/tabero
_OMEGA_ROOT = _MYMODEL_DIR.parents[3]  # Omega-Touch

for _p in (_OMEGA_ROOT, _TABERO_ROOT):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))


def _import_deco_modeling():
    """Import ``modeling`` without running ``models.DECO_WM.__init__`` (avoids train deps)."""
    pkg_name = "models.DECO_WM"
    if pkg_name not in sys.modules:
        pkg = types.ModuleType(pkg_name)
        pkg.__path__ = [str(_OMEGA_ROOT / "models" / "DECO_WM")]
        pkg.__file__ = str(_OMEGA_ROOT / "models" / "DECO_WM" / "__init__.py")
        sys.modules[pkg_name] = pkg
    from models.DECO_WM.DECO import modeling  # noqa: WPS433

    return modeling


def _as_1d_tensor(x: Any) -> torch.Tensor:
    """Same helper as ``TaberoLeRobotDataset._load_norm_stats``."""
    return torch.as_tensor(x, dtype=torch.float32).flatten()


def _load_norm_stats(meta_stats: dict, feature_key: str):
    """Mirror ``TaberoLeRobotDataset._load_norm_stats``."""
    st = meta_stats[feature_key]
    mean = _as_1d_tensor(st["mean"])
    std = _as_1d_tensor(st["std"]).clamp_min(1e-8)
    amin = _as_1d_tensor(st["min"])
    amax = _as_1d_tensor(st["max"])
    return mean, std, amin, amax


def _load_meta_stats(data_dir: Path) -> dict:
    """Load dataset norm stats from ``<data_dir>/meta/stats.json`` only.

    Avoids importing the heavy ``lerobot`` package; content is the same source
    that ``LeRobotDatasetMetadata.stats`` reads under a normal LeRobot layout.
    """
    stats_path = data_dir / "meta" / "stats.json"
    if not stats_path.exists():
        raise FileNotFoundError(
            f"Dataset meta stats not found: {stats_path}. "
            f"Expected LeRobot layout under data_dir={data_dir}"
        )
    with stats_path.open("r", encoding="utf-8") as f:
        return json.load(f)


def load_yaml_config(config_path: str | Path) -> dict:
    path = Path(config_path)
    with path.open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    if not isinstance(cfg, dict):
        raise ValueError(f"Invalid yaml config: {path}")
    return cfg


def load_norm_stats_from_data_cfg(data_cfg: dict) -> dict[str, list[float]]:
    """From ``data_cfg`` -> dataset dir -> ``meta/stats.json`` -> obs/action norm stats.

    Mirrors ``TaberoLeRobotDataset`` field mapping (without importing lerobot):

      data_dir   = data_cfg["data_dir"]
      state_key  = data_cfg.get("state_key", "state")
      action_key = data_cfg.get("action_key", "actions")
      stats.json[state_key]  -> observation_{mean,std,min,max}
      stats.json[action_key] -> action_{mean,std,min,max}

    ``observation_*`` naming matches ``eval/univtac/inference.py`` preprocess keys;
    values come from meta ``state`` / ``actions``, not from YAML.
    """
    if "data_dir" not in data_cfg:
        raise KeyError(
            "data_cfg must contain 'data_dir' "
            "(same key as TaberoLeRobotDataset / yaml data.data_dir)"
        )

    data_dir = Path(data_cfg["data_dir"])
    if not data_dir.exists():
        raise FileNotFoundError(f"data_cfg data_dir does not exist: {data_dir}")

    state_key = data_cfg.get("state_key", "state")
    action_key = data_cfg.get("action_key", "actions")

    meta_stats = _load_meta_stats(data_dir)
    # Same mapping as TaberoLeRobotDataset._load_norm_stats(meta.stats, key)
    obs_mean, obs_std, obs_min, obs_max = _load_norm_stats(meta_stats, state_key)
    act_mean, act_std, act_min, act_max = _load_norm_stats(meta_stats, action_key)

    return {
        "observation_mean": obs_mean.tolist(),
        "observation_std": obs_std.tolist(),
        "observation_min": obs_min.tolist(),
        "observation_max": obs_max.tolist(),
        "action_mean": act_mean.tolist(),
        "action_std": act_std.tolist(),
        "action_min": act_min.tolist(),
        "action_max": act_max.tolist(),
    }


def prepare_tabero_config(config_path: str | Path) -> dict:
    """Load YAML, then fill observation_*/action_* from ``data_dir/meta/stats.json``."""
    cfg = load_yaml_config(config_path)
    data_cfg = dict(cfg.get("data") or {})
    norm_stats = load_norm_stats_from_data_cfg(data_cfg)
    data_cfg.update(norm_stats)
    cfg = dict(cfg)
    cfg["data"] = data_cfg
    stats_path = Path(data_cfg["data_dir"]) / "meta" / "stats.json"
    print(
        f"[norm] loaded from {stats_path} | "
        f"obs_dim={len(data_cfg['observation_mean'])} "
        f"act_dim={len(data_cfg['action_mean'])}"
    )
    return cfg


def strip_module_prefix(state_dict: dict) -> dict:
    if not any(k.startswith("module.") for k in state_dict):
        return state_dict
    return {k.replace("module.", "", 1): v for k, v in state_dict.items()}


def load_policy_model(cfg: dict, checkpoint: str | Path, device: torch.device | None = None):
    """Build DECO_WM from config and load checkpoint weights."""
    if device is None:
        device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    modeling = _import_deco_modeling()
    model_cfg = dict(cfg.get("model") or {})
    for drop_key in ("series_name", "name", "model_name"):
        model_cfg.pop(drop_key, None)

    model = modeling(**model_cfg)
    ckpt_path = Path(checkpoint)
    raw = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    if isinstance(raw, dict) and "model" in raw and isinstance(raw["model"], dict):
        state_dict = raw["model"]
    else:
        state_dict = raw
    state_dict = strip_module_prefix(state_dict)
    missing, unexpected = model.load_state_dict(state_dict, strict=False)
    if missing:
        print(f"[DECO_WM] missing keys while loading: {len(missing)}")
    if unexpected:
        print(f"[DECO_WM] unexpected keys while loading: {len(unexpected)}")
    model = model.to(device).eval()
    return model, device


# Tabero training prompts always include one of these (prefix or suffix).
_TABERO_ADVERBS = ("firmly", "tightly", "gently", "softly")


def _strip_tabero_adverb(text: str) -> str:
    """Remove a leading/trailing Tabero adverb from an instruction, if present."""
    parts = (text or "").strip().split()
    if not parts:
        return ""
    lower0, lower_last = parts[0].lower(), parts[-1].lower()
    if lower0 in _TABERO_ADVERBS and len(parts) > 1:
        return " ".join(parts[1:])
    if lower_last in _TABERO_ADVERBS and len(parts) > 1:
        return " ".join(parts[:-1])
    return " ".join(parts)


def resolve_task_index(prompt: str, data_dir: str | Path) -> int:
    """Map language prompt -> task_index via ``task_name_to_idx.json`` (same as dataset).

    Eval scripts often pass the bare LIBERO instruction (no adverb). Training keys are
    always adverb-augmented, so we fall back to matching the adverb-stripped base and
    prefer a ``firmly`` variant when multiple exist.
    """
    root = Path(data_dir)
    mapping_path = root / "task_name_to_idx.json"
    if not mapping_path.exists():
        raise FileNotFoundError(f"task_name_to_idx.json not found under {root}")

    mapping = json.loads(mapping_path.read_text(encoding="utf-8"))
    mapping = {str(k): int(v) for k, v in mapping.items()}

    text = (prompt or "").strip()
    for prefix in ("perform task:", "perform task："):
        if text.lower().startswith(prefix):
            text = text[len(prefix) :].strip()
            break

    if text in mapping:
        return mapping[text]

    lowered = text.lower()
    for name, idx in mapping.items():
        if name.lower().strip() == lowered:
            return idx

    def _norm(s: str) -> str:
        return " ".join("".join(ch if ch.isalnum() else " " for ch in s.lower()).split())

    ntext = _norm(text)
    for name, idx in mapping.items():
        if _norm(name) == ntext:
            return idx

    # Bare instruction (no adverb) -> match adverb-stripped training keys.
    base = _norm(_strip_tabero_adverb(text))
    if base:
        hits: list[tuple[str, int]] = []
        for name, idx in mapping.items():
            if _norm(_strip_tabero_adverb(name)) == base:
                hits.append((name, idx))
        if hits:
            hits.sort(key=lambda x: (0 if "firmly" in x[0].lower().split() else 1, x[1], x[0]))
            chosen_name, chosen_idx = hits[0]
            print(
                f"[resolve_task_index] prompt has no adverb; "
                f"matched base {text!r} -> {chosen_name!r} (task_idx={chosen_idx}). "
                f"Pass --prompt-adverb / --prompt-adverbs to select a specific variant."
            )
            return chosen_idx

    raise KeyError(
        f"Prompt not found in {mapping_path}: {prompt!r}. "
        "Check adverb rewrite vs training task names."
    )


def load_task_latent(
    task_index: int,
    t5_latent_dir: str | Path,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Load T5 latent the same way as ``TaberoLeRobotDataset._load_prompt``."""
    latent_path = Path(t5_latent_dir) / f"{str(task_index).zfill(4)}.pt"
    if not latent_path.exists():
        raise FileNotFoundError(f"Task latent not found: {latent_path}")

    try:
        latent = torch.load(latent_path, map_location="cpu", weights_only=True)
    except TypeError:
        latent = torch.load(latent_path, map_location="cpu")

    tokens = latent["tokens"]
    mask = latent["mask"]
    if not torch.is_tensor(tokens):
        tokens = torch.as_tensor(tokens)
    if not torch.is_tensor(mask):
        mask = torch.as_tensor(mask)
    mask = mask.to(dtype=torch.bool)

    if tokens.ndim == 2:
        tokens = tokens.unsqueeze(0)
    if mask.ndim == 1:
        mask = mask.unsqueeze(0)
    if tokens.ndim != 3 or mask.ndim != 2:
        raise ValueError(
            f"Bad latent shapes tokens={tuple(tokens.shape)} mask={tuple(mask.shape)}"
        )
    if tokens.shape[0] != mask.shape[0] or tokens.shape[1] != mask.shape[1]:
        raise ValueError(
            f"Latent token/mask mismatch: {tuple(tokens.shape)} vs {tuple(mask.shape)}"
        )
    return tokens.to(device), mask.to(device=device, dtype=torch.bool)


def preprocess(img1, img2, obs, tac1, tac2, yaml_config, device=None):
    """Aligned with ``eval/univtac/inference.py``; norm stats come from injected meta."""
    data_cfg = yaml_config["data"]
    model_cfg = yaml_config.get("model") or {}
    norm_type = data_cfg.get("norm_type", "mean_std")
    use_obs = model_cfg.get("obs_state", True)
    # DECO_WM Tabero stage-1 does not consume tactile.
    use_tac = model_cfg.get("tac_state", False)

    if use_obs:
        obs = torch.tensor(np.asarray(obs), dtype=torch.float32).flatten()
        obs_dim = len(data_cfg["observation_mean"])
        assert obs.numel() >= obs_dim, (
            f"Runtime obs has {obs.numel()} dims, but training obs_dim={obs_dim}"
        )
        obs = obs[:obs_dim]
        # Dataset uses mean/std unless norm_type == "min_max".
        if norm_type in ("min_max", "minmax"):
            obs_min = torch.tensor(data_cfg["observation_min"], dtype=torch.float32)
            obs_max = torch.tensor(data_cfg["observation_max"], dtype=torch.float32)
            obs = (obs - obs_min) / (obs_max - obs_min + 1e-8)
        else:
            obs_mean = torch.tensor(data_cfg["observation_mean"], dtype=torch.float32)
            obs_std = torch.tensor(data_cfg["observation_std"], dtype=torch.float32).clamp_min(1e-8)
            obs = (obs - obs_mean) / obs_std
        obs = obs.unsqueeze(0).to(device)

    img_size = data_cfg.get("img_size", [224, 224])
    img_mean = data_cfg.get("img_mean", [0.485, 0.456, 0.406])
    img_std = data_cfg.get("img_std", [0.229, 0.224, 0.225])
    test_transform = transforms.Compose(
        [
            transforms.Resize(img_size),
            transforms.ToImage(),
            transforms.ToDtype(torch.float32, scale=True),
            transforms.Normalize(mean=img_mean, std=img_std),
        ]
    )
    img1 = test_transform(Image.fromarray(np.asarray(img1))).unsqueeze(0).to(device)
    img2 = test_transform(Image.fromarray(np.asarray(img2))).unsqueeze(0).to(device)

    if use_tac:
        tac_size = data_cfg.get("tac_size", [64, 64])
        tac_mean = data_cfg.get("tac_mean", img_mean)
        tac_std = data_cfg.get("tac_std", img_std)
        tac_transform = transforms.Compose(
            [
                transforms.Resize(tac_size),
                transforms.ToImage(),
                transforms.ToDtype(torch.float32, scale=True),
                transforms.Normalize(mean=tac_mean, std=tac_std),
            ]
        )
        tac1 = tac_transform(Image.fromarray(np.asarray(tac1))).unsqueeze(0).to(device)
        tac2 = tac_transform(Image.fromarray(np.asarray(tac2))).unsqueeze(0).to(device)

    return img1, img2, obs, tac1, tac2


def postprocess(action, yaml_config):
    """Inverse of ``TaberoLeRobotDataset._normalize_action``."""
    data_cfg = yaml_config["data"]
    norm_type = data_cfg.get("norm_type", "mean_std")
    if norm_type in ("min_max", "minmax"):
        action_min = torch.tensor(data_cfg["action_min"], dtype=torch.float32)
        action_max = torch.tensor(data_cfg["action_max"], dtype=torch.float32)
        action = action * (action_max - action_min + 1e-8)[None, :] + action_min[None, :]
    else:
        action_mean = torch.tensor(data_cfg["action_mean"], dtype=torch.float32)
        action_std = torch.tensor(data_cfg["action_std"], dtype=torch.float32).clamp_min(1e-8)
        action = action * action_std[None, :] + action_mean[None, :]
    return action


@torch.no_grad()
def predict_action(
    model,
    device,
    yaml_config,
    img1,
    img2,
    text_embedding,
    mask,
    obs,
    task_idx=None,
    tac1=None,
    tac2=None,
):
    """One DECO_WM forward; returns denormalized actions ``(chunk, act_dim)``."""
    use_task_condition = bool((yaml_config.get("model") or {}).get("use_task_condition", False))
    with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
        img1, img2, obs, tac1, tac2 = preprocess(
            img1, img2, obs, tac1, tac2, yaml_config, device=device
        )
        if use_task_condition:
            task_idx_t = torch.tensor(task_idx, dtype=torch.long).unsqueeze(0).to(device)
            action = model(
                img1,
                img2,
                tac1=tac1,
                tac2=tac2,
                task_idx=task_idx_t,
                obs=obs,
                act=None,
                training=False,
            )
        else:
            imgs = torch.stack([img1, img2], dim=1)
            action = model(
                imgs,
                None,
                prompt=text_embedding,
                act=None,
                obs=obs,
                attn_mask=mask,
                training=False,
            )
    action = action.detach().float().cpu().squeeze(0)
    action = postprocess(action, yaml_config)
    return action


class DecoWMPolicy:
    """Thin wrapper for ``inference_client.py`` (replaces openpi websocket client)."""

    def __init__(self, config_path: str | Path, checkpoint: str | Path, device: str | None = None):
        self.cfg = prepare_tabero_config(config_path)
        self.config_path = Path(config_path)
        self.checkpoint = Path(checkpoint)
        dev = torch.device(device) if device else None
        self.model, self.device = load_policy_model(self.cfg, checkpoint, device=dev)

        data = self.cfg["data"]
        self.data_dir = Path(data["data_dir"])
        self.t5_latent_dir = Path(data.get("t5_latent_dir") or (self.data_dir / "t5_latent"))
        self._latent_cache: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
        self._prompt_to_task: dict[str, int] = {}

        chunk = int((self.cfg.get("model") or {}).get("chunk_size", 8))
        print(
            f"[DECO_WM] loaded {self.checkpoint.name} | device={self.device} | "
            f"chunk_size={chunk} | data_dir={self.data_dir}"
        )

    @property
    def chunk_size(self) -> int:
        return int((self.cfg.get("model") or {}).get("chunk_size", 8))

    def _get_latent(self, prompt: str) -> tuple[torch.Tensor, torch.Tensor, int]:
        key = (prompt or "").strip()
        if key not in self._prompt_to_task:
            self._prompt_to_task[key] = resolve_task_index(key, self.data_dir)
        task_idx = self._prompt_to_task[key]
        if task_idx not in self._latent_cache:
            self._latent_cache[task_idx] = load_task_latent(
                task_idx, self.t5_latent_dir, self.device
            )
        tokens, mask = self._latent_cache[task_idx]
        return tokens, mask, task_idx

    def infer(self, element: dict) -> dict:
        """OpenPI-compatible interface: ``{"actions": np.ndarray[chunk, act_dim]}``."""
        image = element.get("image", element.get("observation/image"))
        wrist = element.get("wrist_image", element.get("observation/wrist_image"))
        state = element.get("state", element.get("observation/state"))
        prompt = element.get("prompt")
        if image is None or wrist is None or state is None:
            raise KeyError("element must contain image, wrist_image, and state")

        tokens, mask, task_idx = self._get_latent(str(prompt))
        actions = predict_action(
            self.model,
            self.device,
            self.cfg,
            np.asarray(image),
            np.asarray(wrist),
            tokens,
            mask,
            np.asarray(state, dtype=np.float32),
            task_idx=task_idx,
        )
        if torch.is_tensor(actions):
            actions_np = actions.numpy()
        else:
            actions_np = np.asarray(actions, dtype=np.float32)
        return {"actions": actions_np.astype(np.float32)}


def _split_tactile_mosaic_hwc(tac: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Split Tabero 4x4 tactile mosaic (left | right) into two HWC panels."""
    arr = np.asarray(tac)
    if arr.ndim == 4:
        arr = arr[0]
    if arr.ndim != 3:
        raise ValueError(f"Expected tactile mosaic HWC, got shape {arr.shape}")
    mid = arr.shape[1] // 2
    return arr[:, :mid].copy(), arr[:, mid:].copy()


def _load_stage2_cfg(yaml_obj: dict[str, Any]) -> dict[str, Any]:
    cfg = yaml_obj["stage2"] if "stage2" in yaml_obj else yaml_obj
    if not isinstance(cfg, dict):
        raise TypeError("stage2 config must be a dict in yaml")
    return dict(cfg)


# Canonical names match the model packages. Short aliases are accepted too.
_STAGE2_ARCH_ALIASES = {
    "transformer": "stage2_transformer",
    "stage2_transformer": "stage2_transformer",
    "mlp": "stage2_mlp",
    "stage2_mlp": "stage2_mlp",
    "rnn": "stage2_rnn",
    "stage2_rnn": "stage2_rnn",
    "gru": "stage2_rnn",
}


def normalize_stage2_arch(stage2_arch: str) -> str:
    """Map ``stage2_arch`` to ``stage2_transformer`` / ``stage2_mlp`` / ``stage2_rnn``."""
    key = str(stage2_arch).strip().lower().replace("-", "_")
    if key not in _STAGE2_ARCH_ALIASES:
        choices = "stage2_transformer, stage2_mlp, stage2_rnn"
        raise ValueError(f"Unknown stage2_arch {stage2_arch!r}. Expected one of: {choices}")
    return _STAGE2_ARCH_ALIASES[key]


def _import_stage2_builders(stage2_arch: str):
    """Return ``(arch, corrector_cls, wrapper_cls)`` for the selected Stage2 branch."""
    arch = normalize_stage2_arch(stage2_arch)
    if arch == "stage2_transformer":
        from models.stage2_transformer import (  # noqa: WPS433
            DECO_WM_Transformer,
            FastTactileCorrectorTransformer,
        )

        return arch, FastTactileCorrectorTransformer, DECO_WM_Transformer
    if arch == "stage2_mlp":
        from models.stage2_mlp import DECO_WM_MLP, FastTactileCorrectorMLP  # noqa: WPS433

        return arch, FastTactileCorrectorMLP, DECO_WM_MLP
    from models.stage2_rnn import DECO_WM_RNN, FastTactileCorrector  # noqa: WPS433

    return arch, FastTactileCorrector, DECO_WM_RNN


def _safe_torch_load(path: Path) -> Any:
    try:
        return torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:
        return torch.load(path, map_location="cpu")


def load_stage2_policy(
    config_path: str | Path,
    stage1_checkpoint: str | Path,
    stage2_checkpoint: str | Path,
    stage2_config_path: str | Path,
    device: torch.device | None = None,
    stage2_arch: str = "stage2_transformer",
):
    """Build stage1 DECO_WM + a Stage2 AR corrector for Tabero eval.

    ``stage2_arch`` selects the corrector package:

      - ``stage2_transformer`` (aliases: ``transformer``)
      - ``stage2_mlp`` (aliases: ``mlp``)
      - ``stage2_rnn`` (aliases: ``rnn``, ``gru``)

    Pair it with the matching yaml (``tabero_stage2_{transformer,mlp,rnn}.yaml``).
    """
    stage2_arch, corrector_cls, wrapper_cls = _import_stage2_builders(stage2_arch)

    if device is None:
        device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    stage1_cfg = prepare_tabero_config(config_path)
    stage2_yaml = yaml.safe_load(Path(stage2_config_path).read_text(encoding="utf-8"))
    stage2_cfg = _load_stage2_cfg(stage2_yaml)

    modeling = _import_deco_modeling()
    model_cfg = dict(stage1_cfg.get("model") or {})
    for drop_key in ("series_name", "name", "model_name"):
        model_cfg.pop(drop_key, None)
    stage1_model = modeling(**model_cfg).to(device)

    raw = _safe_torch_load(Path(stage1_checkpoint))
    state_dict = raw["model"] if isinstance(raw, dict) and "model" in raw else raw
    state_dict = strip_module_prefix(state_dict)
    missing, unexpected = stage1_model.load_state_dict(state_dict, strict=False)
    if missing:
        print(f"[Stage1] missing keys while loading: {len(missing)}")
    if unexpected:
        print(f"[Stage1] unexpected keys while loading: {len(unexpected)}")

    stage2_model = corrector_cls(stage2_cfg).to(device)
    stage1_cfg = dict(stage1_cfg)
    stage1_cfg["data"] = dict(stage1_cfg["data"])
    stage1_cfg["data"]["tac_size"] = stage2_yaml.get("tac_size", stage2_cfg.get("tac_size"))
    model = wrapper_cls(stage1_cfg, stage1_model, stage2_model, device=device)

    s2_raw = _safe_torch_load(Path(stage2_checkpoint))
    if isinstance(s2_raw, dict) and "stage2_model" in s2_raw:
        s2_state = strip_module_prefix(s2_raw["stage2_model"])
    else:
        s2_state = strip_module_prefix(s2_raw if isinstance(s2_raw, dict) else {})
    missing2, unexpected2 = stage2_model.load_state_dict(s2_state, strict=False)
    if missing2:
        print(f"[Stage2] missing keys while loading: {len(missing2)}")
    if unexpected2:
        print(f"[Stage2] unexpected keys while loading: {len(unexpected2)}")

    model.eval()
    return model, stage1_cfg, stage2_cfg, stage2_arch


class Stage2Policy:
    """Stage2 residual corrector on frozen DECO_WM (visual + lagged tactile).

    ``stage2_arch`` picks the decoder branch: ``stage2_transformer``,
    ``stage2_mlp``, or ``stage2_rnn``.
    """

    ar_mode = True

    def __init__(
        self,
        config_path: str | Path,
        checkpoint: str | Path,
        stage2_checkpoint: str | Path,
        stage2_config_path: str | Path,
        device: str | None = None,
        stage2_arch: str = "stage2_transformer",
    ):
        self.config_path = Path(config_path)
        self.checkpoint = Path(checkpoint)
        self.stage2_checkpoint = Path(stage2_checkpoint)
        self.stage2_config_path = Path(stage2_config_path)
        self.stage2_arch = normalize_stage2_arch(stage2_arch)
        dev = torch.device(device) if device else None
        self.model, self.cfg, self.stage2_cfg, loaded_arch = load_stage2_policy(
            self.config_path,
            self.checkpoint,
            self.stage2_checkpoint,
            self.stage2_config_path,
            device=dev,
            stage2_arch=self.stage2_arch,
        )
        self.stage2_arch = loaded_arch
        self.device = self.model.device

        data = self.cfg["data"]
        self.data_dir = Path(data["data_dir"])
        self.t5_latent_dir = Path(data.get("t5_latent_dir") or (self.data_dir / "t5_latent"))
        self._latent_cache: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
        self._prompt_to_task: dict[str, int] = {}
        # Same lag as TaberoLeRobotTFDataset: frame t uses tactile at t - tac_hist_len,
        # clamped to the first frame of the episode.
        self.tac_hist_len = int(data.get("tac_hist_len", 5))
        self._tac1_hist: deque[np.ndarray] = deque(maxlen=max(self.tac_hist_len, 1))
        self._tac2_hist: deque[np.ndarray] = deque(maxlen=max(self.tac_hist_len, 1))

        print(
            f"[Stage2] arch={self.stage2_arch} | "
            f"loaded stage1={self.checkpoint.name} | "
            f"stage2={self.stage2_checkpoint.name} | device={self.device} | "
            f"tac_hist_len={self.tac_hist_len} | data_dir={self.data_dir}"
        )

    @property
    def chunk_size(self) -> int:
        return 1

    def reset(self) -> None:
        self.model.reset()
        self._tac1_hist.clear()
        self._tac2_hist.clear()

    def _lagged_tactile(self, tac1: np.ndarray, tac2: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Return tactile from ``tac_hist_len`` steps ago.

        Before the buffer fills, repeat the first observed frame so the lag
        matches LeRobot clamping negative timestamps to the episode start.
        """
        if self.tac_hist_len <= 0:
            return tac1, tac2
        if len(self._tac1_hist) == 0:
            for _ in range(self.tac_hist_len):
                self._tac1_hist.append(tac1)
                self._tac2_hist.append(tac2)
            return tac1, tac2
        tac1_lag = self._tac1_hist.popleft()
        tac2_lag = self._tac2_hist.popleft()
        self._tac1_hist.append(tac1)
        self._tac2_hist.append(tac2)
        return tac1_lag, tac2_lag

    def _get_latent(self, prompt: str) -> tuple[torch.Tensor, torch.Tensor, int]:
        key = (prompt or "").strip()
        if key not in self._prompt_to_task:
            self._prompt_to_task[key] = resolve_task_index(key, self.data_dir)
        task_idx = self._prompt_to_task[key]
        if task_idx not in self._latent_cache:
            self._latent_cache[task_idx] = load_task_latent(
                task_idx, self.t5_latent_dir, self.device
            )
        tokens, mask = self._latent_cache[task_idx]
        return tokens, mask, task_idx

    def infer(self, element: dict) -> dict:
        """Return one denormalized action per call: ``{"actions": (1, act_dim)}``."""
        image = element.get("image", element.get("observation/image"))
        wrist = element.get("wrist_image", element.get("observation/wrist_image"))
        state = element.get("state", element.get("observation/state"))
        prompt = element.get("prompt")
        tac_img = element.get("tactile_image", element.get("observation/tactile_image"))
        if image is None or wrist is None or state is None:
            raise KeyError("stage2 element must contain image, wrist_image, and state")
        if tac_img is None:
            raise KeyError("stage2 element must contain tactile_image (control_mode tactile/binary)")

        tac1, tac2 = _split_tactile_mosaic_hwc(np.asarray(tac_img))
        tac1_t_5, tac2_t_5 = self._lagged_tactile(tac1, tac2)
        tokens, mask, _ = self._get_latent(str(prompt))
        action = self.model.predict_action(
            img1=np.asarray(image),
            img2=np.asarray(wrist),
            obs_state=np.asarray(state, dtype=np.float32),
            tac1_np=tac1,
            tac2_np=tac2,
            tac1_t_5_np=tac1_t_5,
            tac2_t_5_np=tac2_t_5,
            task_text_embedding=tokens,
            task_mask=mask,
        )
        if torch.is_tensor(action):
            action_np = action.detach().cpu().numpy()
        else:
            action_np = np.asarray(action, dtype=np.float32)
        action_np = action_np.reshape(1, -1).astype(np.float32)
        return {"actions": action_np}


def _import_deco_wm_pro_modeling():
    """Import ``modeling`` without running ``models.DECO_WM_PRO.__init__`` (avoids train deps)."""
    pkg_name = "models.DECO_WM_PRO"
    if pkg_name not in sys.modules:
        pkg = types.ModuleType(pkg_name)
        pkg.__path__ = [str(_OMEGA_ROOT / "models" / "DECO_WM_PRO")]
        pkg.__file__ = str(_OMEGA_ROOT / "models" / "DECO_WM_PRO" / "__init__.py")
        sys.modules[pkg_name] = pkg
    from models.DECO_WM_PRO.DECO import modeling  # noqa: WPS433

    return modeling

def load_deco_wm_pro_model(cfg: dict, checkpoint: str | Path, device: torch.device | None = None):
    """Build DECO_WM from config and load checkpoint weights."""
    if device is None:
        device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    modeling = _import_deco_wm_pro_modeling()
    model_cfg = dict(cfg.get("model") or {})
    for drop_key in ("series_name", "name", "model_name"):
        model_cfg.pop(drop_key, None)

    model = modeling(**model_cfg)
    ckpt_path = Path(checkpoint)
    raw = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    if isinstance(raw, dict) and "model" in raw and isinstance(raw["model"], dict):
        state_dict = raw["model"]
    else:
        state_dict = raw
    state_dict = strip_module_prefix(state_dict)
    missing, unexpected = model.load_state_dict(state_dict, strict=False)
    if missing:
        print(f"[DECO_WM_PRO] missing keys while loading: {len(missing)}")
    if unexpected:
        print(f"[DECO_WM_PRO] unexpected keys while loading: {len(unexpected)}")
    model = model.to(device).eval()
    return model, device


class DecoWMProPolicy(DecoWMPolicy):
    """DECO_WM_PRO policy. Same infer interface as ``DecoWMPolicy``."""

    def __init__(self, config_path: str | Path, checkpoint: str | Path, device: str | None = None):
        self.cfg = prepare_tabero_config(config_path)
        self.config_path = Path(config_path)
        self.checkpoint = Path(checkpoint)
        dev = torch.device(device) if device else None
        self.model, self.device = load_deco_wm_pro_model(self.cfg, self.checkpoint, device=dev)

        data = self.cfg["data"]
        self.data_dir = Path(data["data_dir"])
        self.t5_latent_dir = Path(data.get("t5_latent_dir") or (self.data_dir / "t5_latent"))
        self._latent_cache: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
        self._prompt_to_task: dict[str, int] = {}

        chunk = int((self.cfg.get("model") or {}).get("chunk_size", 8))
        print(
            f"[DECO_WM_PRO] loaded {self.checkpoint.name} | device={self.device} | "
            f"chunk_size={chunk} | data_dir={self.data_dir}"
        )


def _import_jepawm_modeling():
    """Import JEPAWM ``modeling`` without running package ``__init__`` (avoids train deps)."""
    pkg_name = "models.JEPAWM"
    if pkg_name not in sys.modules:
        pkg = types.ModuleType(pkg_name)
        pkg.__path__ = [str(_OMEGA_ROOT / "models" / "JEPAWM")]
        pkg.__file__ = str(_OMEGA_ROOT / "models" / "JEPAWM" / "__init__.py")
        sys.modules[pkg_name] = pkg
    from models.JEPAWM.jepawm import modeling  # noqa: WPS433

    return modeling


def load_jepawm_model(cfg: dict, checkpoint: str | Path, device: torch.device | None = None):
    """Build JEPAWM from config and load checkpoint weights."""
    if device is None:
        device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    modeling = _import_jepawm_modeling()
    model_cfg = dict(cfg.get("model") or {})
    for drop_key in ("series_name", "name", "model_name"):
        model_cfg.pop(drop_key, None)

    model = modeling(**model_cfg)
    ckpt_path = Path(checkpoint)
    raw = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    if isinstance(raw, dict) and "model" in raw and isinstance(raw["model"], dict):
        state_dict = raw["model"]
    else:
        state_dict = raw
    state_dict = strip_module_prefix(state_dict)
    missing, unexpected = model.load_state_dict(state_dict, strict=False)
    if missing:
        print(f"[JEPAWM] missing keys while loading: {len(missing)}")
    if unexpected:
        print(f"[JEPAWM] unexpected keys while loading: {len(unexpected)}")
    model = model.to(device).eval()
    return model, device


def _normalize_action_tensor(action: torch.Tensor, yaml_config: dict) -> torch.Tensor:
    """Normalize physical actions to training space (inverse of ``postprocess``)."""
    data_cfg = yaml_config["data"]
    norm_type = data_cfg.get("norm_type", "mean_std")
    if norm_type in ("min_max", "minmax"):
        action_min = torch.tensor(data_cfg["action_min"], dtype=torch.float32, device=action.device)
        action_max = torch.tensor(data_cfg["action_max"], dtype=torch.float32, device=action.device)
        return (action - action_min) / (action_max - action_min + 1e-8)
    action_mean = torch.tensor(data_cfg["action_mean"], dtype=torch.float32, device=action.device)
    action_std = torch.tensor(data_cfg["action_std"], dtype=torch.float32, device=action.device).clamp_min(1e-8)
    return (action - action_mean) / action_std


class JEPAWMPolicy:
    """JEPAWM closed-loop policy: image + action history -> future action chunk.

    Episode start cold-starts ``act_hist`` from robot state (pose dims + zero force),
    then front-fills with the first predicted action (matches dataset episode-start).
    Subsequent calls slide the history by previously executed ``replan_steps``.
    """

    def __init__(self, config_path: str | Path, checkpoint: str | Path, device: str | None = None):
        self.cfg = prepare_tabero_config(config_path)
        self.config_path = Path(config_path)
        self.checkpoint = Path(checkpoint)
        dev = torch.device(device) if device else None
        self.model, self.device = load_jepawm_model(self.cfg, self.checkpoint, device=dev)

        data = self.cfg["data"]
        model_cfg = self.cfg.get("model") or {}
        self.data_dir = Path(data["data_dir"])
        self.t5_latent_dir = Path(data.get("t5_latent_dir") or (self.data_dir / "t5_latent"))
        self._latent_cache: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
        self._prompt_to_task: dict[str, int] = {}

        self.action_dim = int(model_cfg.get("action_dim", 13))
        self.hist_len = int(model_cfg.get("hist_len", model_cfg.get("chunk_size", 8)))
        self._chunk_size = int(model_cfg.get("chunk_size", 8))
        # Overwritten by inference_client after construction to match eval replan.
        self.replan_steps = self._chunk_size

        self._act_hist: torch.Tensor | None = None  # [1, H, act_dim] normalized
        self._last_norm_chunk: torch.Tensor | None = None  # [chunk, act_dim] normalized
        self._episode_step = 0

        print(
            f"[JEPAWM] loaded {self.checkpoint.name} | device={self.device} | "
            f"chunk_size={self._chunk_size} | hist_len={self.hist_len} | "
            f"data_dir={self.data_dir}"
        )

    @property
    def chunk_size(self) -> int:
        return self._chunk_size

    def reset(self) -> None:
        """Clear action history at the start of each evaluation experiment."""
        self._act_hist = None
        self._last_norm_chunk = None
        self._episode_step = 0

    def _get_latent(self, prompt: str) -> tuple[torch.Tensor, torch.Tensor, int]:
        key = (prompt or "").strip()
        if key not in self._prompt_to_task:
            self._prompt_to_task[key] = resolve_task_index(key, self.data_dir)
        task_idx = self._prompt_to_task[key]
        if task_idx not in self._latent_cache:
            self._latent_cache[task_idx] = load_task_latent(
                task_idx, self.t5_latent_dir, self.device
            )
        tokens, mask = self._latent_cache[task_idx]
        return tokens, mask, task_idx

    def _cold_start_hist(self, state: np.ndarray) -> torch.Tensor:
        """Seed act_hist from current eef state + zero contact forces (normalized)."""
        phys = torch.zeros(self.action_dim, dtype=torch.float32, device=self.device)
        state_t = torch.as_tensor(state, dtype=torch.float32, device=self.device).flatten()
        n = min(7, int(state_t.numel()), self.action_dim)
        phys[:n] = state_t[:n]
        norm = _normalize_action_tensor(phys, self.cfg)
        return norm.view(1, 1, self.action_dim).expand(1, self.hist_len, self.action_dim).clone()

    def _advance_hist_from_last_chunk(self) -> None:
        """Slide history by previously executed replan_steps of the last prediction."""
        if self._act_hist is None or self._last_norm_chunk is None:
            return
        n = max(1, min(int(self.replan_steps), int(self._last_norm_chunk.shape[0])))
        hist = self._act_hist
        for i in range(n):
            step = self._last_norm_chunk[i : i + 1].to(device=self.device, dtype=hist.dtype)
            hist = torch.cat((hist[:, 1:], step.view(1, 1, self.action_dim)), dim=1)
        self._act_hist = hist

    @torch.no_grad()
    def _predict_norm_chunk(
        self,
        img1: np.ndarray,
        img2: np.ndarray,
        state: np.ndarray,
        tokens: torch.Tensor,
        mask: torch.Tensor,
        act_hist: torch.Tensor,
    ) -> torch.Tensor:
        """Return normalized action chunk ``[chunk, act_dim]``."""
        # JEPAWM does not consume obs_state; disable that preprocess branch.
        yaml_cfg = dict(self.cfg)
        yaml_cfg["model"] = dict(yaml_cfg.get("model") or {})
        yaml_cfg["model"]["obs_state"] = False
        yaml_cfg["model"]["tac_state"] = False
        # Keep inputs on model weight dtype (avoid bf16/fp32 matmul mismatch).
        model_dtype = next(self.model.parameters()).dtype
        use_amp = self.device.type == "cuda"
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=use_amp):
            img1_t, img2_t, _obs, _t1, _t2 = preprocess(
                img1, img2, state, None, None, yaml_cfg, device=self.device
            )
            imgs = torch.stack([img1_t, img2_t], dim=1).to(dtype=model_dtype)
            prompt = tokens.to(device=self.device, dtype=model_dtype)
            attn = mask.to(device=self.device, dtype=torch.bool)
            hist = act_hist.to(device=self.device, dtype=model_dtype)
            dummy_act = torch.zeros(
                1, self._chunk_size, self.action_dim, device=self.device, dtype=model_dtype
            )
            pred = self.model(
                imgs,
                None,
                prompt=prompt,
                act=dummy_act,
                attn_mask=attn,
                training=False,
                act_hist=hist,
            )
        # JEPAWM decodes in the same normalized action space as training.
        return pred.detach().float().cpu().squeeze(0)

    def infer(self, element: dict) -> dict:
        """OpenPI-compatible interface: ``{"actions": np.ndarray[chunk, act_dim]}`` (physical)."""
        image = element.get("image", element.get("observation/image"))
        wrist = element.get("wrist_image", element.get("observation/wrist_image"))
        state = element.get("state", element.get("observation/state"))
        prompt = element.get("prompt")
        if image is None or wrist is None or state is None:
            raise KeyError("element must contain image, wrist_image, and state")

        tokens, mask, _task_idx = self._get_latent(str(prompt))
        state_np = np.asarray(state, dtype=np.float32)

        if self._act_hist is None:
            self._act_hist = self._cold_start_hist(state_np)
        else:
            self._advance_hist_from_last_chunk()

        img1 = np.asarray(image)
        img2 = np.asarray(wrist)
        norm_chunk = self._predict_norm_chunk(
            img1, img2, state_np, tokens, mask, self._act_hist
        )

        # Episode-start front-fill (same as A2A eval / dataset padding).
        if self._episode_step == 0:
            first = norm_chunk[0].to(device=self.device, dtype=torch.float32)
            self._act_hist = (
                first.view(1, 1, self.action_dim)
                .expand(1, self.hist_len, self.action_dim)
                .clone()
            )
            norm_chunk = self._predict_norm_chunk(
                img1, img2, state_np, tokens, mask, self._act_hist
            )

        self._last_norm_chunk = norm_chunk.detach().float().cpu()
        self._episode_step += 1

        actions = postprocess(self._last_norm_chunk, self.cfg)
        if torch.is_tensor(actions):
            actions_np = actions.numpy()
        else:
            actions_np = np.asarray(actions, dtype=np.float32)
        return {"actions": actions_np.astype(np.float32)}
