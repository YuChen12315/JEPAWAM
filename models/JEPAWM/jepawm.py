"""JEPAWM: JEPA-style world model + A2A action flow matching.

Architecture (asymmetric):
  - Context: frozen DINO + learnable Q-former -> phi_t
  - Target:  EMA(Q-former) on future images -> s_target (stop-grad)
  - Image:   Predictor directly predicts s_hat; L_jepa = 1 - cos
  - Action:  A2A latent velocity field (hist -> future); L_fm + L_ae + L_ic

Inference (policy): cold-start act_hist from robot state; return future action chunk.
Optional return_img_latent for planning/diagnostics.
"""

from __future__ import annotations

import copy
import math
import os
import sys
from typing import Any, Optional, Tuple, Union

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import einops
import torch
from torch import Tensor, nn
from torch.nn import functional as F

from encoder.timm_encoder import create_timm_features_model
from models.JEPAWM.utils import RotaryPosEmbed, apply_rotary_emb


class QFormerBlock(nn.Module):
    """Self-attn on queries + cross-attn to vision tokens + FFN."""

    def __init__(self, dim: int, heads: int):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.self_attn = nn.MultiheadAttention(dim, heads, batch_first=True)
        self.norm2 = nn.LayerNorm(dim)
        self.cross_attn = nn.MultiheadAttention(dim, heads, batch_first=True)
        self.norm3 = nn.LayerNorm(dim)
        self.mlp = nn.Sequential(
            nn.Linear(dim, dim * 4),
            nn.GELU(approximate="tanh"),
            nn.Linear(dim * 4, dim),
        )

    def forward(self, q: Tensor, kv: Tensor) -> Tensor:
        qn = self.norm1(q)
        q = q + self.self_attn(qn, qn, qn, need_weights=False)[0]
        qn = self.norm2(q)
        q = q + self.cross_attn(qn, kv, kv, need_weights=False)[0]
        q = q + self.mlp(self.norm3(q))
        return q


class QFormer(nn.Module):
    """Compress dense vision tokens into M learnable query tokens."""

    def __init__(self, dim: int, num_queries: int = 32, num_layers: int = 2, heads: int = 8):
        super().__init__()
        self.num_queries = int(num_queries)
        self.query_tokens = nn.Parameter(torch.randn(1, self.num_queries, dim) * 0.02)
        self.blocks = nn.ModuleList(
            [QFormerBlock(dim, heads) for _ in range(num_layers)]
        )
        self.norm = nn.LayerNorm(dim)

    def forward(self, vision_tokens: Tensor) -> Tensor:
        # vision_tokens: [B, N, dim]
        q = self.query_tokens.expand(vision_tokens.shape[0], -1, -1)
        for blk in self.blocks:
            q = blk(q, vision_tokens)
        return self.norm(q)


class JEPAWM(nn.Module):
    """Frozen-DINO + Q-former JEPA world model with A2A action flow."""

    def __init__(
        self,
        act_dim,
        chunk_size,
        inf_step=6,
        num_attn_blocks=6,
        heads=8,
        dim=512,
        prompt_dim=768,
        rope_axes_dim=(256, 256),
        freeze_backbone=True,
        n_imgs=2,
        hist_len: Optional[int] = None,
        latent_dim: int = 512,
        hist_noise_std: float = 0.02,
        lambda_fm: float = 1.0,
        lambda_ae: float = 0.5,
        lambda_ic: float = 1.0,
        lambda_ic0: float = 0.5,
        lambda_jepa: float = 0.2,
        num_queries: int = 32,
        qformer_layers: int = 2,
        ema_rho: float = 0.995,
        # "pretrain": current paradigm (train Q-former / AE / predictor).
        # "posttrain": freeze DINO + context (Q-former/img_head) + Ea/Da; train predictor/flow.
        train_stage: str = "pretrain",
        # EMA teacher in posttrain: "follow" keeps slow EMA; "fixed" freezes teacher copy.
        ema_mode: str = "follow",
        **kwargs,
    ):
        super().__init__()
        head_dim = dim // heads
        self.head_dim = head_dim
        self.chunk_size = int(chunk_size)
        self.hist_len = self.chunk_size
        self.act_dim = act_dim
        self.inference_step = inf_step
        self.img_h, self.img_w = rope_axes_dim
        self.rope = RotaryPosEmbed(head_dim, rope_axes_dim)
        self.freeze_backbone = freeze_backbone
        self.n_imgs = n_imgs
        self.dim = int(dim)
        self.latent_dim = int(latent_dim)
        self.hist_noise_std = float(hist_noise_std)
        self.lambda_fm = float(lambda_fm)
        self.lambda_ae = float(lambda_ae)
        self.lambda_ic = float(lambda_ic)
        self.lambda_ic0 = float(lambda_ic0)
        self.lambda_jepa = float(lambda_jepa)
        self.num_queries = int(num_queries)
        self.ema_rho = float(ema_rho)
        self.train_stage = "pretrain"
        self.ema_mode = "follow"

        self.img_encoder = create_timm_features_model(
            "vit_small_patch16_dinov3.lvd1689m",
            cache_dir=os.path.join(
                os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
                "encoder",
                "dinov3_s",
            ),
        )
        self.img_head = nn.Sequential(nn.Linear(384, dim), nn.Mish(), nn.Linear(dim, dim))
        self.prompt_head = nn.Sequential(
            nn.Linear(prompt_dim, dim), nn.Mish(), nn.Linear(dim, dim)
        )
        self.pos_idx_embedd = nn.Embedding(n_imgs, dim)
        self.qformer = QFormer(dim, num_queries=self.num_queries, num_layers=qformer_layers, heads=heads)

        self.time_embedd = nn.Sequential(
            timeEmb(dim),
            nn.Linear(dim, dim * 4),
            nn.Mish(),
            nn.Linear(dim * 4, dim),
        )
        self.action_embedd = nn.Parameter(torch.zeros(1, self.chunk_size, dim))
        self.action_encoder = nn.Sequential(
            nn.Linear(act_dim, dim), nn.Mish(), nn.Linear(dim, dim)
        )

        self.act_ae_enc = ActionEncoder(act_dim, self.hist_len, latent_dim=self.latent_dim)
        self.act_ae_dec = ActionDecoder(act_dim, self.chunk_size, latent_dim=self.latent_dim)

        self.z_to_act = nn.Sequential(
            nn.Linear(self.latent_dim, dim),
            nn.Mish(),
            nn.Linear(dim, self.chunk_size * act_dim),
        )
        self.vel_head = nn.Sequential(
            nn.Linear(dim, dim),
            nn.Mish(),
            nn.Linear(dim, self.latent_dim),
        )
        # Predictor head: attended compact tokens -> future image latent s_hat
        self.pred_head = nn.Sequential(
            nn.Linear(dim, dim),
            nn.Mish(),
            nn.Linear(dim, dim),
        )

        self.mmattn = nn.ModuleList([MMAttention(heads, dim) for _ in range(num_attn_blocks)])

        self.initialize_weights()
        self._init_ema()
        # Apply stage after EMA copies exist (default = pretrain paradigm).
        self.set_train_stage(train_stage, ema_mode=ema_mode)

    def _init_ema(self):
        self.img_head_ema = copy.deepcopy(self.img_head)
        self.pos_idx_embedd_ema = copy.deepcopy(self.pos_idx_embedd)
        self.qformer_ema = copy.deepcopy(self.qformer)
        for mod in (self.img_head_ema, self.pos_idx_embedd_ema, self.qformer_ema):
            for p in mod.parameters():
                p.requires_grad = False

    def _set_requires_grad(self, module: nn.Module, requires_grad: bool) -> None:
        for p in module.parameters():
            p.requires_grad = requires_grad

    def _context_modules(self) -> tuple[nn.Module, ...]:
        """Visual context stack tied to Q-former (frozen together in posttrain)."""
        return (self.img_head, self.pos_idx_embedd, self.qformer)

    def _action_ae_modules(self) -> tuple[nn.Module, ...]:
        return (self.act_ae_enc, self.act_ae_dec)

    def set_train_stage(
        self,
        stage: str = "pretrain",
        ema_mode: Optional[str] = None,
    ) -> None:
        """Switch between pretrain / posttrain freeze policy.

        pretrain (default, current paradigm):
          - freeze DINO only; train Q-former / img_head / Ea+Da / predictor / flow

        posttrain:
          - freeze DINO, context (img_head + pos_idx + Q-former), Ea+Da
          - keep training predictor (mmattn / pred_head) and A2A flow heads
            (z_to_act / vel_head / action_encoder / time / prompt)
          - EMA teacher: ema_mode='follow' (slow update) or 'fixed' (no update)
        """
        stage = str(stage).strip().lower()
        if stage not in ("pretrain", "posttrain"):
            raise ValueError(f"train_stage must be 'pretrain' or 'posttrain', got {stage!r}")
        if ema_mode is None:
            ema_mode = self.ema_mode
        ema_mode = str(ema_mode).strip().lower()
        if ema_mode not in ("follow", "fixed"):
            raise ValueError(f"ema_mode must be 'follow' or 'fixed', got {ema_mode!r}")

        self.train_stage = stage
        self.ema_mode = ema_mode

        # DINO always frozen.
        self.freeze_dino()

        if stage == "pretrain":
            for mod in self._context_modules():
                self._set_requires_grad(mod, True)
            for mod in self._action_ae_modules():
                self._set_requires_grad(mod, True)
            # EMA copies never receive grads.
            for mod in (self.img_head_ema, self.pos_idx_embedd_ema, self.qformer_ema):
                self._set_requires_grad(mod, False)
            print(
                f"[JEPAWM] train_stage=pretrain | ema_mode={ema_mode} | "
                "trainable: Q-former/img_head/Ea+Da/predictor/flow"
            )
            return

        # posttrain: freeze representation anchors.
        for mod in self._context_modules():
            self._set_requires_grad(mod, False)
        for mod in self._action_ae_modules():
            self._set_requires_grad(mod, False)
        for mod in (self.img_head_ema, self.pos_idx_embedd_ema, self.qformer_ema):
            self._set_requires_grad(mod, False)
        # Sync EMA teacher to current online context once when entering posttrain.
        self.sync_ema_from_online()
        print(
            f"[JEPAWM] train_stage=posttrain | ema_mode={ema_mode} | "
            "frozen: DINO + Q-former/img_head + Ea/Da; "
            "trainable: predictor + A2A flow heads"
        )

    def freeze_dino(self) -> None:
        for param in self.img_encoder.parameters():
            param.requires_grad = False

    def freeze(self) -> None:
        """Backward-compatible alias: freeze DINO backbone only."""
        print("Freezing image encoder backbone (DINO)...")
        self.freeze_dino()

    @torch.no_grad()
    def sync_ema_from_online(self) -> None:
        """Copy online context weights into EMA teacher (hard sync)."""
        pairs = (
            (self.img_head, self.img_head_ema),
            (self.pos_idx_embedd, self.pos_idx_embedd_ema),
            (self.qformer, self.qformer_ema),
        )
        for online, ema in pairs:
            for p_o, p_e in zip(online.parameters(), ema.parameters()):
                p_e.data.copy_(p_o.data)

    @torch.no_grad()
    def update_ema(self, rho: Optional[float] = None):
        """EMA update for target context modules (call after optimizer.step).

        No-op when ``ema_mode='fixed'`` (typical posttrain with frozen teacher).
        """
        if self.ema_mode == "fixed":
            return
        # In posttrain the online Q-former is frozen; follow still allowed but is a no-op
        # unless someone temporarily unfreezes context.
        rho = self.ema_rho if rho is None else float(rho)
        pairs = (
            (self.img_head, self.img_head_ema),
            (self.pos_idx_embedd, self.pos_idx_embedd_ema),
            (self.qformer, self.qformer_ema),
        )
        for online, ema in pairs:
            for p_o, p_e in zip(online.parameters(), ema.parameters()):
                p_e.data.mul_(rho).add_(p_o.data, alpha=1.0 - rho)

    @staticmethod
    def _strip_module_prefix(state_dict: dict) -> dict:
        if not any(k.startswith("module.") for k in state_dict):
            return state_dict
        return {k.replace("module.", "", 1): v for k, v in state_dict.items()}

    @staticmethod
    def _extract_state_dict(raw: Any) -> dict:
        if isinstance(raw, dict) and "model" in raw and isinstance(raw["model"], dict):
            return raw["model"]
        if isinstance(raw, dict) and "state_dict" in raw and isinstance(raw["state_dict"], dict):
            return raw["state_dict"]
        if isinstance(raw, dict):
            return raw
        raise TypeError(f"Unsupported checkpoint type: {type(raw)}")

    def load_pretrained(
        self,
        checkpoint: str | os.PathLike,
        strict: bool = False,
        set_stage: Optional[str] = None,
        ema_mode: Optional[str] = None,
    ) -> tuple[list[str], list[str]]:
        """Load weights from a pretrained JEPAWM checkpoint.

        Supports raw ``state_dict`` or trainer wraps ``{'model': state_dict, ...}``.
        Optionally switches to ``posttrain`` after loading.
        """
        path = os.fspath(checkpoint)
        print(f"[JEPAWM] loading pretrained weights from {path}")
        try:
            raw = torch.load(path, map_location="cpu", weights_only=True)
        except TypeError:
            raw = torch.load(path, map_location="cpu")
        except Exception:
            # Some checkpoints contain non-tensor objects; fall back.
            raw = torch.load(path, map_location="cpu", weights_only=False)

        state_dict = self._strip_module_prefix(self._extract_state_dict(raw))
        missing, unexpected = self.load_state_dict(state_dict, strict=strict)
        if missing:
            print(f"[JEPAWM] missing keys: {len(missing)}")
        if unexpected:
            print(f"[JEPAWM] unexpected keys: {len(unexpected)}")

        # Keep EMA teacher aligned if checkpoint lacked ema_* keys.
        if not any(k.startswith("qformer_ema.") for k in state_dict):
            print("[JEPAWM] checkpoint has no EMA weights; syncing EMA from online context")
            self.sync_ema_from_online()

        if set_stage is not None:
            self.set_train_stage(set_stage, ema_mode=ema_mode)
        return list(missing), list(unexpected)

    @staticmethod
    def cold_start_act_hist(
        robot_state: Tensor,
        hist_len: int,
        act_dim: Optional[int] = None,
    ) -> Tensor:
        """Fill act_hist by repeating current robot state (pad/truncate to act_dim).

        Args:
            robot_state: [B, D] or [D]
            hist_len: history chunk length
            act_dim: action dim; defaults to robot_state's last dim
        Returns:
            act_hist: [B, hist_len, act_dim]
        """
        if robot_state.dim() == 1:
            robot_state = robot_state.unsqueeze(0)
        if robot_state.dim() != 2:
            raise ValueError(f"robot_state must be [B, D] or [D], got {tuple(robot_state.shape)}")
        b, d = robot_state.shape
        act_dim = int(act_dim) if act_dim is not None else d
        if d < act_dim:
            state = torch.cat(
                [robot_state, robot_state.new_zeros(b, act_dim - d)], dim=-1
            )
        else:
            state = robot_state[..., :act_dim]
        return state.unsqueeze(1).expand(b, hist_len, act_dim).contiguous()

    def forward(
        self,
        imgs,
        img_ts,
        prompt,
        act,
        attn_mask=None,
        training=True,
        return_img_latent=False,
        act_hist=None,
    ):
        """
        Args:
            imgs: [B, n_imgs, 3, H, W]
            img_ts: [B, n_imgs, 3, H, W] future images (train only)
            prompt: [B, L, prompt_dim]
            act: [B, chunk, act_dim] future action chunk
            act_hist: [B, hist_len, act_dim] historical actions
        """
        prompt = self.prompt_head(prompt)
        phi = self.encode_phi(imgs, use_ema=False)

        if training:
            if act_hist is None:
                raise ValueError("JEPAWM training requires act_hist")
            if img_ts is None or img_ts.shape != imgs.shape:
                raise ValueError(
                    f"img_ts shape must match imgs; got {None if img_ts is None else tuple(img_ts.shape)}"
                )
            with torch.no_grad():
                s_target = self.encode_phi(img_ts, use_ema=True)

            if self.hist_noise_std > 0:
                act_hist_in = act_hist + self.hist_noise_std * torch.randn_like(act_hist)
            else:
                act_hist_in = act_hist

            z0 = self.act_ae_enc(act_hist_in)
            z1 = self.act_ae_enc(act)
            tau = torch.rand((act.shape[0],), device=act.device, dtype=act.dtype)
            tau_b = tau.view(-1, 1)
            z_tau = (1.0 - tau_b) * z0 + tau_b * z1
            v_tgt = z1 - z0

            t_vec = self.time_embedd(tau)
            s_hat, v_pred = self.flow_forward(phi, z_tau, prompt, t_vec, cross_attn_mask=attn_mask)

            z1_rec = self.act_ae_enc(act)
            act_rec = self.act_ae_dec(z1_rec)

            t1 = torch.ones_like(tau)
            t1_vec = self.time_embedd(t1)
            _, v_ic = self.flow_forward(phi, z0, prompt, t1_vec, cross_attn_mask=attn_mask)
            z_hat1 = z0 + v_ic
            act_ic = self.act_ae_dec(z_hat1)

            return {
                "v_pred": v_pred,
                "v_tgt": v_tgt,
                "act_rec": act_rec,
                "z_hat1": z_hat1,
                "z1": z1,
                "act_ic": act_ic,
                "s_hat": s_hat,
                "s_target": s_target,
                "tau": tau,
            }

        if act_hist is None:
            raise ValueError("JEPAWM inference requires act_hist (use cold_start_act_hist if needed)")
        return self._euler_sample(
            phi=phi,
            prompt=prompt,
            act_hist=act_hist,
            attn_mask=attn_mask,
            return_img_latent=return_img_latent,
        )

    @torch.no_grad()
    def sample(
        self,
        imgs,
        prompt,
        act_hist=None,
        robot_state=None,
        attn_mask=None,
        n_steps=None,
        return_img_latent=False,
    ):
        """Policy inference. Cold-starts act_hist from robot_state when missing."""
        prompt = self.prompt_head(prompt)
        phi = self.encode_phi(imgs, use_ema=False)
        if act_hist is None:
            if robot_state is None:
                raise ValueError("sample requires act_hist or robot_state for cold start")
            act_hist = self.cold_start_act_hist(robot_state, self.hist_len, self.act_dim)
        return self._euler_sample(
            phi=phi,
            prompt=prompt,
            act_hist=act_hist,
            attn_mask=attn_mask,
            n_steps=n_steps,
            return_img_latent=return_img_latent,
        )

    @torch.no_grad()
    def _euler_sample(
        self,
        phi,
        prompt,
        act_hist,
        attn_mask=None,
        n_steps: Optional[int] = None,
        return_img_latent: bool = False,
    ) -> Union[Tensor, Tuple[Tensor, Tensor]]:
        """Euler integrate action latent; optionally also return final s_hat."""
        bsz = act_hist.shape[0]
        n_steps = self.inference_step if n_steps is None else int(n_steps)
        n_steps = max(1, n_steps)
        sched = torch.linspace(0.0, 1.0, n_steps + 1, device=act_hist.device, dtype=act_hist.dtype)

        z = self.act_ae_enc(act_hist)
        s_hat = None
        for i in range(n_steps):
            t_curr = sched[i]
            t_next = sched[i + 1]
            t_vec = torch.full((bsz,), float(t_curr), dtype=act_hist.dtype, device=act_hist.device)
            t_vec = self.time_embedd(t_vec)
            s_hat, v = self.flow_forward(phi, z, prompt, t_vec, cross_attn_mask=attn_mask)
            z = z + (t_next - t_curr) * v
        act_fut = self.act_ae_dec(z)
        if return_img_latent:
            return act_fut, s_hat
        return act_fut

    def flow_forward(self, phi, z, prompt, t, cross_attn_mask=None):
        """Joint backbone: predict s_hat (image) and v_pred (action velocity)."""
        act = self.z_to_act(z).view(z.shape[0], self.chunk_size, self.act_dim)
        act = self.action_encoder(act) + self.action_embedd

        img = phi
        for mma in self.mmattn:
            # Compact Q-former tokens: no spatial RoPE
            img, act = mma(img, act, prompt, t, None, cross_attn_mask)

        s_hat = self.pred_head(img)
        v_pred = self.vel_head(act.mean(dim=1))
        return s_hat, v_pred

    def encode_patches(self, imgs: Tensor, use_ema: bool = False) -> Tensor:
        """Frozen DINO + (EMA) img_head/view-id -> dense tokens [B, N, dim]."""
        if imgs.dim() != 5:
            raise ValueError(f"imgs must be [B, n, 3, H, W], got {tuple(imgs.shape)}")
        b, n = imgs.shape[:2]
        if n < 1 or n > self.n_imgs:
            raise ValueError(
                f"got {n} images, but view-id embedding size is {self.n_imgs}. "
                "Increase n_imgs when building the model."
            )

        flat = imgs.reshape(b * n, *imgs.shape[2:])
        with torch.no_grad():
            feat = self.img_encoder(flat)[-1]
        feat_h, feat_w = feat.shape[-2:]
        feat = einops.rearrange(feat, "(b n) c h w -> b (n h w) c", b=b, n=n)

        head = self.img_head_ema if use_ema else self.img_head
        pos_emb = self.pos_idx_embedd_ema if use_ema else self.pos_idx_embedd

        seq_len = feat_h * feat_w
        img_ids = torch.arange(n, device=imgs.device).repeat_interleave(seq_len)
        img_id = pos_emb(img_ids).unsqueeze(0)
        return head(feat) + img_id

    def encode_phi(self, imgs: Tensor, use_ema: bool = False) -> Tensor:
        """Context/target image latent [B, M, dim]."""
        patches = self.encode_patches(imgs, use_ema=use_ema)
        qformer = self.qformer_ema if use_ema else self.qformer
        return qformer(patches)

    def compute_losses(self, out: dict, act: Tensor, mask: Optional[Tensor] = None) -> dict:
        """L_fm + L_ae + L_ic + L_jepa(cosine)."""
        if mask is None:
            mask = act.new_ones(act.shape[:2], dtype=torch.bool)
        if mask.dim() == 2:
            mask_d = mask.unsqueeze(-1).expand_as(act)
        else:
            mask_d = mask

        fm_loss = F.mse_loss(out["v_pred"], out["v_tgt"])

        ae_err = F.l1_loss(out["act_rec"], act, reduction="none")
        ae_loss = (ae_err * mask_d).sum() / mask_d.sum().clamp_min(1.0)

        ic_z = F.l1_loss(out["z_hat1"], out["z1"].detach())
        ic_a_err = F.l1_loss(out["act_ic"], act, reduction="none")
        ic_a = (ic_a_err * mask_d).sum() / mask_d.sum().clamp_min(1.0)
        ic_loss = ic_z + self.lambda_ic0 * ic_a

        # Cosine alignment in compact latent space [B, M, D]
        s_hat = out["s_hat"]
        s_target = out["s_target"].detach()
        cos = F.cosine_similarity(s_hat, s_target, dim=-1)  # [B, M]
        jepa_loss = (1.0 - cos).mean()

        total = (
            self.lambda_fm * fm_loss
            + self.lambda_ae * ae_loss
            + self.lambda_ic * ic_loss
            + self.lambda_jepa * jepa_loss
        )
        return {
            "loss": total,
            "loss_fm": fm_loss.detach(),
            "loss_ae": ae_loss.detach(),
            "loss_ic": ic_loss.detach(),
            "loss_jepa": jepa_loss.detach(),
        }

    def initialize_weights(self):
        for name, module in self.named_modules():
            if name.startswith("img_encoder"):
                continue
            if isinstance(module, nn.Linear):
                torch.nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.constant_(module.bias, 0)
            elif isinstance(module, nn.Conv1d):
                torch.nn.init.kaiming_uniform_(module.weight, a=math.sqrt(5))
                if module.bias is not None:
                    nn.init.constant_(module.bias, 0)

        # Keep pred_head trainable from step 0 (zero-init would block JEPA grads).
        nn.init.constant_(self.vel_head[-1].weight, 0)
        nn.init.constant_(self.vel_head[-1].bias, 0)


class ActionEncoder(nn.Module):
    """CNN action encoder Ea: [B, T, act_dim] -> [B, latent_dim]."""

    def __init__(self, act_dim: int, seq_len: int, latent_dim: int = 512, hidden: int = 256):
        super().__init__()
        self.seq_len = seq_len
        self.conv = nn.Sequential(
            nn.Conv1d(act_dim, hidden, kernel_size=5, padding=2),
            nn.Mish(),
            nn.Conv1d(hidden, hidden, kernel_size=5, padding=2),
            nn.Mish(),
        )
        self.fc = nn.Sequential(
            nn.Linear(hidden * seq_len, latent_dim),
            nn.Mish(),
            nn.Linear(latent_dim, latent_dim),
        )

    def forward(self, act: Tensor) -> Tensor:
        x = self.conv(act.transpose(1, 2))
        return self.fc(x.flatten(1))


class ActionDecoder(nn.Module):
    """Residual MLP decoder Da: [B, latent_dim] -> [B, T, act_dim]."""

    def __init__(self, act_dim: int, seq_len: int, latent_dim: int = 512, hidden: int = 256):
        super().__init__()
        self.seq_len = seq_len
        self.act_dim = act_dim
        self.fc = nn.Sequential(
            nn.Linear(latent_dim, hidden * seq_len),
            nn.Mish(),
        )
        self.res = nn.Sequential(
            nn.Linear(hidden, hidden),
            nn.Mish(),
            nn.Linear(hidden, act_dim),
        )
        self.skip = nn.Linear(hidden, act_dim)

    def forward(self, z: Tensor) -> Tensor:
        x = self.fc(z).view(z.shape[0], self.seq_len, -1)
        return self.skip(x) + self.res(x)


class CrossAttention(nn.Module):
    def __init__(self, heads, dim):
        super().__init__()
        self.head = heads
        self.head_dim = dim // heads
        self.q = nn.Linear(dim, dim)
        self.kv = nn.Linear(dim, dim * 2)
        self.qknorm = QKNorm(self.head_dim)
        self.attn_proj = nn.Linear(dim, dim)

    def forward(self, x, c, attn_mask=None):
        b, l, s = x.shape[0], x.shape[1], c.shape[1]
        q = einops.rearrange(self.q(x), "b n (h d) -> b h n d", h=self.head, d=self.head_dim)
        k, v = einops.rearrange(self.kv(c), "b n (k h d) -> k b h n d", k=2, h=self.head, d=self.head_dim)
        q, k = self.qknorm(q, k, v)
        if attn_mask is not None:
            attn_mask = attn_mask.reshape(b, 1, 1, s)
            attn_mask = attn_mask.expand((-1, -1, l, -1))

        cross_attn = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask)
        cross_attn = einops.rearrange(cross_attn, "b h n d -> b n (h d)", h=self.head, d=self.head_dim)
        cross_attn = self.attn_proj(cross_attn)
        return cross_attn


class MMAttention(nn.Module):
    def __init__(self, heads, dim):
        super().__init__()
        head_dim = dim // heads
        self.head_dim = dim // heads
        self.head = heads

        self.img_bais = adaLN(dim)
        self.img_norm1 = nn.LayerNorm(dim, elementwise_affine=False, eps=1e-6)
        self.img_qkv = nn.Linear(dim, dim * 3)
        self.img_qknorm = QKNorm(head_dim)
        self.img_proj = nn.Linear(dim, dim)
        self.img_norm2 = nn.LayerNorm(dim, elementwise_affine=False, eps=1e-6)
        self.img_mlp = nn.Sequential(
            nn.Linear(dim, dim * 4, bias=True),
            nn.GELU(approximate="tanh"),
            nn.Linear(dim * 4, dim, bias=True),
        )

        self.cross_attn = CrossAttention(heads, dim)

        self.act_bais = adaLN(dim)
        self.act_norm1 = nn.LayerNorm(dim, elementwise_affine=False, eps=1e-6)
        self.act_qkv = nn.Linear(dim, dim * 3)
        self.act_qknorm = QKNorm(head_dim)
        self.act_proj = nn.Linear(dim, dim)
        self.act_norm2 = nn.LayerNorm(dim, elementwise_affine=False, eps=1e-6)
        self.act_mlp = nn.Sequential(
            nn.Linear(dim, dim * 4, bias=True),
            nn.GELU(approximate="tanh"),
            nn.Linear(dim * 4, dim, bias=True),
        )

    def forward(
        self,
        img,
        act,
        prompt,
        t,
        image_rotary_emb,
        cross_attn_mask=None,
        return_kv=False,
    ):
        total_img_len = img.shape[1]
        scale1_feat, shift1_feat, gate1_feat, scale2_feat, shift2_feat, gate2_feat = self.img_bais(t)
        img_norm = self.img_norm1(img)
        img_norm = (1 + scale1_feat) * img_norm + shift1_feat

        img_qkv = self.img_qkv(img_norm)
        img_q, img_k, img_v = einops.rearrange(
            img_qkv, "B L (K H D) -> K B H L D", K=3, H=self.head, D=self.head_dim
        )
        img_q, img_k = self.img_qknorm(img_q, img_k, img_v)

        # Optional spatial RoPE (dense patch tokens). Compact Q-former tokens pass None.
        if image_rotary_emb is not None:
            cos, _sin = image_rotary_emb
            feat_len = cos.shape[0]
            if total_img_len % feat_len != 0:
                raise ValueError(
                    f"image token length {total_img_len} is not divisible by per-image length {feat_len}"
                )
            n_img = total_img_len // feat_len
            b = img_q.shape[0]
            img_q = einops.rearrange(img_q, "b h (n s) d -> (b n) h s d", n=n_img, s=feat_len)
            img_k = einops.rearrange(img_k, "b h (n s) d -> (b n) h s d", n=n_img, s=feat_len)
            img_q = apply_rotary_emb(img_q, image_rotary_emb)
            img_k = apply_rotary_emb(img_k, image_rotary_emb)
            img_q = einops.rearrange(img_q, "(b n) h s d -> b h (n s) d", b=b, n=n_img)
            img_k = einops.rearrange(img_k, "(b n) h s d -> b h (n s) d", b=b, n=n_img)

        scale1_act, shift1_act, gate1_act, scale2_act, shift2_act, gate2_act = self.act_bais(t)
        act_norm = self.act_norm1(act)
        act_norm = (1 + scale1_act) * act_norm + shift1_act

        act_qkv = self.act_qkv(act_norm)
        act_q, act_k, act_v = einops.rearrange(
            act_qkv, "B L (K H D) -> K B H L D", K=3, H=self.head, D=self.head_dim
        )
        act_q, act_k = self.act_qknorm(act_q, act_k, act_v)

        q = torch.cat([img_q, act_q], dim=2)
        k = torch.cat([img_k, act_k], dim=2)
        v = torch.cat([img_v, act_v], dim=2)
        attn = F.scaled_dot_product_attention(q, k, v)
        attn = einops.rearrange(attn, "B H L D -> B L (H D)")

        cross_attn = self.cross_attn(attn, prompt, attn_mask=cross_attn_mask)
        attn = attn + cross_attn
        img_attn, act_attn = attn[:, :total_img_len, :], attn[:, total_img_len:, :]

        img = img + gate1_feat * self.img_proj(img_attn)
        img = img + gate2_feat * self.img_mlp(
            (1 + scale2_feat) * self.img_norm2(img) + shift2_feat
        )
        act = act + gate1_act * self.act_proj(act_attn)
        act = act + gate2_act * self.act_mlp(
            (1 + scale2_act) * self.act_norm2(act) + shift2_act
        )
        if return_kv:
            kv = {
                "img_k": img_k.detach(),
                "img_v": img_v.detach(),
                "act_k": act_k.detach(),
                "act_v": act_v.detach(),
            }
            return img, act, kv
        return img, act


class adaLN(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.linear = nn.Linear(dim, dim * 6)
        self.silu = nn.SiLU()

    def forward(self, vec: Tensor):
        out = self.linear(self.silu(vec))
        scale1, shift1, gate1, scale2, shift2, gate2 = out[:, None, :].chunk(6, dim=-1)
        return scale1, shift1, gate1, scale2, shift2, gate2


class RMSNorm(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.scale = nn.Parameter(torch.ones(dim))

    def forward(self, x: Tensor):
        x_dtype = x.dtype
        x = x.float()
        rrms = torch.rsqrt(torch.mean(x**2, dim=-1, keepdim=True) + 1e-6)
        return (x * rrms).to(dtype=x_dtype) * self.scale


class QKNorm(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.query_norm = RMSNorm(dim)
        self.key_norm = RMSNorm(dim)

    def forward(self, q: Tensor, k: Tensor, v: Tensor) -> tuple[Tensor, Tensor]:
        q = self.query_norm(q)
        k = self.key_norm(k)
        return q.to(v), k.to(v)


class timeEmb(nn.Module):
    """1D sinusoidal positional embeddings as in Attention is All You Need."""

    def __init__(self, dim: int):
        super().__init__()
        self.dim = dim

    def forward(self, x: Tensor) -> Tensor:
        device = x.device
        half_dim = self.dim // 2
        emb = math.log(10000) / (half_dim - 1)
        emb = torch.exp(torch.arange(half_dim, device=device) * -emb)
        emb = x.unsqueeze(-1) * emb.unsqueeze(0)
        emb = torch.cat((emb.sin(), emb.cos()), dim=-1)
        return emb


def modeling(
    action_dim,
    chunk_size,
    inf_step=6,
    num_attn_blocks=6,
    heads=8,
    dim=512,
    rope_axes_dim=(256, 256),
    pretrain_model_path=False,
    **kwargs,
):
    train_stage = kwargs.get("train_stage", "pretrain")
    ema_mode = kwargs.get("ema_mode", "follow")
    model = JEPAWM(
        act_dim=action_dim,
        chunk_size=chunk_size,
        inf_step=inf_step,
        num_attn_blocks=num_attn_blocks,
        heads=heads,
        dim=dim,
        rope_axes_dim=rope_axes_dim,
        freeze_backbone=kwargs.get("freeze_backbone", True),
        n_imgs=kwargs.get("n_imgs", 2),
        hist_len=kwargs.get("hist_len", chunk_size),
        latent_dim=kwargs.get("latent_dim", dim),
        hist_noise_std=kwargs.get("hist_noise_std", 0.02),
        lambda_fm=kwargs.get("lambda_fm", 1.0),
        lambda_ae=kwargs.get("lambda_ae", 0.5),
        lambda_ic=kwargs.get("lambda_ic", 1.0),
        lambda_ic0=kwargs.get("lambda_ic0", 0.5),
        lambda_jepa=kwargs.get("lambda_jepa", kwargs.get("lambda_img", 0.2)),
        num_queries=kwargs.get("num_queries", 32),
        qformer_layers=kwargs.get("qformer_layers", 2),
        ema_rho=kwargs.get("ema_rho", 0.995),
        prompt_dim=kwargs.get("prompt_dim", 768),
        train_stage=train_stage,
        ema_mode=ema_mode,
    )

    if pretrain_model_path:
        # Load then re-apply stage (load may overwrite requires_grad via new params).
        model.load_pretrained(
            pretrain_model_path,
            strict=False,
            set_stage=train_stage,
            ema_mode=ema_mode,
        )

    return model


if __name__ == "__main__":
    model = modeling(
        action_dim=13,
        chunk_size=8,
        n_imgs=2,
        rope_axes_dim=(224, 224),
        num_queries=32,
    )
    b, n, c = 2, 8, 13
    imgs = torch.randn(b, 2, 3, 224, 224)
    img_ts = torch.randn(b, 2, 3, 224, 224)
    act = torch.randn(b, n, c)
    act_hist = torch.randn(b, n, c)
    prompt = torch.randn(b, 128, 768)
    attn = torch.ones(b, 128)

    out = model(
        imgs, img_ts, prompt, act, attn_mask=attn, training=True, act_hist=act_hist
    )
    losses = model.compute_losses(out, act)
    print({k: float(v) for k, v in losses.items()})
    print("s_hat", tuple(out["s_hat"].shape), "s_target", tuple(out["s_target"].shape))

    pred = model(
        imgs, None, prompt, act, attn_mask=attn, training=False, act_hist=act_hist
    )
    print("infer act", tuple(pred.shape))

    state = torch.randn(b, 7)
    cold = JEPAWM.cold_start_act_hist(state, hist_len=n, act_dim=c)
    pred2, s_hat = model.sample(
        imgs, prompt, robot_state=state, attn_mask=attn, return_img_latent=True
    )
    print("cold", tuple(cold.shape), "sample", tuple(pred2.shape), tuple(s_hat.shape))
    out = model(
        imgs, img_ts, prompt, act, attn_mask=attn, training=True, act_hist=act_hist
    )
    model.compute_losses(out, act)["loss"].backward()
    print(
        "qformer_grad",
        float(model.qformer.query_tokens.grad.abs().mean()),
    )
    model.update_ema()

    # Posttrain freeze smoke check.
    model.set_train_stage("posttrain", ema_mode="fixed")
    assert not model.qformer.query_tokens.requires_grad
    assert not next(model.act_ae_enc.parameters()).requires_grad
    assert next(model.vel_head.parameters()).requires_grad
    model.update_ema()  # no-op in fixed mode
    print("ok")
