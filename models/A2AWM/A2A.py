"""A2AWM: Action-to-Action flow matching on top of DECO_WM.

Core change vs DECO_WM:
  - Source distribution is historical actions (not Gaussian noise)
  - Flow matching runs in a shared action latent space via CNN AE
  - Losses: L_FM + L_AE + L_IC (+ optional image latent loss)
"""

from __future__ import annotations

import os
import sys

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import math
from typing import Optional

import einops
import torch
from torch import Tensor, nn
from torch.nn import functional as F

from encoder.timm_encoder import create_timm_features_model
from models.A2AWM.utils import RotaryPosEmbed
from models.DECO_WM.DECO import MMAttention, timeEmb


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
        # act: [B, T, D] -> [B, D, T]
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


class A2AWM(nn.Module):
    """Action-to-Action World Model (DECO_WM backbone + A2A latent flow)."""

    def __init__(
        self,
        act_dim,
        state_dim,
        chunk_size,
        obs_state=False,
        inf_step=6,
        num_attn_blocks=6,
        heads=8,
        dim=512,
        prompt_dim=768,
        rope_axes_dim=(256, 256),
        freeze_backbone=False,
        n_imgs=2,
        hist_len: Optional[int] = None,
        latent_dim: int = 512,
        hist_noise_std: float = 0.02,
        lambda_fm: float = 1.0,
        lambda_ae: float = 0.5,
        lambda_ic: float = 1.0,
        lambda_ic0: float = 0.5,
        lambda_img: float = 0.1,
        **kwargs,
    ):
        super().__init__()
        head_dim = dim // heads
        self.head_dim = head_dim
        self.chunk_size = int(chunk_size)
        self.hist_len = int(hist_len) if hist_len is not None else self.chunk_size
        if self.hist_len != self.chunk_size:
            # Shared CNN AE expects identical temporal length for history/future.
            raise ValueError(
                f"hist_len ({self.hist_len}) must equal chunk_size ({self.chunk_size}) "
                "for the shared action autoencoder"
            )
        self.act_dim = act_dim
        self.state_dim = state_dim
        self.obs_state = obs_state
        self.inference_step = inf_step
        self.img_h, self.img_w = rope_axes_dim
        self.rope = RotaryPosEmbed(head_dim, rope_axes_dim)
        self.freeze_backbone = freeze_backbone
        self.n_imgs = n_imgs
        self.latent_dim = int(latent_dim)
        self.hist_noise_std = float(hist_noise_std)
        self.lambda_fm = float(lambda_fm)
        self.lambda_ae = float(lambda_ae)
        self.lambda_ic = float(lambda_ic)
        self.lambda_ic0 = float(lambda_ic0)
        self.lambda_img = float(lambda_img)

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

        if self.obs_state:
            self.obs_encoder = nn.Sequential(
                nn.Linear(state_dim, dim), nn.Mish(), nn.Linear(dim, dim)
            )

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

        # Action autoencoder (shared for history / future chunks).
        self.act_ae_enc = ActionEncoder(act_dim, self.hist_len, latent_dim=self.latent_dim)
        self.act_ae_dec = ActionDecoder(act_dim, self.chunk_size, latent_dim=self.latent_dim)

        # Map latent z_τ into the action-token stream expected by MMAttention.
        self.z_to_act = nn.Sequential(
            nn.Linear(self.latent_dim, dim),
            nn.Mish(),
            nn.Linear(dim, self.chunk_size * act_dim),
        )
        # Predict latent velocity from attended action tokens.
        self.vel_head = nn.Sequential(
            nn.Linear(dim, dim),
            nn.Mish(),
            nn.Linear(dim, self.latent_dim),
        )

        self.mmattn = nn.ModuleList([MMAttention(heads, dim) for _ in range(num_attn_blocks)])
        self.final_img_layer = nn.Linear(dim, 384)

        self.initialize_weights()
        self.freeze()

    def forward(
        self,
        imgs,
        img_ts,
        prompt,
        act,
        obs=None,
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
            act: [B, chunk, act_dim] future action chunk a>t
            act_hist: [B, hist_len, act_dim] historical actions a<=t
            obs: [B, state_dim]
        """
        prompt = self.prompt_head(prompt)
        feat, image_rotary_emb = self.img_encoding(imgs)

        if self.obs_state:
            if obs is None:
                raise ValueError("obs_state=True but obs is None")
            obs_emb = self.obs_encoder(obs)
        else:
            obs_emb = None

        if training:
            if act_hist is None:
                raise ValueError("A2AWM training requires act_hist")
            if img_ts is None or img_ts.shape != imgs.shape:
                raise ValueError(
                    f"img_ts shape must match imgs; got {None if img_ts is None else tuple(img_ts.shape)}"
                )
            feat_t = self.img_encoding(img_ts, encoding_target=True)

            # Optional stochasticity on history (paper Fig.S8).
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
            if obs_emb is not None:
                t_vec = t_vec + obs_emb

            img_pred, v_pred = self.flow_forward(
                feat, z_tau, prompt, image_rotary_emb, t_vec, cross_attn_mask=attn_mask
            )

            # Autoencoder reconstruction on future actions.
            z1_rec = self.act_ae_enc(act)
            act_rec = self.act_ae_dec(z1_rec)

            # Inference consistency (1-step Euler from z0, matches one-step regime).
            t1 = torch.ones_like(tau)
            t1_vec = self.time_embedd(t1)
            if obs_emb is not None:
                t1_vec = t1_vec + obs_emb
            _, v_ic = self.flow_forward(
                feat, z0, prompt, image_rotary_emb, t1_vec, cross_attn_mask=attn_mask
            )
            z_hat1 = z0 + v_ic
            act_ic = self.act_ae_dec(z_hat1)

            return {
                "v_pred": v_pred,
                "v_tgt": v_tgt,
                "act_rec": act_rec,
                "z_hat1": z_hat1,
                "z1": z1,
                "act_ic": act_ic,
                "img_pred": img_pred,
                "img_tgt": feat_t,
                "tau": tau,
            }

        # Inference: integrate latent ODE from history encoding.
        if act_hist is None:
            raise ValueError("A2AWM inference requires act_hist")
        sample = self._euler_sample(
            feat=feat,
            prompt=prompt,
            image_rotary_emb=image_rotary_emb,
            act_hist=act_hist,
            obs_emb=obs_emb,
            attn_mask=attn_mask,
        )
        if return_img_latent:
            t0 = torch.zeros((imgs.shape[0],), device=imgs.device, dtype=imgs.dtype)
            t_vec = self.time_embedd(t0)
            if obs_emb is not None:
                t_vec = t_vec + obs_emb
            z0 = self.act_ae_enc(act_hist)
            img_pred, _ = self.flow_forward(
                feat, z0, prompt, image_rotary_emb, t_vec, cross_attn_mask=attn_mask
            )
            return sample, img_pred
        return sample

    @torch.no_grad()
    def sample(self, imgs, prompt, act_hist, obs=None, attn_mask=None, n_steps=None):
        """Public inference helper (raw prompt / obs)."""
        prompt = self.prompt_head(prompt)
        feat, image_rotary_emb = self.img_encoding(imgs)
        obs_emb = self.obs_encoder(obs) if (self.obs_state and obs is not None) else None
        return self._euler_sample(
            feat=feat,
            prompt=prompt,
            image_rotary_emb=image_rotary_emb,
            act_hist=act_hist,
            obs_emb=obs_emb,
            attn_mask=attn_mask,
            n_steps=n_steps,
        )

    @torch.no_grad()
    def _euler_sample(
        self,
        feat,
        prompt,
        image_rotary_emb,
        act_hist,
        obs_emb=None,
        attn_mask=None,
        n_steps: Optional[int] = None,
    ):
        """Euler integrate z from history latent to future latent, then decode."""
        bsz = act_hist.shape[0]
        n_steps = self.inference_step if n_steps is None else int(n_steps)
        n_steps = max(1, n_steps)
        # Integrate τ: 0 -> 1 (history -> future).
        sched = torch.linspace(0.0, 1.0, n_steps + 1, device=act_hist.device, dtype=act_hist.dtype)

        z = self.act_ae_enc(act_hist)
        for i in range(n_steps):
            t_curr = sched[i]
            t_next = sched[i + 1]
            t_vec = torch.full((bsz,), float(t_curr), dtype=act_hist.dtype, device=act_hist.device)
            t_vec = self.time_embedd(t_vec)
            if obs_emb is not None:
                t_vec = t_vec + obs_emb
            _, v = self.flow_forward(
                feat, z, prompt, image_rotary_emb, t_vec, cross_attn_mask=attn_mask
            )
            z = z + (t_next - t_curr) * v
        return self.act_ae_dec(z)

    def flow_forward(self, img, z, prompt, image_rotary_emb, t, cross_attn_mask=None):
        """Predict latent velocity conditioned on vision / language / time."""
        # z: [B, latent_dim] -> pseudo action tokens [B, chunk, act_dim]
        act = self.z_to_act(z).view(z.shape[0], self.chunk_size, self.act_dim)
        act = self.action_encoder(act) + self.action_embedd

        for mma in self.mmattn:
            img, act = mma(img, act, prompt, t, image_rotary_emb, cross_attn_mask)

        img_pred = self.final_img_layer(img)
        v_pred = self.vel_head(act.mean(dim=1))
        return img_pred, v_pred

    def img_encoding(self, imgs, encoding_target=False):
        if imgs.dim() != 5:
            raise ValueError(f"imgs must be [B, n, 3, H, W], got {tuple(imgs.shape)}")
        b, n = imgs.shape[:2]
        if n < 1 or n > self.n_imgs:
            raise ValueError(
                f"got {n} images, but view-id embedding size is {self.n_imgs}. "
                "Increase n_imgs when building the model."
            )

        flat = imgs.reshape(b * n, *imgs.shape[2:])
        feat = self.img_encoder(flat)[-1]
        feat_h, feat_w = feat.shape[-2:]
        feat = einops.rearrange(feat, "(b n) c h w -> b (n h w) c", b=b, n=n)
        if encoding_target:
            return feat

        image_rotary_emb = self.rope(feat_h, feat_w)
        seq_len = feat_h * feat_w
        img_ids = torch.arange(n, device=imgs.device).repeat_interleave(seq_len)
        img_id = self.pos_idx_embedd(img_ids).unsqueeze(0)
        feat = self.img_head(feat) + img_id
        return feat, image_rotary_emb

    def compute_losses(self, out: dict, act: Tensor, mask: Optional[Tensor] = None) -> dict:
        """Aggregate A2A losses. mask: [B, T] or [B, T, D]."""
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

        img_loss = F.l1_loss(out["img_pred"], out["img_tgt"].detach()) * self.lambda_img

        total = (
            self.lambda_fm * fm_loss
            + self.lambda_ae * ae_loss
            + self.lambda_ic * ic_loss
            + img_loss
        )
        return {
            "loss": total,
            "loss_fm": fm_loss.detach(),
            "loss_ae": ae_loss.detach(),
            "loss_ic": ic_loss.detach(),
            "loss_img": img_loss.detach(),
        }

    def freeze(self):
        print("Freezing image encoder backbone...")
        for param in self.img_encoder.parameters():
            param.requires_grad = False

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

        nn.init.constant_(self.final_img_layer.weight, 0)
        nn.init.constant_(self.final_img_layer.bias, 0)
        nn.init.constant_(self.vel_head[-1].weight, 0)
        nn.init.constant_(self.vel_head[-1].bias, 0)


def modeling(
    action_dim,
    chunk_size,
    obs_state,
    inf_step=6,
    num_attn_blocks=6,
    heads=8,
    dim=512,
    rope_axes_dim=(256, 256),
    pretrain_model_path=False,
    **kwargs,
):
    model = A2AWM(
        act_dim=action_dim,
        state_dim=kwargs.get("state_dim", action_dim),
        chunk_size=chunk_size,
        obs_state=obs_state,
        inf_step=inf_step,
        num_attn_blocks=num_attn_blocks,
        heads=heads,
        dim=dim,
        rope_axes_dim=rope_axes_dim,
        freeze_backbone=kwargs.get("freeze_backbone", False),
        n_imgs=kwargs.get("n_imgs", 2),
        hist_len=kwargs.get("hist_len", chunk_size),
        latent_dim=kwargs.get("latent_dim", dim),
        hist_noise_std=kwargs.get("hist_noise_std", 0.02),
        lambda_fm=kwargs.get("lambda_fm", 1.0),
        lambda_ae=kwargs.get("lambda_ae", 0.5),
        lambda_ic=kwargs.get("lambda_ic", 1.0),
        lambda_ic0=kwargs.get("lambda_ic0", 0.5),
        lambda_img=kwargs.get("lambda_img", 0.1),
        prompt_dim=kwargs.get("prompt_dim", 768),
    )

    if pretrain_model_path:
        print(f"loading pretrained weights from {pretrain_model_path}")
        model_dict = torch.load(pretrain_model_path, map_location="cpu", weights_only=True)
        model.load_state_dict(model_dict, strict=False)

    return model


if __name__ == "__main__":
    model = modeling(
        action_dim=13,
        chunk_size=8,
        obs_state=True,
        state_dim=7,
        n_imgs=2,
        rope_axes_dim=(224, 224),
    )
    b, n, c = 2, 8, 13
    imgs = torch.randn(b, 2, 3, 224, 224)
    img_ts = torch.randn(b, 2, 3, 224, 224)
    act = torch.randn(b, n, c)
    act_hist = torch.randn(b, n, c)
    obs = torch.randn(b, 7)
    prompt = torch.randn(b, 128, 768)
    attn = torch.ones(b, 128)

    out = model(
        imgs, img_ts, prompt, act, obs=obs, attn_mask=attn, training=True, act_hist=act_hist
    )
    losses = model.compute_losses(out, act)
    print({k: float(v) for k, v in losses.items()})
    pred = model(
        imgs, None, prompt, act, obs=obs, attn_mask=attn, training=False, act_hist=act_hist
    )
    print("infer", tuple(pred.shape))
