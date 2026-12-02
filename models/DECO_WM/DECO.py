import os
import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import math
import torch
import einops
from typing import List, Dict, Optional, Tuple
from torch import Tensor, nn
from torch.nn import functional as F
from models.DECO_WM.denoise_schedular import get_schedule
from models.DECO_WM.utils import apply_rotary_emb, RotaryPosEmbed
from encoder.timm_encoder import create_timm_features_model
# from torchvision.models import resnet34, ResNet34_Weights


class DECO_WM(nn.Module):  # Decoupled Action Conditioned World model
    def __init__(self, act_dim, state_dim, chunk_size, obs_state=False, inf_step=10, num_attn_blocks=6, heads=8, dim=512, prompt_dim=768, rope_axes_dim=[256, 256], freeze_backbone=False, n_imgs=2):
        super().__init__()
        head_dim = dim // heads
        self.head_dim = head_dim
        self.chunk_size = chunk_size
        self.act_dim = act_dim
        self.state_dim = state_dim
        self.obs_state = obs_state
        self.inference_step = inf_step
        self.img_h, self.img_w = rope_axes_dim
        self.rope = RotaryPosEmbed(head_dim, rope_axes_dim)  # initial mrope embedding
        self.freeze_backbone = freeze_backbone
        self.n_imgs = n_imgs
        self.img_encoder = create_timm_features_model(
            'vit_small_patch16_dinov3.lvd1689m',
            cache_dir=os.path.join(
                os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
                'encoder',
                'dinov3_s',
            ),
        )
        self.img_head = nn.Sequential(
            nn.Linear(384, dim),
            nn.Mish(),
            nn.Linear(dim, dim)
        )
        # img_backbone = resnet34(weights=ResNet34_Weights.IMAGENET1K_V1)
        # self.img_encoder = nn.Sequential(*list(img_backbone.children())[:-2])  # remove avgpool and fc layer
        # self.img_head = nn.Conv2d(512, dim, kernel_size=3, padding=1)

        self.prompt_head = nn.Sequential(
            nn.Linear(prompt_dim, dim),
            nn.Mish(),
            nn.Linear(dim, dim)
        )

        self.pos_idx_embedd = nn.Embedding(n_imgs, dim)

        if self.obs_state:
            self.obs_encoder = nn.Sequential(
                nn.Linear(state_dim, dim),
                nn.Mish(),
                nn.Linear(dim, dim)
            )

        self.time_embedd = nn.Sequential(
            timeEmb(dim),
            nn.Linear(dim, dim * 4),
            nn.Mish(),
            nn.Linear(dim * 4, dim)
        )
        self.action_embedd = nn.Parameter(torch.zeros(1, chunk_size, dim))  # learnable action positional embedding
        self.action_encoder = nn.Sequential(
            nn.Linear(act_dim, dim),
            nn.Mish(),
            nn.Linear(dim, dim)
        )

        self.mmattn = nn.ModuleList([MMAttention(heads, dim) for _ in range(num_attn_blocks)])  # joint attention blocks

        self.final_img_layer = nn.Linear(dim, 384) # final img prediction head
        self.final_act_layer = nn.Linear(dim, act_dim)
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
    ):
        """
        Args:
            imgs: [B, n_imgs, 3, h, w]
            img_ts: [B, n_imgs, 3, h, w]
            prompt: [B, seq_len, prompt_dim] tokenized by t5
            act: [B, chunk, 28]
            obs: [B, 28]
            training: bool
        """
        prompt = self.prompt_head(prompt)
        feat, image_rotary_emb = self.img_encoding(imgs)

        if self.obs_state:
            obs = self.obs_encoder(obs)  # (b, state_dim) --> (b, dim)

        if training:
            if img_ts.shape != imgs.shape:
                raise ValueError(
                    f"img_ts shape {tuple(img_ts.shape)} must match imgs {tuple(imgs.shape)}"
                )
            feat_t = self.img_encoding(img_ts, encoding_target=True)
            ori_t = torch.sigmoid(torch.randn((act.shape[0],), device=act.device))  # t in [0, 1] (b, )
            act, noise = self.add_noise(act, ori_t)
            t_vec = self.time_embedd(ori_t)  # time embedding, (b, ) --> (b, dim)

            if self.obs_state:
                t_vec = t_vec + obs

            feat, act = self.atten_forward(
                feat, 
                act, 
                prompt, 
                image_rotary_emb=image_rotary_emb, 
                t=t_vec, 
                cross_attn_mask=attn_mask
            )
            
            return act, noise, feat, feat_t, ori_t

        else:
            bsz = imgs.shape[0]
            sample = torch.randn(bsz, self.chunk_size, self.act_dim, device=imgs.device, dtype=imgs.dtype)
            t = get_schedule(self.inference_step, self.chunk_size)  # get denoising schedule
            img_pred = None
            for t_curr, t_prev in zip(t[:-1], t[1:]):  # denoising loop
                t_vec = torch.full((bsz,), t_curr, dtype=imgs.dtype, device=imgs.device)
                t_vec = self.time_embedd(t_vec)  # time embedding
                if self.obs_state:
                    t_vec = t_vec + obs

                img_pred, denoise_act = self.atten_forward(
                    feat,
                    sample,
                    prompt,
                    image_rotary_emb=image_rotary_emb,
                    t=t_vec,
                    cross_attn_mask=attn_mask
                )
                # denoise_act : noise - action
                # t_prev - t_curr < 0 ---> -|△t|
                # action =  noise_act + |△t| * (action - noise)
                sample = sample + (t_prev - t_curr) * denoise_act

            if return_img_latent:
                return sample, img_pred
            return sample

    @torch.no_grad()
    def denoise_to_sigma_c(
        self,
        imgs,
        prompt,
        obs=None,
        attn_mask=None,
        sigma_c: float = 0.5,
        n_steps: Optional[int] = None,
    ):
        """Run the backbone denoising loop from sigma=1 down to ``sigma_c``.

        Args:
            imgs: [B, n_imgs, 3, h, w]

        Returns
        -------
        a_sigma_c : [B, chunk_size, act_dim]  intermediate action at sigma_c
        kv_cache  : list[dict] per-layer detached KV captured at the sigma_c step,
                    each dict has ``img_k, img_v, act_k, act_v`` ([B, H, L, D]).

        The KV cache is captured on the *last* denoising step (the one that
        produces ``a_sigma_c``) so the tactile expert reuses the freshest
        backbone context.
        """
        bsz = imgs.shape[0]
        prompt = self.prompt_head(prompt)
        feat, image_rotary_emb = self.img_encoding(imgs)
        if self.obs_state:
            obs = self.obs_encoder(obs)

        if n_steps is None:
            n_steps = self.inference_step
        n_steps = max(1, int(n_steps))
        # Schedule from 1 -> sigma_c (inclusive). Linear; the time-shift used in
        # get_schedule is monotonic so a truncated linear schedule is a fine
        # approximation for the partial-denoise stage.
        sched = torch.linspace(1.0, sigma_c, n_steps + 1, device=imgs.device)

        sample = torch.randn(bsz, self.chunk_size, self.act_dim, device=imgs.device,
                             dtype=imgs.dtype)
        kv_cache = None
        for i in range(n_steps):
            t_curr = sched[i]
            t_prev = sched[i + 1]
            t_vec = torch.full((bsz,), t_curr, dtype=imgs.dtype, device=imgs.device)
            t_vec = self.time_embedd(t_vec)
            if self.obs_state:
                t_vec = t_vec + obs
            is_last = (i == n_steps - 1)
            if is_last:
                _, denoise_act, kv_cache = self.atten_forward(
                    feat, sample, prompt,
                    image_rotary_emb=image_rotary_emb, t=t_vec,
                    cross_attn_mask=attn_mask, return_kv=True,
                )
            else:
                _, denoise_act = self.atten_forward(
                    feat, sample, prompt,
                    image_rotary_emb=image_rotary_emb, t=t_vec,
                    cross_attn_mask=attn_mask, return_kv=False,
                )
            sample = sample + (t_prev - t_curr) * denoise_act
        a_sigma_c = sample
        return a_sigma_c, kv_cache

    def img_encoding(self, imgs, encoding_target=False):
        """Encode a variable number of images with a shared backbone.

        Args:
            imgs: [B, n, 3, H, W]. ``n`` may be any value in ``1..self.n_imgs``.
                  ``self.n_imgs`` is only the view-id embedding capacity.
        Returns:
            encoding_target=True:  [B, n * h * w, C_enc]
            otherwise: (feat [B, n * h * w, dim], image_rotary_emb)
        """
        if imgs.dim() != 5:
            raise ValueError(f"imgs must be [B, n, 3, H, W], got {tuple(imgs.shape)}")
        b, n = imgs.shape[:2]
        if n < 1 or n > self.n_imgs:
            raise ValueError(
                f"got {n} images, but view-id embedding size is {self.n_imgs}. "
                "Increase n_imgs when building the model."
            )

        flat = imgs.reshape(b * n, *imgs.shape[2:])
        feat = self.img_encoder(flat)[-1]  # [B*n, C, h, w]
        feat_h, feat_w = feat.shape[-2:]
        feat = einops.rearrange(feat, '(b n) c h w -> b (n h w) c', b=b, n=n)
        if encoding_target:
            return feat

        image_rotary_emb = self.rope(feat_h, feat_w)
        seq_len = feat_h * feat_w
        img_ids = torch.arange(n, device=imgs.device).repeat_interleave(seq_len)
        img_id = self.pos_idx_embedd(img_ids).unsqueeze(0)  # [1, n*seq_len, dim]
        feat = self.img_head(feat) + img_id
        return feat, image_rotary_emb

    def atten_forward(self, img, act, prompt, image_rotary_emb, t, cross_attn_mask=None,
                      return_kv=False):
        act = self.action_encoder(act)   # (b, seq_len, act_dim) --> (b, seq_len, dim)
        act = act + self.action_embedd   # add learnable action positional embedding

        kv_cache = [] if return_kv else None
        for mma in self.mmattn:
            if return_kv:
                img, act, kv = mma(img, act, prompt, t, image_rotary_emb, cross_attn_mask,
                                   return_kv=True)
                kv_cache.append(kv)
            else:
                img, act = mma(img, act, prompt, t, image_rotary_emb, cross_attn_mask)

        img = self.final_img_layer(img)
        act = self.final_act_layer(act)
        if return_kv:
            return img, act, kv_cache
        return img, act
    
    def add_noise(self, act: torch.Tensor, t: torch.Tensor):
        noise = torch.randn_like(act).to(act.device)
        t = t.view(act.shape[0], 1, 1)
        act = (1 - t) * act + t * noise
        return act, noise
    

    def freeze(self):
        # if self.freeze_backbone:
        print("Freezing image encoder backbone...")
        for param in self.img_encoder.parameters():
            param.requires_grad = False
    

    def initialize_weights(self):
        # Skip img_encoder (backbone) to preserve pretrained DINOv3 weights
        for name, module in self.named_modules():
            if name.startswith('img_encoder'):
                continue
            if isinstance(module, nn.Linear):
                torch.nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.constant_(module.bias, 0)

        nn.init.constant_(self.final_act_layer.weight, 0)
        nn.init.constant_(self.final_act_layer.bias, 0)
        nn.init.constant_(self.final_img_layer.weight, 0)
        nn.init.constant_(self.final_img_layer.bias, 0)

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

        ### img projection
        self.img_bais = adaLN(dim)  # adaLN for time conditioning

        # attention
        self.img_norm1 = nn.LayerNorm(dim, elementwise_affine=False, eps=1e-6)
        self.img_qkv = nn.Linear(dim, dim * 3)
        self.img_qknorm = QKNorm(head_dim)
        self.img_proj = nn.Linear(dim, dim)
        # mlp
        self.img_norm2 = nn.LayerNorm(dim, elementwise_affine=False, eps=1e-6)
        self.img_mlp = nn.Sequential(
            nn.Linear(dim, dim*4, bias=True),
            nn.GELU(approximate="tanh"),
            nn.Linear(dim*4, dim, bias=True),
        )

        ### language projection
        self.cross_attn = CrossAttention(heads, dim)

        ### action projection
        self.act_bais = adaLN(dim)  # adaLN for time conditioning

        # attention
        self.act_norm1 = nn.LayerNorm(dim, elementwise_affine=False, eps=1e-6)
        self.act_qkv = nn.Linear(dim, dim * 3)
        self.act_qknorm = QKNorm(head_dim)
        self.act_proj = nn.Linear(dim, dim)
        # mlp
        self.act_norm2 = nn.LayerNorm(dim, elementwise_affine=False, eps=1e-6)
        self.act_mlp = nn.Sequential(
            nn.Linear(dim, dim*4, bias=True),
            nn.GELU(approximate="tanh"),
            nn.Linear(dim*4, dim, bias=True),
        )


    def forward(self, img, act, prompt, t, image_rotary_emb, cross_attn_mask=None,
                return_kv=False):
        """
        Args:
            img: [B, n_imgs * img_len, dim], views concatenated on the sequence axis
            act: [B, chunk, dim]
            prompt: [B, seq_len, dim]
            t: [B, dim]
            image_rotary_emb: tuple[Tensor, Tensor]
            cross_attn_mask: [B, seq_len]
            return_kv: if True, also return a detached per-layer KV cache
                (post-RoPE, post-QKNorm) for reuse by the tactile expert.
        """
        total_img_len = img.shape[1]
        scale1_feat, shift1_feat, gate1_feat, scale2_feat, shift2_feat, gate2_feat = self.img_bais(t)  # adaLN
        img_norm = self.img_norm1(img)  # layer norm
        img_norm = (1 + scale1_feat) * img_norm + shift1_feat  # scale and shift

        # img qkv projection
        img_qkv = self.img_qkv(img_norm)
        img_q, img_k, img_v = einops.rearrange(img_qkv, "B L (K H D) -> K B H L D", K=3, H=self.head, D=self.head_dim)
        img_q, img_k = self.img_qknorm(img_q, img_k, img_v)  # qk norm
        # q,k,v: [B, H, n_imgs * feat_len, D]
        # RoPE is spatial and shared across views; apply it to each view block.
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
        

        scale1_act, shift1_act, gate1_act, scale2_act, shift2_act, gate2_act = self.act_bais(t) # adaLN
        act_norm = self.act_norm1(act)  # action is already added learnable pos emb
        act_norm = (1 + scale1_act) * act_norm + shift1_act  # scale and shift

        # act qkv projection
        act_qkv = self.act_qkv(act_norm)
        act_q, act_k, act_v = einops.rearrange(act_qkv, "B L (K H D) -> K B H L D", K=3, H=self.head, D=self.head_dim)
        act_q, act_k = self.act_qknorm(act_q, act_k, act_v)  
        # q,k,v: [B, H, l2, D]

        q = torch.cat([img_q, act_q], dim=2)  # [B, H, l1+l2, D]
        k = torch.cat([img_k, act_k], dim=2)  # [B, H, l1+l2, D]
        v = torch.cat([img_v, act_v], dim=2)  # [B, H, l1+l2, D]
        attn = F.scaled_dot_product_attention(q, k, v)  # joint attention between img and act
        # attn = F.scaled_dot_product_attention(q, k, v)  # remove mask
        attn = einops.rearrange(attn, "B H L D -> B L (H D)")


        cross_attn = self.cross_attn(attn, prompt, attn_mask=cross_attn_mask)  # cross attention between img-act and prompt
        attn = attn + cross_attn
        img_attn, act_attn = attn[:, :total_img_len, :], attn[:, total_img_len:, :]  # split img and action
        
        # 然后各自 residual / mlp
        img = img + gate1_feat * self.img_proj(img_attn) # residual after attn proj layer
        img = img + gate2_feat * self.img_mlp((1 + scale2_feat) * self.img_norm2(img) + shift2_feat) # residual after mlp layer

        act = act + gate1_act * self.act_proj(act_attn)  # residual after attn proj layer
        act = act + gate2_act * self.act_mlp((1 + scale2_act) * self.act_norm2(act) + shift2_act)  # residual after mlp layer
        if return_kv:
            # Detached KV (post-RoPE, post-QKNorm) for tactile-expert reuse.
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
        self.linear = nn.Linear(dim,  dim * 6)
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
    

def modeling(action_dim, chunk_size, obs_state, inf_step=10, num_attn_blocks=6, heads=8, dim=512, rope_axes_dim=(256, 256), pretrain_model_path=False, **kwargs):
    DACO = DECO_WM(
            act_dim=action_dim,
            state_dim=kwargs.get('state_dim', action_dim),
            chunk_size=chunk_size,
            obs_state=obs_state,
            inf_step=inf_step,
            num_attn_blocks=num_attn_blocks,
            heads=heads,
            dim=dim,
            rope_axes_dim=rope_axes_dim,
            freeze_backbone=kwargs.get('freeze_backbone', False),
            n_imgs=kwargs.get('n_imgs', 2)
        )
    
    if pretrain_model_path:  # load pretrained weights for finetuning or inference
        print("loading vision pretrained weights from {} for inference".format(pretrain_model_path))
        model_dict = torch.load(pretrain_model_path, map_location='cpu', weights_only=True)
        DACO.load_state_dict(model_dict, strict=True)
        
    return DACO


# if __name__ == "__main__":
#     attn_mask = create_self_attn_mask(img_seq_len=8, action_len=2, device='cpu')
#     print(attn_mask)


if __name__ == '__main__':
    import yaml 
    with open('/home/yu/yu_workspace/Omega-Touch/config/DACO_WM.yaml', 'r') as f:
        config = yaml.safe_load(f)
    n_imgs = 3
    model = modeling(**config['model'], n_imgs=n_imgs)

    imgs = torch.randn(1, n_imgs, 3, 256, 256)
    img_ts = torch.randn(1, n_imgs, 3, 256, 256)
    act = torch.randn(1, 8, 8)
    obs = torch.randn(1, 8)
    prompt = torch.randn(1, 128, 768)
    attn_mask = torch.ones(1, 128)

    act, noise, feat, feat_t, ori_t = model(imgs, img_ts, prompt, act, obs, attn_mask)
    print(act.shape, noise.shape, feat.shape, feat_t.shape, ori_t.shape)

    rec = model(imgs, None, prompt, act, obs, attn_mask, training=False)
    print(rec.shape)
    # from torchinfo import summary
    # summary(model, input_data=(img, img, img, img, prompt, act, attn_mask), device='cpu')
