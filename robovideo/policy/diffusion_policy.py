"""Image-based multi-task Diffusion Policy.

Observation: one upright third-person frame plus the task index. No wrist camera and no
proprioception, on purpose: generated videos have neither, so every data condition gives
the policy exactly the same inputs.

Output: a chunk of ``horizon`` 7-D LIBERO actions; ``n_action_steps`` of them are executed
before re-planning. LIBERO actions already lie in [-1, 1], so no normalization is used.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from robovideo.policy.nets import ColorJitter, ConditionalUnet1D, RandomShift, resnet18_gn, to_float_image


@dataclass
class DPConfig:
    num_tasks: int
    action_dim: int = 7
    horizon: int = 16
    n_action_steps: int = 8
    image_size: int = 128
    obs_feat_dim: int = 256
    task_emb_dim: int = 64
    num_train_timesteps: int = 100
    num_inference_steps: int = 10
    unet_dims: tuple = (256, 512, 1024)


def cosine_alphas_cumprod(t: int, s: float = 0.008) -> torch.Tensor:
    x = torch.linspace(0, t, t + 1, dtype=torch.float64)
    ac = torch.cos(((x / t) + s) / (1 + s) * math.pi * 0.5) ** 2
    ac = ac / ac[0]
    betas = (1 - ac[1:] / ac[:-1]).clamp(max=0.999)
    return torch.cumprod(1 - betas, 0).float()


class DiffusionPolicy(nn.Module):
    def __init__(self, cfg: DPConfig):
        super().__init__()
        self.cfg = cfg
        self.aug = nn.Sequential(RandomShift(pad=8), ColorJitter(0.1))
        self.encoder = resnet18_gn(3, cfg.obs_feat_dim)
        self.task_emb = nn.Embedding(cfg.num_tasks, cfg.task_emb_dim)
        self.unet = ConditionalUnet1D(cfg.action_dim, cfg.obs_feat_dim + cfg.task_emb_dim, dims=tuple(cfg.unet_dims))
        self.register_buffer("alphas_cumprod", cosine_alphas_cumprod(cfg.num_train_timesteps))

    def condition(self, frames_u8: torch.Tensor, task_idx: torch.Tensor) -> torch.Tensor:
        x = to_float_image(frames_u8)
        if x.shape[-1] != self.cfg.image_size:
            x = F.interpolate(x, size=self.cfg.image_size, mode="bilinear", align_corners=False)
        x = self.aug(x)
        return torch.cat([self.encoder(x), self.task_emb(task_idx)], dim=-1)

    def loss(self, batch: dict) -> torch.Tensor:
        actions = batch["actions"]  # (B, H, A)
        mask = batch["action_mask"].float()  # (B, H)
        cond = self.condition(batch["frames"], batch["task_idx"])
        b = actions.shape[0]
        t = torch.randint(0, self.cfg.num_train_timesteps, (b,), device=actions.device)
        noise = torch.randn_like(actions)
        ac = self.alphas_cumprod[t].view(b, 1, 1)
        noisy = ac.sqrt() * actions + (1 - ac).sqrt() * noise
        pred = self.unet(noisy, t, cond)
        # Padded steps past the episode end still get a small weight so the policy learns
        # to output "stay still" there, as in Diffusion Policy.
        w = mask + 0.1 * (1 - mask)
        return ((pred - noise) ** 2).mean(-1).mul(w).sum() / w.sum()

    @torch.no_grad()
    def sample(self, frames_u8: torch.Tensor, task_idx: torch.Tensor, generator=None) -> torch.Tensor:
        """DDIM sampling (eta = 0). Returns (B, horizon, action_dim) in [-1, 1]."""
        cond = self.condition(frames_u8, task_idx)
        b = cond.shape[0]
        x = torch.randn(b, self.cfg.horizon, self.cfg.action_dim, device=cond.device, generator=generator)
        steps = torch.linspace(self.cfg.num_train_timesteps - 1, 0, self.cfg.num_inference_steps).long().tolist()
        for i, t in enumerate(steps):
            tt = torch.full((b,), t, device=cond.device, dtype=torch.long)
            eps = self.unet(x, tt, cond)
            ac = self.alphas_cumprod[t]
            ac_prev = self.alphas_cumprod[steps[i + 1]] if i + 1 < len(steps) else torch.tensor(1.0, device=x.device)
            x0 = ((x - (1 - ac).sqrt() * eps) / ac.sqrt()).clamp(-1, 1)
            x = ac_prev.sqrt() * x0 + (1 - ac_prev).sqrt() * eps
        return x.clamp(-1, 1)

    def config_dict(self) -> dict:
        d = asdict(self.cfg)
        d["unet_dims"] = list(d["unet_dims"])
        return d
