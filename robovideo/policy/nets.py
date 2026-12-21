"""Shared network pieces: image encoder, augmentation, 1D conditional U-Net."""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


def resnet18_gn(in_channels: int = 3, out_dim: int = 512) -> nn.Module:
    """ResNet-18 with GroupNorm instead of BatchNorm (as in Diffusion Policy)."""
    import torchvision

    net = torchvision.models.resnet18(weights=None, norm_layer=lambda c: nn.GroupNorm(c // 16, c))
    if in_channels != 3:
        net.conv1 = nn.Conv2d(in_channels, 64, kernel_size=7, stride=2, padding=3, bias=False)
    net.fc = nn.Linear(512, out_dim) if out_dim != 512 else nn.Identity()
    return net


class RandomShift(nn.Module):
    """Pad-and-random-crop augmentation (DrQ). Same shift for all frames of a sample."""

    def __init__(self, pad: int = 6):
        super().__init__()
        self.pad = pad

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # (B, C, H, W)
        if not self.training or self.pad == 0:
            return x
        b, _, h, w = x.shape
        x = F.pad(x, (self.pad,) * 4, mode="replicate")
        eps = 1.0 / (h + 2 * self.pad)
        ar = torch.linspace(-1 + eps, 1 - eps, h + 2 * self.pad, device=x.device)[:h]
        base = torch.stack(torch.meshgrid(ar, ar, indexing="ij")[::-1], dim=-1)
        shift = torch.randint(0, 2 * self.pad + 1, (b, 1, 1, 2), device=x.device) * (2.0 * eps)
        return F.grid_sample(x, base.unsqueeze(0) + shift, padding_mode="zeros", align_corners=False)


class ColorJitter(nn.Module):
    """Per-sample brightness/contrast jitter on [0, 1] images. Helps the IDM transfer
    from real renders to generated videos, whose colors drift slightly."""

    def __init__(self, strength: float = 0.15):
        super().__init__()
        self.s = strength

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if not self.training or self.s == 0:
            return x
        b = x.shape[0]
        bright = 1 + (torch.rand(b, 1, 1, 1, device=x.device) * 2 - 1) * self.s
        contrast = 1 + (torch.rand(b, 1, 1, 1, device=x.device) * 2 - 1) * self.s
        mean = x.mean(dim=(1, 2, 3), keepdim=True)
        return ((x - mean) * contrast + mean) * bright


def to_float_image(frames_u8: torch.Tensor) -> torch.Tensor:
    """(B, H, W, C) or (B, T, H, W, C) uint8 -> float in [0, 1], channels first, T folded into C."""
    x = frames_u8.float() / 255.0
    if x.dim() == 5:
        b, t, h, w, c = x.shape
        return x.permute(0, 1, 4, 2, 3).reshape(b, t * c, h, w)
    return x.permute(0, 3, 1, 2)


# ---------------------------------------------------------------- 1D conditional U-Net
class SinusoidalPosEmb(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.dim = dim

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        half = self.dim // 2
        f = math.log(10000) / (half - 1)
        f = torch.exp(torch.arange(half, device=t.device) * -f)
        e = t.float()[:, None] * f[None]
        return torch.cat([e.sin(), e.cos()], dim=-1)


class Conv1dBlock(nn.Module):
    def __init__(self, cin, cout, k, groups=8):
        super().__init__()
        self.block = nn.Sequential(nn.Conv1d(cin, cout, k, padding=k // 2), nn.GroupNorm(groups, cout), nn.Mish())

    def forward(self, x):
        return self.block(x)


class CondResBlock1D(nn.Module):
    """Residual block with FiLM conditioning."""

    def __init__(self, cin, cout, cond_dim, k=5):
        super().__init__()
        self.b1 = Conv1dBlock(cin, cout, k)
        self.b2 = Conv1dBlock(cout, cout, k)
        self.film = nn.Sequential(nn.Mish(), nn.Linear(cond_dim, cout * 2))
        self.res = nn.Conv1d(cin, cout, 1) if cin != cout else nn.Identity()

    def forward(self, x, cond):
        h = self.b1(x)
        scale, bias = self.film(cond).unsqueeze(-1).chunk(2, dim=1)
        h = self.b2(h * (1 + scale) + bias)
        return h + self.res(x)


class ConditionalUnet1D(nn.Module):
    """The action denoiser from Diffusion Policy (Chi et al., 2023), compacted."""

    def __init__(self, action_dim: int, cond_dim: int, dims=(256, 512, 1024), t_dim: int = 128):
        super().__init__()
        self.t_emb = nn.Sequential(SinusoidalPosEmb(t_dim), nn.Linear(t_dim, t_dim * 4), nn.Mish(), nn.Linear(t_dim * 4, t_dim))
        c = cond_dim + t_dim
        chans = [action_dim, *dims]
        self.down = nn.ModuleList()
        for i, (a, b) in enumerate(zip(chans[:-1], chans[1:])):
            last = i == len(dims) - 1
            self.down.append(nn.ModuleList([
                CondResBlock1D(a, b, c), CondResBlock1D(b, b, c),
                nn.Conv1d(b, b, 3, 2, 1) if not last else nn.Identity(),
            ]))
        mid = dims[-1]
        self.mid = nn.ModuleList([CondResBlock1D(mid, mid, c), CondResBlock1D(mid, mid, c)])
        self.up = nn.ModuleList()
        rev = list(reversed(dims))
        for i, (a, b) in enumerate(zip(rev[:-1], rev[1:])):
            self.up.append(nn.ModuleList([
                CondResBlock1D(a * 2, b, c), CondResBlock1D(b, b, c),
                nn.ConvTranspose1d(b, b, 4, 2, 1),
            ]))
        self.final = nn.Sequential(Conv1dBlock(dims[0], dims[0], 5), nn.Conv1d(dims[0], action_dim, 1))

    def forward(self, x: torch.Tensor, t: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        # x: (B, T, A) -> (B, A, T)
        x = x.transpose(1, 2)
        g = torch.cat([self.t_emb(t), cond], dim=-1)
        skips = []
        for r1, r2, down in self.down:
            x = r2(r1(x, g), g)
            skips.append(x)
            x = down(x)
        for m in self.mid:
            x = m(x, g)
        for r1, r2, up in self.up:
            x = torch.cat([x, skips.pop()], dim=1)
            x = up(r2(r1(x, g), g))
        return self.final(x).transpose(1, 2)
