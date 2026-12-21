"""Small training helpers: config loading with overrides, seeding, EMA."""

from __future__ import annotations

import copy
import random

import numpy as np
import torch
import yaml


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def _set(d: dict, dotted: str, value):
    keys = dotted.split(".")
    for k in keys[:-1]:
        d = d.setdefault(k, {})
    d[keys[-1]] = value


def load_config(path: str, overrides: list[str] | None = None) -> dict:
    """Load YAML; ``inherit: other.yaml`` merges a base first; ``a.b=v`` overrides values."""
    with open(path) as f:
        cfg = yaml.safe_load(f) or {}
    if "inherit" in cfg:
        from pathlib import Path

        base = load_config(str(Path(path).parent / cfg.pop("inherit")))
        base.update(cfg)
        cfg = base
    for o in overrides or []:
        k, v = o.split("=", 1)
        _set(cfg, k, yaml.safe_load(v))
    return cfg


class EMA:
    def __init__(self, model: torch.nn.Module, decay: float = 0.999):
        self.decay = decay
        self.model = copy.deepcopy(model).eval()
        for p in self.model.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def update(self, model: torch.nn.Module, step: int):
        d = min(self.decay, (1 + step) / (10 + step))
        for pe, p in zip(self.model.parameters(), model.parameters()):
            pe.mul_(d).add_(p.detach(), alpha=1 - d)
        for be, b in zip(self.model.buffers(), model.buffers()):
            be.copy_(b)
