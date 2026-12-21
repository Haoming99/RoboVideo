"""Datasets that mix trajectory sources for policy and IDM training.

A *data spec* is a list of sources, each a dict::

    {"name": "real", "glob": "data/libero/libero_spatial/traj/real/*.npz",
     "per_task": 10,          # keep this many trajectories per task (None = all)
     "stride": null,          # optional: restride stride-1 data to match generated data
     "weight": null,          # optional: fraction of each batch from this source
     "offset": 0}             # optional: skip the first `offset` trajectories per task

Trajectories are chosen per task in natural file order (demo_0, demo_1, ...), so
"real, 10 per task" is always demos 0-9, "real, 50 per task" contains them, and the video
model and IDM can be trained on exactly the demos a condition is allowed to see.
"""

from __future__ import annotations

import glob
import re
from collections import defaultdict
from dataclasses import dataclass

import numpy as np
import torch
from torch.utils.data import Dataset, WeightedRandomSampler

from robovideo.policy.trajstore import Trajectory, action_chunk, restride


def natural_key(s: str):
    return [int(x) if x.isdigit() else x for x in re.split(r"(\d+)", s)]


def select_files(pattern: str, per_task: int | None, offset: int = 0, seed: int = 0) -> list[str]:
    """Pick trajectories ``offset .. offset + per_task`` of each task, in natural file order
    (so demo_2 comes before demo_10). ``seed`` is kept for API stability; order is fixed."""
    files = sorted(glob.glob(pattern), key=natural_key)
    if not files:
        raise FileNotFoundError(f"no trajectories match {pattern}")
    by_task: dict[tuple, list[str]] = defaultdict(list)
    for f in files:
        t = Trajectory.load(f, load_frames=False)
        by_task[(t.suite, t.task_id)].append(f)
    out = []
    for key in sorted(by_task):
        fs = by_task[key]
        out += fs[offset: None if per_task is None else offset + per_task]
    return out


@dataclass
class LoadedSource:
    name: str
    trajs: list[Trajectory]
    weight: float | None


def load_sources(spec: list[dict], seed: int = 0) -> list[LoadedSource]:
    sources = []
    for s in spec:
        files = select_files(s["glob"], s.get("per_task"), s.get("offset", 0), seed)
        trajs = [Trajectory.load(f) for f in files]
        if s.get("stride"):
            trajs = [restride(t, s["stride"]) for t in trajs]
        sources.append(LoadedSource(s.get("name", s["glob"]), trajs, s.get("weight")))
    return sources


def build_task_index(sources: list[LoadedSource], extra_keys=()) -> dict[str, int]:
    keys = {f"{t.suite}/{t.task_id}" for s in sources for t in s.trajs} | set(extra_keys)
    return {k: i for i, k in enumerate(sorted(keys))}


class PolicyDataset(Dataset):
    """Samples (frame, task, action chunk). One sample per frame of every trajectory."""

    def __init__(self, sources: list[LoadedSource], horizon: int, task_index: dict[str, int]):
        self.sources = sources
        self.horizon = horizon
        self.task_index = task_index
        self.items: list[tuple[int, int, int]] = []  # (source, traj, frame)
        self.item_source: list[int] = []
        for si, s in enumerate(sources):
            for ti, t in enumerate(s.trajs):
                n_valid = int(t.action_mask[:, 0].sum())  # frames that start a real action
                for k in range(n_valid):
                    self.items.append((si, ti, k))
                    self.item_source.append(si)

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        si, ti, k = self.items[i]
        t = self.sources[si].trajs[ti]
        acts, mask = action_chunk(t, k, self.horizon)
        return {
            "frames": torch.from_numpy(t.frames[k]),
            "task_idx": torch.tensor(self.task_index[f"{t.suite}/{t.task_id}"]),
            "actions": torch.from_numpy(acts.astype(np.float32)),
            "action_mask": torch.from_numpy(mask),
        }

    def sampler(self, num_samples: int, seed: int = 0) -> WeightedRandomSampler | None:
        """Weighted sampler that honours per-source batch fractions. None = uniform."""
        if all(s.weight is None for s in self.sources):
            return None
        # Sources with a weight get exactly that batch fraction; the rest share what is left
        # in proportion to their number of samples.
        counts = np.bincount(self.item_source, minlength=len(self.sources)).astype(float)
        fixed = np.array([s.weight is not None for s in self.sources])
        w_fixed = sum(s.weight for s in self.sources if s.weight is not None)
        if w_fixed > 1 + 1e-6 or (w_fixed > 1 - 1e-6 and not fixed.all()):
            raise ValueError(f"source weights sum to {w_fixed}, leaving nothing for unweighted sources")
        w_src = np.where(fixed, [s.weight or 0.0 for s in self.sources], 0.0)
        if (~fixed).any():
            w_src[~fixed] = (1 - w_fixed) * counts[~fixed] / counts[~fixed].sum()
        w_src = w_src / w_src.sum()
        per_item = w_src[self.item_source] / counts[self.item_source]
        g = torch.Generator().manual_seed(seed)
        return WeightedRandomSampler(torch.as_tensor(per_item), num_samples, replacement=True, generator=g)


class IDMDataset(Dataset):
    """Samples a window of frames around a transition and the S actions of that transition.

    Window = frames k - context .. k + 1 + context (clamped at the episode edges), so the
    IDM sees the transition k -> k + 1 plus a little temporal context on each side.
    """

    def __init__(self, sources: list[LoadedSource], context: int = 1):
        self.trajs = [t for s in sources for t in s.trajs]
        self.context = context
        strides = {t.frame_stride for t in self.trajs}
        if len(strides) != 1:
            raise ValueError(f"IDM data must share one frame stride, got {strides}")
        self.stride = strides.pop()
        self.items = [
            (ti, k) for ti, t in enumerate(self.trajs)
            for k in range(t.num_frames - 1) if t.action_mask[k].all()
        ]

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        ti, k = self.items[i]
        t = self.trajs[ti]
        return {
            "frames": torch.from_numpy(idm_window(t.frames, k, self.context)),
            "actions": torch.from_numpy(t.actions[k].astype(np.float32)),
        }


def idm_window(frames: np.ndarray, k: int, context: int) -> np.ndarray:
    idx = np.clip(np.arange(k - context, k + 2 + context), 0, len(frames) - 1)
    return frames[idx]
