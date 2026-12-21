"""On-disk trajectory format shared by the IDM, the policy and the replay tools.

One trajectory is one ``.npz`` file with:

- ``frames``:  (F, H, W, 3) uint8, upright third-person frames.
- ``actions``: (F, S, 7) float32. ``actions[k]`` holds the S control actions executed
  between frame k and frame k + 1, where S is the frame stride (control steps per
  video frame). The last row is padding (repeated dummy action) when the episode ends.
- ``action_mask``: (F, S) bool, False where ``actions`` is padding.
- scalars: ``suite``, ``task_id``, ``language``, ``source``, ``frame_stride``, ``traj_id``
- ``meta``: JSON string (for example generator name, pair_id, IDM checkpoint).

``source`` names the data condition, for example ``real``, ``real_idm``, ``gen_idm``,
``gen_replay``. Keeping the stride explicit lets real demos (20 Hz, stride 1) and
generated videos (for example stride 2) live in one format.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

ACTION_DIM = 7
PAD_ACTION = np.array([0, 0, 0, 0, 0, 0, -1], dtype=np.float32)


@dataclass
class Trajectory:
    frames: np.ndarray
    actions: np.ndarray
    action_mask: np.ndarray
    suite: str
    task_id: int
    language: str
    source: str
    frame_stride: int
    traj_id: str
    meta: dict = field(default_factory=dict)

    def __post_init__(self):
        f, s = self.actions.shape[:2]
        assert self.frames.shape[0] == f, (self.frames.shape, self.actions.shape)
        assert s == self.frame_stride, (s, self.frame_stride)
        assert self.action_mask.shape == (f, s)

    @property
    def num_frames(self) -> int:
        return self.frames.shape[0]

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(
            path,
            frames=self.frames,
            actions=self.actions.astype(np.float32),
            action_mask=self.action_mask,
            suite=self.suite,
            task_id=self.task_id,
            language=self.language,
            source=self.source,
            frame_stride=self.frame_stride,
            traj_id=self.traj_id,
            meta=json.dumps(self.meta),
        )

    @classmethod
    def load(cls, path: str | Path, load_frames: bool = True) -> "Trajectory":
        with np.load(path, allow_pickle=False) as z:
            actions = z["actions"]
            frames = z["frames"] if load_frames else np.zeros((actions.shape[0], 1, 1, 3), np.uint8)
            return cls(
                frames=frames,
                actions=actions,
                action_mask=z["action_mask"],
                suite=str(z["suite"]),
                task_id=int(z["task_id"]),
                language=str(z["language"]),
                source=str(z["source"]),
                frame_stride=int(z["frame_stride"]),
                traj_id=str(z["traj_id"]),
                meta=json.loads(str(z["meta"])),
            )


def from_control_rate(
    frames: np.ndarray,
    actions: np.ndarray,
    stride: int,
    **kw,
) -> Trajectory:
    """Build a trajectory with frame stride ``stride`` from per-step frames and actions.

    ``frames`` and ``actions`` are aligned at the control rate: (T, H, W, 3) and (T, 7).
    Frame k of the result is control step k * stride.
    """
    t = actions.shape[0]
    assert frames.shape[0] == t
    n = -(-t // stride)  # ceil
    padded = np.tile(PAD_ACTION, (n * stride, 1))
    padded[:t] = actions
    mask = np.zeros(n * stride, dtype=bool)
    mask[:t] = True
    return Trajectory(
        frames=frames[::stride][:n],
        actions=padded.reshape(n, stride, ACTION_DIM),
        action_mask=mask.reshape(n, stride),
        frame_stride=stride,
        **kw,
    )


def restride(traj: Trajectory, stride: int) -> Trajectory:
    """Subsample a stride-1 trajectory to a coarser stride (for matched comparisons)."""
    if stride == traj.frame_stride:
        return traj
    assert traj.frame_stride == 1, "can only restride from stride 1"
    t = int(traj.action_mask[:, 0].sum())
    out = from_control_rate(
        traj.frames[:t],
        traj.actions[:t, 0],
        stride,
        suite=traj.suite,
        task_id=traj.task_id,
        language=traj.language,
        source=traj.source,
        traj_id=traj.traj_id,
        meta=dict(traj.meta),
    )
    return out


def action_chunk(traj: Trajectory, frame_idx: int, horizon: int) -> tuple[np.ndarray, np.ndarray]:
    """Return the next ``horizon`` control actions starting at frame ``frame_idx``.

    Padded past the episode end with ``PAD_ACTION``; the mask marks real actions.
    """
    flat = traj.actions[frame_idx:].reshape(-1, ACTION_DIM)[:horizon]
    m = traj.action_mask[frame_idx:].reshape(-1)[:horizon]
    if flat.shape[0] < horizon:
        k = horizon - flat.shape[0]
        flat = np.concatenate([flat, np.tile(PAD_ACTION, (k, 1))])
        m = np.concatenate([m, np.zeros(k, dtype=bool)])
    return flat, m
