"""Synthetic LIBERO-like trajectories for tests: a square moves by the action's x/y."""

import numpy as np

from robovideo.policy.trajstore import from_control_rate


def fake_episode(seed: int, t: int = 40, size: int = 32):
    rng = np.random.default_rng(seed)
    actions = np.zeros((t, 7), np.float32)
    actions[:, :2] = rng.uniform(-1, 1, (t, 2))
    actions[:, 6] = np.where(np.arange(t) < t // 2, -1, 1)
    pos = np.array([size / 2, size / 2])
    frames = np.zeros((t, size, size, 3), np.uint8)
    for i in range(t):
        y, x = np.clip(pos, 2, size - 3).astype(int)
        frames[i, y - 2:y + 3, x - 2:x + 3] = 255
        frames[i, ..., 1] = 60 if actions[i, 6] > 0 else 0
        pos = pos + actions[i, :2]
    return frames, actions


def write_fake_trajs(root, suite="libero_spatial", tasks=2, demos=5, stride=1, source="real"):
    paths = []
    for task in range(tasks):
        for d in range(demos):
            f, a = fake_episode(task * 100 + d)
            tr = from_control_rate(f, a, stride, suite=suite, task_id=task, language=f"task {task}",
                                   source=source, traj_id=f"{suite}/{task:02d}_demo_{d}",
                                   meta={"hdf5": "x.hdf5", "demo_key": f"demo_{d}"})
            p = root / f"{task:02d}_demo_{d}.npz"
            tr.save(p)
            paths.append(p)
    return paths
