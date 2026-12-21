"""Replay pseudo-labelled trajectories in the LIBERO simulator.

For every generated clip labelled by the IDM, start the simulator from the exact MuJoCo
state of the real demo the clip was generated from (same first frame), execute the IDM
actions, and record:

- whether the task succeeds (physical consistency of the video plus label quality),
- the pixel error between the replayed frames and the generated frames,
- a new trajectory (``source=gen_replay``) whose frames come from the simulator, so its
  video and actions agree exactly.

    MUJOCO_GL=egl python -m robovideo.sim.replay \
        --traj_glob 'data/.../traj/gen_idm/*.npz' --out_dir data/.../traj/gen_replay \
        --metrics data/.../replay_metrics.jsonl --workers 16
"""

from __future__ import annotations

import argparse
import glob
import json
import multiprocessing as mp
import os
from pathlib import Path

import numpy as np


def initial_state(hdf5: str, demo_key: str) -> np.ndarray:
    import h5py

    with h5py.File(hdf5, "r") as f:
        return f["data"][demo_key]["states"][0]


def replay_one(args) -> dict:
    path, out_dir, stop_at_success = args
    os.environ.setdefault("MUJOCO_GL", "egl")
    from robovideo.policy.trajstore import PAD_ACTION, Trajectory
    from robovideo.sim import libero_utils as lu

    t = Trajectory.load(path)
    task = lu.list_tasks(t.suite)[t.task_id]
    res = t.frames.shape[1]
    env = lu.make_env(task, resolution=res)
    env.reset()
    obs = env.set_init_state(initial_state(t.meta["hdf5"], t.meta["demo_key"]))
    frames = [lu.obs_frame(obs)]
    acts, mask = [], []
    success_step, step = None, 0
    n_valid = int(t.action_mask[:, 0].sum())
    for k in range(n_valid):
        row = t.actions[k]
        acts.append(row)
        mask.append(t.action_mask[k])
        for a in row[t.action_mask[k]]:
            obs, _, done, _ = env.step(a)
            step += 1
            if done and success_step is None:
                success_step = step
        frames.append(lu.obs_frame(obs))
        if stop_at_success and success_step is not None:
            break
    env.close()

    frames = np.stack(frames)
    s = t.frame_stride
    acts.append(np.tile(PAD_ACTION, (s, 1)))
    mask.append(np.zeros(s, dtype=bool))
    n = min(len(frames), t.num_frames)
    mse = float(np.mean((frames[:n].astype(np.float32) - t.frames[:n].astype(np.float32)) ** 2))
    mse_last = float(np.mean((frames[n - 1].astype(np.float32) - t.frames[n - 1].astype(np.float32)) ** 2))
    meta = {**t.meta, "replayed_from": str(path), "replay_success": success_step is not None}
    Trajectory(frames=frames, actions=np.stack(acts), action_mask=np.stack(mask), suite=t.suite,
               task_id=t.task_id, language=t.language, source="gen_replay", frame_stride=s,
               traj_id=t.traj_id, meta=meta).save(Path(out_dir) / Path(path).name)
    return {"traj": str(path), "traj_id": t.traj_id, "pair_id": t.meta.get("pair_id"), "task_id": t.task_id,
            "success": success_step is not None, "success_step": success_step, "pixel_mse": mse,
            "pixel_mse_last_frame": mse_last}


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--traj_glob", required=True)
    p.add_argument("--out_dir", required=True)
    p.add_argument("--metrics", required=True, help="output JSONL, one row per trajectory")
    p.add_argument("--workers", type=int, default=os.cpu_count())
    p.add_argument("--keep_after_success", action="store_true",
                   help="keep replaying after the task succeeds (default: stop at success)")
    a = p.parse_args(argv)
    files = sorted(glob.glob(a.traj_glob))
    jobs = [(f, a.out_dir, not a.keep_after_success) for f in files]
    Path(a.metrics).parent.mkdir(parents=True, exist_ok=True)
    with mp.get_context("spawn").Pool(a.workers) as pool, open(a.metrics, "w") as out:
        rows = []
        for r in pool.imap_unordered(replay_one, jobs):
            out.write(json.dumps(r) + "\n")
            rows.append(r)
    print(f"replayed {len(rows)}: success rate {np.mean([r['success'] for r in rows]):.3f}")


if __name__ == "__main__":
    main()
