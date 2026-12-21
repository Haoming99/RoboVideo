"""Evaluate a policy checkpoint in LIBERO.

Standard protocol: for each task, run one episode from each of the suite's fixed initial
states (50 per task), wait ``NUM_WAIT_STEPS`` with a no-op so objects settle, then act for
up to ``MAX_STEPS[suite]`` steps. Success is LIBERO's own task predicate.

    MUJOCO_GL=egl python -m robovideo.policy.eval_libero --ckpt runs/policy/real10/seed0/policy.pt
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
from pathlib import Path

import numpy as np


def _run_task(args) -> dict:
    ckpt, suite, task_id, n_episodes, device, save_videos, out_dir, seed = args
    os.environ.setdefault("MUJOCO_GL", "egl")
    import torch

    from robovideo.policy.train_policy import load_policy
    from robovideo.sim import libero_utils as lu
    from robovideo.sim.video_io import write_mp4

    policy, task_index, _ = load_policy(ckpt, device)
    task = lu.list_tasks(suite)[task_id]
    init_states = lu.load_init_states(suite, task_id)
    tidx = torch.tensor([task_index[f"{suite}/{task_id}"]], device=device)
    res = policy.cfg.image_size
    env = lu.make_env(task, resolution=res, seed=seed)
    gen = torch.Generator(device=device).manual_seed(seed * 1000 + task_id)
    successes, lengths = [], []
    for ep in range(min(n_episodes, len(init_states))):
        env.reset()
        obs = env.set_init_state(init_states[ep])
        for _ in range(lu.NUM_WAIT_STEPS):
            obs, _, _, _ = env.step(lu.DUMMY_ACTION)
        frames, done, t = [], False, 0
        while t < lu.MAX_STEPS[suite] and not done:
            img = lu.obs_frame(obs)
            frames.append(img)
            chunk = policy.sample(torch.from_numpy(img)[None].to(device), tidx, generator=gen)[0].cpu().numpy()
            for a in chunk[: policy.cfg.n_action_steps]:
                a = a.copy()
                a[6] = 1.0 if a[6] > 0 else -1.0
                obs, _, done, _ = env.step(a)
                t += 1
                if done or t >= lu.MAX_STEPS[suite]:
                    break
        ok = bool(done)
        successes.append(ok)
        lengths.append(t)
        if save_videos and ep < save_videos:
            write_mp4(Path(out_dir) / "videos" / f"task{task_id:02d}_ep{ep:02d}_{'ok' if ok else 'fail'}.mp4",
                      np.stack(frames), fps=20 / policy.cfg.n_action_steps)
    env.close()
    return {"task_id": task_id, "language": task.language, "success": float(np.mean(successes)),
            "episodes": len(successes), "mean_len": float(np.mean(lengths))}


def evaluate_checkpoint(ckpt, suite: str | None = None, task_ids=None, n_episodes: int = 50,
                        workers: int | None = None, devices=None, save_videos: int = 2,
                        out_dir=None, seed: int = 0) -> dict:
    import torch

    from robovideo.policy.train_policy import load_policy

    _, task_index, cfg = load_policy(ckpt, "cpu")
    suite = suite or cfg["suite"]
    task_ids = task_ids if task_ids is not None else list(range(cfg["num_tasks"]))
    out_dir = Path(out_dir or Path(ckpt).parent / f"eval_{suite}")
    out_dir.mkdir(parents=True, exist_ok=True)
    if devices is None:
        n = torch.cuda.device_count()
        devices = [f"cuda:{i}" for i in range(n)] or ["cpu"]
    jobs = [(str(ckpt), suite, tid, n_episodes, devices[i % len(devices)], save_videos, str(out_dir), seed)
            for i, tid in enumerate(task_ids)]
    workers = workers or min(len(jobs), os.cpu_count() or 1)
    with mp.get_context("spawn").Pool(workers) as pool:
        per_task = pool.map(_run_task, jobs)
    result = {"ckpt": str(ckpt), "suite": suite, "n_episodes": n_episodes,
              "success": float(np.mean([r["success"] for r in per_task])), "per_task": per_task}
    (out_dir / "results.json").write_text(json.dumps(result, indent=2))
    print(f"{suite}: mean success {result['success']:.3f}  ({out_dir / 'results.json'})")
    return result


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--ckpt", required=True)
    p.add_argument("--suite", default=None)
    p.add_argument("--task_ids", type=int, nargs="*", default=None)
    p.add_argument("--n_episodes", type=int, default=50)
    p.add_argument("--workers", type=int, default=None)
    p.add_argument("--save_videos", type=int, default=2, help="videos saved per task")
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args(argv)
    evaluate_checkpoint(a.ckpt, a.suite, a.task_ids, a.n_episodes, a.workers, save_videos=a.save_videos, seed=a.seed)


if __name__ == "__main__":
    main()
