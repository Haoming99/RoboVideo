"""Export LIBERO demos into the three formats the pilot needs.

1. Trajectories (``.npz``, see ``robovideo.policy.trajstore``) for IDM and policy training.
2. A Cosmos-Predict2.5 post-training folder (``videos/*.mp4`` + ``metas/*.txt``).
3. Manifest rows for the real clips, each with a first frame and instruction, which the
   shared generation CLI turns into paired generated clips.

Example::

    python -m robovideo.sim.export_libero --suite libero_spatial \
        --out_dir data/libero/libero_spatial --max_demos 50 \
        --cosmos_dir data/cosmos_libero/train --video_stride 2
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from tqdm import tqdm

from robovideo.policy.trajstore import from_control_rate
from robovideo.sim import libero_utils as lu
from robovideo.sim.prompts import libero_prompt
from robovideo.sim.video_io import write_mp4, write_png

CONTROL_HZ = 20


def rerender(task: lu.TaskInfo, states: np.ndarray, resolution: int) -> np.ndarray:
    """Re-render a demo at a new resolution by restoring each saved MuJoCo state."""
    env = lu.make_env(task, resolution=resolution)
    try:
        env.reset()
        frames = [lu.obs_frame(env.set_init_state(s)) for s in states]
    finally:
        env.close()
    return np.stack(frames)


def manifest_row(task: lu.TaskInfo, demo_key: str, clip_path: Path, first_frame: Path,
                 num_frames: int, resolution: int, video_stride: int, split: str) -> dict:
    """One real-clip row in the shared manifest format (robovideo/data/manifest.py).

    Paths are relative to the manifest file, which lives in ``--out_dir``. LIBERO-only
    fields (HDF5 path, demo key, prompt) go in ``extras``."""
    clip_id = f"libero/{task.suite}/{task.task_id:02d}/{demo_key}"
    return {
        "clip_id": clip_id,
        "source": "libero",
        "is_real": True,
        "generator": None,
        "pair_id": clip_id,
        "split": split,
        "suite": task.suite,
        "task_id": task.task_id,
        "instruction": task.language,
        "first_frame": str(first_frame),
        "path": str(clip_path),
        "fps": CONTROL_HZ / video_stride,
        "frame_stride": video_stride,
        "num_frames": num_frames,
        "resolution": [resolution, resolution],
        "seed": None,
        "generator_checkpoint": None,
        "extras": {"hdf5": task.demo_file, "demo_key": demo_key, "prompt": libero_prompt(task.language)},
    }


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--suite", required=True, choices=sorted(lu.MAX_STEPS))
    p.add_argument("--out_dir", required=True, help="where trajectories, clips and the manifest go")
    p.add_argument("--dataset_root", default=None, help="LIBERO datasets folder (default: LIBERO config)")
    p.add_argument("--task_ids", type=int, nargs="*", default=None)
    p.add_argument("--max_demos", type=int, default=50)
    p.add_argument("--resolution", type=int, default=128, help="!=128 re-renders from saved states")
    p.add_argument("--video_stride", type=int, default=2, help="control steps per video frame")
    p.add_argument("--min_video_frames", type=int, default=93,
                   help="pad Cosmos training clips to at least this many frames")
    p.add_argument("--cosmos_dir", default=None, help="also write a Cosmos post-training folder here")
    p.add_argument("--cosmos_max_demos", type=int, default=None,
                   help="only the first N demos per task go to the Cosmos folder (default: all exported)")
    p.add_argument("--split", default="train")
    args = p.parse_args(argv)

    out = Path(args.out_dir)
    tasks = lu.list_tasks(args.suite, args.dataset_root)
    if args.task_ids is not None:
        tasks = [t for t in tasks if t.task_id in set(args.task_ids)]

    rows = []
    for task in tasks:
        demos = lu.iter_demos(task, args.max_demos)
        for demo_idx, demo in enumerate(tqdm(demos, desc=f"{args.suite} task {task.task_id}")):
            frames = demo.frames
            if args.resolution != frames.shape[1]:
                frames = rerender(task, demo.states, args.resolution)
            stem = f"{task.task_id:02d}_{demo.demo_key}"

            traj = from_control_rate(
                frames, demo.actions, stride=1, suite=task.suite, task_id=task.task_id,
                language=demo.language, source="real", traj_id=f"{task.suite}/{stem}",
                meta={"hdf5": task.demo_file, "demo_key": demo.demo_key},
            )
            traj.save(out / "traj" / "real" / f"{stem}.npz")

            clip = frames[:: args.video_stride]
            clip_path = out / "clips" / f"{stem}.mp4"
            write_mp4(clip_path, clip, fps=CONTROL_HZ / args.video_stride)
            first = out / "first_frames" / f"{stem}.png"
            write_png(first, frames[0])
            rows.append(manifest_row(task, demo.demo_key, clip_path.relative_to(out), first.relative_to(out), len(clip),
                                     args.resolution, args.video_stride, args.split))

            if args.cosmos_dir and (args.cosmos_max_demos is None or demo_idx < args.cosmos_max_demos):
                cd = Path(args.cosmos_dir)
                if len(clip) < args.min_video_frames:
                    pad = np.repeat(clip[-1:], args.min_video_frames - len(clip), axis=0)
                    clip = np.concatenate([clip, pad])
                name = f"{task.suite}_{stem}"
                write_mp4(cd / "videos" / f"{name}.mp4", clip, fps=CONTROL_HZ / args.video_stride)
                (cd / "metas").mkdir(parents=True, exist_ok=True)
                (cd / "metas" / f"{name}.txt").write_text(libero_prompt(demo.language))

    out.mkdir(parents=True, exist_ok=True)
    with open(out / "manifest_real.jsonl", "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    print(f"wrote {len(rows)} demos to {out}")


if __name__ == "__main__":
    main()
