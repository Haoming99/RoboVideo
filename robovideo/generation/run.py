"""Generate paired videos for every real clip in a manifest.

Each generated clip is conditioned on the real clip's first frame and
instruction, so real/generated pairs share scene, robot and task.

One process per GPU:
    for i in 0 1 2; do
      CUDA_VISIBLE_DEVICES=$i python -m robovideo.generation.run \
        --manifest datasets/pilot/real.jsonl --generator wan2.2-ti2v-5b \
        --shard $i --num_shards 3 &
    done

Outputs go next to the manifest:
    <dir>/gen/<generator>/<clip_id>.mp4
    <dir>/gen/<generator>/shard<i>.jsonl     (merge with python -m robovideo.data.merge)
Re-running skips clips whose video already exists.
"""
from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
from PIL import Image
from tqdm import tqdm

from robovideo.data.manifest import ClipRecord, read_manifest, resolve_path, shard, write_manifest
from robovideo.data.video_io import read_video, resize_center_crop, write_video
from robovideo.generation.base import GenRequest
from robovideo.generation.prompts import build_prompt
from robovideo.generation.registry import DEFAULTS, get_generator_cls


def aspect_size(src_hw: tuple[int, int], height: int, multiple: int = 32) -> tuple[int, int]:
    """Keep the source aspect ratio at the model's height, rounded to ``multiple``."""
    h, w = src_hw
    width = int(round(height * w / h / multiple)) * multiple
    return height, max(multiple, width)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--manifest", required=True, help="manifest with real clips (is_real=True rows are used)")
    p.add_argument("--generator", required=True, choices=sorted(DEFAULTS))
    p.add_argument("--out_dir", default="", help="default: <manifest dir>/gen/<generator>")
    p.add_argument("--shard", type=int, default=0)
    p.add_argument("--num_shards", type=int, default=1)
    p.add_argument("--limit", type=int, default=0, help="only the first N real clips (after sharding)")
    p.add_argument("--height", type=int, default=0, help="default: model default; width follows the source aspect")
    p.add_argument("--width", type=int, default=0, help="force a width instead of following the aspect ratio")
    p.add_argument("--num_frames", type=int, default=0, help="default: model default")
    p.add_argument("--fps", type=float, default=0, help="fps written to the mp4; default: model native fps")
    p.add_argument("--seeds", type=int, nargs="+", default=[0], help="one generated clip per seed")
    p.add_argument("--checkpoint", default="", help="fine-tuned model dir or hub id")
    p.add_argument("--lora", default="", help="LoRA weights to load on top")
    p.add_argument("--steps", type=int, default=None, help="num_inference_steps override")
    p.add_argument("--guidance", type=float, default=None, help="guidance_scale override")
    p.add_argument("--init_video", action="store_true", help="SDEdit: start from the real clip instead of noise")
    p.add_argument("--strength", type=float, default=None, help="SDEdit noise strength in (0, 1]")
    p.add_argument("--tag", default="", help="suffix for the generator name, e.g. a LoRA name")
    a = p.parse_args()

    manifest = Path(a.manifest)
    reals = [r for r in read_manifest(manifest) if r.is_real]
    todo = shard(reals, a.shard, a.num_shards)
    if a.limit:
        todo = todo[: a.limit]

    gname = a.generator + (f"-{a.tag}" if a.tag else "")
    out_dir = Path(a.out_dir) if a.out_dir else manifest.parent / "gen" / gname
    out_dir.mkdir(parents=True, exist_ok=True)
    shard_manifest = out_dir / f"shard{a.shard}.jsonl"
    done = {r.clip_id for r in read_manifest(shard_manifest)} if shard_manifest.exists() else set()

    d_h, _, d_t = DEFAULTS[a.generator]
    height, num_frames = a.height or d_h, a.num_frames or d_t
    gen = get_generator_cls(a.generator)(
        checkpoint=a.checkpoint, lora=a.lora, num_inference_steps=a.steps, guidance_scale=a.guidance,
    )
    fps = a.fps or gen.native_fps
    timing = []

    for real in tqdm(todo, desc=f"{gname} shard {a.shard}/{a.num_shards}"):
        first = np.asarray(Image.open(resolve_path(manifest, real.first_frame)).convert("RGB"))
        h, w = (height, a.width) if a.width else aspect_size(first.shape[:2], height)
        cond = resize_center_crop(first, h, w)
        prompt = build_prompt(real.instruction, real.source)
        first_rel = os.path.relpath(resolve_path(manifest, real.first_frame).resolve(), out_dir.resolve())
        init_video = None
        if a.init_video:
            init_video = np.stack([resize_center_crop(f, h, w) for f in read_video(resolve_path(manifest, real.path))])
        for seed in a.seeds:
            clip_id = f"{real.clip_id}__{gname}__s{seed}"
            if clip_id in done:
                continue
            t0 = time.time()
            frames = gen.generate(GenRequest(
                first_frame=cond, prompt=prompt, num_frames=num_frames, height=h, width=w, seed=seed,
                init_video=init_video, strength=a.strength,
            ))
            dt = time.time() - t0
            timing.append(dt)
            # Paths in the shard manifest are relative to the shard manifest itself.
            write_video(out_dir / f"{clip_id}.mp4", frames, fps=fps)
            write_manifest(shard_manifest, [ClipRecord(
                clip_id=clip_id, source=real.source, is_real=False, path=f"{clip_id}.mp4",
                instruction=real.instruction, first_frame=first_rel, fps=fps,
                num_frames=len(frames), resolution=list(frames.shape[1:3]), generator=gname,
                generator_checkpoint=a.checkpoint or a.lora, pair_id=real.clip_id, seed=seed,
                suite=real.suite, task_id=real.task_id,
                # Real row's extras are carried over (e.g. LIBERO hdf5 path / demo key for sim replay).
                extras={**real.extras, "prompt": prompt, "gen_seconds": round(dt, 1),
                        "strength": a.strength if a.init_video else None},
            )], append=True)

    if timing:
        stats = {"generator": gname, "clips": len(timing), "mean_s": float(np.mean(timing)),
                 "median_s": float(np.median(timing)), "height": height, "num_frames": num_frames}
        print(json.dumps(stats))
        with open(out_dir / f"timing_shard{a.shard}.json", "w") as f:
            json.dump(stats, f)


if __name__ == "__main__":
    main()
