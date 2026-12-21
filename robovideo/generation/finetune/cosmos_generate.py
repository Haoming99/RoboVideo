"""Generate paired LIBERO clips with a LoRA-fine-tuned Cosmos-Predict2.5 checkpoint.

Uses the official cosmos-predict2.5 inference script (the LoRA checkpoint it writes is in
its own format), then post-processes the outputs into the shared manifest: resized to the
policy resolution, one row per clip, ``pair_id`` pointing to the real clip whose first
frame and instruction were used, and the real row's ``extras`` (HDF5 path, demo key)
copied so the simulator replay can start from the same state.

Plan + run one shard (one GPU)::

    python -m robovideo.generation.finetune.cosmos_generate \
        --real_manifest data/libero/libero_spatial/manifest_real.jsonl \
        --out_dir data/gen/cosmos_lora/libero_spatial \
        --cosmos_repo ~/cosmos-predict2.5 --checkpoint runs/cosmos/.../model_ema_bf16.pt \
        --samples_per_frame 4 --shard 0 --num_shards 3

When all shards finish, ``--merge`` writes ``manifest.jsonl`` for the IDM labeller.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

from robovideo.sim.video_io import read_mp4, resize_frames, write_mp4

GENERATOR_LORA = "cosmos-predict2.5-2b-libero-lora"
GENERATOR_BASE = "cosmos-predict2.5-2b-zeroshot"


def plan(rows: list[dict], samples_per_frame: int, base_seed: int) -> list[dict]:
    jobs = []
    for r in rows:
        for k in range(samples_per_frame):
            seed = base_seed + k
            name = f"{r['clip_id'].replace('/', '__')}__s{seed}"
            jobs.append({"real": r, "seed": seed, "name": name})
    return jobs


def run_shard(a, jobs: list[dict]):
    gen_name = GENERATOR_LORA if a.checkpoint else GENERATOR_BASE
    out = Path(a.out_dir)
    raw = out / "raw"
    raw.mkdir(parents=True, exist_ok=True)
    todo = [j for j in jobs if not (raw / f"{j['name']}.mp4").exists()]
    if todo:
        spec = out / f"cosmos_inputs_shard{a.shard}.jsonl"
        with open(spec, "w") as f:
            for j in todo:
                r = j["real"]
                f.write(json.dumps({
                    "inference_type": "image2world",
                    "name": j["name"],
                    "prompt": r["extras"]["prompt"],
                    "input_path": str((Path(a.real_manifest).parent / r["first_frame"]).resolve()),
                    "seed": j["seed"],
                    "guidance": a.guidance,
                    "num_output_frames": a.num_frames,
                    "resolution": f"{a.height},{a.width}",
                }) + "\n")
        cmd = [a.cosmos_python, "examples/inference.py", "-i", str(spec.resolve()), "-o", str(raw.resolve()),
               "--disable-guardrails"]
        if a.checkpoint:  # LoRA-fine-tuned model; without it, the zero-shot base model is used
            cmd += ["--checkpoint-path", str(Path(a.checkpoint).resolve()), "--experiment", a.experiment]
        if a.enable_autoregressive:
            cmd.append("--enable-autoregressive")
        print(" ".join(cmd))
        subprocess.run(cmd, cwd=os.path.expanduser(a.cosmos_repo), check=True)

    rows = []
    for j in jobs:
        src = raw / f"{j['name']}.mp4"
        if not src.exists():
            print(f"missing output {src}", file=sys.stderr)
            continue
        dst = out / "clips" / f"{j['name']}.mp4"
        if not dst.exists():
            frames = resize_frames(read_mp4(src), a.out_resolution)
            write_mp4(dst, frames, fps=j["real"]["fps"])
        else:
            frames = read_mp4(dst)
        r = j["real"]
        rows.append({
            **r,
            "clip_id": f"{r['clip_id']}/{gen_name}/s{j['seed']}",
            "is_real": False,
            "generator": gen_name,
            "pair_id": r["clip_id"],
            "path": str(dst.relative_to(out)),
            "first_frame": str((Path(a.real_manifest).parent / r["first_frame"]).resolve()),
            "num_frames": len(frames),
            "resolution": [a.out_resolution, a.out_resolution],
            "seed": j["seed"],
            "generator_checkpoint": str(a.checkpoint) if a.checkpoint else "nvidia/Cosmos-Predict2.5-2B",
            "extras": {**(r.get("extras") or {}), "gen_resolution": [a.height, a.width], "guidance": a.guidance},
        })
    with open(out / f"manifest_shard{a.shard}.jsonl", "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    print(f"shard {a.shard}: {len(rows)} clips")


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--real_manifest", required=True)
    p.add_argument("--out_dir", required=True)
    p.add_argument("--cosmos_repo", default="~/cosmos-predict2.5")
    p.add_argument("--cosmos_python", default=os.environ.get("COSMOS_PYTHON", sys.executable),
                   help="python of the cosmos-predict2.5 environment (default: $COSMOS_PYTHON)")
    p.add_argument("--checkpoint", default=None, help="converted LoRA checkpoint; omit for the zero-shot base model")
    p.add_argument("--experiment", default="predict2_lora_training_2b_libero")
    p.add_argument("--task_ids", type=int, nargs="*", default=None)
    p.add_argument("--frames_per_task", type=int, default=None,
                   help="use the first N real first-frames per task (default: all in the manifest)")
    p.add_argument("--samples_per_frame", type=int, default=4)
    p.add_argument("--seed", type=int, default=1000)
    p.add_argument("--num_frames", type=int, default=93)
    p.add_argument("--enable_autoregressive", action="store_true")
    p.add_argument("--height", type=int, default=480)
    p.add_argument("--width", type=int, default=480)
    p.add_argument("--out_resolution", type=int, default=128)
    p.add_argument("--guidance", type=float, default=7.0)
    p.add_argument("--shard", type=int, default=0)
    p.add_argument("--num_shards", type=int, default=1)
    p.add_argument("--merge", action="store_true", help="merge shard manifests and exit")
    a = p.parse_args(argv)

    out = Path(a.out_dir)
    if a.merge:
        rows = [l for f in sorted(out.glob("manifest_shard*.jsonl")) for l in open(f) if l.strip()]
        (out / "manifest.jsonl").write_text("".join(rows))
        print(f"merged {len(rows)} rows into {out / 'manifest.jsonl'}")
        return

    real = [json.loads(l) for l in open(a.real_manifest) if l.strip()]
    if a.task_ids is not None:
        real = [r for r in real if r["task_id"] in set(a.task_ids)]
    if a.frames_per_task is not None:
        by_task: dict[int, list] = {}
        for r in real:
            by_task.setdefault(r["task_id"], []).append(r)
        real = [r for t in sorted(by_task) for r in by_task[t][: a.frames_per_task]]
    jobs = plan(real, a.samples_per_frame, a.seed)[a.shard:: a.num_shards]
    run_shard(a, jobs)


if __name__ == "__main__":
    main()
