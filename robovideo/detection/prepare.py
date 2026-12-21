"""Turn a merged manifest into standardized, identically encoded detector inputs.

For each clip (real or generated):
  1. generated clips are first resized to their real twin's native resolution,
     so resolution and sharpness cannot give the label away;
  2. resample to --fps, drop the shared conditioning frame, keep --num_frames;
  3. resize + center crop to --size;
  4. encode with one fixed H.264 setting (optionally a degraded one), decode back,
     and store uint8 frames in <out>/<clip_id>.npy.

Writes <out>/index.jsonl with clip_id, label (1 = generated), generator, source, pair_key, split.

Degraded copies for robustness tests:
    --crf 35            stronger compression
    --downscale 0.5     downscale then upscale before encoding
"""
from __future__ import annotations

import argparse
import hashlib
import json
import tempfile
from pathlib import Path

import numpy as np
from tqdm import tqdm

from robovideo.data.manifest import read_manifest, resolve_path
from robovideo.data.video_io import read_video, resize_center_crop, standardize, write_video


def split_of(pair_key: str, val: float = 0.1, test: float = 0.2) -> str:
    """Hash split on the real clip id: a real clip and all its generated twins share a split."""
    u = int(hashlib.md5(pair_key.encode()).hexdigest()[:8], 16) / 0xFFFFFFFF
    return "test" if u < test else ("val" if u < test + val else "train")


def degrade(frames: np.ndarray, downscale: float) -> np.ndarray:
    if downscale >= 1.0:
        return frames
    h, w = frames.shape[1:3]
    small = [resize_center_crop(f, max(8, int(h * downscale)), max(8, int(w * downscale))) for f in frames]
    return np.stack([resize_center_crop(f, h, w) for f in small])


def encode_roundtrip(frames: np.ndarray, fps: float, crf: int) -> np.ndarray:
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "c.mp4"
        write_video(p, frames, fps=fps, crf=crf)
        out = read_video(p)
    return out[: len(frames)]


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--manifest", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--fps", type=float, default=5.0)
    p.add_argument("--num_frames", type=int, default=16)
    p.add_argument("--size", type=int, default=224)
    p.add_argument("--crf", type=int, default=23)
    p.add_argument("--downscale", type=float, default=1.0)
    p.add_argument("--splits", nargs="+", default=["train", "val", "test"], help="only prepare these splits")
    a = p.parse_args()

    recs = read_manifest(a.manifest)
    native = {r.clip_id: tuple(r.resolution) for r in recs if r.is_real and r.resolution}
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    index, skipped = [], 0
    for r in tqdm(recs, desc="prepare"):
        split = split_of(r.pair_key)
        if split not in a.splits:
            continue
        dst = out / f"{r.clip_id}.npy"
        if not dst.exists():
            try:
                frames = read_video(resolve_path(a.manifest, r.path))
                if not r.is_real and r.pair_id in native:
                    h, w = native[r.pair_id]
                    frames = np.stack([resize_center_crop(f, h, w) for f in frames])
                fps = r.fps or 5.0
                frames = standardize(frames, fps, a.fps, a.num_frames, a.size, a.size, skip_first=1)
                frames = encode_roundtrip(degrade(frames, a.downscale), a.fps, a.crf)
                if len(frames) < a.num_frames:
                    raise ValueError("decoder returned too few frames")
            except (ValueError, OSError) as e:
                skipped += 1
                print(f"skip {r.clip_id}: {e}")
                continue
            np.save(dst, frames)
        index.append({"clip_id": r.clip_id, "label": int(not r.is_real), "generator": r.generator or "real",
                      "source": r.source, "pair_key": r.pair_key, "split": split})
    with open(out / "index.jsonl", "w") as f:
        for row in index:
            f.write(json.dumps(row) + "\n")
    json.dump(vars(a), open(out / "prepare_args.json", "w"), indent=2)
    print(f"prepared {len(index)} clips into {out} (skipped {skipped})")


if __name__ == "__main__":
    main()
