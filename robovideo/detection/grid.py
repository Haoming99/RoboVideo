"""Side-by-side video for showing real clips next to their generated twins.

    python -m robovideo.detection.grid --manifest datasets/pilot/all.jsonl --n 6 --out docs/pilot_grid.mp4

Each row is one real clip followed by its generated twins (one column per generator),
all resampled to the same fps and cell size. Column titles are burned in.
"""
from __future__ import annotations

import argparse
import random
from collections import defaultdict

import numpy as np
from PIL import Image, ImageDraw

from robovideo.data.manifest import read_manifest, resolve_path
from robovideo.data.video_io import read_video, resize_center_crop, temporal_resample, write_video


def _label(frame: np.ndarray, text: str) -> np.ndarray:
    img = Image.fromarray(frame)
    d = ImageDraw.Draw(img)
    d.rectangle([0, 0, 8 + 7 * len(text), 18], fill=(0, 0, 0))
    d.text((4, 3), text, fill=(255, 255, 255))
    return np.asarray(img)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--manifest", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--n", type=int, default=6, help="rows (real clips)")
    p.add_argument("--fps", type=float, default=8.0)
    p.add_argument("--seconds", type=float, default=4.0)
    p.add_argument("--cell", type=int, nargs=2, default=[180, 240], metavar=("H", "W"))
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--blind", action="store_true", help="shuffle columns and hide labels (for a human quiz)")
    a = p.parse_args()

    recs = read_manifest(a.manifest)
    twins = defaultdict(dict)
    for r in recs:
        if not r.is_real and r.pair_id:
            twins[r.pair_id].setdefault(r.generator, r)
    gens = sorted({g for t in twins.values() for g in t})
    reals = [r for r in recs if r.is_real and all(g in twins[r.clip_id] for g in gens)]
    random.Random(a.seed).shuffle(reals)
    reals = reals[: a.n]
    if not reals:
        raise SystemExit("no real clip has a twin from every generator")

    T, (h, w) = int(a.seconds * a.fps), a.cell
    rows, key = [], []
    for real in reals:
        cells = [("real", real)] + [(g, twins[real.clip_id][g]) for g in gens]
        if a.blind:
            random.Random(real.clip_id).shuffle(cells)
            key.append(f"{real.clip_id}: " + ", ".join(n for n, _ in cells))
        vids = []
        for name, r in cells:
            v = temporal_resample(read_video(resolve_path(a.manifest, r.path)), r.fps or a.fps, a.fps)
            v = np.concatenate([v, np.repeat(v[-1:], max(0, T - len(v)), 0)])[:T]
            v = np.stack([resize_center_crop(f, h, w) for f in v])
            if not a.blind:
                v = np.stack([_label(f, name) for f in v])
            vids.append(v)
        rows.append(np.concatenate(vids, axis=2))
    write_video(a.out, np.concatenate(rows, axis=1), fps=a.fps)
    if a.blind:
        with open(a.out + ".key.txt", "w") as f:
            f.write("\n".join(key) + "\n")
    print(f"wrote {a.out}: {len(reals)} rows x {1 + len(gens)} columns ({', '.join(['real'] + gens)})")


if __name__ == "__main__":
    main()
