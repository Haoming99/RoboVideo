"""Package real clips and their generated twins into a deliverable dataset.

    python -m robovideo.data.package --manifest datasets/build/all.jsonl --out release/robovideo_rvg_v0

Output layout:
    <out>/README.md              dataset card (counts, generators, how it was built)
    <out>/manifest.jsonl         one row per clip, all metadata, paths into raw/ and matched/
    <out>/raw/real/...           real clips at their native resolution and rate
    <out>/raw/gen/<generator>/   generated clips exactly as the model produced them
    <out>/first_frames/          conditioning frames
    <out>/matched/<blind_id>.mp4 every clip (real and generated) in one matched format, see below
    <out>/labels.jsonl           blind_id -> label, generator, source, pair key (keep away from a detector)
    <out>/stats.json             counts and generation timing
    <out>/SHA256SUMS

"matched" clips are what a detector (e.g. Gemini) should see. For each clip:
  - a generated clip is resized to its real twin's native resolution;
  - it is resampled to the real dataset's frame rate;
  - the first frame (identical in a real clip and its twins) is dropped;
  - it is trimmed to the same duration (--seconds);
  - everything is re-encoded with one fixed H.264 setting and has no audio;
  - the file name is an opaque id, so the name does not reveal the label.
This removes resolution, frame rate, length, encoder, file-name and first-frame shortcuts.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from tqdm import tqdm

from robovideo.data.manifest import ClipRecord, read_manifest, resolve_path, write_manifest
from robovideo.data.video_io import read_video, resize_center_crop, standardize, write_video


def blind_id(clip_id: str, salt: str) -> str:
    return hashlib.sha256(f"{salt}:{clip_id}".encode()).hexdigest()[:16]


def matched_frames(rec: ClipRecord, frames: np.ndarray, real: ClipRecord, seconds: float) -> np.ndarray:
    h, w = real.resolution
    fps = real.fps
    n = int(round(seconds * fps))
    if not rec.is_real:
        frames = np.stack([resize_center_crop(f, h, w) for f in frames])
    return standardize(frames, rec.fps or fps, fps, n, h, w, skip_first=1)


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _link_or_copy(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        return
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def package(manifest: str, out: str, seconds: float, crf: int, salt: str, require_all: bool) -> dict:
    recs = read_manifest(manifest)
    reals = {r.clip_id: r for r in recs if r.is_real}
    gens = [r for r in recs if not r.is_real]
    gen_names = sorted({g.generator for g in gens})
    twins = defaultdict(list)
    for g in gens:
        twins[g.pair_id].append(g)

    keep_real = set(reals)
    if require_all:
        keep_real = {cid for cid in reals if {g.generator for g in twins[cid]} >= set(gen_names)}
    out_p = Path(out)
    rows, labels, skipped = [], [], Counter()

    for rid in tqdm(sorted(keep_real), desc="package"):
        real = reals[rid]
        group = [real] + sorted(twins[rid], key=lambda g: (g.generator, g.seed or 0))
        try:
            mats = [matched_frames(r, read_video(resolve_path(manifest, r.path)), real, seconds) for r in group]
        except (ValueError, OSError) as e:
            skipped[type(e).__name__] += 1
            print(f"skip pair {rid}: {e}")
            continue
        for r, m in zip(group, mats):
            src = resolve_path(manifest, r.path)
            raw_rel = Path("raw") / ("real" if r.is_real else f"gen/{r.generator}") / f"{r.clip_id}.mp4"
            _link_or_copy(src, out_p / raw_rel)
            ff_src = resolve_path(manifest, r.first_frame) if r.first_frame else None
            ff_rel = Path("first_frames") / f"{rid}.png"
            if ff_src and ff_src.exists():
                _link_or_copy(ff_src, out_p / ff_rel)
            bid = blind_id(r.clip_id, salt)
            write_video(out_p / "matched" / f"{bid}.mp4", m, fps=real.fps, crf=crf)
            row = ClipRecord(**{**r.__dict__})
            row.path = str(raw_rel)
            row.first_frame = str(ff_rel)
            row.extras = {**r.extras, "blind_id": bid, "matched_path": f"matched/{bid}.mp4",
                          "matched_fps": real.fps, "matched_num_frames": len(m),
                          "matched_resolution": list(m.shape[1:3])}
            rows.append(row)
            labels.append({"blind_id": bid, "label": "real" if r.is_real else "generated",
                           "generator": r.generator or "real", "source": r.source, "pair_key": rid,
                           "clip_id": r.clip_id})

    write_manifest(out_p / "manifest.jsonl", rows)
    with open(out_p / "labels.jsonl", "w") as f:
        for lab in sorted(labels, key=lambda x: x["blind_id"]):
            f.write(json.dumps(lab) + "\n")

    gen_secs = defaultdict(list)
    for r in rows:
        if not r.is_real and r.extras.get("gen_seconds") is not None:
            gen_secs[r.generator].append(r.extras["gen_seconds"])
    stats = {
        "real_clips": sum(r.is_real for r in rows),
        "generated_clips": sum(not r.is_real for r in rows),
        "by_source": dict(Counter(r.source for r in rows if r.is_real)),
        "by_generator": dict(Counter(r.generator for r in rows if not r.is_real)),
        "skipped_pairs": dict(skipped),
        "matched_seconds": seconds,
        "gen_seconds_per_clip_median": {g: float(np.median(v)) for g, v in gen_secs.items()},
    }
    json.dump(stats, open(out_p / "stats.json", "w"), indent=2)
    (out_p / "README.md").write_text(dataset_card(stats, gen_names))

    files = sorted(p for p in out_p.rglob("*") if p.is_file() and p.name != "SHA256SUMS")
    with open(out_p / "SHA256SUMS", "w") as f:
        for p in tqdm(files, desc="checksums"):
            f.write(f"{sha256(p)}  {p.relative_to(out_p)}\n")
    return stats


def dataset_card(stats: dict, gen_names: list[str]) -> str:
    src = ", ".join(f"{k}: {v}" for k, v in sorted(stats["by_source"].items()))
    gen = ", ".join(f"{k}: {v}" for k, v in sorted(stats["by_generator"].items()))
    return f"""# RoboVideo real vs generated robot video dataset

Real robot clips paired with videos generated from the same first frame and instruction.

- Real clips: {stats['real_clips']} ({src})
- Generated clips: {stats['generated_clips']} ({gen})
- Generators: {', '.join(gen_names)}

## Files

| Path | Contents |
| --- | --- |
| `matched/` | Every clip in one matched format for detection: generated clips resized to their real twin's resolution and frame rate, conditioning frame dropped, {stats['matched_seconds']} s long, one H.264 setting, opaque file names |
| `labels.jsonl` | `blind_id` to label (`real` / `generated`), generator, source dataset, and `pair_key` (the real clip a group belongs to). Do not show this file to a detector |
| `manifest.jsonl` | Full metadata per clip: instruction, prompt, seed, fps, resolution, `pair_id`, paths into `raw/` and `matched/` |
| `raw/real/`, `raw/gen/<generator>/` | Clips as recorded or as generated, at native resolution and frame rate |
| `first_frames/` | The conditioning frame of each real clip |
| `stats.json`, `SHA256SUMS` | Counts, generation timing, checksums |

Real clips come from DROID and BridgeData V2 (Open X-Embodiment RLDS releases). Check those datasets'
licenses and the generators' licenses before redistributing.

When evaluating a detector, keep all clips of one `pair_key` in the same split.
"""


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--manifest", required=True, help="merged manifest with real and generated rows")
    p.add_argument("--out", required=True)
    p.add_argument("--seconds", type=float, default=4.0, help="duration of every matched clip")
    p.add_argument("--crf", type=int, default=18, help="H.264 quality of matched clips (lower = better)")
    p.add_argument("--salt", default="robovideo-v0", help="salt for opaque matched file names")
    p.add_argument("--keep_incomplete", action="store_true",
                   help="also keep real clips that lack a twin from some generator")
    a = p.parse_args()
    stats = package(a.manifest, a.out, a.seconds, a.crf, a.salt, require_all=not a.keep_incomplete)
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
