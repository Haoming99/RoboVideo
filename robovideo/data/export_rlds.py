"""Export real robot clips from Open X-Embodiment style RLDS datasets.

Streams episodes straight from the public GCS bucket (no full download), takes
the start of each episode from one camera, and writes:

    <out>/real/<clip_id>.mp4          real clip at the dataset's native rate
    <out>/real/<clip_id>_first.png    first frame (the generation condition)
    <out>/real.jsonl                  manifest rows (is_real=True)

Example:
    python -m robovideo.data.export_rlds --dataset droid --num_episodes 500 \
        --out datasets/pilot --min_seconds 4
"""
from __future__ import annotations

import argparse
import hashlib
from dataclasses import dataclass

import numpy as np
from tqdm import tqdm

from robovideo.data.manifest import ClipRecord, write_manifest
from robovideo.data.video_io import save_image, write_video


@dataclass(frozen=True)
class RLDSSpec:
    gcs_dir: str
    camera: str          # key under steps/observation
    fps: float           # control / recording rate of the dataset


SPECS: dict[str, RLDSSpec] = {
    # DROID: Franka, 15 Hz, 180x320 exterior cameras.
    "droid": RLDSSpec("gs://gresearch/robotics/droid/1.0.1", "exterior_image_1_left", 15.0),
    # BridgeData V2 (OXE version): WidowX, 5 Hz, 480x640.
    "bridge": RLDSSpec("gs://gresearch/robotics/bridge/0.1.0", "image", 5.0),
    # RT-1 / Fractal: Google robot, 3 Hz, 256x320.
    "fractal": RLDSSpec("gs://gresearch/robotics/fractal20220817_data/0.1.0", "image", 3.0),
}


def _decode_instruction(step: dict) -> str:
    for key in ("language_instruction", "natural_language_instruction"):
        for container in (step, step.get("observation", {})):
            if key in container:
                v = container[key]
                v = v.numpy() if hasattr(v, "numpy") else v
                return v.decode("utf-8").strip() if isinstance(v, bytes) else str(v).strip()
    return ""


def _episode_meta(ep: dict) -> dict:
    out = {}
    for k, v in (ep.get("episode_metadata") or {}).items():
        v = v.numpy() if hasattr(v, "numpy") else v
        if isinstance(v, bytes):
            v = v.decode("utf-8", "replace")
        elif isinstance(v, np.generic):
            v = v.item()
        if isinstance(v, (str, int, float, bool)):
            out[k] = v
    return out


def export(dataset: str, num_episodes: int, out: str, min_seconds: float, max_seconds: float,
           split: str = "train", seed: int = 0, data_dir: str = "") -> list[ClipRecord]:
    import tensorflow as tf
    import tensorflow_datasets as tfds

    tf.config.set_visible_devices([], "GPU")
    spec = SPECS[dataset]
    builder = tfds.builder_from_directory(data_dir or spec.gcs_dir)
    ds = builder.as_dataset(
        split=split, shuffle_files=True,
        read_config=tfds.ReadConfig(shuffle_seed=seed, interleave_cycle_length=4),
    )

    min_len, max_len = int(np.ceil(min_seconds * spec.fps)), int(np.floor(max_seconds * spec.fps))
    records: list[ClipRecord] = []
    skipped = {"no_instruction": 0, "too_short": 0}
    bar = tqdm(total=num_episodes, desc=f"export {dataset}")
    for ep in ds:
        steps = list(ep["steps"].as_numpy_iterator()) if hasattr(ep["steps"], "as_numpy_iterator") else list(ep["steps"])
        if len(steps) < min_len:
            skipped["too_short"] += 1
            continue
        instruction = _decode_instruction(steps[0])
        if not instruction:
            skipped["no_instruction"] += 1
            continue
        frames = np.stack([np.asarray(s["observation"][spec.camera]) for s in steps[:max_len]]).astype(np.uint8)
        meta = _episode_meta(ep)
        key = meta.get("file_path") or meta.get("recording_folderpath") or f"{instruction}-{len(records)}"
        clip_id = f"{dataset}-{hashlib.sha1(str(key).encode()).hexdigest()[:12]}"
        write_video(f"{out}/real/{clip_id}.mp4", frames, fps=spec.fps)
        save_image(f"{out}/real/{clip_id}_first.png", frames[0])
        records.append(ClipRecord(
            clip_id=clip_id, source=dataset, is_real=True, path=f"real/{clip_id}.mp4",
            instruction=instruction, first_frame=f"real/{clip_id}_first.png", fps=spec.fps,
            num_frames=len(frames), resolution=list(frames.shape[1:3]), frame_stride=1,
            extras={"camera": spec.camera, "episode_len": len(steps), **meta},
        ))
        bar.update(1)
        if len(records) >= num_episodes:
            break
    bar.close()
    print(f"exported {len(records)} clips, skipped {skipped}")
    return records


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dataset", choices=sorted(SPECS), required=True)
    p.add_argument("--num_episodes", type=int, required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--min_seconds", type=float, default=4.0, help="skip episodes shorter than this")
    p.add_argument("--max_seconds", type=float, default=8.0, help="keep at most this much of each episode")
    p.add_argument("--split", default="train")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--append", action="store_true", help="append to an existing real.jsonl")
    p.add_argument("--data_dir", default="", help="local copy of the RLDS version dir, if GCS streaming fails")
    a = p.parse_args()
    recs = export(a.dataset, a.num_episodes, a.out, a.min_seconds, a.max_seconds, a.split, a.seed, a.data_dir)
    write_manifest(f"{a.out}/real.jsonl", recs, append=a.append)


if __name__ == "__main__":
    main()
