"""Clip manifest: one JSON object per line, one line per video clip.

The manifest is the hand-off format between data export, generation, detection
and policy learning. Real clips and generated clips live in the same format; a
generated clip points at the real clip it was conditioned on through ``pair_id``.
"""
from __future__ import annotations

import dataclasses
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Iterator


@dataclass
class ClipRecord:
    clip_id: str                      # unique across all manifests
    source: str                       # dataset name, e.g. "droid", "bridge", "libero"
    is_real: bool
    path: str                         # video file, relative to the manifest's directory or absolute
    instruction: str = ""
    first_frame: str = ""             # PNG of the conditioning frame
    fps: float = 0.0
    num_frames: int = 0
    resolution: list[int] = field(default_factory=list)   # [height, width]
    generator: str = ""               # "" for real clips, else e.g. "cosmos2.5-2b"
    generator_checkpoint: str = ""    # fine-tuned checkpoint or LoRA path, if any
    pair_id: str = ""                 # clip_id of the real clip this was generated from ("" for real)
    seed: int | None = None
    split: str = ""                   # "train" / "val" / "test" or ""
    suite: str = ""                   # e.g. LIBERO suite
    task_id: str = ""
    frame_stride: int = 1             # control steps (or source frames) per video frame
    extras: dict[str, Any] = field(default_factory=dict)  # area-specific fields

    def to_json(self) -> str:
        return json.dumps(dataclasses.asdict(self), ensure_ascii=False)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "ClipRecord":
        known = {f.name for f in dataclasses.fields(cls)}
        extras = dict(d.get("extras") or {})
        # Keep unknown keys instead of dropping them, so newer manifests still load.
        extras.update({k: v for k, v in d.items() if k not in known})
        kwargs = {k: v for k, v in d.items() if k in known}
        kwargs["extras"] = extras
        return cls(**kwargs)

    @property
    def pair_key(self) -> str:
        """The real clip a record belongs to; used to keep twins in the same split."""
        return self.clip_id if self.is_real else (self.pair_id or self.clip_id)


def read_manifest(path: str | Path) -> list[ClipRecord]:
    return list(iter_manifest(path))


def iter_manifest(path: str | Path) -> Iterator[ClipRecord]:
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                yield ClipRecord.from_dict(json.loads(line))


def write_manifest(path: str | Path, records: Iterable[ClipRecord], append: bool = False) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a" if append else "w", encoding="utf-8") as f:
        for r in records:
            f.write(r.to_json() + "\n")


def resolve_path(manifest_path: str | Path, p: str) -> Path:
    """Paths in a manifest are relative to the manifest file unless absolute."""
    q = Path(p)
    return q if q.is_absolute() else Path(manifest_path).parent / q


def shard(records: list[ClipRecord], index: int, num_shards: int) -> list[ClipRecord]:
    """Deterministic round-robin shard, for running one process per GPU."""
    if not 0 <= index < num_shards:
        raise ValueError(f"shard index {index} out of range for {num_shards} shards")
    return records[index::num_shards]
