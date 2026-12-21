"""Merge manifests: python -m robovideo.data.merge out.jsonl in1.jsonl in2.jsonl ...

Paths are rewritten relative to the output manifest's directory.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

from robovideo.data.manifest import read_manifest, resolve_path, write_manifest


def merge(out: str, inputs: list[str]) -> int:
    out_dir = Path(out).resolve().parent
    seen, rows = set(), []
    for m in inputs:
        for r in read_manifest(m):
            if r.clip_id in seen:
                continue
            seen.add(r.clip_id)
            for attr in ("path", "first_frame"):
                v = getattr(r, attr)
                if v:
                    setattr(r, attr, os.path.relpath(resolve_path(m, v).resolve(), out_dir))
            rows.append(r)
    write_manifest(out, rows)
    return len(rows)


if __name__ == "__main__":
    n = merge(sys.argv[1], sys.argv[2:])
    print(f"wrote {n} rows to {sys.argv[1]}")
