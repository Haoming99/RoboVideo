"""Split trajectories into subsets by a per-trajectory score, as symlinked folders.

Used for "generated videos whose replay succeeds vs fails" (E2) and for score quintiles
(E4: detector score, physics score, replay error, ...).

    python -m robovideo.policy.split_by_metric --metrics replay_metrics.jsonl \
        --key success --out_root data/.../traj/gen_idm_by_replay
    python -m robovideo.policy.split_by_metric --metrics scores.jsonl --key detector_score \
        --bins 5 --out_root data/.../traj/gen_idm_by_detector
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--metrics", required=True, help="JSONL with a 'traj' path and the score key")
    p.add_argument("--key", required=True)
    p.add_argument("--bins", type=int, default=0, help="0: boolean split; k: k quantile bins")
    p.add_argument("--out_root", required=True)
    a = p.parse_args(argv)
    rows = [json.loads(l) for l in open(a.metrics) if l.strip()]
    rows = [r for r in rows if r.get(a.key) is not None]
    out = Path(a.out_root)
    if a.bins == 0:
        groups = {f"{a.key}_true": [r for r in rows if r[a.key]], f"{a.key}_false": [r for r in rows if not r[a.key]]}
    else:
        v = np.array([float(r[a.key]) for r in rows])
        edges = np.quantile(v, np.linspace(0, 1, a.bins + 1))
        idx = np.clip(np.searchsorted(edges, v, side="right") - 1, 0, a.bins - 1)
        groups = {f"q{i}": [r for r, j in zip(rows, idx) if j == i] for i in range(a.bins)}
    for name, rs in groups.items():
        d = out / name
        d.mkdir(parents=True, exist_ok=True)
        for r in rs:
            src = Path(r["traj"]).resolve()
            dst = d / src.name
            if not dst.exists():
                os.symlink(src, dst)
        print(f"{name}: {len(rs)}")


if __name__ == "__main__":
    main()
