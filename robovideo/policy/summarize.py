"""Collect pilot results into one Markdown table (and a CSV for plotting).

    python -m robovideo.policy.summarize --runs runs/policy/pilot --out runs/policy/pilot/summary.md
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

DESCRIPTIONS = {
    "e1_real10": "10 real demos/task",
    "e1_real50": "50 real demos/task",
    "e1_real10_gen": "10 real + 200 generated/task",
    "e1_real50_gen": "50 real + 200 generated/task",
    "e1_gen": "200 generated/task, no real",
    "e2_rgt": "R-GT: real video, true actions",
    "e2_ridm": "R-IDM: real video, IDM actions",
    "e2_gidm": "G-IDM: generated video, IDM actions",
    "e2_greplay": "G-replay: IDM actions re-executed in sim",
    "e2_gidm_replay_ok": "G-IDM, only clips whose replay succeeds",
}


def collect(runs: Path) -> dict[str, list[float]]:
    res = defaultdict(list)
    for f in sorted(runs.glob("*/seed*/eval_*/results.json")):
        res[f.parts[-4]].append(json.loads(f.read_text())["success"])
    return res


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--runs", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--replay_metrics", nargs="*", default=[], help="replay JSONL files to summarize")
    a = p.parse_args(argv)
    res = collect(Path(a.runs))
    lines = ["| Condition | Data | Success (mean ± std over seeds) | Seeds |", "| --- | --- | --- | --- |"]
    rows = []
    for cond in list(DESCRIPTIONS) + sorted(set(res) - set(DESCRIPTIONS)):
        if cond not in res:
            continue
        v = np.array(res[cond]) * 100
        lines.append(f"| {cond} | {DESCRIPTIONS.get(cond, '')} | {v.mean():.1f} ± {v.std():.1f} % | {len(v)} |")
        rows.append({"condition": cond, "mean": v.mean(), "std": v.std(), "n": len(v), "values": list(v)})
    for m in a.replay_metrics:
        r = [json.loads(l) for l in open(m) if l.strip()]
        lines.append("")
        lines.append(f"Replay {m}: {len(r)} trajectories, success {100 * np.mean([x['success'] for x in r]):.1f} %, "
                     f"pixel MSE {np.mean([x['pixel_mse'] for x in r]):.1f}")
    Path(a.out).write_text("\n".join(lines) + "\n")
    with open(Path(a.out).with_suffix(".csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["condition", "mean", "std", "n", "values"])
        w.writeheader()
        w.writerows(rows)
    print("\n".join(lines))


if __name__ == "__main__":
    main()
