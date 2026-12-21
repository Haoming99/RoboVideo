#!/usr/bin/env bash
# Pack everything we need to analyse the pilot into one small archive (no datasets,
# no checkpoints): results tables, per-task results, training logs, replay metrics,
# IDM logs, a few evaluation videos and a few generated vs real clips.
#
#   bash scripts/policy/collect_results.sh            # -> utility_pilot_results.tar.gz
set -euo pipefail

OUT=${1:-utility_pilot_results}
GEN=data/gen/cosmos_lora/libero_spatial
REAL=data/libero/libero_spatial
rm -rf "$OUT" && mkdir -p "$OUT"/{runs,replay,idm,clips/generated,clips/real,env}

python -m robovideo.policy.summarize --runs runs/policy/pilot --out "$OUT/summary.md" \
    --replay_metrics $GEN/replay_metrics.jsonl $REAL/real_idm_replay_metrics.jsonl || true

# Per-run config, training log, evaluation results and 1 video per task.
for d in runs/policy/pilot/*/seed*; do
  [ -d "$d" ] || continue
  dst="$OUT/runs/${d#runs/policy/pilot/}"
  mkdir -p "$dst"
  cp "$d"/config.json "$d"/log.jsonl "$dst"/ 2>/dev/null || true
  cp "$d"/eval_*/results.json "$dst"/ 2>/dev/null || true
  mkdir -p "$dst/videos" && cp "$d"/eval_*/videos/*ep00_* "$dst/videos/" 2>/dev/null || true
done
cp runs/policy/pilot/logs/*.log "$OUT/runs/" 2>/dev/null || true
cp $GEN/replay_metrics.jsonl $REAL/real_idm_replay_metrics.jsonl "$OUT/replay/" 2>/dev/null || true
cp runs/idm/pilot_spatial/log.jsonl "$OUT/idm/" 2>/dev/null || true

# 2 generated clips per task and their real twins.
python - "$OUT" <<'EOF'
import json, shutil, sys
from collections import defaultdict
from pathlib import Path
out = Path(sys.argv[1]); gen = Path("data/gen/cosmos_lora/libero_spatial"); real = Path("data/libero/libero_spatial")
m = gen / "manifest.jsonl"
if m.exists():
    per = defaultdict(int)
    for r in map(json.loads, open(m)):
        if per[r["task_id"]] >= 2 or r.get("seed") != 1000:
            continue
        per[r["task_id"]] += 1
        name = r["pair_id"].replace("/", "__")
        shutil.copy(gen / r["path"], out / "clips/generated" / f"{name}.mp4")
        twin = real / "clips" / f"{r['task_id']:02d}_{r['extras']['demo_key']}.mp4"
        if twin.exists():
            shutil.copy(twin, out / "clips/real" / f"{name}.mp4")
EOF

nvidia-smi > "$OUT/env/nvidia-smi.txt" 2>&1 || true
pip freeze > "$OUT/env/pip-freeze.txt" 2>&1 || true
git rev-parse HEAD > "$OUT/env/git-commit.txt"
tar czf "$OUT.tar.gz" "$OUT"
echo "Wrote $OUT.tar.gz ($(du -h "$OUT.tar.gz" | cut -f1)). Send this file back."
