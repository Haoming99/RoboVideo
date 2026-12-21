#!/usr/bin/env bash
# Bundle everything the research team needs from a pilot run into one small archive
# (no raw generated videos except the two showcase grids).
#
#   bash scripts/pilot/pack_results.sh            -> pilot_results_<host>_<date>.tar.gz
set -euo pipefail
OUT=${OUT:-datasets/pilot}
RES=${RES:-outputs/pilot}
NAME=pilot_results_$(hostname -s)_$(date +%Y%m%d_%H%M)
STAGE_DIR=$(mktemp -d)/$NAME
mkdir -p "$STAGE_DIR"
cp -r "$RES/results" "$STAGE_DIR/" 2>/dev/null || echo "no results yet"
cp "$RES"/*.mp4 "$RES"/*.key.txt "$STAGE_DIR/" 2>/dev/null || true
mkdir -p "$STAGE_DIR/logs" "$STAGE_DIR/timing"
cp "$OUT"/*.log "$STAGE_DIR/logs/" 2>/dev/null || true
for f in "$OUT"/gen/*/timing_shard*.json; do [[ -f "$f" ]] && cp "$f" "$STAGE_DIR/timing/$(basename "$(dirname "$f")")_$(basename "$f")"; done
cp "$OUT/all.jsonl" "$OUT/real.jsonl" "$STAGE_DIR/" 2>/dev/null || true
for c in cache cache_crf35 cache_half; do [[ -f "$RES/$c/index.jsonl" ]] && cp "$RES/$c/index.jsonl" "$STAGE_DIR/${c}_index.jsonl"; done
{ echo "git: $(git rev-parse HEAD 2>/dev/null)"; nvidia-smi --query-gpu=name,memory.total --format=csv 2>/dev/null; pip freeze 2>/dev/null; } > "$STAGE_DIR/env.txt"
tar -czf "$NAME.tar.gz" -C "$(dirname "$STAGE_DIR")" "$NAME"
echo "wrote $NAME.tar.gz ($(du -h "$NAME.tar.gz" | cut -f1))"
