#!/usr/bin/env bash
# Run Gemini detection on a packaged dataset and write reports. See docs/internal/gemini_eval.md.
#   bash scripts/gemini/run_eval.sh release/robovideo_rvg_v0
#   MODELS="gemini-3.8-flash gemini-4-argon" LIMIT_GROUPS=50 bash scripts/gemini/run_eval.sh release/robovideo_rvg_v0
set -euo pipefail
DATASET=${1:?usage: run_eval.sh <packaged dataset dir>}
OUT=${OUT:-outputs/gemini}
MODELS=${MODELS:-gemini-3.8-flash}
PROTOCOLS=${PROTOCOLS:-"single pair"}
LIMIT_GROUPS=${LIMIT_GROUPS:-0}
WORKERS=${WORKERS:-4}
EXTRA=${EXTRA:-}            # e.g. "--mock" or "--samples 3"
VER=$(python -c "from robovideo.detection.gemini.prompts import PROMPT_VERSION; print(PROMPT_VERSION)")

for m in $MODELS; do
  for p in $PROTOCOLS; do
    python -m robovideo.detection.gemini.run --dataset "$DATASET" --model "$m" --protocol "$p" \
      --out "$OUT" --limit_groups "$LIMIT_GROUPS" --workers "$WORKERS" $EXTRA
    python -m robovideo.detection.gemini.evaluate --dataset "$DATASET" \
      --results "$OUT/${m//\//_}/${p}_${VER}.jsonl" --out "$OUT/report_${m//\//_}_${p}"
  done
done
echo "reports in $OUT/report_*/report.md"
