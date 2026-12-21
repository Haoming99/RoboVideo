#!/usr/bin/env bash
# End-to-end detection pilot on one machine with several GPUs.
#
#   bash scripts/pilot/run_pilot.sh            # quick pilot: 100 DROID + 100 Bridge clips
#   N_PER_DATASET=500 bash scripts/pilot/run_pilot.sh
#   STAGE=generate bash scripts/pilot/run_pilot.sh   # run one stage only
#
# Stages: export -> smoke -> generate -> prepare -> features -> evaluate -> grid
# Every stage is resumable: finished clips and files are skipped on re-run.
set -euo pipefail

OUT=${OUT:-datasets/pilot}
RES=${RES:-outputs/pilot}
N_PER_DATASET=${N_PER_DATASET:-100}
GPUS=${GPUS:-0,1,2}
GENERATORS=${GENERATORS:-"wan2.2-ti2v-5b cosmos2.5-2b"}
FEATURES=${FEATURES:-"handcrafted dinov2 videomae vjepa2"}
STAGE=${STAGE:-all}
IFS=',' read -ra GPU_LIST <<< "$GPUS"
NG=${#GPU_LIST[@]}

run() { [[ "$STAGE" == all || "$STAGE" == "$1" ]]; }

if run export && [[ ! -f "$OUT/real.jsonl" ]]; then
  python -m robovideo.data.export_rlds --dataset droid  --num_episodes "$N_PER_DATASET" --out "$OUT"
  python -m robovideo.data.export_rlds --dataset bridge --num_episodes "$N_PER_DATASET" --out "$OUT" --append
fi

if run smoke; then
  # Two clips per generator on one GPU: checks the model loads and prints seconds per clip.
  for g in $GENERATORS; do
    CUDA_VISIBLE_DEVICES=${GPU_LIST[0]} python -m robovideo.generation.run \
      --manifest "$OUT/real.jsonl" --generator "$g" --limit 2
  done
fi

if run generate; then
  for g in $GENERATORS; do
    for i in "${!GPU_LIST[@]}"; do
      CUDA_VISIBLE_DEVICES=${GPU_LIST[$i]} python -m robovideo.generation.run \
        --manifest "$OUT/real.jsonl" --generator "$g" --shard "$i" --num_shards "$NG" \
        > "$OUT/gen_${g}_shard$i.log" 2>&1 &
    done
    wait
  done
fi

if run prepare; then
  python -m robovideo.data.merge "$OUT/all.jsonl" "$OUT/real.jsonl" "$OUT"/gen/*/shard*.jsonl
  python -m robovideo.detection.prepare --manifest "$OUT/all.jsonl" --out "$RES/cache"
  python -m robovideo.detection.prepare --manifest "$OUT/all.jsonl" --out "$RES/cache_crf35" --crf 35 --splits test
  python -m robovideo.detection.prepare --manifest "$OUT/all.jsonl" --out "$RES/cache_half" --downscale 0.5 --splits test
fi

if run features; then
  for f in $FEATURES; do
    for c in cache cache_crf35 cache_half; do
      [[ -f "$RES/$c/features_$f.npz" ]] || \
        CUDA_VISIBLE_DEVICES=${GPU_LIST[0]} python -m robovideo.detection.features --cache "$RES/$c" --feature "$f"
    done
  done
fi

if run evaluate; then
  python -m robovideo.detection.evaluate --cache "$RES/cache" --features $FEATURES \
    --degraded crf35="$RES/cache_crf35" half="$RES/cache_half" --out "$RES/results"
fi

if run grid; then
  python -m robovideo.detection.grid --manifest "$OUT/all.jsonl" --n 6 --out "$RES/real_vs_generated.mp4"
  python -m robovideo.detection.grid --manifest "$OUT/all.jsonl" --n 10 --blind --out "$RES/quiz.mp4"
fi
