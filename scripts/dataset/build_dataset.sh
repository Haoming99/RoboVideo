#!/usr/bin/env bash
# Build the real vs generated robot video dataset. See docs/dataset_build.md.
#
#   STAGE=export   bash scripts/dataset/build_dataset.sh   # real clips (CPU)
#   STAGE=smoke    bash scripts/dataset/build_dataset.sh   # 2 clips per model, prints seconds per clip
#   STAGE=generate bash scripts/dataset/build_dataset.sh   # all GPUs, resumable
#   STAGE=package  bash scripts/dataset/build_dataset.sh   # final dataset folder + archive
#   bash scripts/dataset/build_dataset.sh                  # export, generate, package in one go
set -euo pipefail

WORK=${WORK:-datasets/build}               # intermediate files
RELEASE=${RELEASE:-release/robovideo_rvg_v0}
N_PER_DATASET=${N_PER_DATASET:-250}        # real clips per source dataset
DATASETS=${DATASETS:-"droid bridge"}
GENERATORS=${GENERATORS:-"cosmos3-nano wan2.2-i2v-a14b"}   # optional: cosmos3-super-i2v-4step
SEEDS=${SEEDS:-0}                          # one generated clip per seed per model
GPUS=${GPUS:-0,1,2}
SECONDS_MATCHED=${SECONDS_MATCHED:-4}
STAGE=${STAGE:-all}
IFS=',' read -ra GPU_LIST <<< "$GPUS"
NG=${#GPU_LIST[@]}
mkdir -p "$WORK/logs"

run() { [[ "$STAGE" == all || "$STAGE" == "$1" ]]; }

if run export; then
  if [[ -f "$WORK/real.jsonl" ]]; then
    echo "export: $WORK/real.jsonl exists, skipping (delete it to re-export)"
  else
    first=1
    for d in $DATASETS; do
      python -m robovideo.data.export_rlds --dataset "$d" --num_episodes "$N_PER_DATASET" --out "$WORK" \
        --min_seconds $(python -c "print($SECONDS_MATCHED + 0.5)") $([[ $first == 1 ]] || echo --append)
      first=0
    done
  fi
fi

# Models too large for one GPU run as a single process that sees all GPUs.
multi_gpu() { [[ "$1" == *super* ]]; }

if [[ "$STAGE" == smoke ]]; then
  for g in $GENERATORS; do
    if multi_gpu "$g"; then vis=$GPUS; else vis=${GPU_LIST[0]}; fi
    CUDA_VISIBLE_DEVICES=$vis python -m robovideo.generation.run \
      --manifest "$WORK/real.jsonl" --generator "$g" --limit 2 --out_dir "$WORK/smoke/$g"
  done
  echo "Smoke test done. Send the two {\"generator\": ..., \"mean_s\": ...} lines above to the research team."
fi

if run generate; then
  for g in $GENERATORS; do
    echo "generate: $g on GPUs $GPUS (logs in $WORK/logs/)"
    if multi_gpu "$g"; then
      CUDA_VISIBLE_DEVICES=$GPUS python -m robovideo.generation.run \
        --manifest "$WORK/real.jsonl" --generator "$g" --seeds $SEEDS > "$WORK/logs/gen_${g}_shard0.log" 2>&1
      continue
    fi
    for i in "${!GPU_LIST[@]}"; do
      CUDA_VISIBLE_DEVICES=${GPU_LIST[$i]} python -m robovideo.generation.run \
        --manifest "$WORK/real.jsonl" --generator "$g" --shard "$i" --num_shards "$NG" --seeds $SEEDS \
        > "$WORK/logs/gen_${g}_shard$i.log" 2>&1 &
    done
    wait
    n=$(cat "$WORK"/gen/"$g"/shard*.jsonl 2>/dev/null | wc -l)
    echo "generate: $g produced $n clips so far"
  done
fi

if run package; then
  python -m robovideo.data.merge "$WORK/all.jsonl" "$WORK/real.jsonl" "$WORK"/gen/*/shard*.jsonl
  mkdir -p "$RELEASE/build_logs"
  cp "$WORK"/logs/*.log "$RELEASE/build_logs/" 2>/dev/null || true
  { echo "git: $(git rev-parse HEAD)"; nvidia-smi --query-gpu=name,memory.total --format=csv 2>/dev/null || true; pip freeze; } \
    > "$RELEASE/build_logs/build_env.txt"
  python -m robovideo.data.package --manifest "$WORK/all.jsonl" --out "$RELEASE" --seconds "$SECONDS_MATCHED"
  tar -cf "$RELEASE.tar" -C "$(dirname "$RELEASE")" "$(basename "$RELEASE")"
  echo "package: wrote $RELEASE/ and $RELEASE.tar ($(du -h "$RELEASE.tar" | cut -f1))"
fi
