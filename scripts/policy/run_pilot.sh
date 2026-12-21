#!/usr/bin/env bash
# LIBERO-Spatial pilot: does Cosmos-generated video help a Diffusion Policy, and where
# does the real-vs-generated gap come from?  Run one stage at a time:
#
#   bash scripts/policy/run_pilot.sh export      # CPU, ~1 h
#   bash scripts/policy/run_pilot.sh finetune    # 3 GPUs, ~1 day
#   bash scripts/policy/run_pilot.sh generate    # 3 GPUs
#   bash scripts/policy/run_pilot.sh idm         # 1 GPU, a few hours (can overlap finetune)
#   bash scripts/policy/run_pilot.sh label       # 1 GPU, minutes
#   bash scripts/policy/run_pilot.sh replay      # CPU
#   bash scripts/policy/run_pilot.sh policies    # 3 GPUs, 20 runs
#   bash scripts/policy/run_pilot.sh summarize
#
# See docs/internal/utility_pilot.md for what each stage produces and the GPU-hour estimates.
set -euo pipefail

STAGE=${1:?stage}
NUM_GPUS=${NUM_GPUS:-3}
COSMOS_REPO=${COSMOS_REPO:-$HOME/cosmos-predict2.5}
# Python of the cosmos-predict2.5 environment (its own uv/conda env, see docs/internal/utility_pilot.md).
export COSMOS_PYTHON=${COSMOS_PYTHON:-$COSMOS_REPO/.venv/bin/python}
SUITE=libero_spatial
REAL=data/libero/$SUITE
GEN=data/gen/cosmos_lora/$SUITE
COSMOS_DATA=$PWD/data/cosmos_libero/train
SEEDS=${SEEDS:-"0 1"}
export MUJOCO_GL=${MUJOCO_GL:-egl}
# Where Cosmos writes fine-tuning checkpoints (its default is /tmp).
export IMAGINAIRE_OUTPUT_ROOT=${IMAGINAIRE_OUTPUT_ROOT:-$PWD/runs/cosmos}

case $STAGE in
export)
  # LIBERO-90: all demos go to the video model and IDM.
  python -m robovideo.sim.export_libero --suite libero_90 --out_dir data/libero/libero_90 \
      --max_demos 50 --cosmos_dir "$COSMOS_DATA"
  # Target suite: all 50 demos as trajectories, but only demos 0-9 to the video model.
  python -m robovideo.sim.export_libero --suite $SUITE --out_dir $REAL \
      --max_demos 50 --cosmos_dir "$COSMOS_DATA" --cosmos_max_demos 10
  ;;
finetune)
  cp robovideo/generation/finetune/cosmos_libero_lora.py "$COSMOS_REPO/cosmos_predict2/experiments/base/libero_lora.py"
  (cd "$COSMOS_REPO" && LIBERO_COSMOS_DATA=$COSMOS_DATA \
    "$COSMOS_PYTHON" -m torch.distributed.run --nproc_per_node=$NUM_GPUS scripts/train.py \
      --config=cosmos_predict2/_src/predict2/configs/video2world/config.py -- \
      experiment=predict2_lora_training_2b_libero)
  CK=$IMAGINAIRE_OUTPUT_ROOT/cosmos_predict_v2p5/lora/2b_libero_lora/checkpoints
  IT=$(cat "$CK/latest_checkpoint.txt")
  (cd "$COSMOS_REPO" && "$COSMOS_PYTHON" scripts/convert_distcp_to_pt.py "$CK/$IT/model" "$CK/$IT")
  echo "checkpoint: $CK/$IT/model_ema_bf16.pt   (export COSMOS_CKPT to this path)"
  ;;
generate)
  : "${COSMOS_CKPT:?set COSMOS_CKPT to the converted model_ema_bf16.pt}"
  for i in $(seq 0 $((NUM_GPUS - 1))); do
    CUDA_VISIBLE_DEVICES=$i python -m robovideo.generation.finetune.cosmos_generate \
      --real_manifest $REAL/manifest_real.jsonl --out_dir $GEN --cosmos_repo "$COSMOS_REPO" \
      --checkpoint "$COSMOS_CKPT" --samples_per_frame 4 --shard $i --num_shards $NUM_GPUS &
  done
  wait
  python -m robovideo.generation.finetune.cosmos_generate --real_manifest $REAL/manifest_real.jsonl \
      --out_dir $GEN --merge
  ;;
idm)
  python -m robovideo.policy.idm train --config configs/policy/idm.yaml
  ;;
label)
  python -m robovideo.policy.idm label --ckpt runs/idm/pilot_spatial/idm.pt \
      --manifest $GEN/manifest.jsonl --out_dir $GEN/traj/gen_idm
  python -m robovideo.policy.idm label --ckpt runs/idm/pilot_spatial/idm.pt \
      --traj_glob "$REAL/traj/real/*.npz" --out_dir $REAL/traj/real_idm
  ;;
replay)
  python -m robovideo.sim.replay --traj_glob "$GEN/traj/gen_idm/*.npz" --out_dir $GEN/traj/gen_replay \
      --metrics $GEN/replay_metrics.jsonl
  python -m robovideo.sim.replay --traj_glob "$REAL/traj/real_idm/*.npz" --out_dir $REAL/traj/real_idm_replay \
      --metrics $REAL/real_idm_replay_metrics.jsonl
  python -m robovideo.policy.split_by_metric --metrics $GEN/replay_metrics.jsonl --key success \
      --out_root $GEN/traj/gen_idm_by_replay
  ;;
policies)
  CONDS=${CONDS:-"e1_real10 e1_real50 e1_real10_gen e1_real50_gen e1_gen e2_rgt e2_ridm e2_gidm e2_greplay e2_gidm_replay_ok"}
  mkdir -p runs/policy/pilot/logs
  i=0
  for c in $CONDS; do for s in $SEEDS; do
    # Two runs per GPU at a time; each is small (ResNet-18 + 1D U-Net at 128 px).
    CUDA_VISIBLE_DEVICES=$((i % NUM_GPUS)) python -m robovideo.policy.train_policy \
      --config configs/policy/pilot/$c.yaml seed=$s out_dir=runs/policy/pilot/$c/seed$s --eval \
      > "runs/policy/pilot/logs/${c}_seed${s}.log" 2>&1 &
    i=$((i + 1))
    if (( i % (2 * NUM_GPUS) == 0 )); then wait; fi
  done; done
  wait
  ;;
summarize)
  python -m robovideo.policy.summarize --runs runs/policy/pilot --out runs/policy/pilot/summary.md \
      --replay_metrics $GEN/replay_metrics.jsonl $REAL/real_idm_replay_metrics.jsonl
  ;;
*) echo "unknown stage $STAGE"; exit 1 ;;
esac
