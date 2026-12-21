#!/usr/bin/env bash
# End-to-end smoke test of the utility pilot on 1 GPU, about 20-40 minutes (most of it is
# downloading the Cosmos weights the first time). Every stage of the pilot runs on a
# tiny amount of data. Run from the repo root inside the robovideo-libero env:
#
#   conda activate robovideo-libero
#   export MUJOCO_GL=egl COSMOS_REPO=~/cosmos-predict2.5 COSMOS_PYTHON=~/cosmos-predict2.5/.venv/bin/python
#   bash scripts/policy/smoke_test.sh
set -euo pipefail

export MUJOCO_GL=${MUJOCO_GL:-egl}
COSMOS_REPO=${COSMOS_REPO:-$HOME/cosmos-predict2.5}
export COSMOS_PYTHON=${COSMOS_PYTHON:-$COSMOS_REPO/.venv/bin/python}
S=data/smoke
rm -rf $S runs/smoke
step() { echo; echo "=== [smoke] $*"; }

step "1/7 unit tests (CPU)"
python -m pytest -q tests/test_policy.py tests/test_sim_fake_env.py

step "2/7 LIBERO import, task list, init states"
python - <<'EOF'
from robovideo.sim import libero_utils as lu
tasks = lu.list_tasks("libero_spatial")
print(len(tasks), "tasks;", tasks[0].language)
print("init states:", lu.load_init_states("libero_spatial", 0).shape)
import os; assert os.path.exists(tasks[0].demo_file), f"missing demos: {tasks[0].demo_file}"
EOF

step "3/7 export 3 demos of task 0"
python -m robovideo.sim.export_libero --suite libero_spatial --task_ids 0 --max_demos 3 \
    --out_dir $S/libero/libero_spatial --cosmos_dir $S/cosmos_train

step "4/7 train a policy for 300 steps and evaluate 2 episodes (checks rendering)"
python -m robovideo.policy.train_policy --config configs/policy/pilot/base.yaml \
    steps=300 num_workers=2 out_dir=runs/smoke/policy \
    "data=[{name: real, glob: '$S/libero/libero_spatial/traj/real/*.npz'}]"
python -m robovideo.policy.eval_libero --ckpt runs/smoke/policy/policy.pt --task_ids 0 --n_episodes 2 --workers 1

step "5/7 generate 1 clip with zero-shot Cosmos-Predict2.5-2B (checks Hugging Face access + GPU)"
CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0} python -m robovideo.generation.finetune.cosmos_generate \
    --real_manifest $S/libero/libero_spatial/manifest_real.jsonl --out_dir $S/gen \
    --cosmos_repo "$COSMOS_REPO" --frames_per_task 1 --samples_per_frame 1
python -m robovideo.generation.finetune.cosmos_generate \
    --real_manifest $S/libero/libero_spatial/manifest_real.jsonl --out_dir $S/gen --merge

step "6/7 train an IDM for 200 steps, label the generated clip and the real demos"
python -m robovideo.policy.idm train --config configs/policy/idm.yaml steps=200 num_workers=2 \
    out_dir=runs/smoke/idm val_data=null \
    "data=[{glob: '$S/libero/libero_spatial/traj/real/*.npz'}]"
python -m robovideo.policy.idm label --ckpt runs/smoke/idm/idm.pt --manifest $S/gen/manifest.jsonl \
    --out_dir $S/gen/traj/gen_idm
python -m robovideo.policy.idm label --ckpt runs/smoke/idm/idm.pt \
    --traj_glob "$S/libero/libero_spatial/traj/real/*.npz" --out_dir $S/libero/libero_spatial/traj/real_idm

step "7/7 replay the labelled clip in the simulator"
python -m robovideo.sim.replay --traj_glob "$S/gen/traj/gen_idm/*.npz" --out_dir $S/gen/traj/gen_replay \
    --metrics $S/gen/replay_metrics.jsonl --workers 1

echo
echo "SMOKE TEST PASSED. Generated clip: $(ls $S/gen/clips/*.mp4 | head -1)"
echo "Policy eval videos: runs/smoke/policy/eval_libero_spatial/videos/"
