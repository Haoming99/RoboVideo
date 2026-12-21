#!/usr/bin/env bash
# One-time setup for the utility (policy-learning) pilot. Creates:
#   1. conda env "robovideo-libero" (Python 3.10): LIBERO simulator + this repo's policy code
#   2. ~/cosmos-predict2.5 with its own uv environment: Cosmos fine-tuning and generation
# and downloads the LIBERO-Spatial and LIBERO-90 demos.
#
# Usage (from the repo root):  bash scripts/policy/setup_envs.sh
# Override locations with LIBERO_DIR, COSMOS_REPO, LIBERO_DATA.
set -euo pipefail

REPO_ROOT=$(cd "$(dirname "$0")/../.." && pwd)
LIBERO_DIR=${LIBERO_DIR:-$HOME/LIBERO}
COSMOS_REPO=${COSMOS_REPO:-$HOME/cosmos-predict2.5}
LIBERO_DATA=${LIBERO_DATA:-$LIBERO_DIR/libero/datasets}
ENV=robovideo-libero

eval "$(conda shell.bash hook)"

echo "== 1/4 conda env $ENV"
if ! conda env list | grep -q "^$ENV "; then
  conda create -y -n $ENV python=3.10
fi
conda activate $ENV
pip install -q torch torchvision                       # default CUDA 12.x wheels from PyPI
pip install -q "numpy<2" robosuite==1.4.1 bddl==1.0.1 easydict gym==0.25.2 cloudpickle \
    h5py pyyaml huggingface_hub
pip install -q -e "$REPO_ROOT[policy,dev]"

echo "== 2/4 LIBERO"
[ -d "$LIBERO_DIR" ] || git clone --depth 1 https://github.com/Lifelong-Robot-Learning/LIBERO.git "$LIBERO_DIR"
pip install -q -e "$LIBERO_DIR"
# LIBERO asks for paths interactively on first import unless this file exists.
mkdir -p ~/.libero "$LIBERO_DATA"
cat > ~/.libero/config.yaml <<EOF
benchmark_root: $LIBERO_DIR/libero/libero
bddl_files: $LIBERO_DIR/libero/libero/bddl_files
init_states: $LIBERO_DIR/libero/libero/init_files
datasets: $LIBERO_DATA
assets: $LIBERO_DIR/libero/libero/assets
EOF

echo "== 3/4 LIBERO demos (libero_spatial ~ 2 GB, libero_90 ~ 15-20 GB)"
for ds in libero_spatial libero_90; do
  if [ ! -d "$LIBERO_DATA/$ds" ] || [ -z "$(ls -A "$LIBERO_DATA/$ds" 2>/dev/null)" ]; then
    (cd "$LIBERO_DIR" && python benchmark_scripts/download_libero_datasets.py --datasets $ds --use-huggingface)
  fi
done

echo "== 4/4 Cosmos-Predict2.5"
[ -d "$COSMOS_REPO" ] || git clone --depth 1 https://github.com/nvidia-cosmos/cosmos-predict2.5.git "$COSMOS_REPO"
command -v uv >/dev/null || pip install -q uv
CUDA_EXTRA=${CUDA_EXTRA:-cu128}   # see cosmos-predict2.5/docs/setup.md for other CUDA versions
(cd "$COSMOS_REPO" && uv python install && uv sync --extra=$CUDA_EXTRA)

echo
echo "Done. Before running anything:"
echo "  conda activate $ENV"
echo "  export MUJOCO_GL=egl COSMOS_REPO=$COSMOS_REPO COSMOS_PYTHON=$COSMOS_REPO/.venv/bin/python"
echo "  huggingface-cli login   # an account that accepted the NVIDIA Cosmos model license"
echo "Then: bash scripts/policy/smoke_test.sh"
