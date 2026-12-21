# Setup for the policy-learning experiments

Two Python environments, because LIBERO pins old simulator packages and
Cosmos-Predict2.5 ships its own `uv` environment.

## 1. LIBERO environment (export, IDM, policy, replay, evaluation)

```bash
conda create -n robovideo python=3.10 -y && conda activate robovideo
pip install torch torchvision            # CUDA build matching the machine
git clone https://github.com/Lifelong-Robot-Learning/LIBERO.git ~/LIBERO
pip install -e ~/LIBERO
pip install robosuite==1.4.1 bddl==1.0.1 easydict gym==0.25.2 cloudpickle h5py
pip install -e ".[dev]" pyyaml            # this repo
# Datasets (HDF5 demos), saved under ~/LIBERO/libero/datasets by default:
python ~/LIBERO/benchmark_scripts/download_libero_datasets.py --datasets libero_spatial --use-huggingface
python ~/LIBERO/benchmark_scripts/download_libero_datasets.py --datasets libero_90 --use-huggingface
export MUJOCO_GL=egl                      # headless rendering on the GPU machine
```

LIBERO asks for a config folder on first import; accept the defaults. Check with:

```bash
python -c "from robovideo.sim import libero_utils as lu; print(lu.list_tasks('libero_spatial')[0])"
pytest tests/                              # CPU tests, no LIBERO needed
```

## 2. Cosmos-Predict2.5 environment (fine-tuning and generation)

```bash
git clone https://github.com/nvidia-cosmos/cosmos-predict2.5.git ~/cosmos-predict2.5
cd ~/cosmos-predict2.5 && uv python install && uv sync --extra=cu128
huggingface-cli login                     # accept the Cosmos model license on Hugging Face first
export COSMOS_REPO=~/cosmos-predict2.5 COSMOS_PYTHON=~/cosmos-predict2.5/.venv/bin/python
```

Follow `docs/setup.md` in that repo if the CUDA version differs (it also offers Docker).
`scripts/policy/run_pilot.sh finetune` copies our experiment file
(`robovideo/generation/finetune/cosmos_libero_lora.py`) into the checkout and launches
training with `$COSMOS_PYTHON`.
