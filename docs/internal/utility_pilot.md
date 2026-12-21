> **Internal research runbook. Not part of the dataset build:** if you are building the dataset, use [docs/dataset_build.md](../dataset_build.md) instead.

# Utility pilot: do generated robot videos help policy learning?

This runbook is self-contained: someone with GPU access can run the whole pilot from it.
Full research design: [experimental design doc](https://claude.ai/artifact/Fx2q4cXMpWxE1i2wJZhiLB).

**What you need:** a Linux machine with 3 GPUs (H100s, 80 GB), CUDA 12.x drivers, conda,
git, ~150 GB free disk, internet access to GitHub, PyPI and Hugging Face, and a Hugging Face
account that has accepted the license of
[nvidia/Cosmos-Predict2.5-2B](https://huggingface.co/nvidia/Cosmos-Predict2.5-2B).

**Time:** setup ~1 hour, smoke test ~30 minutes, pilot ~2 to 3 days of GPU time (estimate).

**What you send back:** one file, `utility_pilot_results.tar.gz` (step 5).

All commands run from the repository root.

## 1. Set up (once, ~1 hour)

```bash
git clone https://github.com/Haoming99/RoboVideo.git && cd RoboVideo
bash scripts/policy/setup_envs.sh
```

This creates the conda env `robovideo-libero` (Python 3.10, LIBERO simulator, this repo),
clones [cosmos-predict2.5](https://github.com/nvidia-cosmos/cosmos-predict2.5) to
`~/cosmos-predict2.5` with its own environment, and downloads the LIBERO-Spatial and
LIBERO-90 demos. If your CUDA is not 12.8, set `CUDA_EXTRA` (for example `cu126`) as
described in cosmos-predict2.5's `docs/setup.md`.

Then, in every new shell:

```bash
conda activate robovideo-libero
export MUJOCO_GL=egl COSMOS_REPO=~/cosmos-predict2.5 COSMOS_PYTHON=~/cosmos-predict2.5/.venv/bin/python
huggingface-cli login        # once
```

## 2. Smoke test (~30 minutes, 1 GPU)

```bash
bash scripts/policy/smoke_test.sh
```

It runs every stage on 3 demos: unit tests, LIBERO rendering, policy training and
evaluation, one zero-shot Cosmos clip, IDM training and labelling, and simulator replay.
It ends with `SMOKE TEST PASSED`. If it fails, send the full terminal output and stop here.

## 3. Run the pilot (~2-3 days)

Run the stages in order. Each one can be re-run; finished outputs are reused where possible.
Use `tmux` or `screen`, since several stages take hours.

| # | Command | GPUs | Time (estimate) | Produces |
| --- | --- | --- | --- | --- |
| 1 | `bash scripts/policy/run_pilot.sh export` | 0 | ~1 h | `data/libero/`, `data/cosmos_libero/` |
| 2 | `bash scripts/policy/run_pilot.sh finetune` | 3 | ~15-20 h | `runs/cosmos/...` LoRA checkpoint; prints its path |
| 3 | `export COSMOS_CKPT=<path printed by step 2>` | | | |
| 4 | `bash scripts/policy/run_pilot.sh idm` | 1 | ~2-4 h | `runs/idm/pilot_spatial/idm.pt` (can run during step 2 if a GPU is free: `NUM_GPUS=2` for step 2) |
| 5 | `bash scripts/policy/run_pilot.sh generate` | 3 | ~8-20 h | `data/gen/cosmos_lora/libero_spatial/` (2,000 clips + manifest) |
| 6 | `bash scripts/policy/run_pilot.sh label` | 1 | <1 h | IDM-labelled trajectories |
| 7 | `bash scripts/policy/run_pilot.sh replay` | 0 | ~1-2 h | replay metrics and re-rendered trajectories |
| 8 | `bash scripts/policy/run_pilot.sh policies` | 3 | ~10-20 h | 20 trained + evaluated policies in `runs/policy/pilot/` |
| 9 | `bash scripts/policy/run_pilot.sh summarize` | 0 | 1 min | `runs/policy/pilot/summary.md` |

Checks worth a glance along the way:

- After step 5: open a few clips in `data/gen/cosmos_lora/libero_spatial/clips/`. The
  robot arm should move toward the object named in the instruction.
- After step 4: `runs/idm/pilot_spatial/log.jsonl` reports `val_l1_move` and
  `val_grip_acc` on held-out demos; gripper accuracy should be well above 0.9.
- After step 7: the script prints the replay success rate of generated clips. Any value
  is a result, but 0 % usually means a bug (please send the output).

## 4. Where outputs go

- `data/`: exported demos, generated clips, trajectories (large; do not send).
- `runs/cosmos/`: Cosmos checkpoints (large; do not send).
- `runs/idm/`, `runs/policy/pilot/<condition>/seed<k>/`: checkpoints, `log.jsonl`,
  `eval_libero_spatial/results.json` and evaluation videos.
- `runs/policy/pilot/logs/`: one log per policy run.

## 5. Send results back

```bash
bash scripts/policy/collect_results.sh
```

Send `utility_pilot_results.tar.gz` (a few hundred MB at most: tables, logs, metrics,
sample videos, and sample generated vs real clips; no datasets or checkpoints).

## What the pilot measures

Benchmark: LIBERO-Spatial (10 tasks, 50 human demos each). Policy: an image-only Diffusion
Policy (third-person frame + task id, no wrist camera or proprioception, because generated
videos have neither). Every condition uses the same training steps and hyperparameters and is
evaluated with the standard 50 episodes per task, 2 seeds each.

The video model (Cosmos-Predict2.5-2B + LoRA) and the inverse dynamics model (IDM) are
trained only on LIBERO-90 and LIBERO-Spatial demos 0-9. Generated clips start from a real
demo's first frame and instruction; the IDM turns them into actions.

| Config (`configs/policy/pilot/`) | Data per task | Question |
| --- | --- | --- |
| e1_real10 | 10 real | baseline, low data |
| e1_real50 | 50 real | baseline, full data |
| e1_real10_gen | 10 real + 200 generated | does generated data help at low data? |
| e1_real50_gen | 50 real + 200 generated | does it still help at full data? |
| e1_gen | 200 generated | can generated data replace real? |
| e2_rgt | real demos 10-49, true actions | upper bound for the decomposition |
| e2_ridm | real demos 10-49, IDM actions | cost of label error alone |
| e2_gidm | 1 generated clip per demo 10-49 | full generated pipeline, matched count |
| e2_greplay | e2_gidm's actions re-executed in the simulator | the generator's motion with physics and labels repaired |
| e2_gidm_replay_ok | e2_gidm clips whose replay succeeds | value of physically consistent clips |

Reading the gaps: e2_rgt − e2_ridm is label error; e2_ridm − e2_gidm is what the generated
video itself costs; e2_greplay vs e2_gidm is how much a simulator check repairs.

## Code map

| Path | Purpose |
| --- | --- |
| `robovideo/sim/export_libero.py` | LIBERO HDF5 → trajectories, clips, manifest, Cosmos training folder |
| `robovideo/generation/finetune/` | Cosmos LoRA experiment config and paired generation |
| `robovideo/policy/idm.py` | inverse dynamics model: train, label clips |
| `robovideo/sim/replay.py` | replay labelled actions in LIBERO |
| `robovideo/policy/train_policy.py`, `eval_libero.py` | Diffusion Policy training and LIBERO evaluation |
| `robovideo/policy/trajstore.py` | the trajectory file format |
| `scripts/policy/` | setup, smoke test, pilot stages, results packing |

## Troubleshooting

- **LIBERO asks "Do you want to specify a custom path"**: `~/.libero/config.yaml` is missing;
  re-run `scripts/policy/setup_envs.sh` (it writes that file).
- **`EGL` / `GLEW` / rendering errors**: make sure `MUJOCO_GL=egl` is set and the NVIDIA
  driver's EGL library is installed (`libegl1`). `MUJOCO_GL=osmesa` works too, but slower.
- **Cosmos 401/403 from Hugging Face**: accept the model license on its Hugging Face page
  and run `huggingface-cli login` again.
- **Cosmos out of memory or too slow**: lower the resolution with
  `LIBERO_COSMOS_H=384 LIBERO_COSMOS_W=384` for fine-tuning and pass `--height 384 --width 384`
  to generation (edit the `generate` stage in `run_pilot.sh`).
