> **Internal research runbook. Not part of the dataset build:** if you are building the dataset, use [docs/dataset_build.md](../dataset_build.md) instead.

# Detection pilot runbook (real vs generated robot videos)

This page is everything needed to run the detection pilot on a GPU machine and send
the results back. It assumes no prior context. Expected hands-on time is about 30
minutes; the rest runs unattended.

**What it does:** takes 100 real robot clips from DROID and 100 from BridgeData V2,
generates a "fake twin" of each with two open video models (Wan2.2-TI2V-5B and
Cosmos-Predict2.5-2B) from the same first frame and instruction, then trains and
evaluates simple real-vs-generated detectors.

## 0. Requirements

| | Needed |
| --- | --- |
| GPUs | 1 or more NVIDIA GPUs with at least 48 GB memory (tested target: 3x H100 80 GB) |
| Disk | about 80 GB free: model weights (roughly 60 GB in the Hugging Face cache) plus videos |
| Network | Hugging Face (model weights) and `storage.googleapis.com` (robot datasets, public, no account) |
| Accounts | A Hugging Face account and token. Some model pages ask you to accept a license first |
| Software | Linux, conda or venv, CUDA driver for CUDA 12.x |

Run long stages inside `tmux` or `screen` so they survive a dropped SSH session.

## 1. Set up the environment

```bash
git clone https://github.com/Haoming99/RoboVideo.git
cd RoboVideo
conda create -n robovideo python=3.11 -y
conda activate robovideo
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu126   # pick the CUDA build for your driver: https://pytorch.org/get-started/locally/
pip install -e ".[data,gen,detect,dev]"

huggingface-cli login                     # paste a token from https://huggingface.co/settings/tokens
# Optional: put the large model cache on a big disk
# export HF_HOME=/path/to/big/disk/hf_cache
```

Then open these pages while logged in and click "Agree" if a license prompt appears:
[Cosmos-Predict2.5-2B](https://huggingface.co/nvidia/Cosmos-Predict2.5-2B),
[Wan2.2-TI2V-5B-Diffusers](https://huggingface.co/Wan-AI/Wan2.2-TI2V-5B-Diffusers).

## 2. Check the machine

```bash
python scripts/check_env.py
pytest -q tests                           # about 20 s, CPU only
```

Every line of `check_env.py` should say `[ ok ]`. If not, see Troubleshooting below.

## 3. Export real clips (CPU, about 10 minutes)

```bash
STAGE=export bash scripts/pilot/run_pilot.sh
```

Creates `datasets/pilot/real.jsonl` and `datasets/pilot/real/*.mp4` (about 200 clips).

## 4. Smoke test the generators (1 GPU, under an hour)

```bash
STAGE=smoke GPUS=0 bash scripts/pilot/run_pilot.sh
```

This downloads both models (the first run takes a while) and generates 2 clips per model.
At the end of each model's run a line like this is printed:

```
{"generator": "wan2.2-ti2v-5b", "clips": 2, "mean_s": 123.4, ...}
```

**Send these two lines (seconds per clip) to the team before continuing**, so they can
confirm the full run size. If a model fails here, send the full error output.

## 5. Run the pilot (all GPUs, unattended)

```bash
GPUS=0,1,2 bash scripts/pilot/run_pilot.sh
```

Stages run in order: generate, prepare, features, evaluate, grid. Each stage resumes
where it stopped, so after an interruption run the same command again. To run one
stage only: `STAGE=generate GPUS=0,1,2 bash scripts/pilot/run_pilot.sh`.

Generation logs: `datasets/pilot/gen_<model>_shard<i>.log`.

Size knobs (environment variables): `N_PER_DATASET` (default 100 real clips per dataset),
`GENERATORS` (default `"wan2.2-ti2v-5b cosmos2.5-2b"`), `FEATURES`
(default `"handcrafted dinov2 videomae vjepa2"`).

## 6. Send results back

```bash
bash scripts/pilot/pack_results.sh
```

This writes `pilot_results_<host>_<date>.tar.gz` (tens of MB) containing:

| File | What it is |
| --- | --- |
| `results/results.md`, `results/results.json` | Detection numbers: AUC, accuracy, TPR at 1% FPR per generator, leave-one-generator-out, and after re-compression / downscaling |
| `real_vs_generated.mp4` | Side-by-side real clip and its generated twins, for presentations |
| `quiz.mp4`, `quiz.mp4.key.txt` | Blind version (columns shuffled, unlabeled) plus the answer key |
| `timing/`, `logs/` | Seconds per generated clip and generation logs |
| `all.jsonl`, `*_index.jsonl`, `env.txt` | Manifests, splits, git commit and package versions |

Send the archive to the team. Raw videos stay on the machine in `datasets/pilot/`;
keep them, since later experiments reuse them.

## Troubleshooting

| Symptom | Fix |
| --- | --- |
| `check_env.py` fails on GCS | The bucket is public. Behind a proxy or firewall, copy a few shards instead: `gsutil -m cp gs://gresearch/robotics/droid/1.0.1/{dataset_info.json,features.json,droid_101-train.tfrecord-0000*} local/droid/1.0.1/` and add `--data_dir local/droid/1.0.1` to the export command in `scripts/pilot/run_pilot.sh` |
| `401` / `GatedRepoError` from Hugging Face | Run `huggingface-cli login` and accept the license on the model page |
| CUDA out of memory | Use GPUs with 80 GB, or lower `--height` (for example `--height 480`) in the generate stage |
| `module 'diffusers' has no attribute 'Cosmos2_5_PredictBasePipeline'` | `pip install -U diffusers` (needs 0.36 or newer) |
| A clip is skipped in `prepare` with "frames after resampling" | That clip is too short; skipping is expected for a few clips |
| Anything else | Send the command, the full error and `env.txt` from `pack_results.sh` |

## What the pipeline controls for

Detectors can cheat by reading resolution, frame rate, length, the video encoder or the
identical first frame. `robovideo.detection.prepare` resizes each generated clip to its real
twin's resolution, uses the same frame rate, length and crop for every clip, drops the
conditioning frame and re-encodes everything with one fixed H.264 setting. Train, validation
and test splits are assigned per real clip, so a real clip and its twins never cross splits.
