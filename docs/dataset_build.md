# Building the real vs generated robot video dataset

This is the only part of this repository you need to run. It produces one dataset
folder (and a `.tar` of it) to hand back to the research team. Hands-on time is about
an hour; generation then runs unattended for roughly 8 hours on 3 H100s.

**What gets built:** real robot clips from DROID (Franka arm) and BridgeData V2 (WidowX
arm), and for each real clip one "generated twin" per video model, produced from the
real clip's first frame and its task instruction. Default models:

| Model | Released | Size | Why |
| --- | --- | --- | --- |
| [Cosmos3-Nano](https://huggingface.co/nvidia/Cosmos3-Nano) | May 2026 | 16B | Newest NVIDIA Cosmos world model that fits one 80 GB GPU |
| [Wan2.2-I2V-A14B](https://huggingface.co/Wan-AI/Wan2.2-I2V-A14B-Diffusers) | Jul 2025 | 27B MoE (14B active) | Newest Wan with open weights (Wan 2.6, 2.7 and 3.0 are API-only) |

Optional: `cosmos3-super-i2v-4step` (64B distilled, spread across all GPUs; experimental),
and the older `cosmos2.5-2b` and `wan2.2-ti2v-5b`.

## 0. Requirements

| | Needed |
| --- | --- |
| GPUs | NVIDIA GPUs with 80 GB memory (target: 3x H100 80 GB) |
| Disk | about 200 GB free: model weights (about 120 GB in the Hugging Face cache) plus videos |
| Network | `huggingface.co` (model weights) and `storage.googleapis.com` (robot datasets, public, no account) |
| Accounts | A Hugging Face account and read token |
| Software | Linux, conda, an NVIDIA driver that supports CUDA 12.x |

Run long stages inside `tmux` or `screen` so they survive a dropped SSH session.

## 1. Set up

```bash
git clone https://github.com/Haoming99/RoboVideo.git
cd RoboVideo
conda create -n robovideo python=3.11 -y
conda activate robovideo
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu126   # pick the build for your driver: https://pytorch.org/get-started/locally/
pip install -e ".[data,gen]"
huggingface-cli login                       # paste a read token from https://huggingface.co/settings/tokens
# Optional: keep model weights on a large disk
# export HF_HOME=/path/to/large/disk/hf_cache
```

While logged in to Hugging Face in a browser, open these pages and accept the access
conditions where asked (access to the Guardrail repo can take a little while to be granted):

- https://huggingface.co/nvidia/Cosmos-1.0-Guardrail (required by Cosmos 3's built-in safety check)
- https://huggingface.co/nvidia/Cosmos3-Nano
- https://huggingface.co/Wan-AI/Wan2.2-I2V-A14B-Diffusers

## 2. Check the machine

```bash
python scripts/check_env.py
```

Every line should say `[ ok ]`. If not, see Troubleshooting.

## 3. Export real clips (CPU, about 15 minutes)

```bash
STAGE=export bash scripts/dataset/build_dataset.sh
```

Writes `datasets/build/real.jsonl` and `datasets/build/real/` (100 DROID + 100 Bridge clips
by default, so 200 real clips; set `N_PER_DATASET` to change).

## 4. Smoke test (1 GPU, under an hour including model downloads)

```bash
STAGE=smoke GPUS=0 bash scripts/dataset/build_dataset.sh
```

Generates 2 clips per model into `datasets/build/smoke/` and prints one line per model:

```
{"generator": "cosmos3-nano", "clips": 2, "mean_s": 61.2, ...}
```

**Send these lines (seconds per clip) to the research team and wait for a go-ahead**,
in case they want to change the dataset size. Also open one or two of the smoke videos to
check they show a robot doing the task. If a model fails, send the full error.

## 5. Generate (all GPUs, unattended)

```bash
GPUS=0,1,2 STAGE=generate bash scripts/dataset/build_dataset.sh
```

One process per GPU per model; logs are in `datasets/build/logs/`. Generation resumes where
it stopped, so after any interruption run the same command again. Rough cost at the defaults
(200 real clips, so 200 generated clips per model, 480p, about 5 s per clip) from the model
makers' published H100 timings: Wan2.2-I2V-A14B about 5.5 minutes per clip (about 6 hours on
3 GPUs), Cosmos3-Nano about 1 minute per clip (about 1.5 hours on 3 GPUs). The smoke test gives the real numbers.

## 6. Package the dataset

```bash
STAGE=package bash scripts/dataset/build_dataset.sh
```

Creates `release/robovideo_rvg_v0/` and `release/robovideo_rvg_v0.tar`. **Hand back the
`.tar`** (or the folder). It contains:

| Path | Contents |
| --- | --- |
| `matched/` | Every clip, real and generated, in one matched format for detection (same resolution, frame rate, length and encoding within each real/generated group, opaque file names) |
| `labels.jsonl` | Which `matched/` file is real or generated, and by which model |
| `manifest.jsonl` | Full metadata: instruction, prompt, seed, source dataset, paths |
| `raw/` | Real clips as recorded and generated clips exactly as the models produced them |
| `first_frames/`, `stats.json`, `SHA256SUMS`, `build_logs/` | Conditioning frames, counts, checksums, logs and environment |

Keep `datasets/build/` until the team confirms the dataset is complete.

## Settings

All are environment variables for `scripts/dataset/build_dataset.sh`:

| Variable | Default | Meaning |
| --- | --- | --- |
| `N_PER_DATASET` | `100` | Real clips per source dataset (200 real clips with the default two datasets) |
| `DATASETS` | `droid bridge` | Source datasets (`fractal` also available) |
| `GENERATORS` | `cosmos3-nano wan2.2-i2v-a14b` | Video models |
| `SEEDS` | `0` | Generated clips per real clip and model (e.g. `"0 1"` for two) |
| `GPUS` | `0,1,2` | GPUs to use |
| `SECONDS_MATCHED` | `4` | Length of each `matched/` clip |
| `WORK`, `RELEASE` | `datasets/build`, `release/robovideo_rvg_v0` | Output locations |

## Troubleshooting

| Symptom | Fix |
| --- | --- |
| `401`, `403` or `GatedRepoError` from Hugging Face | `huggingface-cli login`, then accept the conditions on the model pages above (including Cosmos-1.0-Guardrail) |
| `cosmos_guardrail` not installed | `pip install cosmos_guardrail` |
| `diffusers` has no `Cosmos3OmniPipeline` | `pip install -U "diffusers>=0.43"` |
| CUDA out of memory | Make sure nothing else runs on the GPU; generation needs a free 80 GB GPU per process |
| GCS check fails | The bucket is public. Behind a firewall, copy shards with `gsutil -m cp gs://gresearch/robotics/droid/1.0.1/{dataset_info.json,features.json,droid_101-train.tfrecord-0000*} local/droid/1.0.1/` and pass `--data_dir local/droid/1.0.1` to the export command in the script |
| `package` prints "skip pair ..." | A real clip or its twin was too short; a few skips are expected |
| Anything else | Send the command, the full error, and `pip freeze` output |
