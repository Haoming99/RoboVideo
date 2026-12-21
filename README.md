# RoboVideo

Research code for two questions about robot videos produced by video generation models:

1. **Detection** – can a model tell generated robot videos from real ones?
2. **Utility** – do generated robot videos help robot learning as much as real ones?

## Layout

| Path | Owner area | Contents |
| --- | --- | --- |
| `robovideo/data/` | shared (detection thread) | clip manifest format, real-dataset exporters (DROID, Bridge), video IO |
| `robovideo/generation/` | shared (detection thread); `finetune/` by utility thread | paired generation from first frame + instruction (Cosmos-Predict2.5, Wan2.2) |
| `robovideo/detection/` | detection | real-vs-generated detectors, baselines, evaluation |
| `robovideo/policy/` | utility | policy learning, IDM, evaluation |
| `robovideo/sim/` | utility | LIBERO data and simulator replay |
| `configs/<area>/`, `scripts/<area>/` | per area | configs and launch scripts |

Work happens on branches and lands on `main` through pull requests.

## Quick start

```bash
git clone https://github.com/Haoming99/RoboVideo.git && cd RoboVideo
conda create -n robovideo python=3.11 -y && conda activate robovideo
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu126   # pick the CUDA build for your driver: https://pytorch.org/get-started/locally/
pip install -e ".[data,gen,detect,dev]"
huggingface-cli login
python scripts/check_env.py
```

## Pilots

| Pilot | Question | Runbook |
| --- | --- | --- |
| Detection | Can a model tell generated robot videos from real ones? | [docs/detection_pilot.md](docs/detection_pilot.md) |
| Utility | Do generated robot videos help policy learning? | [docs/utility_pilot.md](docs/utility_pilot.md) |

Each runbook is self-contained: setup, smoke test, full run, and what to send back.
The quick-start environment above is for the detection pilot. The utility pilot uses its own conda env
(`robovideo-libero`, Python 3.10, created by `scripts/policy/setup_envs.sh`) because LIBERO and robosuite 1.4
need it; follow its runbook for setup.

## Detection pipeline

| Step | Module | Notes |
| --- | --- | --- |
| Export real clips | `robovideo.data.export_rlds` | Streams DROID / Bridge / Fractal RLDS from `gs://gresearch/robotics`; no full download |
| Generate twins | `robovideo.generation.run` | First frame + instruction of each real clip; Cosmos-Predict2.5-2B, Wan2.2-TI2V-5B, Wan2.2-I2V-A14B via diffusers; `--shard/--num_shards` for one process per GPU; `--checkpoint`, `--lora`, `--init_video --strength` |
| Merge manifests | `robovideo.data.merge` | |
| Standardize | `robovideo.detection.prepare` | Removes resolution, fps, length, encoder and first-frame shortcuts; splits by real clip |
| Features | `robovideo.detection.features` | `handcrafted` (CPU), `dinov2`, `videomae`, `vjepa2` |
| Evaluate | `robovideo.detection.evaluate` | Linear probe; in-distribution, leave-one-generator-out, robustness |
| Show | `robovideo.detection.grid` | Side-by-side or blind-quiz video |

`--generator dummy` is a CPU stand-in for testing; its clips are trivially detectable.

## Clip manifest

All pipelines exchange clips through JSONL manifests (`robovideo/data/manifest.py`): one row per
clip with `clip_id`, `source`, `is_real`, `path` (relative to the manifest), `instruction`,
`first_frame`, `fps`, `num_frames`, `resolution`, `generator`, `pair_id` (real twin of a generated
clip), `seed`, `split`, `suite`, `task_id`, `frame_stride`, `generator_checkpoint`, and a free
`extras` dict.
