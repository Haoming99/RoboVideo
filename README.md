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

## Install

```bash
pip install -e ".[data,gen,detect,dev]"     # or only the extras you need
```

## Detection pilot (quick start)

```bash
# 1. Smoke test: export clips, generate 2 clips per model, print seconds per clip
STAGE=export bash scripts/pilot/run_pilot.sh
STAGE=smoke  bash scripts/pilot/run_pilot.sh

# 2. Full quick pilot on 3 GPUs (100 DROID + 100 Bridge real clips, 2 generators)
GPUS=0,1,2 bash scripts/pilot/run_pilot.sh
```

Outputs: `outputs/pilot/results/results.md` (AUC / accuracy / TPR at 1% FPR per generator,
leave-one-generator-out, and under re-encoding and downscaling), plus
`outputs/pilot/real_vs_generated.mp4` (side-by-side grid) and `outputs/pilot/quiz.mp4`
(blind version with an answer key) for showing collaborators.

### Pipeline

| Step | Module | Notes |
| --- | --- | --- |
| Export real clips | `robovideo.data.export_rlds` | Streams DROID / Bridge / Fractal RLDS from `gs://gresearch/robotics`; no full download |
| Generate twins | `robovideo.generation.run` | First frame + instruction of each real clip; Cosmos-Predict2.5-2B, Wan2.2-TI2V-5B, Wan2.2-I2V-A14B via diffusers; `--shard/--num_shards` for one process per GPU; `--checkpoint`, `--lora`, `--init_video --strength` |
| Merge manifests | `robovideo.data.merge` | |
| Standardize | `robovideo.detection.prepare` | Fakes resized to the twin's native resolution, same fps / length / crop, one fixed H.264 encode, conditioning frame dropped. Splits by real clip so twins never cross splits |
| Features | `robovideo.detection.features` | `handcrafted` (CPU), `dinov2`, `videomae`, `vjepa2` |
| Evaluate | `robovideo.detection.evaluate` | Linear probe; in-distribution, leave-one-generator-out, robustness |
| Show | `robovideo.detection.grid` | Side-by-side or blind-quiz video |

`--generator dummy` is a CPU stand-in for testing the pipeline; its clips are trivially detectable.

### Shortcut controls

A detector can trivially separate real and generated clips by resolution, frame
rate, length, encoder or the shared first frame. `prepare` removes all of these, so
any remaining signal comes from the generated content itself.
