# RoboVideo

Research code for studying robot videos produced by video generation models: can generated
robot videos be told apart from real ones, and do they help robot learning?

## Building the dataset (start here)

**If you were asked to build the dataset, follow [docs/dataset_build.md](docs/dataset_build.md) and
nothing else.** It covers setup, a smoke test, generation on GPUs, and packaging the dataset to hand
back. The rest of this repository is research code that you do not need to run.

The dataset pairs real robot clips (DROID, BridgeData V2) with clips generated from the same first
frame and instruction by the newest open video models (Cosmos3-Nano, Wan2.2-I2V-A14B).

## Layout

| Path | Contents |
| --- | --- |
| `robovideo/data/` | clip manifest format, real-dataset exporters (DROID, Bridge, Fractal), video IO, dataset packaging |
| `robovideo/generation/` | paired generation from first frame + instruction (Cosmos 3, Cosmos-Predict2.5, Wan2.2) |
| `scripts/dataset/` | the dataset build script |
| `robovideo/detection/` | internal: detection baselines and evaluation; `gemini/` runs Gemini as a zero-shot detector (`docs/internal/gemini_eval.md`) |
| `robovideo/policy/`, `robovideo/sim/`, `scripts/policy/` | internal: policy-learning study (LIBERO) |
| `docs/internal/` | internal runbooks, not part of the dataset build |

## Clip manifest

All code exchanges clips through JSONL manifests (`robovideo/data/manifest.py`): one row per
clip with `clip_id`, `source`, `is_real`, `path` (relative to the manifest), `instruction`,
`first_frame`, `fps`, `num_frames`, `resolution`, `generator`, `pair_id` (real twin of a generated
clip), `seed`, `split`, `suite`, `task_id`, `frame_stride`, `generator_checkpoint`, and a free
`extras` dict.

## Development

```bash
pip install -e ".[data,gen,detect,dev]"
pytest -q tests          # CPU only
```

`--generator dummy` is a CPU stand-in for testing the pipeline; its clips are trivially detectable.
Work happens on branches and lands on `main` through pull requests.
