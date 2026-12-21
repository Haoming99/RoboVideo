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
