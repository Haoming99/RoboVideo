# LIBERO-Spatial pilot

Goal: a first, honest answer to "do generated robot videos help a policy as much as real
ones?" plus a first look at where the gap comes from. Full design:
[experimental design doc](https://claude.ai/artifact/Fx2q4cXMpWxE1i2wJZhiLB).

## Data flow

1. **Export** (`robovideo.sim.export_libero`). LIBERO HDF5 demos become trajectories
   (`.npz`, frames + actions, see `robovideo/policy/trajstore.py`), real clips with first
   frames, and a manifest. Frames are rotated upright once, here and in the live env.
2. **Fine-tune Cosmos-Predict2.5-2B with LoRA** on LIBERO-90 (all demos) plus
   LIBERO-Spatial demos 0-9 at 10 fps (stride 2). The video model never sees demos 10-49.
3. **Generate** 4 clips per LIBERO-Spatial first frame (200 per task), from the first frame
   and the instruction only. Each generated row has `pair_id` = its real clip.
4. **IDM** (`robovideo.policy.idm`) trained on the same real data as the video model.
   It labels every generated clip (`gen_idm`) and, for the decomposition, real demos
   with their true actions hidden (`real_idm`).
5. **Replay** (`robovideo.sim.replay`). IDM actions are executed in the simulator from
   the exact state of the paired real demo: success rate, pixel error, and a re-rendered
   trajectory (`gen_replay`) whose video and actions agree by construction.
6. **Policies**: image-only Diffusion Policy (third-person frame + task id; no wrist camera
   or proprioception, since generated videos have neither). Same steps and hyperparameters
   in every condition; evaluated with the standard 50 episodes per task.

## Conditions (configs/policy/pilot/)

| Config | Data per task | Question |
| --- | --- | --- |
| e1_real10 | 10 real | baseline, low data |
| e1_real50 | 50 real | baseline, full data |
| e1_real10_gen | 10 real + 200 generated | does generated data help at low data? |
| e1_real50_gen | 50 real + 200 generated | does it still help at full data? |
| e1_gen | 200 generated | can generated data replace real? |
| e2_rgt | demos 10-49, true actions, stride 2 | upper bound |
| e2_ridm | demos 10-49, IDM actions | cost of label error alone |
| e2_gidm | 1 generated clip per demo 10-49 first frame | full generated pipeline, matched count |
| e2_greplay | IDM actions of e2_gidm, re-executed in sim | generator's motion plan with physics and labels repaired |
| e2_gidm_replay_ok | only e2_gidm clips whose replay succeeds | value of physically consistent clips (count varies) |

Gaps: e2_rgt − e2_ridm = label error; e2_ridm − e2_gidm = what the generated video
itself costs (appearance + dynamics); e2_greplay vs e2_gidm = how much a simulator check
repairs. Appearance vs dynamics (SDEdit re-noising) comes after the pilot.

## Running

```bash
bash scripts/policy/run_pilot.sh export
bash scripts/policy/run_pilot.sh finetune && export COSMOS_CKPT=...   # path printed at the end
bash scripts/policy/run_pilot.sh idm          # can run while Cosmos trains, on a free GPU
bash scripts/policy/run_pilot.sh generate
bash scripts/policy/run_pilot.sh label
bash scripts/policy/run_pilot.sh replay
bash scripts/policy/run_pilot.sh policies     # 10 conditions x 2 seeds, evaluated after training
bash scripts/policy/run_pilot.sh summarize
```

## Cost estimate (3 H100s, not yet measured)

| Stage | GPU-hours (guess) |
| --- | --- |
| Cosmos LoRA fine-tune (6k iters, 480x480, 93 frames) | 40-60 |
| Generation (2,000 clips) | 20-60 |
| IDM | 5-10 |
| 20 policy runs (30k steps) + evaluation | 30-60 |
| **Total** | **~100-200, about 2-3 days on 3 GPUs** |

Things to check on the first real run: Cosmos throughput at 480x480 (lower to 384 if
slow), whether 93 frames at 10 fps covers LIBERO-Spatial demos (most finish within ~70
frames), and IDM validation error on demos 10-49 before labelling anything.
