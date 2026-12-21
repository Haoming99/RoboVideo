"""Train a Diffusion Policy on one data condition.

Every condition trains for the same number of gradient steps with the same
hyperparameters, so only the data differs.

    python -m robovideo.policy.train_policy --config configs/policy/pilot/real10.yaml seed=1
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm

from robovideo.policy.data import PolicyDataset, load_sources
from robovideo.policy.diffusion_policy import DiffusionPolicy, DPConfig
from robovideo.policy.train_utils import EMA, load_config, set_seed


def task_keys(cfg: dict) -> list[str]:
    return [f"{cfg['suite']}/{i}" for i in range(cfg["num_tasks"])]


def save_policy(path, model: DiffusionPolicy, ema: EMA, task_index: dict, cfg: dict, step: int):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model_cfg": model.config_dict(), "state_dict": ema.model.state_dict(),
                "task_index": task_index, "train_config": cfg, "step": step}, path)


def load_policy(path, device="cpu") -> tuple[DiffusionPolicy, dict, dict]:
    ck = torch.load(path, map_location=device, weights_only=False)
    mc = dict(ck["model_cfg"])
    mc["unet_dims"] = tuple(mc["unet_dims"])
    m = DiffusionPolicy(DPConfig(**mc))
    m.load_state_dict(ck["state_dict"])
    return m.to(device).eval(), ck["task_index"], ck["train_config"]


def train(cfg: dict):
    seed = cfg.get("seed", 0)
    set_seed(seed)
    device = cfg.get("device", "cuda" if torch.cuda.is_available() else "cpu")
    keys = task_keys(cfg)
    task_index = {k: i for i, k in enumerate(keys)}

    # Data selection uses a fixed seed (data_seed) so training seeds vary only the model.
    sources = load_sources(cfg["data"], seed=cfg.get("data_seed", 0))
    for s in sources:
        bad = [t.traj_id for t in s.trajs if f"{t.suite}/{t.task_id}" not in task_index]
        if bad:
            raise ValueError(f"source {s.name} has trajectories outside {cfg['suite']}: {bad[:3]}")
    mcfg = DPConfig(num_tasks=len(keys), **cfg.get("model", {}))
    ds = PolicyDataset(sources, mcfg.horizon, task_index)
    steps = cfg.get("steps", 30000)
    bs = cfg.get("batch_size", 64)
    sampler = ds.sampler(steps * bs, seed)
    dl = DataLoader(ds, batch_size=bs, shuffle=sampler is None, sampler=sampler, drop_last=True,
                    num_workers=cfg.get("num_workers", 8), pin_memory=device == "cuda",
                    persistent_workers=cfg.get("num_workers", 8) > 0)

    out = Path(cfg["out_dir"])
    out.mkdir(parents=True, exist_ok=True)
    summary = {s.name: {"trajectories": len(s.trajs), "frames": sum(t.num_frames for t in s.trajs)} for s in sources}
    (out / "config.json").write_text(json.dumps({**cfg, "data_summary": summary}, indent=2))
    print(json.dumps(summary, indent=2))

    model = DiffusionPolicy(mcfg).to(device)
    ema = EMA(model, cfg.get("ema_decay", 0.999))
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.get("lr", 1e-4), weight_decay=1e-6)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, cfg.get("lr", 1e-4), total_steps=steps, pct_start=0.02,
                                                anneal_strategy="cos")
    log = open(out / "log.jsonl", "a")
    step, t0 = 0, time.time()
    pbar = tqdm(total=steps, desc=out.name)
    while step < steps:
        for batch in dl:
            batch = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
            model.train()
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device == "cuda"):
                loss = model.loss(batch)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            ema.update(model, step)
            step += 1
            pbar.update(1)
            if step % 100 == 0:
                log.write(json.dumps({"step": step, "loss": loss.item(), "sec": time.time() - t0}) + "\n")
                log.flush()
                pbar.set_postfix(loss=f"{loss.item():.4f}")
            if step % cfg.get("save_every", 10000) == 0 or step >= steps:
                save_policy(out / "policy.pt", model, ema, task_index, cfg, step)
            if step >= steps:
                break
    print(f"saved {out / 'policy.pt'}")
    return out / "policy.pt"


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", required=True)
    p.add_argument("overrides", nargs="*")
    p.add_argument("--eval", action="store_true", help="run LIBERO evaluation after training")
    args = p.parse_args(argv)
    cfg = load_config(args.config, args.overrides)
    cfg.setdefault("out_dir", f"runs/policy/{Path(args.config).stem}/seed{cfg.get('seed', 0)}")
    ckpt = train(cfg)
    if args.eval:
        from robovideo.policy.eval_libero import evaluate_checkpoint

        evaluate_checkpoint(ckpt, **cfg.get("eval", {}))


if __name__ == "__main__":
    main()
