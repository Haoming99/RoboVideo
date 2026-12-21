"""Inverse dynamics model (IDM): frames -> actions, used to pseudo-label videos.

The IDM sees a short window of frames around a transition k -> k + 1 (stacked along the
channel axis) and predicts the S = frame_stride control actions of that transition.
Translation dims use an L1 loss, the gripper dim a logistic loss on its sign.

Train::

    python -m robovideo.policy.idm train --config configs/policy/pilot/idm.yaml

Label generated clips listed in a manifest (writes trajectories with source=gen_idm)::

    python -m robovideo.policy.idm label --ckpt runs/idm/idm.pt \
        --manifest data/gen/cosmos_lora/manifest.jsonl --out_dir data/.../traj/gen_idm

Label real trajectories, ignoring their true actions (the R-IDM condition)::

    python -m robovideo.policy.idm label --ckpt runs/idm/idm.pt \
        --traj_glob 'data/.../traj/real/*.npz' --out_dir data/.../traj/real_idm
"""

from __future__ import annotations

import argparse
import glob
import json
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import yaml
from torch.utils.data import DataLoader
from tqdm import tqdm

from robovideo.policy.data import IDMDataset, idm_window, load_sources
from robovideo.policy.nets import ColorJitter, RandomShift, resnet18_gn, to_float_image
from robovideo.policy.trajstore import ACTION_DIM, PAD_ACTION, Trajectory, restride
from robovideo.policy.train_utils import set_seed


@dataclass
class IDMConfig:
    frame_stride: int = 2
    context: int = 1
    image_size: int = 128
    hidden: int = 512


class IDM(nn.Module):
    def __init__(self, cfg: IDMConfig):
        super().__init__()
        self.cfg = cfg
        n_frames = 2 + 2 * cfg.context
        self.aug = nn.Sequential(RandomShift(pad=6), ColorJitter(0.2))
        self.encoder = resnet18_gn(3 * n_frames, cfg.hidden)
        self.head = nn.Sequential(nn.Mish(), nn.Linear(cfg.hidden, cfg.hidden), nn.Mish(),
                                  nn.Linear(cfg.hidden, cfg.frame_stride * ACTION_DIM))

    def forward(self, frames_u8: torch.Tensor) -> torch.Tensor:
        """(B, W, H, W, 3) uint8 -> raw predictions (B, S, 7); gripper as a logit."""
        x = to_float_image(frames_u8)
        if x.shape[-1] != self.cfg.image_size:
            x = F.interpolate(x, size=self.cfg.image_size, mode="bilinear", align_corners=False)
        out = self.head(self.encoder(self.aug(x)))
        return out.view(-1, self.cfg.frame_stride, ACTION_DIM)

    def loss(self, batch: dict) -> tuple[torch.Tensor, dict]:
        pred = self(batch["frames"])
        tgt = batch["actions"]
        l_move = F.l1_loss(pred[..., :6], tgt[..., :6])
        l_grip = F.binary_cross_entropy_with_logits(pred[..., 6], (tgt[..., 6] > 0).float())
        with torch.no_grad():
            grip_acc = ((pred[..., 6] > 0) == (tgt[..., 6] > 0)).float().mean()
        return l_move + 0.1 * l_grip, {"l1_move": l_move.item(), "grip_acc": grip_acc.item()}

    @torch.no_grad()
    def predict(self, frames_u8: torch.Tensor) -> torch.Tensor:
        """Actions in LIBERO convention: 6 dims clipped to [-1, 1], gripper in {-1, 1}."""
        p = self(frames_u8)
        move = p[..., :6].clamp(-1, 1)
        grip = torch.where(p[..., 6:] > 0, 1.0, -1.0)
        return torch.cat([move, grip], dim=-1)


def save_idm(model: IDM, path: str | Path, extra: dict | None = None):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    torch.save({"cfg": asdict(model.cfg), "state_dict": model.state_dict(), "extra": extra or {}}, path)


def load_idm(path: str | Path, device="cpu") -> IDM:
    ck = torch.load(path, map_location=device, weights_only=False)
    m = IDM(IDMConfig(**ck["cfg"]))
    m.load_state_dict(ck["state_dict"])
    return m.to(device).eval()


# ------------------------------------------------------------------------------ train
def train(cfg: dict):
    set_seed(cfg.get("seed", 0))
    device = cfg.get("device", "cuda" if torch.cuda.is_available() else "cpu")
    mcfg = IDMConfig(**cfg.get("model", {}))
    spec = [dict(s, stride=s.get("stride", mcfg.frame_stride)) for s in cfg["data"]]
    ds = IDMDataset(load_sources(spec, cfg.get("seed", 0)), context=mcfg.context)
    val_spec = cfg.get("val_data")
    val_ds = IDMDataset(load_sources([dict(s, stride=s.get("stride", mcfg.frame_stride)) for s in val_spec]),
                        context=mcfg.context) if val_spec else None
    dl = DataLoader(ds, batch_size=cfg.get("batch_size", 128), shuffle=True, drop_last=True,
                    num_workers=cfg.get("num_workers", 8), persistent_workers=cfg.get("num_workers", 8) > 0)
    model = IDM(mcfg).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.get("lr", 3e-4), weight_decay=1e-4)
    steps = cfg.get("steps", 30000)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, cfg.get("lr", 3e-4), total_steps=steps, pct_start=0.03)
    out = Path(cfg["out_dir"])
    out.mkdir(parents=True, exist_ok=True)
    log = open(out / "log.jsonl", "a")
    step = 0
    pbar = tqdm(total=steps, desc="idm")
    while step < steps:
        for batch in dl:
            batch = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
            model.train()
            loss, info = model.loss(batch)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            step += 1
            pbar.update(1)
            if step % 200 == 0:
                rec = {"step": step, "loss": loss.item(), **info}
                if val_ds is not None and step % cfg.get("val_every", 2000) == 0:
                    rec.update({f"val_{k}": v for k, v in evaluate(model, val_ds, device).items()})
                log.write(json.dumps(rec) + "\n")
                log.flush()
                pbar.set_postfix(loss=f"{loss.item():.3f}")
            if step >= steps:
                break
    save_idm(model, out / "idm.pt", {"train_config": cfg})
    print(f"saved {out / 'idm.pt'}")


@torch.no_grad()
def evaluate(model: IDM, ds: IDMDataset, device, max_batches: int = 50) -> dict:
    model.eval()
    dl = DataLoader(ds, batch_size=256, shuffle=True, num_workers=0)
    l1, acc, n = 0.0, 0.0, 0
    for i, b in enumerate(dl):
        if i >= max_batches:
            break
        pred = model.predict(b["frames"].to(device)).cpu()
        l1 += (pred[..., :6] - b["actions"][..., :6]).abs().mean().item()
        acc += ((pred[..., 6] > 0) == (b["actions"][..., 6] > 0)).float().mean().item()
        n += 1
    model.train()
    return {"l1_move": l1 / max(n, 1), "grip_acc": acc / max(n, 1)}


# ------------------------------------------------------------------------------ label
@torch.no_grad()
def label_frames(model: IDM, frames: np.ndarray, device, batch: int = 256) -> tuple[np.ndarray, np.ndarray]:
    """Label every transition of a clip. Returns actions (F, S, 7) and mask (F, S)."""
    f = len(frames)
    s = model.cfg.frame_stride
    acts = np.tile(PAD_ACTION, (f, s, 1)).astype(np.float32)
    mask = np.zeros((f, s), dtype=bool)
    ks = list(range(f - 1))
    for i in range(0, len(ks), batch):
        idx = ks[i: i + batch]
        win = np.stack([idm_window(frames, k, model.cfg.context) for k in idx])
        acts[idx] = model.predict(torch.from_numpy(win).to(device)).cpu().numpy()
        mask[idx] = True
    return acts, mask


def label(args):
    from robovideo.sim.video_io import read_mp4, resize_frames

    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    model = load_idm(args.ckpt, device)
    s = model.cfg.frame_stride
    out = Path(args.out_dir)
    jobs = []
    if args.manifest:
        rows = [json.loads(l) for l in open(args.manifest) if l.strip()]
        rows = [dict(r, _root=str(Path(args.manifest).parent)) for r in rows if not r.get("is_real", False)]
        jobs = rows[args.shard::args.num_shards]
    else:
        jobs = sorted(glob.glob(args.traj_glob))[args.shard::args.num_shards]

    for job in tqdm(jobs, desc="label"):
        if isinstance(job, dict):  # a generated clip from the manifest
            if int(job.get("frame_stride") or s) != s:
                raise ValueError(f"clip {job['clip_id']} has stride {job.get('frame_stride')}, IDM expects {s}")
            frames = resize_frames(read_mp4(Path(job["_root"]) / job["path"]), model.cfg.image_size)
            extras = job.get("extras") or {}
            meta = {"clip_id": job["clip_id"], "pair_id": job.get("pair_id"), "generator": job.get("generator"),
                    "generator_checkpoint": job.get("generator_checkpoint"), "seed": job.get("seed"),
                    "idm": str(args.ckpt), **extras}
            kw = dict(suite=job["suite"], task_id=int(job["task_id"]), language=job["instruction"],
                      traj_id=job["clip_id"], meta=meta)
            name = job["clip_id"].replace("/", "__")
        else:  # a real trajectory: drop its true actions
            t = restride(Trajectory.load(job), s)
            frames = t.frames[: int(t.action_mask[:, 0].sum()) + 1]
            kw = dict(suite=t.suite, task_id=t.task_id, language=t.language, traj_id=t.traj_id,
                      meta={**t.meta, "idm": str(args.ckpt), "pair_id": t.traj_id})
            name = Path(job).stem
        acts, mask = label_frames(model, frames, device)
        Trajectory(frames=frames, actions=acts, action_mask=mask, source=args.source,
                   frame_stride=s, **kw).save(out / f"{name}.npz")


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("train")
    t.add_argument("--config", required=True)
    t.add_argument("overrides", nargs="*", help="key=value overrides, e.g. steps=1000")
    l = sub.add_parser("label")
    l.add_argument("--ckpt", required=True)
    g = l.add_mutually_exclusive_group(required=True)
    g.add_argument("--manifest")
    g.add_argument("--traj_glob")
    l.add_argument("--out_dir", required=True)
    l.add_argument("--source", default=None, help="default: gen_idm for manifests, real_idm for trajectories")
    l.add_argument("--shard", type=int, default=0)
    l.add_argument("--num_shards", type=int, default=1)
    l.add_argument("--device", default=None)
    args = p.parse_args(argv)
    if args.cmd == "train":
        from robovideo.policy.train_utils import load_config

        train(load_config(args.config, args.overrides))
    else:
        args.source = args.source or ("gen_idm" if args.manifest else "real_idm")
        label(args)


if __name__ == "__main__":
    main()
