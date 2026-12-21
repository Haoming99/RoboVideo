"""Clip-level feature extractors for linear-probe baselines.

    handcrafted  CPU-only forensic statistics (noise residual, spectrum, temporal flicker, motion)
    dinov2       per-frame DINOv2 embeddings, pooled over time (mean, std, mean |diff|)
    videomae     VideoMAE (Kinetics) clip embedding, mean-pooled tokens
    vjepa2       V-JEPA 2 clip embedding, mean-pooled tokens

Usage:
    python -m robovideo.detection.features --cache outputs/pilot/cache --feature videomae
writes <cache>/features_<name>.npz with arrays X and clip_id.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from tqdm import tqdm

# ---------------------------------------------------------------- handcrafted


def _gray(frames: np.ndarray) -> np.ndarray:
    return frames[..., :3].astype(np.float32) @ np.array([0.299, 0.587, 0.114], np.float32)


def _box_blur(x: np.ndarray) -> np.ndarray:
    p = np.pad(x, ((0, 0), (1, 1), (1, 1)), mode="edge")
    return sum(p[:, i:i + x.shape[1], j:j + x.shape[2]] for i in range(3) for j in range(3)) / 9.0


def _radial_spectrum(img: np.ndarray, bins: int = 12) -> np.ndarray:
    f = np.abs(np.fft.fftshift(np.fft.fft2(img)))
    h, w = img.shape
    yy, xx = np.mgrid[:h, :w]
    r = np.hypot(yy - h / 2, xx - w / 2) / (min(h, w) / 2)
    idx = np.minimum((r * bins).astype(int), bins)
    s = np.bincount(idx.ravel(), weights=np.log1p(f).ravel(), minlength=bins + 1)[:bins]
    n = np.bincount(idx.ravel(), minlength=bins + 1)[:bins]
    return s / np.maximum(n, 1)


def handcrafted(frames: np.ndarray) -> np.ndarray:
    g = _gray(frames) / 255.0                      # (T, H, W)
    res = g - _box_blur(g)                         # noise residual
    d = np.diff(g, axis=0)                         # temporal difference
    dres = np.diff(res, axis=0)
    feats = [
        res.std(axis=(1, 2)).mean(), res.std(axis=(1, 2)).std(),
        np.abs(res).mean(), ((res - res.mean()) ** 4).mean() / (res.var() ** 2 + 1e-12),   # kurtosis
        np.abs(d).mean(), np.abs(d).std(), np.abs(d).mean(axis=(1, 2)).std(),
        np.abs(dres).mean(), np.abs(dres).mean() / (np.abs(res).mean() + 1e-8),          # residual flicker
        np.abs(np.diff(d, axis=0)).mean() if len(d) > 1 else 0.0,                        # motion jerk
        g.mean(axis=(1, 2)).std(),                                                        # brightness drift
        frames[..., :3].astype(np.float32).std(axis=(1, 2)).mean(axis=0).mean() / 255.0,  # colour contrast
    ]
    spec = np.mean([_radial_spectrum(r) for r in res[:: max(1, len(res) // 4)]], axis=0)
    tspec = np.abs(np.fft.rfft(g.mean(axis=(1, 2)) - g.mean()))[1:7]
    tspec = np.pad(tspec, (0, 6 - len(tspec)))
    return np.concatenate([np.asarray(feats, np.float32), spec.astype(np.float32), tspec.astype(np.float32)])


# ---------------------------------------------------------------- deep encoders


class _HF:
    def __init__(self, name: str, device: str):
        import torch
        from transformers import AutoImageProcessor, AutoModel

        self.torch, self.device, self.name = torch, device, name
        ids = {
            "dinov2": "facebook/dinov2-base",
            "videomae": "MCG-NJU/videomae-base-finetuned-kinetics",
            "vjepa2": "facebook/vjepa2-vitl-fpc64-256",
        }
        mid = ids[name]
        if name == "vjepa2":
            from transformers import AutoVideoProcessor
            self.proc = AutoVideoProcessor.from_pretrained(mid)
        else:
            self.proc = AutoImageProcessor.from_pretrained(mid)
        dtype = torch.float16 if device.startswith("cuda") else torch.float32
        self.model = AutoModel.from_pretrained(mid, torch_dtype=dtype).to(device).eval()
        self.dtype = dtype

    def __call__(self, frames: np.ndarray) -> np.ndarray:
        torch = self.torch
        with torch.no_grad():
            if self.name == "dinov2":
                x = self.proc(images=list(frames), return_tensors="pt")["pixel_values"].to(self.device, self.dtype)
                e = self.model(pixel_values=x).pooler_output.float().cpu().numpy()      # (T, D)
                return np.concatenate([e.mean(0), e.std(0), np.abs(np.diff(e, axis=0)).mean(0)])
            if self.name == "videomae":
                x = self.proc(list(frames), return_tensors="pt")["pixel_values"].to(self.device, self.dtype)
                h = self.model(pixel_values=x).last_hidden_state.float()
                return h.mean(1)[0].cpu().numpy()
            x = self.proc(frames, return_tensors="pt")["pixel_values_videos"].to(self.device, self.dtype)
            h = self.model.get_vision_features(x) if hasattr(self.model, "get_vision_features") else \
                self.model(pixel_values_videos=x).last_hidden_state
            return h.float().mean(1)[0].cpu().numpy()


def get_extractor(name: str, device: str = "cuda"):
    if name == "handcrafted":
        return handcrafted
    return _HF(name, device)


def extract(cache: str | Path, name: str, device: str = "cuda") -> Path:
    cache = Path(cache)
    rows = [json.loads(l) for l in open(cache / "index.jsonl")]
    fn = get_extractor(name, device)
    X = np.stack([fn(np.load(cache / f"{r['clip_id']}.npy")) for r in tqdm(rows, desc=f"features {name}")])
    out = cache / f"features_{name}.npz"
    np.savez(out, X=X.astype(np.float32), clip_id=np.array([r["clip_id"] for r in rows]))
    return out


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--cache", required=True, help="output dir of robovideo.detection.prepare")
    p.add_argument("--feature", required=True, choices=["handcrafted", "dinov2", "videomae", "vjepa2"])
    p.add_argument("--device", default="cuda")
    a = p.parse_args()
    print(extract(a.cache, a.feature, a.device))


if __name__ == "__main__":
    main()
