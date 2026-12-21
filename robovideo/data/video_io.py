"""Video reading, writing and standardization.

Every clip that reaches a detector (real or generated) goes through
``standardize`` and is re-encoded with the same codec settings. Otherwise a
detector can learn trivial shortcuts such as resolution, frame count, frame
rate or the generator's default encoder instead of generation traces.
"""
from __future__ import annotations

from pathlib import Path

import imageio.v3 as iio
import numpy as np
from PIL import Image


def read_video(path: str | Path) -> np.ndarray:
    """Return frames as uint8 array of shape (T, H, W, 3)."""
    frames = iio.imread(str(path), plugin="pyav") if _has_pyav() else iio.imread(str(path))
    frames = np.asarray(frames)
    if frames.ndim == 3:  # single frame
        frames = frames[None]
    return frames[..., :3].astype(np.uint8, copy=False)


def write_video(path: str | Path, frames: np.ndarray, fps: float, crf: int = 18) -> None:
    """Write uint8 (T, H, W, 3) frames as H.264 MP4 with fixed settings."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    frames = np.asarray(frames, dtype=np.uint8)
    import imageio

    with imageio.get_writer(
        str(path), fps=fps, codec="libx264", quality=None, macro_block_size=1,
        pixelformat="yuv420p", ffmpeg_params=["-crf", str(crf), "-preset", "medium"],
    ) as w:
        for fr in frames:
            w.append_data(fr)


def save_image(path: str | Path, frame: np.ndarray) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(np.asarray(frame, dtype=np.uint8)).save(path)


def resize_center_crop(frame: np.ndarray, height: int, width: int) -> np.ndarray:
    """Scale so the frame covers (height, width), then center-crop."""
    h, w = frame.shape[:2]
    s = max(height / h, width / w)
    nh, nw = max(height, round(h * s)), max(width, round(w * s))
    img = Image.fromarray(frame).resize((nw, nh), Image.BICUBIC)
    top, left = (nh - height) // 2, (nw - width) // 2
    return np.asarray(img.crop((left, top, left + width, top + height)))


def temporal_resample(frames: np.ndarray, src_fps: float, dst_fps: float) -> np.ndarray:
    """Nearest-frame resampling from src_fps to dst_fps (no interpolation artifacts)."""
    if src_fps <= 0 or abs(src_fps - dst_fps) < 1e-6:
        return frames
    n_out = max(1, int(np.floor(len(frames) * dst_fps / src_fps)))
    idx = np.minimum(np.round(np.arange(n_out) * src_fps / dst_fps).astype(int), len(frames) - 1)
    return frames[idx]


def standardize(frames: np.ndarray, src_fps: float, fps: float, num_frames: int,
                height: int, width: int, skip_first: int = 0) -> np.ndarray:
    """Resample to ``fps``, drop ``skip_first`` frames, keep ``num_frames``, resize-crop.

    ``skip_first=1`` drops the conditioning frame, which is identical in a real
    clip and its generated twin and therefore carries no signal.
    Raises ValueError if the clip is too short.
    """
    frames = temporal_resample(frames, src_fps, fps)[skip_first:]
    if len(frames) < num_frames:
        raise ValueError(f"clip has {len(frames)} frames after resampling, need {num_frames}")
    frames = frames[:num_frames]
    return np.stack([resize_center_crop(f, height, width) for f in frames])


def _has_pyav() -> bool:
    try:
        import av  # noqa: F401
        return True
    except ImportError:
        return False
