"""Minimal video and image IO.

Swap for ``robovideo.data`` helpers once the shared module lands; the signatures here are
deliberately small so that is a one-line change.
"""

from __future__ import annotations

from pathlib import Path

import imageio.v2 as imageio
import numpy as np


def write_mp4(path: str | Path, frames: np.ndarray, fps: float) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    # Near-lossless H.264 so compression artifacts do not differ between real and generated.
    with imageio.get_writer(
        path, fps=fps, codec="libx264", quality=None, macro_block_size=1,
        ffmpeg_params=["-crf", "10", "-pix_fmt", "yuv420p"],
    ) as w:
        for fr in frames:
            w.append_data(np.asarray(fr, dtype=np.uint8))


def read_mp4(path: str | Path) -> np.ndarray:
    with imageio.get_reader(path) as r:
        return np.stack([np.asarray(f)[..., :3] for f in r])


def write_png(path: str | Path, frame: np.ndarray) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    imageio.imwrite(path, np.asarray(frame, dtype=np.uint8))


def resize_frames(frames: np.ndarray, size: int) -> np.ndarray:
    """Resize (T, H, W, 3) uint8 frames to (T, size, size, 3) with area/bicubic filtering."""
    if frames.shape[1] == size and frames.shape[2] == size:
        return frames
    from PIL import Image

    out = [np.asarray(Image.fromarray(f).resize((size, size), Image.BICUBIC)) for f in frames]
    return np.stack(out)
