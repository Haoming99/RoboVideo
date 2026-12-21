"""A CPU-only stand-in generator for testing the pipeline end to end.

It pans and slightly blurs the first frame. Its videos are trivially
detectable; never report results on them.
"""
from __future__ import annotations

import numpy as np
from PIL import Image, ImageFilter

from robovideo.generation.base import GenRequest, VideoGenerator


class DummyGenerator(VideoGenerator):
    name = "dummy"
    native_fps = 16.0

    def generate(self, req: GenRequest) -> np.ndarray:
        rng = np.random.default_rng(req.seed)
        img = Image.fromarray(req.first_frame).resize((req.width, req.height), Image.BICUBIC)
        base = np.asarray(img.filter(ImageFilter.GaussianBlur(0.8)))
        dx, dy = rng.uniform(-0.3, 0.3, size=2)
        frames = [np.roll(base, (int(round(dy * t)), int(round(dx * t))), axis=(0, 1)) for t in range(req.num_frames)]
        return np.stack(frames).astype(np.uint8)
