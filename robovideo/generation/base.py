"""Common interface for image(+text)-to-video generators."""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass

import numpy as np

NEGATIVE_PROMPT = (
    "The video captures a series of frames showing ugly scenes, static with no motion, motion blur, "
    "over-saturation, shaky footage, low resolution, grainy texture, pixelated images, poorly lit areas, "
    "underexposed and overexposed scenes, poor color balance, washed out colors, choppy sequences, jerky "
    "movements, low frame rate, artifacting, color banding, unnatural transitions, camera motion, "
    "fake elements, unconvincing visuals, visual noise, and flickering."
)


@dataclass
class GenRequest:
    first_frame: np.ndarray            # uint8 (H, W, 3)
    prompt: str
    num_frames: int
    height: int
    width: int
    seed: int = 0
    negative_prompt: str = NEGATIVE_PROMPT
    init_video: np.ndarray | None = None   # uint8 (T, H, W, 3) for SDEdit-style video-to-video
    strength: float | None = None          # fraction of the noise schedule to re-run, (0, 1]


class VideoGenerator(ABC):
    """Loads a model once and turns GenRequests into uint8 (T, H, W, 3) frames."""

    name: str = "base"
    native_fps: float = 16.0

    def __init__(self, device: str = "cuda", checkpoint: str = "", lora: str = "",
                 num_inference_steps: int | None = None, guidance_scale: float | None = None):
        self.device = device
        self.checkpoint = checkpoint
        self.lora = lora
        self.num_inference_steps = num_inference_steps
        self.guidance_scale = guidance_scale

    @abstractmethod
    def generate(self, req: GenRequest) -> np.ndarray: ...

    def _maybe_load_lora(self, pipe) -> None:
        if self.lora:
            pipe.load_lora_weights(self.lora)

    def _call_kwargs(self) -> dict:
        kw = {}
        if self.num_inference_steps is not None:
            kw["num_inference_steps"] = self.num_inference_steps
        if self.guidance_scale is not None:
            kw["guidance_scale"] = self.guidance_scale
        return kw


def to_uint8_frames(frames) -> np.ndarray:
    """Convert pipeline output (list of PIL, float array in [0,1], or uint8) to uint8 (T,H,W,3)."""
    if isinstance(frames, list) and frames and hasattr(frames[0], "size"):
        return np.stack([np.asarray(f.convert("RGB")) for f in frames])
    arr = np.asarray(frames)
    if arr.ndim == 5:          # (1, T, H, W, C) batch of one
        arr = arr[0]
    if arr.dtype != np.uint8:
        arr = (np.clip(arr, 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8)
    return arr
