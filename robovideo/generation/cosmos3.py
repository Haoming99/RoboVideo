"""NVIDIA Cosmos 3 (released May 2026) image-to-video via diffusers' Cosmos3OmniPipeline.

Cosmos3-Nano (16B) fits on one 80 GB GPU. Cosmos3-Super image-to-video (64B) does not:
it is spread over all visible GPUs with device_map="balanced", so run it as a single
process that sees every GPU (see scripts/dataset/build_dataset.sh).
"""
from __future__ import annotations

import numpy as np
from PIL import Image

from robovideo.generation.base import GenRequest, VideoGenerator, to_uint8_frames


class Cosmos3Generator(VideoGenerator):
    name = "cosmos3-nano"
    native_fps = 24.0
    default_model = "nvidia/Cosmos3-Nano"
    device_map = "cuda"
    default_steps: int | None = None       # pipeline default (35)
    default_guidance: float | None = None  # pipeline default (6.0)

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        import torch
        from diffusers import Cosmos3OmniPipeline

        self.pipe = Cosmos3OmniPipeline.from_pretrained(
            self.checkpoint or self.default_model, torch_dtype=torch.bfloat16, device_map=self.device_map,
        )
        self._maybe_load_lora(self.pipe)
        self.pipe.set_progress_bar_config(disable=True)
        if self.num_inference_steps is None:
            self.num_inference_steps = self.default_steps
        if self.guidance_scale is None:
            self.guidance_scale = self.default_guidance

    def generate(self, req: GenRequest) -> np.ndarray:
        import torch

        if req.init_video is not None:
            raise NotImplementedError("SDEdit-style video-to-video is not implemented for Cosmos 3")
        out = self.pipe(
            prompt=req.prompt, negative_prompt=req.negative_prompt, image=Image.fromarray(req.first_frame),
            num_frames=req.num_frames, height=req.height, width=req.width, fps=self.native_fps,
            generator=torch.Generator(device="cpu").manual_seed(req.seed), output_type="np",
            **self._call_kwargs(),
        )
        return to_uint8_frames(out.video)


class Cosmos3SuperI2V4StepGenerator(Cosmos3Generator):
    """Distilled 4-step Super image-to-video. Experimental: settings not yet checked against the model card."""

    name = "cosmos3-super-i2v-4step"
    default_model = "nvidia/Cosmos3-Super-Image2Video-4Step"
    device_map = "balanced"
    default_steps = 4
    default_guidance = 1.0
