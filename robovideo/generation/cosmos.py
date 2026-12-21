"""NVIDIA Cosmos-Predict2.5 via diffusers (Image2World / Video2World)."""
from __future__ import annotations

import numpy as np
from PIL import Image

from robovideo.generation.base import GenRequest, VideoGenerator, to_uint8_frames


class Cosmos25Generator(VideoGenerator):
    name = "cosmos2.5-2b"
    native_fps = 16.0
    default_model = "nvidia/Cosmos-Predict2.5-2B"
    default_revision = "diffusers/base/post-trained"

    def __init__(self, *args, revision: str | None = None, **kwargs):
        super().__init__(*args, **kwargs)
        import torch
        from diffusers import Cosmos2_5_PredictBasePipeline

        model = self.checkpoint or self.default_model
        rev = revision if revision is not None else (None if self.checkpoint else self.default_revision)
        self.pipe = Cosmos2_5_PredictBasePipeline.from_pretrained(model, revision=rev, torch_dtype=torch.bfloat16)
        self._maybe_load_lora(self.pipe)
        self.pipe.to(self.device)
        self.pipe.set_progress_bar_config(disable=True)

    def generate(self, req: GenRequest) -> np.ndarray:
        import torch

        if req.init_video is not None or req.strength is not None:
            # Cosmos conditions on leading frames of a video; it has no noise-strength knob.
            raise NotImplementedError("SDEdit-style video-to-video is not implemented for Cosmos yet")
        out = self.pipe(
            image=Image.fromarray(req.first_frame), video=None,
            prompt=req.prompt, negative_prompt=req.negative_prompt,
            height=req.height, width=req.width, num_frames=req.num_frames,
            generator=torch.Generator(device="cpu").manual_seed(req.seed),
            **self._call_kwargs(),
        )
        return to_uint8_frames(out.frames[0])
