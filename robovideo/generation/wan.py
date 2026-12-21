"""Wan2.2 TI2V-5B (and I2V-A14B) via diffusers."""
from __future__ import annotations

import numpy as np
from PIL import Image

from robovideo.generation.base import GenRequest, VideoGenerator, to_uint8_frames


class Wan22Generator(VideoGenerator):
    name = "wan2.2-ti2v-5b"
    native_fps = 24.0
    default_model = "Wan-AI/Wan2.2-TI2V-5B-Diffusers"

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        import torch
        from diffusers import AutoencoderKLWan, WanImageToVideoPipeline

        model = self.checkpoint or self.default_model
        vae = AutoencoderKLWan.from_pretrained(model, subfolder="vae", torch_dtype=torch.float32)
        self.pipe = WanImageToVideoPipeline.from_pretrained(model, vae=vae, torch_dtype=torch.bfloat16)
        self._maybe_load_lora(self.pipe)
        self.pipe.to(self.device)
        self.pipe.set_progress_bar_config(disable=True)
        self._v2v = None

    def generate(self, req: GenRequest) -> np.ndarray:
        import torch

        gen = torch.Generator(device="cpu").manual_seed(req.seed)
        if req.init_video is not None:
            return self._video_to_video(req, gen)
        out = self.pipe(
            image=Image.fromarray(req.first_frame), prompt=req.prompt, negative_prompt=req.negative_prompt,
            height=req.height, width=req.width, num_frames=req.num_frames, generator=gen,
            **self._call_kwargs(),
        )
        return to_uint8_frames(out.frames[0])

    def _video_to_video(self, req: GenRequest, gen) -> np.ndarray:
        """SDEdit-style: noise the real clip to ``strength`` and denoise with the prompt.

        Uses diffusers' WanVideoToVideoPipeline built from the same components.
        Not yet validated on Wan2.2-TI2V-5B (its expand_timesteps mode); check outputs before use.
        """
        from diffusers import WanVideoToVideoPipeline

        if self._v2v is None:
            c = self.pipe.components
            self._v2v = WanVideoToVideoPipeline(
                tokenizer=c["tokenizer"], text_encoder=c["text_encoder"], vae=c["vae"],
                scheduler=c["scheduler"], transformer=c["transformer"],
            )
            self._v2v.set_progress_bar_config(disable=True)
        video = [Image.fromarray(f) for f in req.init_video]
        out = self._v2v(
            video=video, prompt=req.prompt, negative_prompt=req.negative_prompt,
            height=req.height, width=req.width, strength=req.strength if req.strength is not None else 0.5,
            generator=gen, **self._call_kwargs(),
        )
        return to_uint8_frames(out.frames[0])


class Wan22A14BGenerator(Wan22Generator):
    name = "wan2.2-i2v-a14b"
    native_fps = 16.0
    default_model = "Wan-AI/Wan2.2-I2V-A14B-Diffusers"
