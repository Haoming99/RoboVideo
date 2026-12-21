"""Name -> generator class. Model defaults (resolution, frames) live here too."""
from __future__ import annotations

from robovideo.generation.base import VideoGenerator

# Defaults follow each model card: (height, width, num_frames).
DEFAULTS: dict[str, tuple[int, int, int]] = {
    "cosmos2.5-2b": (704, 1280, 93),
    "wan2.2-ti2v-5b": (704, 1280, 121),
    "wan2.2-i2v-a14b": (480, 832, 81),
    "dummy": (256, 320, 96),   # CPU test stand-in
}


def get_generator_cls(name: str) -> type[VideoGenerator]:
    if name == "cosmos2.5-2b":
        from robovideo.generation.cosmos import Cosmos25Generator
        return Cosmos25Generator
    if name == "wan2.2-ti2v-5b":
        from robovideo.generation.wan import Wan22Generator
        return Wan22Generator
    if name == "wan2.2-i2v-a14b":
        from robovideo.generation.wan import Wan22A14BGenerator
        return Wan22A14BGenerator
    if name == "dummy":
        from robovideo.generation.dummy import DummyGenerator
        return DummyGenerator
    raise KeyError(f"unknown generator {name!r}; known: {sorted(DEFAULTS)}")
