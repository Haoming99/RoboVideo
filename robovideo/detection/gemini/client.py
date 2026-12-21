"""Thin client around the Gemini API (google-genai SDK) plus an offline mock.

Uses client.models.generate_content with inline video bytes (matched clips are small),
per-video fps set through VideoMetadata, temperature 0, and JSON output. If the SDK or
model rejects one of those options, the call is retried without it and the fallback is
recorded in the result, so a run never silently changes settings.
"""
from __future__ import annotations

import hashlib
import json
import os
import random
import re
import time
from dataclasses import dataclass, field


@dataclass
class Reply:
    text: str
    parsed: dict | None
    usage: dict = field(default_factory=dict)
    fallbacks: list[str] = field(default_factory=list)


def parse_json(text: str) -> dict | None:
    """Parse the first JSON object in a reply (tolerates code fences and surrounding prose)."""
    if not text:
        return None
    t = re.sub(r"^```(?:json)?\s*|\s*```$", "", text.strip(), flags=re.S)
    try:
        v = json.loads(t)
        return v if isinstance(v, dict) else None
    except json.JSONDecodeError:
        pass
    m = re.search(r"\{.*\}", t, flags=re.S)
    if m:
        try:
            v = json.loads(m.group(0))
            return v if isinstance(v, dict) else None
        except json.JSONDecodeError:
            return None
    return None


class GeminiClient:
    def __init__(self, model: str, temperature: float = 0.0, fps: float = 5.0, api_key: str | None = None,
                 media_resolution: str | None = None, max_retries: int = 6):
        from google import genai

        self.genai = genai
        from google.genai import types

        self.types = types
        self.client = genai.Client(api_key=api_key or os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY"))
        self.model, self.temperature, self.fps = model, temperature, fps
        self.media_resolution = media_resolution
        self.max_retries = max_retries
        self._drop: set[str] = set()   # options the API rejected once; skipped from then on

    def _video_part(self, data: bytes):
        t = self.types
        kw = {"inline_data": t.Blob(data=data, mime_type="video/mp4")}
        if "fps" not in self._drop:
            kw["video_metadata"] = t.VideoMetadata(fps=self.fps)
        return t.Part(**kw)

    def _config(self, system: str):
        t = self.types
        kw = {"system_instruction": system}
        if "temperature" not in self._drop:
            kw["temperature"] = self.temperature
        if "json" not in self._drop:
            kw["response_mime_type"] = "application/json"
        if self.media_resolution and "media_resolution" not in self._drop:
            kw["media_resolution"] = self.media_resolution
        return t.GenerateContentConfig(**kw)

    def ask(self, videos: list[bytes], prompt: str, system: str) -> Reply:
        fallbacks: list[str] = []
        for attempt in range(self.max_retries):
            parts = []
            for i, v in enumerate(videos):
                if len(videos) > 1:
                    parts.append(self.types.Part(text=f"Video {'AB'[i]}:"))
                parts.append(self._video_part(v))
            parts.append(self.types.Part(text=prompt))
            try:
                r = self.client.models.generate_content(
                    model=self.model, contents=self.types.Content(role="user", parts=parts),
                    config=self._config(system),
                )
                text = r.text or ""
                um = getattr(r, "usage_metadata", None)
                usage = {k: getattr(um, k, None) for k in ("prompt_token_count", "candidates_token_count",
                                                           "thoughts_token_count", "total_token_count")} if um else {}
                return Reply(text=text, parsed=parse_json(text), usage=usage, fallbacks=fallbacks)
            except Exception as e:  # noqa: BLE001
                msg = str(e)
                low = msg.lower()
                for opt, keys in (("fps", ("video_metadata", "fps")), ("temperature", ("temperature",)),
                                  ("json", ("response_mime_type",)), ("media_resolution", ("media_resolution",))):
                    if opt not in self._drop and any(k in low for k in keys) and ("invalid" in low or "unsupported" in low
                                                                                   or "not supported" in low):
                        self._drop.add(opt)
                        fallbacks.append(f"dropped {opt}: {msg[:200]}")
                        break
                else:
                    retryable = any(s in low for s in ("429", "resource_exhausted", "500", "503", "unavailable",
                                                       "deadline", "timeout", "internal"))
                    if not retryable or attempt == self.max_retries - 1:
                        raise
                    time.sleep(min(120, 2 ** attempt * 5) * (0.5 + random.random()))
        raise RuntimeError("unreachable")


class MockClient:
    """Offline stand-in: deterministic pseudo-random JSON replies. For tests only."""

    def __init__(self, model: str = "mock", **_):
        self.model = model

    def ask(self, videos: list[bytes], prompt: str, system: str) -> Reply:
        h = int(hashlib.sha256(b"".join(videos)).hexdigest()[:8], 16) / 0xFFFFFFFF
        if '"generated": "A" or "B"' in prompt:
            obj = {"generated": "A" if h < 0.5 else "B", "confidence": 0.5 + h / 2,
                   "evidence": [{"category": "robot_deformation", "video": "A", "time_s": 1.0, "description": "mock"}],
                   "reasoning": "mock"}
        else:
            obj = {"p_generated": round(h, 3), "verdict": "generated" if h >= 0.5 else "real",
                   "evidence": [{"category": "none" if h < 0.5 else "contact_fidelity", "time_s": None,
                                 "description": "mock"}], "reasoning": "mock"}
        text = json.dumps(obj)
        return Reply(text=text, parsed=obj, usage={"total_token_count": 0})
