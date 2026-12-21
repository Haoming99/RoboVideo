"""Query Gemini on a packaged dataset (output of robovideo.data.package).

Gemini only ever receives the bytes of clips in <dataset>/matched/ and a fixed prompt:
never file names, labels, instructions or metadata.

Protocols
  single  one clip at a time -> p_generated in [0, 1]  (gives AUC; the main protocol)
  pair    a real clip and one generated twin, random order -> which one is generated  (2AFC accuracy)

    export GEMINI_API_KEY=...
    python -m robovideo.detection.gemini.run --dataset release/robovideo_rvg_v0 \
        --model gemini-3.8-flash --protocol single --out outputs/gemini
    python -m robovideo.detection.gemini.run ... --model gemini-4-argon --limit_groups 50   # cheaper subset

Results are appended to <out>/<model>/<protocol>_<prompt version>.jsonl, one line per query.
Re-running skips finished queries (add --retry_errors to redo failed ones).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import threading
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from tqdm import tqdm

from robovideo.detection.gemini import prompts
from robovideo.detection.gemini.client import GeminiClient, MockClient


def load_labels(dataset: Path) -> list[dict]:
    return [json.loads(l) for l in open(dataset / "labels.jsonl")]


def select_groups(labels: list[dict], limit: int, seed: int) -> set[str]:
    """Choose real-clip groups, balanced across source datasets, deterministically."""
    by_src = defaultdict(set)
    for l in labels:
        by_src[l["source"]].add(l["pair_key"])
    keys = {s: sorted(v) for s, v in by_src.items()}
    rng = random.Random(seed)
    for v in keys.values():
        rng.shuffle(v)
    if not limit:
        return {k for v in keys.values() for k in v}
    out, i = set(), 0
    while len(out) < limit and any(i < len(v) for v in keys.values()):
        for v in keys.values():
            if i < len(v) and len(out) < limit:
                out.add(v[i])
        i += 1
    return out


def build_queries(labels: list[dict], protocol: str, groups: set[str], samples: int, seed: int) -> list[dict]:
    labels = [l for l in labels if l["pair_key"] in groups]
    qs = []
    if protocol == "single":
        for l in labels:
            for s in range(samples):
                qs.append({"key": f"{l['blind_id']}#{s}", "sample": s, "blind_ids": [l["blind_id"]]})
    else:
        reals = {l["pair_key"]: l for l in labels if l["label"] == "real"}
        for l in labels:
            if l["label"] != "generated" or l["pair_key"] not in reals:
                continue
            r = reals[l["pair_key"]]
            for s in range(samples):
                flip = int(hashlib.sha256(f"{seed}:{l['blind_id']}:{s}".encode()).hexdigest(), 16) % 2
                order = [l["blind_id"], r["blind_id"]] if flip else [r["blind_id"], l["blind_id"]]
                qs.append({"key": f"{order[0]}|{order[1]}#{s}", "sample": s, "blind_ids": order,
                           "generated_position": "A" if flip else "B"})
    return qs


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dataset", required=True, help="packaged dataset dir with matched/ and labels.jsonl")
    p.add_argument("--model", default="gemini-3.8-flash")
    p.add_argument("--protocol", choices=["single", "pair"], default="single")
    p.add_argument("--out", default="outputs/gemini")
    p.add_argument("--fps", type=float, default=5.0, help="frames per second Gemini samples from each clip")
    p.add_argument("--temperature", type=float, default=0.0)
    p.add_argument("--media_resolution", default=None, help="e.g. MEDIA_RESOLUTION_HIGH; default: API default")
    p.add_argument("--samples", type=int, default=1, help="repeated queries per item (scores are averaged)")
    p.add_argument("--limit_groups", type=int, default=0, help="only N real clips and their twins (0 = all)")
    p.add_argument("--workers", type=int, default=4, help="parallel requests")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--retry_errors", action="store_true")
    p.add_argument("--mock", action="store_true", help="offline mock replies, for testing the pipeline")
    a = p.parse_args()

    dataset = Path(a.dataset)
    labels = load_labels(dataset)
    groups = select_groups(labels, a.limit_groups, a.seed)
    queries = build_queries(labels, a.protocol, groups, a.samples, a.seed)

    out = Path(a.out) / a.model.replace("/", "_") / f"{a.protocol}_{prompts.PROMPT_VERSION}.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    done = {}
    if out.exists():
        for line in open(out):
            r = json.loads(line)
            done[r["key"]] = r
    todo = [q for q in queries if q["key"] not in done or (a.retry_errors and done[q["key"]].get("error"))]
    frames = a.fps * 4 * (1 if a.protocol == "single" else 2)
    print(f"{len(queries)} queries, {len(todo)} to run; about {frames:.0f} frames per query -> {out}")

    client = MockClient(a.model) if a.mock else GeminiClient(
        a.model, temperature=a.temperature, fps=a.fps, media_resolution=a.media_resolution)
    prompt = prompts.single_prompt() if a.protocol == "single" else prompts.pair_prompt()
    settings = {"model": a.model, "protocol": a.protocol, "prompt_version": prompts.PROMPT_VERSION, "fps": a.fps,
                "temperature": a.temperature, "media_resolution": a.media_resolution}
    lock = threading.Lock()

    def work(q: dict) -> dict:
        videos = [(dataset / "matched" / f"{b}.mp4").read_bytes() for b in q["blind_ids"]]
        t0 = time.time()
        rec = {**q, **settings}
        try:
            r = client.ask(videos, prompt, prompts.SYSTEM)
            rec.update(text=r.text, parsed=r.parsed, usage=r.usage, fallbacks=r.fallbacks,
                       error=None if r.parsed is not None else "unparseable reply")
        except Exception as e:  # noqa: BLE001
            rec.update(text=None, parsed=None, usage={}, fallbacks=[], error=f"{type(e).__name__}: {e}"[:500])
        rec["seconds"] = round(time.time() - t0, 2)
        with lock, open(out, "a") as f:
            f.write(json.dumps(rec) + "\n")
        return rec

    errors = 0
    with ThreadPoolExecutor(max_workers=a.workers) as ex:
        for fut in tqdm(as_completed([ex.submit(work, q) for q in todo]), total=len(todo), desc=a.model):
            errors += bool(fut.result()["error"])
    print(f"done; {errors} errors this run (re-run with --retry_errors to redo them)")


if __name__ == "__main__":
    main()
