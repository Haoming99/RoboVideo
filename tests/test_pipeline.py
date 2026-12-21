"""CPU tests: manifest round trip, standardization, and the full detection pipeline on synthetic clips."""
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

from robovideo.data.manifest import ClipRecord, read_manifest, shard, write_manifest
from robovideo.data.video_io import read_video, standardize, write_video
from robovideo.detection.metrics import summarize
from robovideo.detection.prepare import split_of


def test_manifest_roundtrip_keeps_unknown_keys(tmp_path):
    r = ClipRecord(clip_id="a", source="droid", is_real=True, path="a.mp4", extras={"k": 1})
    p = tmp_path / "m.jsonl"
    write_manifest(p, [r])
    with open(p, "a") as f:
        f.write(json.dumps({"clip_id": "b", "source": "x", "is_real": False, "path": "b.mp4", "new_field": 3}) + "\n")
    a, b = read_manifest(p)
    assert a == r and b.extras["new_field"] == 3 and b.pair_key == "b"


def test_shard_partitions():
    recs = [ClipRecord(clip_id=str(i), source="s", is_real=True, path="") for i in range(10)]
    parts = [shard(recs, i, 3) for i in range(3)]
    assert sorted(r.clip_id for p in parts for r in p) == sorted(r.clip_id for r in recs)


def test_standardize_shapes():
    fr = np.random.default_rng(0).integers(0, 255, (60, 180, 320, 3), dtype=np.uint8)
    out = standardize(fr, src_fps=15, fps=5, num_frames=16, height=224, width=224, skip_first=1)
    assert out.shape == (16, 224, 224, 3) and out.dtype == np.uint8


def test_video_roundtrip(tmp_path):
    fr = np.full((8, 64, 96, 3), 128, np.uint8)
    write_video(tmp_path / "v.mp4", fr, fps=5)
    assert read_video(tmp_path / "v.mp4").shape == (8, 64, 96, 3)


def test_split_is_shared_by_twins():
    assert split_of("droid-abc") == split_of("droid-abc")


def test_metrics():
    m = summarize(np.array([0, 0, 1, 1]), np.array([0.1, 0.2, 0.8, 0.9]))
    assert m["auc"] == 1.0 and m["acc"] == 1.0


def test_end_to_end_dummy(tmp_path):
    """Synthetic real clips -> dummy generator -> prepare -> handcrafted features -> evaluate."""
    rng = np.random.default_rng(0)
    rows = []
    for i in range(24):
        base = rng.integers(0, 255, (120, 160, 3), dtype=np.uint8)
        frames = np.stack([np.roll(base, t, axis=1) for t in range(30)])
        frames = np.clip(frames.astype(int) + rng.integers(-20, 20, frames.shape), 0, 255).astype(np.uint8)
        write_video(tmp_path / f"real/r{i}.mp4", frames, fps=5)
        from robovideo.data.video_io import save_image
        save_image(tmp_path / f"real/r{i}.png", frames[0])
        rows.append(ClipRecord(clip_id=f"r{i}", source="bridge", is_real=True, path=f"real/r{i}.mp4",
                               first_frame=f"real/r{i}.png", fps=5, num_frames=30, resolution=[120, 160],
                               instruction="pick up the block"))
    write_manifest(tmp_path / "real.jsonl", rows)
    py = [sys.executable, "-m"]
    run = lambda *a: subprocess.run(py + list(a), check=True, capture_output=True, text=True)
    run("robovideo.generation.run", "--manifest", str(tmp_path / "real.jsonl"), "--generator", "dummy")
    run("robovideo.data.merge", str(tmp_path / "all.jsonl"), str(tmp_path / "real.jsonl"),
        str(tmp_path / "gen/dummy/shard0.jsonl"))
    run("robovideo.detection.prepare", "--manifest", str(tmp_path / "all.jsonl"), "--out", str(tmp_path / "cache"),
        "--size", "64", "--num_frames", "8")
    run("robovideo.detection.features", "--cache", str(tmp_path / "cache"), "--feature", "handcrafted")
    res = run("robovideo.detection.evaluate", "--cache", str(tmp_path / "cache"), "--features", "handcrafted",
              "--out", str(tmp_path / "res"))
    assert "in_dist" in res.stdout
    assert json.loads((tmp_path / "res/results.json").read_text())[0]["in_dist"]["all"]["n"] > 0


def test_package_dummy(tmp_path):
    """Real clips -> dummy twins -> package: matched clips align per pair and names are blind."""
    rng = np.random.default_rng(1)
    rows = []
    from robovideo.data.video_io import save_image
    for i in range(3):
        frames = rng.integers(0, 255, (30, 90, 160, 3), dtype=np.uint8)
        write_video(tmp_path / f"real/r{i}.mp4", frames, fps=5)
        save_image(tmp_path / f"real/r{i}.png", frames[0])
        rows.append(ClipRecord(clip_id=f"r{i}", source="bridge", is_real=True, path=f"real/r{i}.mp4",
                               first_frame=f"real/r{i}.png", fps=5, num_frames=30, resolution=[90, 160]))
    write_manifest(tmp_path / "real.jsonl", rows)
    run = lambda *a: subprocess.run([sys.executable, "-m", *a], check=True, capture_output=True, text=True)
    run("robovideo.generation.run", "--manifest", str(tmp_path / "real.jsonl"), "--generator", "dummy")
    run("robovideo.data.merge", str(tmp_path / "all.jsonl"), str(tmp_path / "real.jsonl"),
        str(tmp_path / "gen/dummy/shard0.jsonl"))
    run("robovideo.data.package", "--manifest", str(tmp_path / "all.jsonl"), "--out", str(tmp_path / "rel"))
    labels = [json.loads(l) for l in open(tmp_path / "rel/labels.jsonl")]
    assert len(labels) == 6 and {l["label"] for l in labels} == {"real", "generated"}
    shapes = {l["blind_id"]: read_video(tmp_path / f"rel/matched/{l['blind_id']}.mp4").shape for l in labels}
    assert len(set(shapes.values())) == 1                     # same shape for real and generated
    assert all("r" not in b[:1] for b in shapes)              # opaque names
    assert (tmp_path / "rel/SHA256SUMS").exists()


def test_gemini_mock_end_to_end(tmp_path):
    """Packaged dataset -> mock Gemini (single + pair) -> evaluate."""
    test_package_dummy(tmp_path)
    rel = tmp_path / "rel"
    run = lambda *a: subprocess.run([sys.executable, "-m", *a], check=True, capture_output=True, text=True)
    for proto in ("single", "pair"):
        run("robovideo.detection.gemini.run", "--dataset", str(rel), "--mock", "--model", "mock",
            "--protocol", proto, "--out", str(tmp_path / "gem"))
        run("robovideo.detection.gemini.evaluate", "--dataset", str(rel),
            "--results", str(tmp_path / f"gem/mock/{proto}_v1.jsonl"), "--out", str(tmp_path / f"rep_{proto}"))
        m = json.loads((tmp_path / f"rep_{proto}/metrics.json").read_text())
        assert "all" in m["breakdown"]


def test_gemini_reply_parsing():
    from robovideo.detection.gemini.client import parse_json
    from robovideo.detection.gemini.evaluate import clip_score
    assert parse_json('```json\n{"p_generated": 0.8}\n```') == {"p_generated": 0.8}
    assert parse_json('Sure. {"p_generated": 0.2, "verdict": "real"} done')["verdict"] == "real"
    assert parse_json("no json") is None
    assert clip_score({"p_generated": 85}) == 0.85 and clip_score({"p_generated": "x"}) is None
