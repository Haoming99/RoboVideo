"""CPU tests for the policy-learning pipeline on synthetic data (no LIBERO needed)."""

import json
import sys
from pathlib import Path

import numpy as np
import pytest
torch = pytest.importorskip("torch")

sys.path.insert(0, str(Path(__file__).parent))
from policy_helpers import fake_episode, write_fake_trajs  # noqa: E402

from robovideo.policy.data import IDMDataset, PolicyDataset, load_sources, select_files  # noqa: E402
from robovideo.policy.diffusion_policy import DiffusionPolicy, DPConfig  # noqa: E402
from robovideo.policy.trajstore import Trajectory, action_chunk, from_control_rate, restride  # noqa: E402


def test_trajstore_roundtrip_and_restride(tmp_path):
    f, a = fake_episode(0, t=41)
    tr = from_control_rate(f, a, 1, suite="s", task_id=3, language="l", source="real", traj_id="x")
    tr.save(tmp_path / "x.npz")
    back = Trajectory.load(tmp_path / "x.npz")
    assert back.task_id == 3 and back.frames.shape == f.shape
    r2 = restride(back, 2)
    assert r2.num_frames == 21 and r2.frame_stride == 2
    assert r2.action_mask.sum() == 41  # every real action kept exactly once
    np.testing.assert_array_equal(r2.actions[0], a[0:2])
    np.testing.assert_array_equal(r2.frames[1], f[2])
    chunk, m = action_chunk(r2, 19, 8)
    assert chunk.shape == (8, 7) and m.sum() == 3  # steps 38, 39, 40 remain


def test_select_files_natural_order(tmp_path):
    write_fake_trajs(tmp_path, tasks=2, demos=12)
    sel = select_files(str(tmp_path / "*.npz"), per_task=3, offset=1)
    names = [Path(p).stem for p in sel]
    assert names == ["00_demo_1", "00_demo_2", "00_demo_3", "01_demo_1", "01_demo_2", "01_demo_3"]


def test_policy_dataset_mixing_weights(tmp_path):
    (tmp_path / "r").mkdir()
    (tmp_path / "g").mkdir()
    write_fake_trajs(tmp_path / "r", demos=2)
    write_fake_trajs(tmp_path / "g", demos=6, stride=2, source="gen_idm")
    spec = [{"name": "real", "glob": str(tmp_path / "r/*.npz")},
            {"name": "gen", "glob": str(tmp_path / "g/*.npz"), "weight": 0.25}]
    srcs = load_sources(spec)
    ti = {"libero_spatial/0": 0, "libero_spatial/1": 1}
    ds = PolicyDataset(srcs, horizon=16, task_index=ti)
    item = ds[0]
    assert item["frames"].shape == (32, 32, 3) and item["actions"].shape == (16, 7)
    idx = list(ds.sampler(20000))
    frac_gen = np.mean([ds.item_source[i] == 1 for i in idx])
    assert abs(frac_gen - 0.25) < 0.02


def test_diffusion_policy_learns_and_samples():
    torch.manual_seed(0)
    cfg = DPConfig(num_tasks=2, image_size=32, obs_feat_dim=32, task_emb_dim=8, unet_dims=(32, 64), horizon=8)
    m = DiffusionPolicy(cfg)
    b = {"frames": torch.randint(0, 255, (4, 32, 32, 3), dtype=torch.uint8),
         "task_idx": torch.tensor([0, 1, 0, 1]),
         "actions": torch.rand(4, 8, 7) * 2 - 1,
         "action_mask": torch.ones(4, 8, dtype=torch.bool)}
    opt = torch.optim.Adam(m.parameters(), 1e-3)
    losses = []
    for _ in range(30):
        loss = m.loss(b)
        opt.zero_grad()
        loss.backward()
        opt.step()
        losses.append(loss.item())
    assert losses[-1] < losses[0]
    m.eval()
    out = m.sample(b["frames"], b["task_idx"])
    assert out.shape == (4, 8, 7) and out.abs().max() <= 1


def test_train_policy_end_to_end(tmp_path):
    from robovideo.policy.train_policy import load_policy, train

    write_fake_trajs(tmp_path / "r", demos=3)
    cfg = {"suite": "libero_spatial", "num_tasks": 2, "steps": 6, "batch_size": 8, "num_workers": 0,
           "device": "cpu", "out_dir": str(tmp_path / "run"),
           "model": {"image_size": 32, "obs_feat_dim": 32, "task_emb_dim": 8, "unet_dims": [32, 64], "horizon": 8},
           "data": [{"name": "real", "glob": str(tmp_path / "r/*.npz"), "per_task": 2}]}
    ck = train(cfg)
    m, ti, c = load_policy(ck)
    assert ti == {"libero_spatial/0": 0, "libero_spatial/1": 1}
    summary = json.loads((tmp_path / "run/config.json").read_text())["data_summary"]
    assert summary["real"]["trajectories"] == 4


def test_train_policy_rejects_other_suite(tmp_path):
    from robovideo.policy.train_policy import train

    write_fake_trajs(tmp_path / "r", suite="libero_goal", demos=1)
    cfg = {"suite": "libero_spatial", "num_tasks": 2, "steps": 1, "num_workers": 0, "device": "cpu",
           "out_dir": str(tmp_path / "run"), "data": [{"glob": str(tmp_path / "r/*.npz")}]}
    with pytest.raises(ValueError):
        train(cfg)


def test_idm_train_and_label(tmp_path):
    from robovideo.policy import idm
    from robovideo.sim.video_io import write_mp4

    write_fake_trajs(tmp_path / "r", tasks=1, demos=8)
    cfg = {"out_dir": str(tmp_path / "idm"), "steps": 60, "batch_size": 32, "num_workers": 0, "device": "cpu",
           "lr": 1e-3, "model": {"frame_stride": 2, "context": 1, "image_size": 32, "hidden": 64},
           "data": [{"glob": str(tmp_path / "r/*.npz")}]}
    idm.train(cfg)
    ck = tmp_path / "idm/idm.pt"
    assert ck.exists()

    # Label a "generated" clip from a manifest row, and a real trajectory.
    f, _ = fake_episode(999)
    clip = tmp_path / "gen.mp4"
    write_mp4(clip, f[::2], fps=10)
    row = {"clip_id": "libero/libero_spatial/00/demo_0/gen/s1000", "is_real": False, "suite": "libero_spatial",
           "task_id": 0, "instruction": "task 0", "path": "gen.mp4", "frame_stride": 2,
           "pair_id": "libero/libero_spatial/00/demo_0", "extras": {"hdf5": "x.hdf5", "demo_key": "demo_0"}}
    (tmp_path / "m.jsonl").write_text(json.dumps(row) + "\n")
    idm.main(["label", "--ckpt", str(ck), "--manifest", str(tmp_path / "m.jsonl"), "--out_dir", str(tmp_path / "g"),
              "--device", "cpu"])
    out = Trajectory.load(next((tmp_path / "g").glob("*.npz")))
    assert out.source == "gen_idm" and out.frame_stride == 2 and out.meta["demo_key"] == "demo_0"
    assert out.actions.shape == (20, 2, 7) and out.action_mask.sum() == 38
    assert set(np.unique(out.actions[out.action_mask][:, 6])) <= {-1.0, 1.0}

    idm.main(["label", "--ckpt", str(ck), "--traj_glob", str(tmp_path / "r/*.npz"), "--out_dir",
              str(tmp_path / "ri"), "--device", "cpu"])
    ri = Trajectory.load(tmp_path / "ri/00_demo_0.npz")
    assert ri.source == "real_idm" and ri.frame_stride == 2


def test_idm_window_dataset(tmp_path):
    write_fake_trajs(tmp_path / "r", tasks=1, demos=1)
    ds = IDMDataset(load_sources([{"glob": str(tmp_path / "r/*.npz"), "stride": 2}]), context=1)
    it = ds[0]
    assert it["frames"].shape == (4, 32, 32, 3) and it["actions"].shape == (2, 7)


def test_prompt_template():
    from robovideo.sim.prompts import libero_prompt

    p = libero_prompt("pick up the black bowl and place it on the plate.")
    assert "pick up the black bowl and place it on the plate." in p and ".." not in p
