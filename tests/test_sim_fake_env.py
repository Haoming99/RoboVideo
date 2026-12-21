"""Exercise the eval and replay loops against a fake LIBERO environment."""

import sys
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("torch")

sys.path.insert(0, str(Path(__file__).parent))
from policy_helpers import write_fake_trajs  # noqa: E402

from robovideo.sim import libero_utils as lu  # noqa: E402


class FakeEnv:
    """Succeeds after `succeed_after` steps; images are upside-down like LIBERO's."""

    def __init__(self, res, succeed_after=30):
        self.res, self.t, self.n = res, 0, succeed_after

    def _obs(self):
        img = np.zeros((self.res, self.res, 3), np.uint8)
        img[0, :, 0] = 255  # top row red in raw = bottom row after to_upright
        return {"agentview_image": img}

    def reset(self):
        self.t = 0
        return self._obs()

    def set_init_state(self, s):
        self.t = 0
        return self._obs()

    def step(self, a):
        assert a.shape == (7,) and a[6] in (-1.0, 1.0)
        self.t += 1
        return self._obs(), 0.0, self.t >= self.n, {}

    def close(self):
        pass


def _patch(monkeypatch):
    task = lu.TaskInfo("libero_spatial", 0, "t0", "task 0", "x.bddl", "x.hdf5", "x.init")
    monkeypatch.setattr(lu, "list_tasks", lambda suite, root=None: [task, task])
    monkeypatch.setattr(lu, "make_env", lambda task, resolution=128, seed=0: FakeEnv(resolution))
    monkeypatch.setattr(lu, "load_init_states", lambda suite, tid: np.zeros((3, 5)))


def test_to_upright():
    raw = FakeEnv(8)._obs()["agentview_image"]
    up = lu.to_upright(raw)
    assert up[-1, :, 0].all() and not up[0, :, 0].any()


def test_eval_loop(tmp_path, monkeypatch):
    _patch(monkeypatch)
    from robovideo.policy.eval_libero import _run_task
    from robovideo.policy.train_policy import train

    write_fake_trajs(tmp_path / "r", demos=2)
    cfg = {"suite": "libero_spatial", "num_tasks": 2, "steps": 2, "batch_size": 4, "num_workers": 0,
           "device": "cpu", "out_dir": str(tmp_path / "run"),
           "model": {"image_size": 32, "obs_feat_dim": 16, "task_emb_dim": 4, "unet_dims": [16, 32], "horizon": 8},
           "data": [{"glob": str(tmp_path / "r/*.npz")}]}
    ck = train(cfg)
    r = _run_task((str(ck), "libero_spatial", 1, 2, "cpu", 1, str(tmp_path / "ev"), 0))
    assert r["success"] == 1.0 and r["episodes"] == 2
    assert list((tmp_path / "ev/videos").glob("task01_ep00_ok.mp4"))


def test_replay(tmp_path, monkeypatch):
    _patch(monkeypatch)
    from robovideo.policy.trajstore import Trajectory
    from robovideo.sim import replay

    monkeypatch.setattr(replay, "initial_state", lambda h, k: np.zeros(5))
    write_fake_trajs(tmp_path / "g", tasks=1, demos=1, stride=2, source="gen_idm")
    src = next((tmp_path / "g").glob("*.npz"))
    r = replay.replay_one((str(src), str(tmp_path / "out"), True))
    assert r["success"] and r["success_step"] == 30
    out = Trajectory.load(tmp_path / "out" / src.name)
    assert out.source == "gen_replay" and out.num_frames == 16  # 15 transitions of 2 steps + final frame
    assert out.action_mask[:-1].all() and not out.action_mask[-1].any()
