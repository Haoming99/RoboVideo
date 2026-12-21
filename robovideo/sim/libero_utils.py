"""Thin helpers around LIBERO: suites, demo files, environments and image orientation.

LIBERO renders with OpenGL, so every image it produces (in the HDF5 demos and from the
live environment) is upside down. We rotate every frame by 180 degrees with
`to_upright` at the single place it enters our code, so the video model sees natural
videos and the policy sees the same orientation in training and in evaluation.

The `libero` package is imported lazily so that the rest of the code (and the tests)
runs without MuJoCo installed.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

# Evaluation horizon per suite, following the OpenVLA / OpenVLA-OFT LIBERO protocol.
MAX_STEPS = {
    "libero_spatial": 220,
    "libero_object": 280,
    "libero_goal": 300,
    "libero_10": 520,
    "libero_90": 400,
}

# Steps of "do nothing, gripper open" at the start of every episode so objects settle.
NUM_WAIT_STEPS = 10
DUMMY_ACTION = np.array([0, 0, 0, 0, 0, 0, -1], dtype=np.float32)
ACTION_DIM = 7


def to_upright(frames: np.ndarray) -> np.ndarray:
    """Rotate LIBERO frames by 180 degrees. Works on (H, W, C) and (T, H, W, C)."""
    return np.ascontiguousarray(frames[..., ::-1, ::-1, :])


@dataclass
class TaskInfo:
    suite: str
    task_id: int
    name: str
    language: str
    bddl_file: str
    demo_file: str
    init_states_file: str


@dataclass
class Demo:
    """One demonstration, with frames already upright."""

    suite: str
    task_id: int
    demo_key: str
    language: str
    frames: np.ndarray  # (T, H, W, 3) uint8, third-person "agentview" camera
    actions: np.ndarray  # (T, 7) float32
    states: np.ndarray  # (T, S) float64 MuJoCo states, used for exact replay
    wrist_frames: np.ndarray | None = None
    meta: dict = field(default_factory=dict)


def _libero():
    try:
        from libero.libero import benchmark, get_libero_path
    except ImportError as e:  # pragma: no cover - depends on the GPU machine
        raise ImportError(
            "LIBERO is not installed. See docs/internal/utility_pilot.md (setup) for the install steps."
        ) from e
    return benchmark, get_libero_path


def list_tasks(suite: str, dataset_root: str | os.PathLike | None = None) -> list[TaskInfo]:
    benchmark, get_libero_path = _libero()
    bench = benchmark.get_benchmark_dict()[suite]()
    dataset_root = Path(dataset_root or get_libero_path("datasets"))
    tasks = []
    for i in range(bench.get_num_tasks()):
        t = bench.get_task(i)
        tasks.append(
            TaskInfo(
                suite=suite,
                task_id=i,
                name=t.name,
                language=t.language,
                bddl_file=os.path.join(get_libero_path("bddl_files"), t.problem_folder, t.bddl_file),
                demo_file=str(dataset_root / bench.get_task_demonstration(i)),
                init_states_file=os.path.join(
                    get_libero_path("init_states"), t.problem_folder, t.init_states_file
                ),
            )
        )
    return tasks


def load_init_states(suite: str, task_id: int) -> np.ndarray:
    """The suite's fixed evaluation initial states (50 per task).

    Loaded here rather than with LIBERO's own helper, which calls ``torch.load`` without
    ``weights_only=False`` and therefore fails on torch >= 2.6.
    """
    import torch

    task = list_tasks(suite)[task_id]
    return np.asarray(torch.load(task.init_states_file, weights_only=False))


def iter_demos(task: TaskInfo, max_demos: int | None = None, with_wrist: bool = False):
    """Yield `Demo`s from a LIBERO HDF5 file, sorted by demo index."""
    import h5py

    with h5py.File(task.demo_file, "r") as f:
        data = f["data"]
        language = task.language
        if "problem_info" in data.attrs:
            language = json.loads(data.attrs["problem_info"]).get("language_instruction", language)
        keys = sorted(data.keys(), key=lambda k: int(k.split("_")[-1]))
        if max_demos is not None:
            keys = keys[:max_demos]
        for k in keys:
            g = data[k]
            yield Demo(
                suite=task.suite,
                task_id=task.task_id,
                demo_key=k,
                language=language,
                frames=to_upright(g["obs"]["agentview_rgb"][()]),
                actions=g["actions"][()].astype(np.float32),
                states=g["states"][()],
                wrist_frames=to_upright(g["obs"]["eye_in_hand_rgb"][()]) if with_wrist else None,
            )


def make_env(task: TaskInfo, resolution: int = 128, seed: int = 0):
    """Create an off-screen LIBERO environment for a task."""
    _libero()
    from libero.libero.envs import OffScreenRenderEnv

    env = OffScreenRenderEnv(
        bddl_file_name=task.bddl_file, camera_heights=resolution, camera_widths=resolution
    )
    env.seed(seed)
    return env


def obs_frame(obs: dict, key: str = "agentview_image") -> np.ndarray:
    return to_upright(obs[key])
