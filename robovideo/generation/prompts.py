"""Turn a dataset instruction into a generation prompt.

Kept deliberately plain and identical across generators so differences between
generators are not differences in prompting.
"""
from __future__ import annotations

ROBOT_NAMES = {
    "droid": "a Franka Panda robot arm",
    "bridge": "a WidowX robot arm",
    "fractal": "a Google mobile manipulator robot",
    "libero": "a Franka Panda robot arm in simulation",
}


def build_prompt(instruction: str, source: str) -> str:
    robot = ROBOT_NAMES.get(source, "a robot arm")
    instr = instruction.strip().rstrip(".")
    if instr:
        instr = instr[0].lower() + instr[1:]
    return (
        f"A static camera records {robot} performing a manipulation task: {instr}. "
        "The robot moves smoothly and completes the task. The camera does not move. "
        "Realistic lighting, real-world footage."
    )
