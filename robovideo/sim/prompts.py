"""Prompt template used both to fine-tune the video model and to generate from it.

Keeping one template matters: a fine-tuned model follows the caption style it saw.
"""

LIBERO_TEMPLATE = (
    "A Franka robot arm in a simulated tabletop scene, seen from a fixed third-person "
    "camera, performs the task: {instruction}. The arm moves smoothly and completes the task."
)


def libero_prompt(instruction: str) -> str:
    instruction = instruction.strip().rstrip(".")
    return LIBERO_TEMPLATE.format(instruction=instruction)
