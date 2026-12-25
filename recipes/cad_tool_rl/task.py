"""Synthetic CAD problems: reproduce a target drawing, seeing your renders between turns."""

from __future__ import annotations

import random

from recipes.cad_tool_rl import render as cad_render
from recipes.cad_tool_rl.loop import Episode

SYSTEM = (
    "You write programs for a 64x64 canvas. Commands: `box X Y W H`, `circle X Y R`, `line X1 Y1 X2 Y2`; a line "
    "`---` starts a new view. Put the program in <program>...</program>. The tool renders it and shows you the "
    "views; revise until they match the target, then reply without a program block."
)


def make_problem(seed: int, views: int = 1) -> dict:
    """A random target program with ``views`` views, and its render."""
    rng = random.Random(seed)
    blocks = []
    for _ in range(views):
        lines = []
        for _ in range(rng.randint(1, 3)):
            kind = rng.choice(("box", "circle", "line"))
            if kind == "box":
                lines.append(f"box {rng.randint(0, 40)} {rng.randint(0, 40)} {rng.randint(4, 24)} {rng.randint(4, 24)}")
            elif kind == "circle":
                lines.append(f"circle {rng.randint(10, 54)} {rng.randint(10, 54)} {rng.randint(3, 10)}")
            else:
                lines.append("line " + " ".join(str(rng.randint(0, 63)) for _ in range(4)))
        blocks.append("\n".join(lines))
    program = "\n---\n".join(blocks)
    return {"seed": seed, "program": program, "target": cad_render.render(program)}


def new_episode(problem: dict) -> Episode:
    """An episode whose first user message shows the target views (they enter at turn 0)."""
    parts: list[dict] = [{"type": "text", "text": "Reproduce these target views."}]
    parts.extend({"type": "image", "data": image} for image in problem["target"])
    messages = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": parts}]
    return Episode(problem=problem, messages=messages, image_turns=[0] * len(problem["target"]))
