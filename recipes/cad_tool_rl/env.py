"""The tool the policy calls, and example replies that call it."""

from __future__ import annotations

from recipes.cad_tool_rl.loop import extract_program
from recipes.cad_tool_rl.render import render

__all__ = ["example_action", "extract_program", "render"]


def example_action(i: int) -> str:
    """A well-formed policy reply that calls the render tool with a valid program; each ``i`` gives another program.

    ``i`` sets the shapes, and every third ``i`` draws a second view, so tool replies carry one or two images.
    """
    i = int(i)
    lines = [f"box {i % 40} {(i * 7) % 40} {4 + i % 20} {4 + (i * 3) % 20}"]
    if i % 2:
        lines.append(f"circle {10 + (i * 5) % 44} {10 + (i * 11) % 44} {3 + i % 8}")
    if i % 3 == 2:
        lines += ["---", f"line 0 {i % 64} 63 {(i * 13) % 64}"]
    program = "\n".join(lines)
    return f"Here is my drawing.\n<program>\n{program}\n</program>"
