"""A stub renderer and scorer for a small CAD-like program language (pure Python with PIL, deterministic).

A program is lines of shape commands on a 64x64 canvas, in views separated by a line holding ``---``:

    box X Y W H        a filled rectangle
    circle X Y R       a filled disc
    line X1 Y1 X2 Y2   a 2-pixel segment

Blank lines and lines starting with ``#`` are ignored. Each view with at least one shape renders to one PNG, so a
program draws zero, one or several images. An unknown command or a bad number raises :class:`RenderError`, which the
tool returns to the policy as text.
"""

from __future__ import annotations

import io

CANVAS = 64
_ARITY = {"box": 4, "circle": 3, "line": 4}
MAX_VIEWS = 16


class RenderError(ValueError):
    """The program does not parse; the message says which line."""


def parse(program: str) -> list[list[tuple[str, tuple[int, ...]]]]:
    """The program's views, each a list of ``(command, args)``; views with no shape are left out."""
    views: list[list[tuple[str, tuple[int, ...]]]] = [[]]
    for number, raw in enumerate(program.splitlines(), start=1):
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        if line == "---":
            views.append([])
            continue
        command, *args = line.split()
        if command not in _ARITY:
            raise RenderError(f"line {number}: unknown command {command!r}")
        if len(args) != _ARITY[command]:
            raise RenderError(f"line {number}: {command} takes {_ARITY[command]} numbers, got {len(args)}")
        try:
            values = tuple(int(arg) for arg in args)
        except ValueError:
            raise RenderError(f"line {number}: {command} takes integers") from None
        views[-1].append((command, values))
    views = [view for view in views if view]
    if len(views) > MAX_VIEWS:
        raise RenderError(f"a program draws at most {MAX_VIEWS} views, got {len(views)}")
    return views


def _draw(view):
    from PIL import Image, ImageDraw

    image = Image.new("L", (CANVAS, CANVAS), 0)
    draw = ImageDraw.Draw(image)
    for command, args in view:
        if command == "box":
            x, y, w, h = args
            if w > 0 and h > 0:
                draw.rectangle((x, y, x + w - 1, y + h - 1), fill=255)
        elif command == "circle":
            x, y, r = args
            if r > 0:
                draw.ellipse((x - r, y - r, x + r, y + r), fill=255)
        else:
            draw.line(args, fill=255, width=2)
    return image


def render(program: str) -> list[bytes]:
    """PNG bytes for each view of ``program``, in order; the same program always gives the same bytes.

    Raises:
        RenderError: The program does not parse.
    """
    out = []
    for view in parse(program):
        buffer = io.BytesIO()
        _draw(view).save(buffer, format="PNG", optimize=False)
        out.append(buffer.getvalue())
    return out


def _pixels(png: bytes):
    from PIL import Image

    with Image.open(io.BytesIO(png)) as image:
        return [value > 127 for value in image.convert("L").tobytes()]


def score(rendered: list[bytes], target: list[bytes]) -> float:
    """Mean pixel IoU of each rendered view with the target view at the same index, in [0, 1].

    A missing or extra view scores 0 for that index; two empty programs score 1.
    """
    if not rendered and not target:
        return 1.0
    total = 0.0
    for got, want in zip(rendered, target):
        a, b = _pixels(got), _pixels(want)
        union = sum(1 for x, y in zip(a, b) if x or y)
        inter = sum(1 for x, y in zip(a, b) if x and y)
        total += 1.0 if union == 0 else inter / union
    return total / max(len(rendered), len(target))
