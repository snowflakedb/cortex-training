# Copyright 2025 Snowflake Inc.
# SPDX-License-Identifier: Apache-2.0

"""Synthetic video clips of coloured shapes moving on a plain background, with questions answered by their parameters.

A clip is drawn with PIL and numpy only, so no video file is needed to train on it. Every clip is fixed by its id:
its seed decides the frame size (160x160 or 240x160), the frame rate (4-8 fps), the length (2-4 s, at most 32 frames,
so the sampler's default ``num_frames=32`` takes every frame) and two or three shapes:

- the *mover* travels in a straight line, left, right, up or down, without touching an edge;
- the *bouncer* travels fast along one axis and reflects off the edges, bouncing a known number of times;
- an optional third shape stands still.

Each shape has its own colour. Shapes appear at different frames (one of them in the first frame), never touch one
another, and stay to the end; each of the bouncer's steps moves it back the other way exactly when it bounces.
Frame ``i`` is shown at ``i / fps`` seconds, the time sampling prints before it. The questions:

- ``direction``: which way the mover moves (``left``, ``right``, ``up``, ``down``);
- ``bounces``: how many times the bouncer bounces off the edges (digits);
- ``first`` / ``later``: which of two shapes appears first, or later (the shape's name, ``<colour> <kind>``);
- ``appear_time``: at what second a shape appears (the frame's time as sampling prints it, ``{t:.1f}``, ``1.5``).

The train split and the held-out split (always its 128 clips) have disjoint ids and seeds. The CLI writes one JSONL
row per clip and question (keys ``id``, ``clip_id``, ``split``, ``seed``, ``fps``, ``frames``, ``question``,
``answer``, ``qtype``, ``shapes``), with the clip's frames as PNG files under ``image_root``:

    PYTHONPATH=src:. python -m recipes.sft_quickstart.video_inkling.clips split=train n=4096 \\
        out=data/train.jsonl image_root=data
"""

from __future__ import annotations

import io
import json
import logging
import random
import re
from dataclasses import dataclass
from pathlib import Path

import chz
import numpy as np

logger = logging.getLogger(__name__)

SPLITS = ("train", "heldout")
HELDOUT_CLIPS = 128
# Seeds are SEED_BASE[split] + index: train indices stay below 10**9, so the splits' seeds never meet.
SEED_BASE = {"train": 0, "heldout": 10**9}
MAX_TRAIN_CLIPS = 10**9
SIZES = ((160, 160), (240, 160))  # (width, height)
FPS = (4, 5, 6, 8)
SECONDS = (2, 3, 4)
MAX_FRAMES = 32
HALF = 12  # a shape is 24x24 pixels
COLOURS = {
    "red": (220, 40, 40),
    "green": (40, 170, 60),
    "blue": (40, 80, 220),
    "yellow": (230, 200, 30),
    "purple": (150, 60, 190),
}
KINDS = ("circle", "square", "triangle")
BACKGROUNDS = ((245, 245, 245), (30, 30, 30), (200, 220, 240))
DIRECTIONS = {"left": (-1, 0), "right": (1, 0), "up": (0, -1), "down": (0, 1)}
QTYPES = ("direction", "bounces", "first", "later", "appear_time")


@dataclass(frozen=True)
class Shape:
    colour: str
    kind: str
    appear: int  # first frame it is drawn in
    x: float  # centre at its first frame
    y: float
    vx: float  # pixels per frame
    vy: float

    @property
    def name(self) -> str:
        return f"{self.colour} {self.kind}"


@dataclass(frozen=True)
class Clip:
    clip_id: str
    seed: int
    width: int
    height: int
    fps: int
    n_frames: int
    background: tuple[int, int, int]
    shapes: tuple[Shape, ...]  # mover, bouncer, then an optional still shape

    def time(self, frame: int) -> float:
        """Frame ``frame``'s time in seconds, as sampling computes it (index / fps)."""
        return frame / self.fps


def clip_id(split: str, index: int) -> str:
    return f"{split}-{index:06d}"


def parse_clip_id(clip: str) -> tuple[str, int]:
    """``(split, index)`` of a clip id."""
    split, index = clip.rsplit("-", 1)
    return split, int(index)


def clip_seed(split: str, index: int) -> int:
    if split not in SPLITS:
        raise ValueError(f"split must be one of {SPLITS}, got {split!r}")
    if index < 0 or (split == "heldout" and index >= HELDOUT_CLIPS) or index >= MAX_TRAIN_CLIPS:
        raise ValueError(f"clip index {index} is outside the {split} split")
    return SEED_BASE[split] + index


def make_clip(split: str, index: int) -> Clip:
    """Clip ``index`` of ``split``, fixed by its seed."""
    seed = clip_seed(split, index)
    rng = random.Random(seed)
    for _ in range(50):
        width, height = rng.choice(SIZES)
        fps = rng.choice(FPS)
        n_frames = min(fps * rng.choice(SECONDS), MAX_FRAMES)
        background = rng.choice(BACKGROUNDS)
        n_shapes = rng.choice((2, 3))
        # Each shape its own colour, so a shape is found in a frame by its colour alone.
        looks = [(colour, rng.choice(KINDS)) for colour in rng.sample(sorted(COLOURS), n_shapes)]
        # Appearance frames: one of them frame 0, the others at least 2 frames apart, each shape visible for >= 4 frames
        # (n_frames >= 8, so frames 2 and 4 always fit).
        later = rng.randrange(2, n_frames - 5)
        appears = [0, later] if n_shapes == 2 else [0, later, rng.randrange(later + 2, n_frames - 3)]
        rng.shuffle(appears)
        # Positions are drawn again until the frames show every answer plainly (_readable), then the whole clip.
        for _ in range(200):
            shapes = []
            # The mover: straight, slow enough never to reach an edge.
            direction = rng.choice(sorted(DIRECTIONS))
            dx, dy = DIRECTIONS[direction]
            steps = n_frames - 1 - appears[0]
            speed = rng.choice((2, 3, 4))
            x, y = _start(rng, width, height, dx * speed * steps, dy * speed * steps)
            shapes.append(Shape(*looks[0], appears[0], x, y, dx * speed, dy * speed))
            # The bouncer: fast along one axis, reflecting off the edges.
            axis = rng.choice(("x", "y"))
            speed = rng.choice((10, 14, 18, 22)) * rng.choice((-1, 1))
            x = rng.uniform(HALF, width - HALF)
            y = rng.uniform(HALF, height - HALF)
            shapes.append(Shape(*looks[1], appears[1], x, y, speed if axis == "x" else 0, speed if axis == "y" else 0))
            if n_shapes == 3:
                x = rng.uniform(HALF, width - HALF)
                y = rng.uniform(HALF, height - HALF)
                shapes.append(Shape(*looks[2], appears[2], x, y, 0, 0))
            clip = Clip(clip_id(split, index), seed, width, height, fps, n_frames, background, tuple(shapes))
            if _readable(clip):
                return clip
    raise AssertionError(f"no clear layout for {clip_id(split, index)}")


def _readable(clip: Clip) -> bool:
    """Whether the frames show every answer plainly: no two shapes touch in any frame, and each of the bouncer's
    steps moves it at least 2 pixels, back the other way exactly when it bounces, and not in its first step."""
    tracks = [track(clip, shape) for shape in clip.shapes]
    for frame in range(clip.n_frames):
        placed = [path[frame] for path in tracks if path[frame] is not None]
        for i, a in enumerate(placed):
            for b in placed[i + 1 :]:
                if abs(a[0] - b[0]) < 2 * HALF + 2 and abs(a[1] - b[1]) < 2 * HALF + 2:
                    return False
    bouncer = clip.shapes[1]
    axis = 0 if bouncer.vx else 1
    velocity = bouncer.vx or bouncer.vy
    path = [p for p in tracks[1] if p is not None]
    if path[1][2] > 0:
        return False  # a bounce in its first step would not show as a turn
    for before, after in zip(path, path[1:]):
        step = round(after[axis]) - round(before[axis])
        if after[2] > before[2]:
            velocity = velocity * (-1) ** (after[2] - before[2])
        if abs(step) < 2 or (step > 0) != (velocity > 0):
            return False
    return True


def _start(rng: random.Random, width: int, height: int, travel_x: float, travel_y: float) -> tuple[float, float]:
    """A start centre from which a straight travel of (travel_x, travel_y) stays inside the frame."""
    lo_x, hi_x = HALF - min(travel_x, 0), width - HALF - max(travel_x, 0)
    lo_y, hi_y = HALF - min(travel_y, 0), height - HALF - max(travel_y, 0)
    if lo_x > hi_x or lo_y > hi_y:
        raise AssertionError("the mover's travel does not fit the frame")
    return rng.uniform(lo_x, hi_x), rng.uniform(lo_y, hi_y)


def _reflect(position: float, velocity: float, lo: float, hi: float) -> tuple[float, float, int]:
    position += velocity
    bounces = 0
    while position < lo or position > hi:
        position = 2 * lo - position if position < lo else 2 * hi - position
        velocity = -velocity
        bounces += 1
    return position, velocity, bounces


def track(clip: Clip, shape: Shape) -> list[tuple[float, float, int] | None]:
    """Per frame: the shape's centre and how many bounces it has made so far, or None before it appears."""
    out: list[tuple[float, float, int] | None] = [None] * shape.appear
    x, y, vx, vy, bounces = shape.x, shape.y, shape.vx, shape.vy, 0
    for _ in range(shape.appear, clip.n_frames):
        out.append((x, y, bounces))
        x, vx, bx = _reflect(x, vx, HALF, clip.width - HALF)
        y, vy, by = _reflect(y, vy, HALF, clip.height - HALF)
        bounces += bx + by
    return out


def bounce_count(clip: Clip, shape: Shape) -> int:
    """The bounces the shape makes between its first and the clip's last frame."""
    return track(clip, shape)[-1][2]


def frames(clip: Clip) -> list[np.ndarray]:
    """The clip's frames, ``height x width x 3`` uint8 RGB arrays."""
    from PIL import Image
    from PIL import ImageDraw

    tracks = [track(clip, shape) for shape in clip.shapes]
    out = []
    for index in range(clip.n_frames):
        image = Image.new("RGB", (clip.width, clip.height), clip.background)
        draw = ImageDraw.Draw(image)
        for shape, path in zip(clip.shapes, tracks):
            if path[index] is None:
                continue
            x, y = round(path[index][0]), round(path[index][1])
            box = (x - HALF, y - HALF, x + HALF - 1, y + HALF - 1)
            colour = COLOURS[shape.colour]
            if shape.kind == "circle":
                draw.ellipse(box, fill=colour)
            elif shape.kind == "square":
                draw.rectangle(box, fill=colour)
            else:
                draw.polygon([(x, y - HALF), (x - HALF, y + HALF - 1), (x + HALF - 1, y + HALF - 1)], fill=colour)
        out.append(np.asarray(image, dtype=np.uint8))
    return out


def png(frame: np.ndarray) -> bytes:
    """A frame as PNG bytes (PIL, the same bytes every time)."""
    from PIL import Image

    buffer = io.BytesIO()
    Image.fromarray(frame).save(buffer, format="PNG")
    return buffer.getvalue()


def direction_of(shape: Shape) -> str:
    sign = (int(np.sign(shape.vx)), int(np.sign(shape.vy)))
    return next(name for name, step in DIRECTIONS.items() if step == sign)


def questions(clip: Clip) -> list[dict]:
    """The clip's four questions (direction, bounces, first or later, appear_time), each with its exact answer, its
    ``qtype`` and the shapes it names."""
    rng = random.Random(clip.seed * 7 + 1)
    mover, bouncer = clip.shapes[0], clip.shapes[1]
    out = [
        {
            "qtype": "direction",
            "question": f"Which way does the {mover.name} move? Answer with one word: left, right, up or down.",
            "answer": direction_of(mover),
            "shapes": [mover],
        },
        {
            "qtype": "bounces",
            "question": f"How many times does the {bouncer.name} bounce off the edges? Answer with a number.",
            "answer": str(bounce_count(clip, bouncer)),
            "shapes": [bouncer],
        },
    ]
    first, second = rng.sample(clip.shapes, 2)
    which = rng.choice(("first", "later"))
    earlier, later = sorted((first, second), key=lambda shape: shape.appear)
    out.append(
        {
            "qtype": which,
            "question": (
                f"Which appears {which}, the {first.name} or the {second.name}? "
                "Answer with the shape's colour and kind."
            ),
            "answer": (earlier if which == "first" else later).name,
            "shapes": [first, second],
        }
    )
    late = rng.choice([shape for shape in clip.shapes if shape.appear > 0])
    out.append(
        {
            "qtype": "appear_time",
            "question": f"At what second does the {late.name} appear? Answer with the time in seconds.",
            "answer": f"{clip.time(late.appear):.1f}",
            "shapes": [late],
        }
    )
    return out


# ─── Answers ──────────────────────────────────────────────────────────────────

_SHAPE_NAME = "(?:" + "|".join(COLOURS) + ") (?:" + "|".join(KINDS) + ")"
_ANSWER_FORMS = {
    "direction": re.compile("left|right|up|down"),
    "bounces": re.compile("0|[1-9][0-9]*"),
    "first": re.compile(_SHAPE_NAME),
    "later": re.compile(_SHAPE_NAME),
    "appear_time": re.compile("[0-9]+\\.[0-9]"),
}


def parse_answer(text: str | None, qtype: str) -> str | None:
    """The answer in ``text`` for a ``qtype`` question, or None when it is not exactly one answer of that form.

    Strict: only surrounding whitespace and one final full stop are dropped; nothing else (no case folding, no
    extra words, no units) is accepted.
    """
    if qtype not in _ANSWER_FORMS:
        raise ValueError(f"unknown question type {qtype!r}")
    if not isinstance(text, str):
        return None
    text = text.strip()
    if text.endswith("."):
        text = text[:-1]
    return text if _ANSWER_FORMS[qtype].fullmatch(text) else None


def is_correct(text: str | None, qtype: str, answer: str) -> bool:
    return parse_answer(text, qtype) == answer


# ─── Rows ─────────────────────────────────────────────────────────────────────


def split_indices(split: str, n_clips: int | None = None) -> range:
    """The split's clip indices: the held-out split's 128 always, the train split's first ``n_clips``."""
    if split == "heldout":
        return range(HELDOUT_CLIPS)
    if split not in SPLITS:
        raise ValueError(f"split must be one of {SPLITS}, got {split!r}")
    if n_clips is None or n_clips < 1:
        raise ValueError("the train split needs a clip count n >= 1")
    return range(n_clips)


def frame_paths(clip: Clip) -> list[str]:
    """The clip's frame files, relative to the image root."""
    split = parse_clip_id(clip.clip_id)[0]
    return [f"{split}/{clip.clip_id}/{index:02d}.png" for index in range(clip.n_frames)]


def row(clip: Clip, question: dict, number: int) -> dict:
    """One JSONL row: the clip (its frame files, frame ``i`` shown at ``i / fps``), one question and its answer."""
    return {
        "id": f"{clip.clip_id}#q{number}",
        "clip_id": clip.clip_id,
        "split": parse_clip_id(clip.clip_id)[0],
        "seed": clip.seed,
        "fps": clip.fps,
        "frames": frame_paths(clip),
        "question": question["question"],
        "answer": question["answer"],
        "qtype": question["qtype"],
        "shapes": [{"name": shape.name, "rgb": list(COLOURS[shape.colour])} for shape in question["shapes"]],
    }


def clip_rows(clip: Clip) -> list[dict]:
    return [row(clip, question, number) for number, question in enumerate(questions(clip))]


def split_rows(split: str, n_clips: int | None = None) -> list[dict]:
    """The split's rows, clip by clip."""
    return [item for index in split_indices(split, n_clips) for item in clip_rows(make_clip(split, index))]


def write_split(split: str, out: str | Path, image_root: str | Path, n_clips: int | None = None) -> int:
    """Write the split's rows to ``out`` and its frames under ``image_root``; returns the row count."""
    out, image_root = Path(out), Path(image_root)
    out.parent.mkdir(parents=True, exist_ok=True)
    n_rows = 0
    with out.open("w") as handle:
        for index in split_indices(split, n_clips):
            clip = make_clip(split, index)
            for path, frame in zip(frame_paths(clip), frames(clip)):
                target = image_root / path
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(png(frame))
            for item in clip_rows(clip):
                handle.write(json.dumps(item) + "\n")
                n_rows += 1
    return n_rows


@chz.chz
class Config:
    # train or heldout.
    split: str
    # The JSONL file to write, one row per clip and question.
    out: str
    # The directory the rows' frame paths are relative to; the frames are written under it.
    image_root: str
    # How many train clips (four rows each); the held-out split is always its 128 clips.
    n: int | None = None


def main(config: Config) -> int:
    n_rows = write_split(config.split, config.out, config.image_root, config.n)
    logger.info("wrote %d rows to %s, frames under %s", n_rows, config.out, config.image_root)
    return n_rows


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    chz.nested_entrypoint(main)
