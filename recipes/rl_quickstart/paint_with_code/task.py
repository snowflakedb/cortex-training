# Copyright 2025 Snowflake Inc.
# SPDX-License-Identifier: Apache-2.0

"""Paint with code: prompts, extraction, gates, rendering and reward.

Ported from Modal's paint_flowers example (modal-labs/modal-examples,
06_gpu_and_ml/paint_flowers/): the prompts, system prompt, extraction rules,
gates, length score and reward composition are the published ones.
"""

from __future__ import annotations

import base64
import io
import itertools
import math
import os
import queue
import random
import re
import shutil
import signal
import subprocess
import tempfile
import threading
from concurrent.futures import ThreadPoolExecutor
from concurrent.futures import as_completed
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
from typing import Any
from typing import Callable

# ─── Prompts ──────────────────────────────────────────────────────────────────

SPECIES = ["hibiscus"]
PALETTES = [
    "peach",
    "crimson",
    "butter",
    "lilac",
    "coral",
    "indigo",
    "blush",
    "amber",
]
USER_TEMPLATE = (
    "Paint a {palette} {species} in watercolour: one bloom, seen from the "
    "front, with a stem and leaves, on coloured paper."
)
SHUFFLE_SEED = 7
N_TRAIN = 224
N_EVAL = 8

SYSTEM_PROMPT = """\
You paint watercolours by writing a p5.js 2.x sketch that uses the p5.brush library, available as the global `brush`.

Reply with one ```javascript fence containing a complete sketch, and nothing else.

Use exactly this skeleton:

  async function setup() {
    createCanvas(600, 600, WEBGL);
    brush.scaleBrushes(3);
    angleMode(DEGREES);
    noLoop();
  }

  function draw() {
    translate(-width / 2, -height / 2);
    background(hex);
    // painting goes here
  }

So: angles are in degrees, and after the translate the canvas runs from 0 to 600 on both axes with the origin at the top LEFT, not the centre. The centre of the canvas is (300, 300). Every coordinate you paint at must be between 0 and 600: a negative coordinate is off the canvas and paints nothing at all. Colours are hex strings like "#e08a72".

Follow the user brief for species and palette.

Paint one flower, centred, filling most of the frame, with a stem and leaves. Do not fill the canvas edge to edge.

Three numbers matter more than any adjective:
- Five petals. Paint each petal two or three times over, not once: a first pass at full size, then a smaller and more opaque pass inside it, and a small dark one near the centre. That layering is where a watercolour gets its depth, and it puts the whole painting at fifteen to thirty filled shapes. Keep the petals as five broad lobes, not fifteen separate little marks.
- Petals reaching 200 to 240 units from the centre, so the flower occupies the frame.
- Opacity never below 150, and 180 to 230 on the petals, with brush.fillBleed between 0.2 and 0.3. A dilute wash with a wide bleed disperses until no pigment reaches density and the flower comes out invisible.

These ten brush methods exist. Nothing else on `brush` exists, and there is no way to
name or select a brush: everything is painted as a filled shape. Do not call any other brush
method, and never use the bare p5 drawing functions such as ellipse, rect, vertex or beginShape:
  brush.scaleBrushes(factor)
  brush.noStroke()
  brush.fill(colorHex, opacity)
  brush.noFill()
  brush.fillBleed(amount)
  brush.fillTexture(amount, borderIntensity)
  brush.beginShape(curvature)
  brush.vertex(x, y)
  brush.endShape(true)
  brush.circle(x, y, radius, scribble)

colorHex is a string like "#e08a72". opacity runs 0 to 255. amount, curvature,
borderIntensity and scribble run 0 to 1.

Every mark is a filled shape. Build petals and leaves with brush.beginShape, a run of at least
three brush.vertex calls, then brush.endShape(true), and call brush.fill before each one. A stem
is a long narrow filled shape, not a line. brush.circle fills a disc.
"""


def _combos() -> list[tuple[str, str]]:
    combos = list(itertools.product(SPECIES, PALETTES))
    random.Random(SHUFFLE_SEED).shuffle(combos)
    return combos


def build_prompts(combos: list[tuple[str, str]], n: int) -> list[str]:
    return [
        USER_TEMPLATE.format(species=species, palette=palette)
        for species, palette in itertools.islice(itertools.cycle(combos), n)
    ]


# ─── Varied prompts (prompt_set="varied") ────────────────────────────────────

# (subject, category); each category has a framing that fits its subjects.
SUBJECTS = [
    ("hibiscus", "flower"),
    ("rose", "flower"),
    ("tulip", "flower"),
    ("poppy", "flower"),
    ("sunflower", "flower"),
    ("iris", "flower"),
    ("peony", "flower"),
    ("daisy", "flower"),
    ("lotus", "flower"),
    ("camellia", "flower"),
    ("red fox", "animal"),
    ("owl", "animal"),
    ("cat", "animal"),
    ("rabbit", "animal"),
    ("heron", "animal"),
    ("goldfish", "animal"),
    ("hedgehog", "animal"),
    ("deer", "animal"),
    ("sparrow", "animal"),
    ("snail", "animal"),
    ("bowl of lemons", "still life"),
    ("teapot", "still life"),
    ("vase of reeds", "still life"),
    ("basket of pears", "still life"),
    ("wine bottle and glass", "still life"),
    ("stack of books", "still life"),
    ("pair of cherries", "still life"),
    ("loaf of bread", "still life"),
    ("candle in a holder", "still life"),
    ("jug and an apple", "still life"),
    ("mountain lake", "landscape"),
    ("pine forest", "landscape"),
    ("rolling hills", "landscape"),
    ("seashore at dusk", "landscape"),
    ("desert dunes", "landscape"),
    ("waterfall", "landscape"),
    ("field of wheat", "landscape"),
    ("snowy valley", "landscape"),
    ("lighthouse", "building"),
    ("windmill", "building"),
    ("country cottage", "building"),
    ("stone bridge", "building"),
    ("pagoda", "building"),
    ("barn", "building"),
    ("church tower", "building"),
    ("row of townhouses", "building"),
]
FRAMINGS = {
    "flower": "one bloom, seen from the front, with a stem and leaves",
    "animal": "the whole animal, centred, in a simple setting",
    "still life": "arranged on a table, lit from one side",
    "landscape": "a wide view with a clear foreground, middle ground and sky",
    "building": "the whole building, centred, with the ground and sky around it",
}
VARIED_TEMPLATE = "Paint a {palette} {subject} in watercolour: {framing}, on coloured paper."
HELD_OUT_SHARE = 0.2
N_EVAL_PER_SUBJECT = 2

# The published system prompt is about one flower; a varied run keeps its p5.brush technique guidance and swaps
# the flower-specific composition rules (one flower, five petals, stem and leaves) for the brief's subject.
VARIED_SYSTEM_PROMPT = (
    SYSTEM_PROMPT.replace(
        "Follow the user brief for species and palette.\n\n"
        "Paint one flower, centred, filling most of the frame, with a stem and leaves.",
        "Follow the user brief for subject, framing and palette.\n\n"
        "Paint the subject of the brief, filling most of the frame.",
    )
    .replace(
        "- Five petals. Paint each petal two or three times over, not once: a first pass at full size, then a "
        "smaller and more opaque pass inside it, and a small dark one near the centre. That layering is where a "
        "watercolour gets its depth, and it puts the whole painting at fifteen to thirty filled shapes. Keep the "
        "petals as five broad lobes, not fifteen separate little marks.\n"
        "- Petals reaching 200 to 240 units from the centre, so the flower occupies the frame.\n"
        "- Opacity never below 150, and 180 to 230 on the petals,",
        "- Paint each main shape two or three times over, not once: a first pass at full size, then a smaller and "
        "more opaque pass inside it, and a small dark one for the shadows. That layering is where a watercolour "
        "gets its depth, and it puts the whole painting at fifteen to forty filled shapes.\n"
        "- The subject spanning 400 to 480 units, so it occupies the frame.\n"
        "- Opacity never below 150, and 180 to 230 on the main shapes,",
    )
    .replace("the flower comes out invisible", "the painting comes out invisible")
    .replace("Build petals and leaves with", "Build each shape with")
    .replace("A stem\nis a long narrow filled shape", "A thin part\n(a branch, a mast, a leg) is a long narrow filled shape")
)


def split_subjects(seed: int = SHUFFLE_SEED) -> tuple[list[str], list[str]]:
    """``(train_subjects, held_out_subjects)``: a seeded shuffle of the subjects, the first 20% held out.
    Each category gives up the same share, so the held-out set spans every category."""
    train: list[str] = []
    held_out: list[str] = []
    rng = random.Random(seed)
    for category in FRAMINGS:
        names = [name for name, cat in SUBJECTS if cat == category]
        rng.shuffle(names)
        k = max(1, round(len(names) * HELD_OUT_SHARE))
        held_out.extend(names[:k])
        train.extend(names[k:])
    return train, held_out


def varied_prompt(subject: str, palette: str) -> str:
    framing = FRAMINGS[dict(SUBJECTS)[subject]]
    return VARIED_TEMPLATE.format(palette=palette, subject=subject, framing=framing)


def varied_train_combos(seed: int = SHUFFLE_SEED) -> list[tuple[str, str]]:
    combos = list(itertools.product(split_subjects(seed)[0], PALETTES))
    random.Random(seed).shuffle(combos)
    return combos


def varied_eval_combos(seed: int = SHUFFLE_SEED) -> list[tuple[str, str]]:
    """Each held-out subject ``N_EVAL_PER_SUBJECT`` times, with palettes drawn without repeats."""
    rng = random.Random(seed + 1)
    return [
        (subject, palette)
        for subject in split_subjects(seed)[1]
        for palette in rng.sample(PALETTES, N_EVAL_PER_SUBJECT)
    ]


def train_prompts(prompt_set: str = "published") -> list[str]:
    if prompt_set == "varied":
        combos = varied_train_combos()
        return [varied_prompt(s, p) for s, p in itertools.islice(itertools.cycle(combos), N_TRAIN)]
    _check_prompt_set(prompt_set)
    return build_prompts(_combos(), N_TRAIN)


def eval_prompts(prompt_set: str = "published") -> list[str]:
    if prompt_set == "varied":
        return [varied_prompt(s, p) for s, p in varied_eval_combos()]
    _check_prompt_set(prompt_set)
    return build_prompts(_combos(), N_EVAL)


def _check_prompt_set(prompt_set: str) -> None:
    if prompt_set not in ("published", "varied"):
        raise ValueError(f"prompt_set must be published or varied, not {prompt_set!r}")


def prompt_palette(prompt: str) -> str | None:
    """The palette word a prompt (published or varied) asks for, or None."""
    m = re.match(r"Paint an? (\w+) ", prompt)
    return m.group(1) if m and m.group(1) in PALETTES else None


# ─── Extraction ───────────────────────────────────────────────────────────────

MAX_SKETCH_CHARS = 24000
_JS_FENCE = re.compile(r"```(?:javascript|js)\s*\n(.*?)```", re.DOTALL)
_BANNED = re.compile(
    r"\b(loadImage|loadBytes|loadJSON|fetch|XMLHttpRequest|WebSocket|document\.|window\.|eval|import|require)\b"
)
_ENTRY = re.compile(r"\b(?:function\s+(?:setup|draw)\s*\(|(?:setup|draw)\s*=\s*(?:function|\())")
_DATA_IMAGE = re.compile(r"data\s*:\s*image/", re.I)
# Inkling's chat markers: the answer is the text part of the model's message.
_CONTENT_TEXT = "<|content_text|>"
_MESSAGE_END = re.compile(r"<\|(?:end_message|content_model_end_sampling|endoftext)\|>")


def response_content(response: str) -> str:
    """The answer text of an Inkling completion: after the last text marker, before an end marker."""
    text = response or ""
    if _CONTENT_TEXT in text:
        text = text.rsplit(_CONTENT_TEXT, 1)[1]
    elif "<|content_thinking|>" in text:
        return ""
    return _MESSAGE_END.split(text, 1)[0]


def extract_sketch(response: str) -> str | None:
    """The sketch in the first javascript fence, or None (Modal's extraction rules)."""
    m = _JS_FENCE.search(response_content(response))
    if not m:
        return None
    code = m.group(1).strip()
    if not code or not _ENTRY.search(code) or len(code) > MAX_SKETCH_CHARS:
        return None
    if _BANNED.search(code) or _DATA_IMAGE.search(code):
        return None
    return code


# ─── Gates ────────────────────────────────────────────────────────────────────

_BRUSH_CALL = re.compile(r"\bbrush\s*\.\s*([A-Za-z_$][\w$]*)")
_TEXT_CALL = re.compile(r"(^|[^\w.])text\s*\(")
_BARE_P5 = re.compile(
    r"(^|[^.\w])(arc|beginShape|bezier|box|circle|cone|curve|cylinder|ellipse|"
    r"line|plane|point|quad|rect|sphere|square|torus|triangle|vertex)\s*\(",
    re.MULTILINE,
)
BRUSH_METHODS = (
    "scaleBrushes",
    "noStroke",
    "fill",
    "noFill",
    "fillBleed",
    "fillTexture",
    "beginShape",
    "vertex",
    "endShape",
    "circle",
)
_PAINTING = frozenset({"circle", "endShape"})
_KNOWN = frozenset(BRUSH_METHODS) | {"load"}
MIN_PAINT_FRACTION = 0.005
PAINT_THRESHOLD = 30


def _paint_mask(png: bytes):
    """``(pixels, mask)``: the RGB pixels and the ones more than 30 (summed abs RGB difference) from
    the corner-average background; ``(pixels, None)`` for an empty image."""
    import numpy as np
    from PIL import Image

    pixels = np.asarray(Image.open(io.BytesIO(png)).convert("RGB"), dtype=np.int64)
    h, w = pixels.shape[:2]
    if w == 0 or h == 0:
        return pixels, None
    corners = [pixels[0, 0], pixels[0, w - 1], pixels[h - 1, 0], pixels[h - 1, w - 1]]
    bg = np.array([sum(int(c[i]) for c in corners) // 4 for i in range(3)], dtype=np.int64)
    distance = np.abs(pixels - bg).sum(axis=-1)
    return pixels, distance > PAINT_THRESHOLD


def paint_fraction(png: bytes) -> float:
    """Fraction of pixels more than 30 (summed abs RGB difference) from the corner-average background."""
    pixels, mask = _paint_mask(png)
    if mask is None:
        return 0.0
    h, w = pixels.shape[:2]
    return float(mask.sum()) / float(h * w)


# ─── Colour adherence (color_weight > 0) ──────────────────────────────────────

# A reference sRGB colour for each palette word.
PALETTE_COLOURS = {
    "peach": (255, 203, 164),
    "crimson": (220, 20, 60),
    "butter": (255, 225, 120),
    "lilac": (200, 162, 200),
    "coral": (255, 127, 80),
    "indigo": (75, 0, 130),
    "blush": (222, 93, 131),
    "amber": (255, 191, 0),
}
# CIE76 ΔE at which a pixel scores 0; ΔE 0 scores 1.
COLOUR_DELTA_E_ZERO = 100.0


def _srgb_to_lab(rgb):
    """CIE Lab (D65) of an ``(..., 3)`` array of sRGB values in 0..255."""
    import numpy as np

    c = np.asarray(rgb, dtype=np.float64) / 255.0
    c = np.where(c > 0.04045, ((c + 0.055) / 1.055) ** 2.4, c / 12.92)
    m = np.array([[0.4124, 0.3576, 0.1805], [0.2126, 0.7152, 0.0722], [0.0193, 0.1192, 0.9505]])
    xyz = c @ m.T / np.array([0.95047, 1.0, 1.08883])
    f = np.where(xyz > (6 / 29) ** 3, np.cbrt(xyz), xyz / (3 * (6 / 29) ** 2) + 4 / 29)
    return np.stack([116 * f[..., 1] - 16, 500 * (f[..., 0] - f[..., 1]), 200 * (f[..., 1] - f[..., 2])], axis=-1)


def colour_score(png: bytes, palette: str) -> float:
    """How close the painted pixels (the ones ``paint_fraction`` counts) are to the palette's
    reference colour: the mean over those pixels of ``max(0, 1 - ΔE76 / 100)`` in CIE Lab, in [0, 1].
    0 when nothing is painted."""
    import numpy as np

    pixels, mask = _paint_mask(png)
    if mask is None or not mask.any():
        return 0.0
    delta_e = np.linalg.norm(_srgb_to_lab(pixels[mask]) - _srgb_to_lab(PALETTE_COLOURS[palette]), axis=-1)
    return float(np.clip(1.0 - delta_e / COLOUR_DELTA_E_ZERO, 0.0, 1.0).mean())


def gate_sketch(code: str, png_bytes: bytes | None) -> tuple[bool, dict]:
    """Modal's gates. ``meta["gate"]`` is the comma-joined reasons, or ``"ok"``.

    The pigment gate needs the render; with ``png_bytes=None`` only the code gates run.
    """
    body = re.sub(r"/\*.*?\*/", " ", code, flags=re.S)
    body = re.sub(r"//[^\n]*", " ", body)
    used = set(_BRUSH_CALL.findall(body))
    reasons = []
    if "WEBGL" not in code:
        reasons.append("not_webgl")
    if _TEXT_CALL.search(body):
        reasons.append("text")
    if _BARE_P5.search(body):
        reasons.append("bare_p5")
    if used - _KNOWN:
        reasons.append("unknown_brush")
    if not (used & _PAINTING):
        reasons.append("no_brush_paint")
    meta: dict[str, Any] = {"brush_calls": sorted(used)}
    if png_bytes is not None:
        frac = paint_fraction(png_bytes)
        meta["paint"] = round(frac, 4)
        if frac < MIN_PAINT_FRACTION:
            reasons.append("pigment")
    meta["gate"] = ",".join(reasons) or "ok"
    return (not reasons), meta


# ─── Length score and reward ──────────────────────────────────────────────────

GATE_WEIGHT = 0.05
LENGTH_WEIGHT = 0.05
PROBE_WEIGHT = 0.30
JUDGE_WEIGHT = 0.60
MIN_LENGTH_TOKENS = 150
TARGET_LENGTH_TOKENS = 3000
RUNAWAY_LENGTH_TOKENS = 6000


def length_score(source: str) -> float:
    tokens = len(source) / 4
    if tokens < MIN_LENGTH_TOKENS or tokens > RUNAWAY_LENGTH_TOKENS:
        return 0.0
    if tokens >= TARGET_LENGTH_TOKENS:
        return 1.0
    return (tokens - MIN_LENGTH_TOKENS) / (TARGET_LENGTH_TOKENS - MIN_LENGTH_TOKENS)


def probe_value(mu: float) -> float:
    return 1.0 / (1.0 + math.exp(-mu / 4.0))


def combine_reward(
    length: float, mu: float, wins: float, *, probe: float | None = None, colour: float = 0.0, color_weight: float = 0.0
) -> float:
    """The published reward, at most 1.0; ``probe`` replaces ``probe_value(mu)`` (group_rank), and
    ``color_weight * colour`` is added when ``color_weight`` is set, so the maximum is ``1 + color_weight``."""
    probe = probe_value(mu) if probe is None else probe
    total = GATE_WEIGHT + LENGTH_WEIGHT * length + PROBE_WEIGHT * probe + JUDGE_WEIGHT * wins
    if color_weight:
        total += color_weight * colour
    return round(total, 4)


def group_ranks(values: list[float]) -> list[float]:
    """Each value's rank among ``values`` scaled to [0, 1] (lowest 0, highest 1); ties take the
    average rank; a group of one gets 0.5."""
    n = len(values)
    if n == 1:
        return [0.5]
    order = sorted(range(n), key=lambda i: values[i])
    ranks = [0.0] * n
    i = 0
    while i < n:
        j = i
        while j + 1 < n and values[order[j + 1]] == values[order[i]]:
            j += 1
        for k in range(i, j + 1):
            ranks[order[k]] = (i + j) / 2 / (n - 1)
        i = j + 1
    return ranks


def group_advantages(rewards: list[float | None]) -> list[float | None]:
    """Modal's skip_infra_rewards for one group: a dropped sample (None) stays None; the mean
    and the sample std (+1e-6) are over the kept samples only. The mean is the exact mean rounded
    once and the variance uses math.fsum, so the result does not depend on the Python version's
    sum, and a group of equal rewards gets exact zeros."""
    kept = [reward for reward in rewards if reward is not None]
    if not kept:
        return [None] * len(rewards)
    mean = float(sum(map(Fraction, kept)) / len(kept))
    if len(kept) > 1:
        var = math.fsum((v - mean) ** 2 for v in kept) / (len(kept) - 1)
        scale = var**0.5 + 1e-6
    else:
        scale = 1e-6
    return [None if reward is None else (reward - mean) / scale for reward in rewards]


# ─── Pairwise judge ───────────────────────────────────────────────────────────

JUDGE_REFS = 4


class JudgeUnavailable(RuntimeError):
    """Raised by a judge whose backend is down (connection, timeout, quota): the sample is
    dropped as an infrastructure failure instead of losing one vote."""


def _vote(judge, a: bytes, b: bytes) -> str | None:
    try:
        winner = judge(a, b)
    except JudgeUnavailable:
        raise
    except Exception:  # noqa: BLE001 - a failed judge call is a missing vote, as in Modal
        return None
    return winner if winner in ("A", "B") else None


def win_rate(judge: Callable[[bytes, bytes], str | None], png: bytes, references: list[bytes]) -> float | None:
    """Each reference judged in both orders; a reference missing either vote is left out;
    the mean of the pair scores, or None when no reference got both votes."""
    jobs = [(ref, flip) for ref in references for flip in (False, True)]
    with ThreadPoolExecutor(max_workers=max(len(jobs), 1)) as pool:
        raw = list(pool.map(lambda job: _pair(judge, png, *job), jobs))
    got = []
    for i in range(0, len(raw), 2):
        a, b = raw[i], raw[i + 1]
        if a is None or b is None:
            continue
        got.append((a + b) / 2)
    if not got:
        return None
    return sum(got) / len(got)


def _pair(judge, candidate: bytes, reference: bytes, flip: bool) -> float | None:
    a, b = (reference, candidate) if flip else (candidate, reference)
    winner = _vote(judge, a, b)
    if winner is None:
        return None
    return float((winner == "A") != flip)


# ─── Deterministic stubs (tests) ──────────────────────────────────────────────


class StubProbe:
    """Deterministic aesthetic probe: mu from the image bytes' hash, in [-4, 4)."""

    def __call__(self, png: bytes) -> float:
        import hashlib

        digest = hashlib.sha256(png).digest()
        return (int.from_bytes(digest[:4], "big") / 2**32) * 8.0 - 4.0


class StubJudge:
    """Deterministic pairwise judge: the larger image (by byte length) wins; ties go to A."""

    def __call__(self, image_a: bytes, image_b: bytes) -> str:
        return "A" if len(image_a) >= len(image_b) else "B"


# ─── Renderer ─────────────────────────────────────────────────────────────────

RENDER_SCRIPT = Path(__file__).resolve().parent / "render.js"
RENDER_PACKAGES = {"p5": "2.3.2", "p5.brush": "2.2.1", "puppeteer-core": "23.11.1"}
RENDER_TIMEOUT_S = 180
# render.js kills its own browser this long before the Python timeout; after the timeout node
# gets SIGTERM and this long to close chromium before SIGKILL.
RENDER_WATCHDOG_MARGIN_S = 10
RENDER_TERM_GRACE_S = 5
CHROMIUM_ENV_VARS = ("PAINT_RENDER_CHROMIUM", "PUPPETEER_EXECUTABLE_PATH", "CHROMIUM_PATH")
CHROMIUM_NAMES = ("chromium", "chromium-browser", "google-chrome", "chrome")
DEFAULT_RENDER_HOME = Path.home() / ".cache" / "cortex-training" / "paint-render"


def find_chromium() -> str | None:
    for name in CHROMIUM_ENV_VARS:
        value = os.environ.get(name)
        if value and Path(value).is_file() and os.access(value, os.X_OK):
            return value
    for name in CHROMIUM_NAMES:
        found = shutil.which(name)
        if found:
            return found
    return None


def find_node() -> str | None:
    value = os.environ.get("PAINT_RENDER_NODE")
    if value and Path(value).is_file() and os.access(value, os.X_OK):
        return value
    return shutil.which("node")


def _has_packages(modules: Path) -> bool:
    return all((modules / package / "package.json").is_file() for package in RENDER_PACKAGES)


def render_home() -> Path:
    return Path(os.environ.get("PAINT_RENDER_HOME") or DEFAULT_RENDER_HOME)


def render_modules() -> Path | None:
    """``node_modules`` holding p5, p5.brush and puppeteer-core under the render home, else None."""
    modules = render_home() / "node_modules"
    return modules if _has_packages(modules) else None


def setup_renderer() -> Path:
    """Install the three pinned packages into the render home with npm (the only step with network)."""
    modules = render_modules()
    if modules is not None:
        return modules
    npm = shutil.which("npm")
    if npm is None:
        raise RuntimeError("npm not found: install node, or point PAINT_RENDER_HOME at a folder with node_modules")
    home = render_home()
    home.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [npm, "install", "--no-audit", "--no-fund", "--prefix", str(home)]
        + [f"{name}@{version}" for name, version in RENDER_PACKAGES.items()],
        check=True,
    )
    modules = render_modules()
    if modules is None:
        raise RuntimeError(f"npm install did not produce the packages under {home}")
    return modules


def _signal_group(proc: subprocess.Popen, sig: int) -> None:
    try:
        os.killpg(proc.pid, sig)
    except (ProcessLookupError, PermissionError):
        pass


def _kill_group(proc: subprocess.Popen) -> None:
    # puppeteer launches chromium detached, in its own session, so killing node's group does
    # not reach it: SIGTERM first lets puppeteer's handler close the browser, then SIGKILL.
    _signal_group(proc, signal.SIGTERM)
    try:
        proc.communicate(timeout=RENDER_TERM_GRACE_S)
    except subprocess.TimeoutExpired:
        _signal_group(proc, signal.SIGKILL)
        # A browser that outlived node may still hold the pipes: do not wait for their end.
        proc.wait()
        for pipe in (proc.stdout, proc.stderr):
            if pipe is not None:
                pipe.close()


PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"
PNG_END = b"\x00\x00\x00\x00IEND\xaeB`\x82"


def _decode_png(text: str) -> tuple[bytes | None, str]:
    """``(png, "")`` for the renderer's base64 text, else ``(None, reason)``: a reply cut short,
    not base64 or not a whole PNG is an infrastructure drop, not an exception."""
    try:
        png = base64.b64decode(text, validate=True)
    except ValueError as err:
        return None, f"renderer reply is not base64 ({len(text)} chars): {err}"[:200]
    if not png.startswith(PNG_SIGNATURE):
        return None, f"renderer reply is not a PNG ({len(png)} bytes)"
    if not png.endswith(PNG_END):
        return None, f"renderer reply is a PNG cut short ({len(png)} bytes)"
    return png, ""


def render_sketch(code: str, *, timeout: float = RENDER_TIMEOUT_S) -> tuple[bytes | None, dict]:
    """Render ``code`` in headless chromium. ``(png, {"render": "ok"})``; ``(None, {"render": "fail"})``
    when the sketch errored without a canvas; ``(None, {"render": "unavailable"})`` when the browser,
    node or the packages are missing, the renderer crashed or timed out, or its reply is not a whole PNG
    (an infrastructure failure)."""
    chromium = find_chromium()
    node = find_node()
    modules = render_modules()
    missing = [name for name, value in (("chromium", chromium), ("node", node), ("node_modules", modules)) if not value]
    if missing:
        return None, {"render": "unavailable", "stderr": "missing " + ",".join(missing)}
    with tempfile.TemporaryDirectory(prefix="paint-render-") as workdir:
        sketch_path = Path(workdir) / "sketch.js"
        sketch_path.write_text(code, encoding="utf-8")
        env = {
            "PATH": os.environ.get("PATH", ""),
            "HOME": workdir,
            "PAINT_RENDER_CHROMIUM": chromium,
            "PAINT_RENDER_MODULES": str(modules),
            "PAINT_RENDER_WATCHDOG_MS": str(int(max(timeout - RENDER_WATCHDOG_MARGIN_S, timeout / 2) * 1000)),
        }
        try:
            proc = subprocess.Popen(
                [node, str(RENDER_SCRIPT), str(sketch_path)],
                cwd=workdir,
                env=env,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                errors="replace",
                start_new_session=True,
            )
        except OSError as err:
            return None, {"render": "unavailable", "stderr": str(err)[-400:]}
        try:
            out, err = proc.communicate(timeout=timeout)
        except subprocess.TimeoutExpired:
            _kill_group(proc)
            return None, {"render": "unavailable", "stderr": f"timed out after {timeout:g} s"}
        finally:
            if proc.poll() is None:
                _kill_group(proc)
    if "PNGB64:" in out:
        png, reason = _decode_png(out.split("PNGB64:", 1)[1].strip())
        if png is None:
            return None, {"render": "unavailable", "stderr": reason + ("; " + err[-300:] if err else "")}
        return png, {"render": "ok"}
    kind = "fail" if "SKETCH_ERROR:" in err else "unavailable"
    return None, {"render": kind, "stderr": err[-400:] or "renderer reply has no PNGB64: line"}


# ─── Dataset and task ─────────────────────────────────────────────────────────


@dataclass
class PaintProblems:
    train: list[tuple[str, None]]
    test: list[tuple[str, None]] | None


class PaintTask:
    """Scores completions with Modal's rules. Every scorer is optional and pluggable:
    ``renderer(code) -> (png, meta)``, ``probe(png) -> mu``, ``judge(image_a, image_b) -> "A" | "B" | None``
    and ``references() -> [png, ...]`` (called once per sample). With no judge, ``wins`` is 0;
    with no probe, the CPU HPSv3 probe is used.
    A probe may also offer ``score_many(pngs) -> [mu | None, ...]`` for batched scoring.
    """

    name = "paint_with_code"
    evaluation_name = "paint_with_code reward"

    def __init__(
        self,
        *,
        renderer: Callable[[str], tuple[bytes | None, dict]] | None = None,
        probe: Callable[[bytes], float | None] | None = None,
        judge: Callable[[bytes, bytes], str | None] | None = None,
        references: Callable[[], list[bytes]] | None = None,
        render_workers: int = 8,
        prompt_set: str = "published",
        probe_shaping: str = "sigmoid",
        color_weight: float = 0.0,
    ) -> None:
        _check_prompt_set(prompt_set)
        if probe_shaping not in ("sigmoid", "group_rank"):
            raise ValueError(f"probe_shaping must be sigmoid or group_rank, not {probe_shaping!r}")
        self.prompt_set = prompt_set
        self.probe_shaping = probe_shaping
        self.color_weight = float(color_weight)
        self.renderer = renderer or render_sketch
        if probe is None:
            from recipes.rl_quickstart.paint_with_code.probe import HPSv3Probe

            probe = HPSv3Probe()
        self.probe = probe
        self.judge = judge
        self.references = references
        self.render_workers = render_workers

    def load(self, *, seed: int = 0) -> PaintProblems:
        # The split is fixed by Random(7), as published; ``seed`` does not reshuffle it. The
        # answer is the prompt's palette when the colour term needs it, else None as published.
        def answer(prompt: str) -> str | None:
            return prompt_palette(prompt) if self.color_weight else None

        return PaintProblems(
            train=[(prompt, answer(prompt)) for prompt in train_prompts(self.prompt_set)],
            test=[(prompt, answer(prompt)) for prompt in eval_prompts(self.prompt_set)],
        )

    def build_prompt(self, problem: str, tokenizer, **template_kwargs) -> list[int]:
        system = VARIED_SYSTEM_PROMPT if self.prompt_set == "varied" else SYSTEM_PROMPT
        messages = [{"role": "system", "content": system}, {"role": "user", "content": problem}]
        tokens = tokenizer.apply_chat_template(messages, add_generation_prompt=True, tokenize=True, **template_kwargs)
        if isinstance(tokens, dict) or hasattr(tokens, "input_ids"):
            tokens = tokens["input_ids"]
        return [int(token) for token in tokens]

    # Scoring is split in stages so a batch can render in parallel and probe while it renders.

    def _render(self, code: str) -> tuple[bytes | None, dict]:
        try:
            return self.renderer(code)
        except Exception as err:  # noqa: BLE001 - a renderer that raises is down
            return None, {"render": "unavailable", "stderr": f"{type(err).__name__}: {err}"[-400:]}

    def _probe_many(self, pngs: list[bytes]) -> list[float | None]:
        many = getattr(self.probe, "score_many", None)
        if callable(many):
            try:
                return list(many(pngs))
            except Exception:  # noqa: BLE001 - a probe that raises is down
                return [None] * len(pngs)
        out: list[float | None] = []
        for png in pngs:
            try:
                out.append(self.probe(png))
            except Exception:  # noqa: BLE001
                out.append(None)
        return out

    def _finish(
        self, code: str, png: bytes | None, render_meta: dict, mu: float | None, *, probed: bool, palette=None
    ):
        if png is None:
            if render_meta.get("render") == "unavailable":
                return None, {**render_meta, "infra": "render"}
            return 0.0, dict(render_meta)
        meta = dict(render_meta)
        ok, gate_meta = gate_sketch(code, png)
        meta.update(gate_meta)
        if not ok:
            return 0.0, meta
        length = length_score(code)
        meta["length"] = round(length, 3)
        if not probed:
            mu = self._probe_many([png])[0]
        if mu is None:
            return None, {**meta, "infra": "hpsv3"}
        meta["mu"] = float(mu)
        meta["probe"] = round(probe_value(float(mu)), 3)
        wins = 0.0
        if self.judge is not None:
            try:
                references = list(self.references()) if self.references is not None else []
                wins = win_rate(self.judge, png, references) if references else None
            except Exception:  # noqa: BLE001 - a judge or pool that raises is down
                wins = None
            if wins is None:
                return None, {**meta, "infra": "judge"}
            meta["wins"] = round(wins, 3)
        colour = 0.0
        if self.color_weight:
            colour = colour_score(png, palette) if palette in PALETTE_COLOURS else 0.0
            meta["colour"] = round(colour, 3)
        reward = combine_reward(length, float(mu), wins, colour=colour, color_weight=self.color_weight)
        meta["reward"] = reward
        if self.probe_shaping != "sigmoid":
            meta["_terms"] = (length, wins, colour)  # unrounded, for shape_group
        return reward, meta

    def shape_group(self, scored: list[tuple[float | None, dict]]) -> list[tuple[float | None, dict]]:
        """One group's ``(reward, meta)`` after probe shaping. With ``sigmoid`` (published) it is
        unchanged; with ``group_rank`` each sample that reached the probe gets its rank among the
        group's kept mu values, scaled to [0, 1], in place of ``probe_value(mu)``."""
        if self.probe_shaping == "sigmoid":
            return scored
        kept = [i for i, (reward, meta) in enumerate(scored) if reward is not None and "_terms" in meta]
        if not kept:
            return scored
        out = list(scored)
        for i, rank in zip(kept, group_ranks([scored[i][1]["mu"] for i in kept])):
            meta = dict(scored[i][1])
            meta["probe"] = round(rank, 3)
            length, wins, colour = meta["_terms"]
            reward = combine_reward(
                length, meta["mu"], wins, probe=rank, colour=colour, color_weight=self.color_weight
            )
            meta["reward"] = reward
            out[i] = (reward, meta)
        return out

    def score_response(self, response: str, answer: Any, *, result: dict, max_tokens: int | None):
        """``(reward, meta)``; reward None is an infrastructure drop."""
        code = extract_sketch(response)
        if code is None:
            return 0.0, {"gate": "no valid sketch"}
        png, render_meta = self._render(code)
        return self._finish(code, png, render_meta, None, probed=False, palette=answer)

    def score_many(self, responses: list[str], answers: list | None = None) -> list[tuple[float | None, dict]]:
        """``score_response`` for a batch: renders in a thread pool, and each PNG that passes the
        gates is probed as soon as its render ends (one probe thread, which takes every PNG
        that is ready in one batched call), so the probe works while other renders run."""
        codes = [extract_sketch(response) for response in responses]
        todo = [i for i, code in enumerate(codes) if code is not None]
        renders: dict[int, tuple[bytes | None, dict]] = {}
        mus: dict[int, float | None] = {}
        if todo:
            ready: queue.Queue = queue.Queue()

            def prober() -> None:
                done = False
                while not done:
                    batch = [ready.get()]
                    while not ready.empty():
                        batch.append(ready.get())
                    if None in batch:
                        done = True
                        batch = [i for i in batch if i is not None]
                    if batch:
                        mus.update(zip(batch, self._probe_many([renders[i][0] for i in batch])))

            thread = threading.Thread(target=prober, name="paint-probe", daemon=True)
            thread.start()
            try:
                with ThreadPoolExecutor(max_workers=max(1, min(self.render_workers, len(todo)))) as pool:
                    futures = {pool.submit(self._render, codes[i]): i for i in todo}
                    for future in as_completed(futures):
                        i = futures[future]
                        renders[i] = future.result()
                        png = renders[i][0]
                        if png is not None and gate_sketch(codes[i], png)[0]:
                            ready.put(i)
            finally:
                ready.put(None)
                thread.join()

        def finish(i: int) -> tuple[float | None, dict]:
            code = codes[i]
            if code is None:
                return 0.0, {"gate": "no valid sketch"}
            png, render_meta = renders[i]
            palette = answers[i] if answers is not None else None
            return self._finish(code, png, render_meta, mus.get(i), probed=i in mus, palette=palette)

        if self.judge is None or len(codes) <= 1:
            return [finish(i) for i in range(len(codes))]
        # Probe here any gated PNG the probe thread left unscored, in one batched call, so no
        # probe call runs inside the judge pool; one still unscored is a probe drop there.
        missing = [
            i
            for i in todo
            if i not in mus and renders[i][0] is not None and gate_sketch(codes[i], renders[i][0])[0]
        ]
        if missing:
            mus.update(zip(missing, self._probe_many([renders[i][0] for i in missing])))
            for i in missing:
                mus.setdefault(i, None)
        # With a judge, every sample's votes are asked at once (64 x 4 x 2 = 512 per step);
        # the judge bounds how many calls run concurrently.
        with ThreadPoolExecutor(max_workers=len(codes), thread_name_prefix="paint-judge") as pool:
            return list(pool.map(finish, range(len(codes))))
