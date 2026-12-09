"""Paint with code: prompts, extraction, gates, rendering and reward for the GRPO loop.

DRAFT (call 1). Pieces marked TODO(published) need the published source
(paint_flowers.py, helpers/__init__.py) verbatim; they are not invented here.
"""

from __future__ import annotations

import io
import math
import random
import re
from dataclasses import dataclass
from typing import Any
from typing import Callable

# ─── Prompts ──────────────────────────────────────────────────────────────────

SPECIES = ("hibiscus",)
# TODO(published): the 8 palette strings, in published order.
PALETTES: tuple[str, ...] = ()
PROMPT_TEMPLATE = (
    "Paint a {palette} {species} in watercolour: one bloom, seen from the front, "
    "with a stem and leaves, on coloured paper."
)
SHUFFLE_SEED = 7
N_TRAIN = 224
N_EVAL = 8
# TODO(published): verbatim system prompt.
SYSTEM_PROMPT = ""

# ─── Length score ─────────────────────────────────────────────────────────────

CHARS_PER_TOKEN = 4
MIN_TOKENS = 150
FULL_TOKENS = 3000
MAX_TOKENS = 6000


def estimated_tokens(source: str) -> float:
    return len(source) / CHARS_PER_TOKEN


def length_score(source: str) -> float:
    """0 below 150 or above 6000 estimated tokens, 1 from 3000 to 6000, linear from 150 to 3000."""
    tokens = estimated_tokens(source)
    if tokens < MIN_TOKENS or tokens > MAX_TOKENS:
        return 0.0
    if tokens >= FULL_TOKENS:
        return 1.0
    return (tokens - MIN_TOKENS) / (FULL_TOKENS - MIN_TOKENS)


# ─── Blank-render (pigment) gate ──────────────────────────────────────────────

MIN_PAINTED_FRACTION = 0.005
PAINT_L1_THRESHOLD = 30


def painted_fraction(png_bytes: bytes) -> float:
    """Fraction of pixels more than 30 (L1 over RGB) from the mean corner colour."""
    import numpy as np
    from PIL import Image

    pixels = np.asarray(Image.open(io.BytesIO(png_bytes)).convert("RGB"), dtype=np.int32)
    corners = np.stack([pixels[0, 0], pixels[0, -1], pixels[-1, 0], pixels[-1, -1]])
    background = corners.mean(axis=0)
    distance = np.abs(pixels - background).sum(axis=-1)
    return float((distance > PAINT_L1_THRESHOLD).mean())


# ─── Reward ───────────────────────────────────────────────────────────────────


def sigmoid(value: float) -> float:
    return 1.0 / (1.0 + math.exp(-value))


def combine_reward(length: float, mu: float, wins: float) -> float:
    return 0.05 + 0.05 * length + 0.30 * sigmoid(mu / 4.0) + 0.60 * wins


def group_advantages(rewards: list[float | None], eps: float = 1e-6) -> list[float | None]:
    """GRPO advantages over the kept samples; a dropped sample (None) stays None.

    Mean and std are taken over the kept samples only. A group whose kept rewards
    are all equal gets zero advantages.
    """
    kept = [reward for reward in rewards if reward is not None]
    if not kept:
        return [None] * len(rewards)
    mean = sum(kept) / len(kept)
    std = math.sqrt(sum((reward - mean) ** 2 for reward in kept) / len(kept))
    # TODO(published): confirm the std normaliser (population vs sample, eps).
    return [None if reward is None else (reward - mean) / (std + eps) for reward in rewards]


# ─── Renderer ─────────────────────────────────────────────────────────────────

import base64
import os
import shutil
import subprocess
import tempfile
from pathlib import Path

RENDER_SCRIPT = Path(__file__).resolve().parent / "render.js"
RENDER_PACKAGES = {"puppeteer-core": "23.11.1", "p5": "2.3.2", "p5.brush": "2.2.1"}
RENDER_TIMEOUT_S = 180
CHROMIUM_ENV_VARS = ("PAINT_RENDER_CHROMIUM", "PUPPETEER_EXECUTABLE_PATH", "CHROMIUM_PATH")
CHROMIUM_NAMES = ("chromium", "chromium-browser", "google-chrome", "chrome")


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


def render_modules() -> Path | None:
    """``$PAINT_RENDER_HOME/node_modules`` when it holds all three packages, else None.

    TODO(call 2): the install-on-setup path (npm install of RENDER_PACKAGES into a
    cache folder) when PAINT_RENDER_HOME is unset or incomplete.
    """
    home = os.environ.get("PAINT_RENDER_HOME")
    if not home:
        return None
    modules = Path(home) / "node_modules"
    if all((modules / package / "package.json").is_file() for package in RENDER_PACKAGES):
        return modules
    return None


def _kill_group(proc: subprocess.Popen) -> None:
    import signal

    try:
        os.killpg(proc.pid, signal.SIGKILL)
    except (ProcessLookupError, PermissionError):
        pass
    proc.communicate()


def render_sketch(code: str, *, seed: int = 0, timeout: float = RENDER_TIMEOUT_S) -> tuple[bytes | None, dict]:
    """Render ``code`` to a PNG. Returns ``(png, {"render": "ok"})``, ``(None, {"render": "fail", ...})``
    when the sketch or canvas failed, or ``(None, {"render": "unavailable", ...})`` when the
    browser, node or the packages are missing (an infrastructure failure)."""
    chromium = find_chromium()
    node = find_node()
    modules = render_modules()
    missing = [name for name, value in (("chromium", chromium), ("node", node), ("node_modules", modules)) if not value]
    if missing:
        return None, {"render": "unavailable", "missing": ",".join(missing)}
    with tempfile.TemporaryDirectory(prefix="paint-render-") as workdir:
        sketch_path = Path(workdir) / "sketch.js"
        sketch_path.write_text(code, encoding="utf-8")
        env = {
            "PATH": os.environ.get("PATH", ""),
            "HOME": workdir,
            "PAINT_RENDER_CHROMIUM": chromium,
            "PAINT_RENDER_MODULES": str(modules),
        }
        try:
            proc = subprocess.Popen(
                [node, str(RENDER_SCRIPT), str(sketch_path), str(seed)],
                cwd=workdir,
                env=env,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                start_new_session=True,
            )
        except OSError as err:
            return None, {"render": "unavailable", "reason": str(err)}
        try:
            stdout, stderr = proc.communicate(timeout=timeout)
        except subprocess.TimeoutExpired:
            # node's chromium children share its session: end them all.
            _kill_group(proc)
            return None, {"render": "fail", "reason": "timeout"}
        finally:
            if proc.poll() is None:
                _kill_group(proc)
    if proc.returncode == 0:
        for line in stdout.splitlines():
            if line.startswith("PNGB64:"):
                return base64.b64decode(line[len("PNGB64:"):]), {"render": "ok"}
        return None, {"render": "fail", "reason": "no image on stdout"}
    reason = {2: "sketch_error", 3: "render_error"}.get(proc.returncode, f"exit_{proc.returncode}")
    return None, {"render": "fail", "reason": reason, "stderr": stderr[-500:]}


# ─── Pairwise judge aggregation ───────────────────────────────────────────────

N_REFERENCES = 4


def pair_votes(judge: Callable[[bytes, bytes], str | None], sample: bytes, reference: bytes) -> list[float]:
    """The sample's votes against one reference, judged in both orders (sample as A, then as B).

    A vote the judge could not give (None, or anything but "A"/"B") is left out.
    """
    votes: list[float] = []
    first = judge(sample, reference)
    if first in ("A", "B"):
        votes.append(1.0 if first == "A" else 0.0)
    second = judge(reference, sample)
    if second in ("A", "B"):
        votes.append(1.0 if second == "B" else 0.0)
    return votes


def win_rate(judge: Callable[[bytes, bytes], str | None], sample: bytes, references: list[bytes]) -> float | None:
    """Mean over references of the pair score (mean of its two votes); None if no reference got both votes."""
    # A reference missing either vote is left out.
    pairs = [votes for votes in (pair_votes(judge, sample, reference) for reference in references) if len(votes) == 2]
    if not pairs:
        return None
    return sum(sum(votes) / len(votes) for votes in pairs) / len(pairs)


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


# ─── Extraction and gates ─────────────────────────────────────────────────────

MAX_SKETCH_CHARS = 24_000
# TODO(published): full list and match rules (the summary elides it with "...").
BANNED_TOKENS: tuple[str, ...] = (
    "loadImage",
    "fetch",
    "XMLHttpRequest",
    "document.",
    "window.",
    "eval",
    "import",
    "require",
)
# TODO(published): the ten allowed brush methods and the bare p5 shape list.
ALLOWED_BRUSH_METHODS: frozenset[str] = frozenset()
BARE_P5_SHAPES: tuple[str, ...] = ()
_FENCE = re.compile(r"```(?:javascript|js)[ \t]*\n(.*?)```", re.DOTALL)


def _defines(code: str, name: str) -> bool:
    """``function name(`` or ``name = ...`` (a function expression or arrow assigned to it)."""
    return bool(re.search(rf"\bfunction\s+{name}\s*\(|(?<![\w.$]){name}\s*=(?!=)", code))


def extract_sketch(response: str) -> str | None:
    """The sketch in the response's javascript fence, or None when a pre-render rule fails
    (no fence, no setup/draw, over 24,000 chars, a banned token, a data:image/ URI).

    TODO(published): which fence when several, and the exact setup/draw test.
    """
    match = _FENCE.search(response)
    if match is None:
        return None
    code = match.group(1)
    if len(code) > MAX_SKETCH_CHARS:
        return None
    if not (_defines(code, "setup") and _defines(code, "draw")):
        return None
    if any(token in code for token in BANNED_TOKENS):
        return None
    if "data:image/" in code:
        return None
    return code


def gate_sketch(code: str, png_bytes: bytes | None) -> tuple[bool, dict]:
    """Modal's gates; ``meta["gate"]`` is the comma-joined failing reasons, or ``"ok"``.

    The pigment gate needs the render, so it is checked only when ``png_bytes`` is given.
    """
    reasons: list[str] = []
    if not re.search(r"createCanvas\s*\([^)]*\bWEBGL\b", code):
        reasons.append("not_webgl")
    if re.search(r"(?<![\w.])text\s*\(", code):
        reasons.append("text")
    if any(re.search(rf"(?<![\w.]){re.escape(name)}\s*\(", code) for name in BARE_P5_SHAPES):
        reasons.append("bare_p5")
    used = set(re.findall(r"\bbrush\.(\w+)", code))
    if ALLOWED_BRUSH_METHODS and used - ALLOWED_BRUSH_METHODS:
        reasons.append("unknown_brush")
    if not re.search(r"\bbrush\.(circle|endShape)\s*\(", code):
        reasons.append("no_brush_paint")
    meta: dict[str, Any] = {}
    if png_bytes is not None:
        fraction = painted_fraction(png_bytes)
        meta["painted_fraction"] = fraction
        if fraction < MIN_PAINTED_FRACTION:
            reasons.append("pigment")
    meta["gate"] = ",".join(reasons) if reasons else "ok"
    return not reasons, meta


# ─── Dataset and task ─────────────────────────────────────────────────────────


@dataclass
class PaintProblems:
    train: list[tuple[str, None]]
    test: list[tuple[str, None]] | None


def all_prompts() -> list[str]:
    prompts = [PROMPT_TEMPLATE.format(palette=palette, species=species) for species in SPECIES for palette in PALETTES]
    # TODO(published): how 8 prompts become 224 train + 8 eval (repetition / order) under Random(7).
    random.Random(SHUFFLE_SEED).shuffle(prompts)
    return prompts


def train_prompts() -> list[str]:
    raise NotImplementedError("TODO(published): needs the published split rule")


def eval_prompts() -> list[str]:
    raise NotImplementedError("TODO(published): needs the published split rule")


class PaintTask:
    name = "paint_with_code"
    evaluation_name = "paint_with_code reward"

    def __init__(
        self,
        *,
        renderer: Callable[[str], tuple[bytes | None, dict]] | None = None,
        probe: Callable[[bytes], float | None] | None = None,
        judge: Callable[[bytes, bytes], str | None] | None = None,
        references: Callable[[], list[bytes]] | None = None,
    ) -> None:
        self.renderer = renderer or render_sketch
        # TODO(call 2): default probe = CPU HPSv3 (lazy); None here means "no probe configured".
        self.probe = probe
        self.judge = judge
        self.references = references
        self._reference_images: list[bytes] | None = None

    def load(self, *, seed: int = 0) -> PaintProblems:
        # The split is fixed by Random(7), as published; ``seed`` does not reshuffle it.
        return PaintProblems(
            train=[(prompt, None) for prompt in train_prompts()],
            test=[(prompt, None) for prompt in eval_prompts()],
        )

    def build_prompt(self, problem: str, tokenizer, **template_kwargs) -> list[int]:
        messages = [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": problem}]
        tokens = tokenizer.apply_chat_template(messages, add_generation_prompt=True, tokenize=True, **template_kwargs)
        if isinstance(tokens, dict) or hasattr(tokens, "input_ids"):
            tokens = tokens["input_ids"]
        return [int(token) for token in tokens]

    def _references(self) -> list[bytes]:
        if self._reference_images is None:
            self._reference_images = list(self.references()) if self.references else []
        return self._reference_images

    def score_response(self, response: str, answer: Any, *, result: dict, max_tokens: int | None):
        code = extract_sketch(response)
        if code is None:
            return 0.0, {"gate": "extract"}
        ok, meta = gate_sketch(code, None)
        if not ok:
            return 0.0, meta
        try:
            png, render_meta = self.renderer(code)
        except Exception as err:  # noqa: BLE001 - a renderer that raises is down
            meta.update({"render": "unavailable", "error": type(err).__name__})
            return None, meta
        meta.update(render_meta)
        if render_meta.get("render") == "unavailable":
            return None, meta
        if png is None:
            return 0.0, meta
        ok, pigment_meta = gate_sketch(code, png)
        meta.update(pigment_meta)
        if not ok:
            return 0.0, meta
        length = length_score(code)
        meta["length"] = length
        try:
            mu = self.probe(png) if self.probe is not None else None
        except Exception:  # noqa: BLE001 - a probe that raises is down
            mu = None
        if mu is None:
            meta["probe"] = "unavailable"
            return None, meta
        meta["mu"] = float(mu)
        wins = 0.0
        if self.judge is not None:
            try:
                references = self._references()
                wins = win_rate(self.judge, png, references) if references else None
            except Exception:  # noqa: BLE001 - a judge or pool that raises is down
                wins = None
            if wins is None:
                meta["judge"] = "unavailable"
                return None, meta
        meta["wins"] = wins
        reward = combine_reward(length, float(mu), wins)
        meta["reward"] = reward
        return reward, meta
