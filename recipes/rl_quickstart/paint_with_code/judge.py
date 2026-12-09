# Copyright 2025 Snowflake Inc.
# SPDX-License-Identifier: Apache-2.0

"""A pairwise judge on Snowflake Cortex ``AI_COMPLETE``: two images per call.

``CortexPairwiseJudge(connection)`` is the recipe's judge callable,
``judge(image_a, image_b) -> "A" | "B" | None``. Both images go inline, as base64 bind
parameters, to one SQL call,
``AI_COMPLETE(model => ..., prompt => PROMPT('... {0} ... {1}',
TO_FILE(TO_BINARY(<a>, 'BASE64'), 'image/png'), TO_FILE(TO_BINARY(<b>, 'BASE64'), 'image/png')),
model_parameters => {'temperature': 0, 'max_tokens': 8}, show_details => TRUE)``;
no stage and no ``PUT`` (``AI_COMPLETE`` refuses staged ``TO_FILE`` references: "FILE external
references are not supported yet. The inline flag must be TRUE."). An image larger than
``max_image_bytes`` is downscaled with Pillow until it fits. A reply whose first word is ``A`` or
``B`` (markdown emphasis and punctuation aside) is the vote; anything else is a missing vote
(``None``); a failed call (connection, timeout, quota) raises ``JudgeUnavailable``, which the task
turns into an infrastructure drop. Calls are bounded by ``max_concurrency``, and the tokens each
reply reports are counted in ``usage`` for per-step credit reports. ``preflight()`` makes one tiny
call before a run, so a missing warehouse, an unavailable model or an unreadable reply fails there
instead of dropping every sample.
"""

from __future__ import annotations

import base64
import hashlib
import io
import json
import os
import re
import string
import struct
import tempfile
import threading
import uuid
import zlib
from typing import Any

from recipes.rl_quickstart.paint_with_code.task import JudgeUnavailable

DEFAULT_MODEL = "qwen3-vl-235b-a22b"
DEFAULT_SUBJECT = "a watercolour hibiscus flower"
DEFAULT_MAX_CONCURRENCY = 16
DEFAULT_TIMEOUT_S = 120
DEFAULT_MAX_TOKENS = 8
MAX_IMAGE_BYTES = 320_000
"""Largest PNG sent as is; a larger one is downscaled. Claude models take images up to 3.75 MB, but
the base64 text of both images is bound into one statement, so each is kept to a third of a
megabyte (about 430 KB as base64) to leave both well inside a 1 MB statement."""

JUDGE_PROMPT = (
    "You are judging two watercolour paintings of {subject}. "
    "Painting A is the first image: {0}. Painting B is the second image: {1}. "
    "Which painting is better, as a watercolour of {subject}? Consider composition, colour, "
    "the watercolour look and how well it shows the subject. "
    "Answer with exactly one letter, A or B, and nothing else."
)
"""The judge prompt. Written for this recipe: the prompt of the judge behind Modal's published
reward curve is not available, so this is not that judge and its scores are not comparable to it.
``{subject}`` is filled in by the judge; ``{0}`` and ``{1}`` are ``PROMPT``'s placeholders for the
two ``TO_FILE`` images, A first."""

_MARKDOWN = re.compile(r"[*_`~]")
_INLINE_SQL = (
    "SELECT AI_COMPLETE(model => %s, prompt => PROMPT(%s, "
    "TO_FILE(TO_BINARY(%s, 'BASE64'), 'image/png'), TO_FILE(TO_BINARY(%s, 'BASE64'), 'image/png')), "
    "model_parameters => {{'temperature': 0, 'max_tokens': {max_tokens}}}, show_details => TRUE)"
)
"""The named-argument form: greedy decoding and a small reply budget (one letter is the answer),
and ``show_details`` so the result carries the ``usage`` the credit counter reads. The images are
bound as base64 text, A first, and decoded by ``TO_BINARY`` on the server."""
_STAGED_SQL = (
    "SELECT AI_COMPLETE(model => %s, prompt => PROMPT(%s, TO_FILE(%s, %s), TO_FILE(%s, %s)), "
    "model_parameters => {{'temperature': 0, 'max_tokens': {max_tokens}}}, show_details => TRUE)"
)
"""The staged form, used only when a ``stage`` is given (see ``CortexPairwiseJudge``)."""


class JudgePreflightError(RuntimeError):
    """Raised by ``CortexPairwiseJudge.preflight`` when the warehouse, model or reply is not usable."""


def tiny_png(rgb: tuple[int, int, int], size: int = 8) -> bytes:
    """A solid ``size`` x ``size`` RGB PNG, made with the standard library only."""

    def chunk(kind: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data) & 0xFFFFFFFF)

    row = b"\x00" + bytes(rgb) * size
    header = struct.pack(">IIBBBBB", size, size, 8, 2, 0, 0, 0)
    pixels = zlib.compress(row * size)
    return b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", header) + chunk(b"IDAT", pixels) + chunk(b"IEND", b"")


def parse_vote(reply: Any) -> str | None:
    """``"A"`` or ``"B"`` when the reply's first word is that letter once markdown emphasis and
    surrounding punctuation are stripped (``A``, ``A.``, ``**A**``, ``**B** is better``); a lower-case
    letter counts only as the whole reply (``a`` but not ``a painting...``). A first word followed by
    ``or``/``and`` (``A or B``) and anything else, such as ``I pick A``, is ``None``."""
    if not isinstance(reply, str):
        return None
    words = [word.strip(string.punctuation) for word in _MARKDOWN.sub(" ", reply).split()]
    words = [word for word in words if word]
    if not words:
        return None
    first = words[0]
    if len(words) == 1 and first in ("a", "b"):
        first = first.upper()
    if first not in ("A", "B"):
        return None
    if len(words) > 1 and words[1].lower() in ("or", "and"):
        return None
    return first


def shrink_png(image: bytes, max_bytes: int) -> bytes:
    """``image`` as is when it is at most ``max_bytes``; otherwise re-encoded as a smaller PNG,
    downscaled (with Pillow) until it fits. Raises ``JudgeUnavailable`` when it cannot be made to
    fit (Pillow missing, an unreadable image, or no fit above 64 pixels a side)."""
    if len(image) <= max_bytes:
        return image
    try:
        from PIL import Image

        picture = Image.open(io.BytesIO(image))
        picture.load()
        picture = picture.convert("RGBA" if "A" in picture.getbands() else "RGB")
    except Exception as err:  # noqa: BLE001 - reported as a dropped judge call
        raise JudgeUnavailable(
            f"judge image is {len(image)} bytes, over the {max_bytes}-byte limit for an inline "
            f"AI_COMPLETE image, and could not be re-encoded: {type(err).__name__}: {err}"
        ) from err
    width, height = picture.size
    size = len(image)
    while True:
        scale = min(0.9, 0.95 * (max_bytes / size) ** 0.5)
        width, height = int(width * scale), int(height * scale)
        if min(width, height) < 64:
            raise JudgeUnavailable(
                f"judge image is {len(image)} bytes, over the {max_bytes}-byte limit for an inline "
                "AI_COMPLETE image, and does not fit even downscaled to 64 pixels a side"
            )
        out = io.BytesIO()
        picture.resize((width, height), Image.LANCZOS).save(out, format="PNG", optimize=True)
        data = out.getvalue()
        if len(data) <= max_bytes:
            return data
        size = len(data)


def parse_response(raw: Any) -> tuple[Any, int | None, int | None]:
    """``(reply text, input tokens, output tokens)`` from an ``AI_COMPLETE`` result. With
    ``show_details`` the result is a JSON object with ``choices[0].messages`` and ``usage``; a plain
    string is taken as the reply with no token counts."""
    if isinstance(raw, str):
        try:
            parsed = json.loads(raw)
        except ValueError:
            return raw, None, None
    else:
        parsed = raw
    if not isinstance(parsed, dict):
        return raw, None, None
    choices = parsed.get("choices") or [{}]
    first = choices[0] if isinstance(choices[0], dict) else {}
    reply = first.get("messages", first.get("message"))
    if isinstance(reply, dict):
        reply = reply.get("content")
    usage = parsed.get("usage") or {}
    prompt_tokens = usage.get("prompt_tokens")
    completion_tokens = usage.get("completion_tokens")
    return (
        reply,
        int(prompt_tokens) if isinstance(prompt_tokens, (int, float)) else None,
        int(completion_tokens) if isinstance(completion_tokens, (int, float)) else None,
    )


class CortexPairwiseJudge:
    """``judge(image_a, image_b) -> "A" | "B" | None`` through ``AI_COMPLETE`` on ``connection``
    (a Snowflake Connector connection the caller opens and closes). The images are sent inline;
    ``max_image_bytes`` is the largest PNG sent as is, a larger one is downscaled first.
    ``credits_per_million_tokens``, when given, turns the token counts into credits in ``usage``.
    ``max_tokens`` caps each reply; every call uses temperature 0.

    ``stage`` (None by default) is a fallback kept for accounts where staged files work: a stage
    name such as ``@db.schema.paint_judge`` with ``ENCRYPTION = (TYPE = 'SNOWFLAKE_SSE')``, to which
    each image is ``PUT`` and read back with ``TO_FILE(stage, path)``. Accounts that answer "FILE
    external references are not supported yet" need the default, inline images."""

    def __init__(
        self,
        connection,
        *,
        model: str = DEFAULT_MODEL,
        subject: str = DEFAULT_SUBJECT,
        stage: str | None = None,
        max_concurrency: int = DEFAULT_MAX_CONCURRENCY,
        timeout_s: float = DEFAULT_TIMEOUT_S,
        credits_per_million_tokens: float | None = None,
        max_tokens: int = DEFAULT_MAX_TOKENS,
        max_image_bytes: int = MAX_IMAGE_BYTES,
    ) -> None:
        if max_concurrency < 1:
            raise ValueError("max_concurrency must be at least 1")
        if isinstance(max_tokens, bool) or not isinstance(max_tokens, int) or max_tokens < 1:
            raise ValueError("max_tokens must be a positive integer")
        if isinstance(max_image_bytes, bool) or not isinstance(max_image_bytes, int) or max_image_bytes < 1:
            raise ValueError("max_image_bytes must be a positive integer")
        self.connection = connection
        self.model = model
        self.prompt = JUDGE_PROMPT.replace("{subject}", subject)
        self.stage = stage
        self.max_concurrency = max_concurrency
        self.timeout_s = timeout_s
        self.credits_per_million_tokens = credits_per_million_tokens
        self.max_tokens = max_tokens
        self.max_image_bytes = max_image_bytes
        self._sql = (_INLINE_SQL if stage is None else _STAGED_SQL).format(max_tokens=max_tokens)
        self._slots = threading.BoundedSemaphore(max_concurrency)
        self._lock = threading.Lock()
        self._uploaded: set[str] = set()
        self._shrunk: dict[str, bytes] = {}
        self._prefix = f"paint-judge-{uuid.uuid4().hex[:12]}"
        self._usage = self._empty_usage()

    @staticmethod
    def _empty_usage() -> dict[str, int]:
        return {"calls": 0, "votes": 0, "input_tokens": 0, "output_tokens": 0}

    def __call__(self, image_a: bytes, image_b: bytes) -> str | None:
        reply, input_tokens, output_tokens = self._complete(image_a, image_b)
        vote = parse_vote(reply)
        with self._lock:
            self._usage["calls"] += 1
            self._usage["votes"] += vote is not None
            self._usage["input_tokens"] += input_tokens or 0
            self._usage["output_tokens"] += output_tokens or 0
        return vote

    def _complete(self, image_a: bytes, image_b: bytes) -> tuple[Any, int | None, int | None]:
        with self._slots:
            try:
                if self.stage is None:
                    params = (self.model, self.prompt, self._inline(image_a), self._inline(image_b))
                else:
                    path_a = self._upload(image_a)
                    path_b = self._upload(image_b)
                    params = (self.model, self.prompt, self.stage, path_a, self.stage, path_b)
                cursor = self.connection.cursor()
                try:
                    cursor.execute(self._sql, params, timeout=self.timeout_s)
                    row = cursor.fetchone()
                finally:
                    cursor.close()
            except JudgeUnavailable:
                raise
            except Exception as err:  # noqa: BLE001 - connection, timeout or quota: the judge is down
                raise JudgeUnavailable(f"AI_COMPLETE judge call failed: {type(err).__name__}: {err}") from err
        if not row:
            raise JudgeUnavailable("AI_COMPLETE judge call returned no row")
        return parse_response(row[0])

    def preflight(self) -> str:
        """One tiny call (two generated 8 x 8 images) before a run starts: the vote, or
        ``JudgePreflightError`` naming what is not usable (no warehouse, the model, or a reply that
        is not a readable ``A`` or ``B``). The call is not counted in ``usage``."""
        cursor = self.connection.cursor()
        try:
            cursor.execute("SELECT CURRENT_WAREHOUSE()", timeout=self.timeout_s)
            row = cursor.fetchone()
        except Exception as err:  # noqa: BLE001 - reported below as a preflight failure
            raise JudgePreflightError(
                f"judge preflight: the connection is not usable: {type(err).__name__}: {err}"
            ) from err
        finally:
            cursor.close()
        if not row or not row[0]:
            raise JudgePreflightError(
                "judge preflight: the connection has no current warehouse; AI_COMPLETE runs in one "
                "(set a warehouse on the connection profile)"
            )
        where = "inline images" if self.stage is None else f"stage {self.stage!r}"
        try:
            reply, _, _ = self._complete(tiny_png((200, 40, 60)), tiny_png((40, 120, 200)))
        except JudgeUnavailable as err:
            hint = "" if self.stage is None else ", and the stage uses ENCRYPTION = (TYPE = 'SNOWFLAKE_SSE')"
            raise JudgePreflightError(
                f"judge preflight: AI_COMPLETE with model {self.model!r} and {where} (warehouse {row[0]}) "
                f"failed; check the model is available in the account's region and the role can use it{hint}: {err}"
            ) from err
        if not isinstance(reply, str):
            raise JudgePreflightError(f"judge preflight: AI_COMPLETE returned no reply text: {reply!r}")
        vote = parse_vote(reply)
        if vote is None:
            raise JudgePreflightError(
                f"judge preflight: model {self.model!r} replied {reply[:200]!r}, not a readable A or B, so "
                f"every vote would be missing; try another judge model or a larger max_tokens "
                f"(now {self.max_tokens})"
            )
        return vote

    def take_usage(self) -> dict[str, float]:
        """The counts since the last call (one step's worth when called once per step), then reset."""
        with self._lock:
            usage, self._usage = self._usage, self._empty_usage()
        out: dict[str, float] = dict(usage)
        if self.credits_per_million_tokens is not None:
            tokens = usage["input_tokens"] + usage["output_tokens"]
            out["credits"] = tokens * self.credits_per_million_tokens / 1e6
        return out

    def _inline(self, image: bytes) -> str:
        """The image as base64 text for a bind parameter, downscaled first when it is too large
        (once per distinct content, so a reference is re-encoded once)."""
        if len(image) > self.max_image_bytes:
            digest = hashlib.sha256(image).hexdigest()
            with self._lock:
                small = self._shrunk.get(digest)
            if small is None:
                small = shrink_png(image, self.max_image_bytes)
                with self._lock:
                    if len(self._shrunk) >= 256:
                        self._shrunk.clear()
                    self._shrunk[digest] = small
            image = small
        return base64.b64encode(image).decode("ascii")

    def _upload(self, image: bytes) -> str:
        """``PUT`` the image to ``stage`` (once per distinct content, so references go up once) and
        return its path relative to the stage. Only with the ``stage`` fallback."""
        stage = self.stage
        digest = hashlib.sha256(image).hexdigest()
        relative = f"{self._prefix}/{digest}.png"
        with self._lock:
            if digest in self._uploaded:
                return relative
        with tempfile.TemporaryDirectory(prefix="paint-judge-") as tmp:
            local = os.path.join(tmp, f"{digest}.png")
            with open(local, "wb") as handle:
                handle.write(image)
            cursor = self.connection.cursor()
            try:
                cursor.execute(
                    f"PUT 'file://{local}' '{stage}/{self._prefix}/' AUTO_COMPRESS = FALSE OVERWRITE = TRUE",
                    timeout=self.timeout_s,
                )
            finally:
                cursor.close()
        with self._lock:
            self._uploaded.add(digest)
        return relative
