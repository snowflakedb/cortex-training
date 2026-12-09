# Copyright 2025 Snowflake Inc.
# SPDX-License-Identifier: Apache-2.0

"""A pairwise judge on Snowflake Cortex ``AI_COMPLETE``: two images per call.

``CortexPairwiseJudge(connection)`` is the recipe's judge callable,
``judge(image_a, image_b) -> "A" | "B" | None``. Each image is ``PUT`` to a stage
(a temporary one by default) and both go to one SQL call,
``AI_COMPLETE(model => ..., prompt => PROMPT('... {0} ... {1}', TO_FILE(...), TO_FILE(...)),
model_parameters => {'temperature': 0, 'max_tokens': 8}, show_details => TRUE)``.
A reply that is not exactly ``A`` or ``B`` is a missing vote (``None``); a failed
call (connection, timeout, quota) raises ``JudgeUnavailable``, which the task turns
into an infrastructure drop. Calls are bounded by ``max_concurrency``, and the
tokens each reply reports are counted in ``usage`` for per-step credit reports.
``preflight()`` makes one tiny call before a run, so a missing warehouse, stage or model fails
there instead of dropping every sample.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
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

_ANSWER = re.compile(r"\s*([AaBb])\s*\.?\s*")
_SQL = (
    "SELECT AI_COMPLETE(model => %s, prompt => PROMPT(%s, TO_FILE(%s, %s), TO_FILE(%s, %s)), "
    "model_parameters => {{'temperature': 0, 'max_tokens': {max_tokens}}}, show_details => TRUE)"
)
"""The named-argument form: greedy decoding and a small reply budget (one letter is the answer),
and ``show_details`` so the result carries the ``usage`` the credit counter reads."""


class JudgePreflightError(RuntimeError):
    """Raised by ``CortexPairwiseJudge.preflight`` when the warehouse, stage or model is not usable."""


def tiny_png(rgb: tuple[int, int, int], size: int = 8) -> bytes:
    """A solid ``size`` x ``size`` RGB PNG, made with the standard library only."""

    def chunk(kind: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data) & 0xFFFFFFFF)

    row = b"\x00" + bytes(rgb) * size
    header = struct.pack(">IIBBBBB", size, size, 8, 2, 0, 0, 0)
    pixels = zlib.compress(row * size)
    return b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", header) + chunk(b"IDAT", pixels) + chunk(b"IEND", b"")


def parse_vote(reply: Any) -> str | None:
    """``"A"`` or ``"B"`` when the reply is that one letter (any case, surrounding space and a
    trailing full stop allowed); anything else, such as ``I pick A``, is ``None``."""
    if not isinstance(reply, str):
        return None
    match = _ANSWER.fullmatch(reply)
    return match.group(1).upper() if match else None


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
    (a Snowflake Connector connection the caller opens and closes). ``stage`` is a stage name such
    as ``@db.schema.paint_judge``; None creates a temporary stage in the session's current schema.
    ``credits_per_million_tokens``, when given, turns the token counts into credits in ``usage``.
    ``max_tokens`` caps each reply; every call uses temperature 0."""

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
    ) -> None:
        if max_concurrency < 1:
            raise ValueError("max_concurrency must be at least 1")
        if isinstance(max_tokens, bool) or not isinstance(max_tokens, int) or max_tokens < 1:
            raise ValueError("max_tokens must be a positive integer")
        self.connection = connection
        self.model = model
        self.prompt = JUDGE_PROMPT.replace("{subject}", subject)
        self.stage = stage
        self.max_concurrency = max_concurrency
        self.timeout_s = timeout_s
        self.credits_per_million_tokens = credits_per_million_tokens
        self.max_tokens = max_tokens
        self._sql = _SQL.format(max_tokens=max_tokens)
        self._slots = threading.BoundedSemaphore(max_concurrency)
        self._lock = threading.Lock()
        self._uploaded: set[str] = set()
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
                path_a = self._upload(image_a)
                path_b = self._upload(image_b)
                cursor = self.connection.cursor()
                try:
                    cursor.execute(
                        self._sql,
                        (self.model, self.prompt, self.stage, path_a, self.stage, path_b),
                        timeout=self.timeout_s,
                    )
                    row = cursor.fetchone()
                finally:
                    cursor.close()
            except Exception as err:  # noqa: BLE001 - connection, timeout or quota: the judge is down
                raise JudgeUnavailable(f"AI_COMPLETE judge call failed: {type(err).__name__}: {err}") from err
        if not row:
            raise JudgeUnavailable("AI_COMPLETE judge call returned no row")
        return parse_response(row[0])

    def preflight(self) -> str | None:
        """One tiny call (two generated 8 x 8 images) before a run starts: the vote, or
        ``JudgePreflightError`` naming what is not usable (no warehouse, the stage or the model).
        The call is not counted in ``usage``."""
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
        try:
            reply, _, _ = self._complete(tiny_png((200, 40, 60)), tiny_png((40, 120, 200)))
        except JudgeUnavailable as err:
            raise JudgePreflightError(
                f"judge preflight: AI_COMPLETE with model {self.model!r} on stage {self.stage!r} (warehouse "
                f"{row[0]}) failed; check the model is available in the account's region, the role can use it, "
                f"and the stage uses ENCRYPTION = (TYPE = 'SNOWFLAKE_SSE'): {err}"
            ) from err
        if not isinstance(reply, str):
            raise JudgePreflightError(f"judge preflight: AI_COMPLETE returned no reply text: {reply!r}")
        return parse_vote(reply)

    def take_usage(self) -> dict[str, float]:
        """The counts since the last call (one step's worth when called once per step), then reset."""
        with self._lock:
            usage, self._usage = self._usage, self._empty_usage()
        out: dict[str, float] = dict(usage)
        if self.credits_per_million_tokens is not None:
            tokens = usage["input_tokens"] + usage["output_tokens"]
            out["credits"] = tokens * self.credits_per_million_tokens / 1e6
        return out

    def _ensure_stage(self) -> str:
        with self._lock:
            if self.stage is None:
                name = f"paint_judge_{uuid.uuid4().hex[:12]}"
                cursor = self.connection.cursor()
                try:
                    # AI_COMPLETE reads TO_FILE images only from a stage with server-side encryption.
                    cursor.execute(f"CREATE TEMPORARY STAGE {name} ENCRYPTION = (TYPE = 'SNOWFLAKE_SSE')")
                finally:
                    cursor.close()
                self.stage = f"@{name}"
            return self.stage

    def _upload(self, image: bytes) -> str:
        """``PUT`` the image (once per distinct content, so references go up once) and return its
        path relative to the stage."""
        stage = self._ensure_stage()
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
