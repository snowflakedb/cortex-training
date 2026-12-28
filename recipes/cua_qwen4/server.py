# Copyright 2025 Snowflake Inc.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""An OpenAI-compatible chat server over generate, for multimodal computer-use agents.

A computer-use agent sends a screenshot or several with every turn. The
generate API takes those as chunked prompts (text and image chunks, REST API
section 6.6), which an OpenAI client cannot build. This server listens on
localhost, turns each ``POST /v1/chat/completions`` into one chunked generate
on a running sampling job, and answers in the OpenAI shape::

    POST /v1/chat/completions   messages, max_tokens or max_completion_tokens,
                                temperature, top_p, top_k, stop, logit_bias
    GET  /v1/models             the job id as the one model
    GET  /health                200 while the job is running, else 503

Two prompt modes, picked per request:

- ``raw``: the first text part starts with ``<|im_start|>``. Every text part
  is the model's own chat-format text and each ``image_url`` part sits where
  the image placeholder goes, as agents that render their own prompts send it.
- ``chat``: ordinary OpenAI messages, rendered with the model's processor
  chat template and split at its image token.

The reply's ``message.content`` is the answer and ``message.reasoning_content``
the thought before ``</think>`` (``None`` when there is no marker). The reply
is decoded from ``token_ids`` with special tokens kept, because the result's
``text`` drops them and ``</think>`` with them.

Generate takes no ``logit_bias``. A ban (a bias of -100 or below, OpenAI's
convention) is emulated by rejection sampling; see
:meth:`ChatServer.generate_banned` for when it is exact.

Run ``python -m recipes.cua_qwen4.server --help`` for the options.
"""

from __future__ import annotations

import argparse
import base64
import binascii
import hmac
import json
import logging
import re
import threading
import time
import uuid
from collections.abc import Mapping
from collections.abc import Sequence
from http.server import BaseHTTPRequestHandler
from http.server import ThreadingHTTPServer
from pathlib import Path
from typing import Any

import requests

from cortex_training.model_input import EncodedTextChunk
from cortex_training.model_input import ImageChunk
from cortex_training.model_input import ModelInput
from cortex_training.wire import WireError
from recipes.inference.prompts import split_reasoning

logger = logging.getLogger(__name__)

DEFAULT_MODEL = "Qwen/Qwen4-35B-A3B"
RAW_PREFIX = "<|im_start|>"
IMAGE_PLACEHOLDER = "<|image_pad|>"
# Special-token strings that raw mode needs to encode to one id each.
RAW_SPECIAL_TOKENS = ("<|im_start|>", "<|im_end|>", "<|vision_start|>", "<|vision_end|>", IMAGE_PLACEHOLDER)
# Dropped from the end of a reply: the stop token is not part of the answer.
STOP_TEXTS = ("<|im_end|>", "<|endoftext|>")
# Generate's default cap on image and video chunks in one prompt (REST API section 6.6).
DEFAULT_MAX_IMAGES = 64
# Largest request body read, in bytes: 64 large screenshots as base64 fit.
DEFAULT_MAX_BODY_BYTES = 512 * 2**20
# Seconds a socket read or write waits before the connection is dropped.
DEFAULT_SOCKET_TIMEOUT = 60.0
# Resamples after a banned token before the reply is cut there.
MAX_REJECTIONS = 8


class BadRequest(ValueError):
    """A request that cannot succeed as sent; answered with HTTP 400."""


def image_format(data: bytes) -> str:
    if data.startswith(b"\x89PNG"):
        return "png"
    if data.startswith(b"\xff\xd8\xff"):
        return "jpeg"
    raise BadRequest("an image_url must be a PNG or JPEG data URL")


def image_bytes(part: Mapping[str, Any]) -> bytes:
    """The decoded bytes of an ``image_url`` part; only ``data:`` URLs, nothing is fetched."""
    value = part.get("image_url")
    url = value.get("url", "") if isinstance(value, Mapping) else str(value or "")
    match = re.match(r"data:image/[a-z]+;base64,(.*)$", url, re.S)
    if not match:
        raise BadRequest("only data: URLs are accepted for images (nothing is fetched)")
    try:
        return base64.b64decode(match.group(1), validate=False)
    except (binascii.Error, ValueError) as exc:
        raise BadRequest(f"an image data URL is not valid base64: {exc}") from exc


def _parts(content: Any) -> list[dict]:
    if isinstance(content, list):
        return [p if isinstance(p, dict) else {"type": "text", "text": str(p)} for p in content]
    return [{"type": "text", "text": "" if content is None else str(content)}]


def banned_ids(body: Mapping[str, Any]) -> frozenset[int]:
    """Token ids the request bans: ``logit_bias`` entries of -100 or below.

    Generate takes no ``logit_bias``, so any other bias is refused rather than
    silently dropped.
    """
    bias = body.get("logit_bias") or {}
    if not isinstance(bias, Mapping):
        raise BadRequest("logit_bias must be an object of token id to bias")
    banned, other = set(), []
    for key, value in bias.items():
        try:
            token, weight = int(key), float(value)
        except (TypeError, ValueError) as exc:
            raise BadRequest(f"logit_bias entry {key!r}: {value!r} is not a token id and a number") from exc
        if weight <= -100:
            banned.add(token)
        else:
            other.append(token)
    if other:
        raise BadRequest(
            f"logit_bias above -100 (token ids {sorted(other)[:8]}) cannot be applied on generate; "
            "only bans (-100) are emulated"
        )
    return frozenset(banned)


def sampling_params(body: Mapping[str, Any]) -> dict:
    """Generate ``sampling_params`` from an OpenAI chat body."""
    try:
        params: dict[str, Any] = {
            "max_tokens": int(next((body[k] for k in ("max_completion_tokens", "max_tokens") if body.get(k) is not None), 512)),
            "temperature": float(body.get("temperature", 1.0)),
            "top_p": float(body.get("top_p", 1.0)),
        }
        if body.get("top_k") is not None:
            params["top_k"] = int(body["top_k"])
    except (TypeError, ValueError) as exc:
        raise BadRequest(f"bad sampling field: {exc}") from exc
    if params["max_tokens"] <= 0:
        raise BadRequest("max_tokens must be positive")
    stop = body.get("stop")
    if stop:
        params["stop"] = list(stop) if isinstance(stop, list) else [stop]
    return params


def cut_at_stop(text: str, stops: Sequence[str]) -> tuple[str, bool]:
    """``text`` up to the first of the ``stops`` strings in it, and whether one was found.

    Generate stops at a stop string, but the reply is decoded from its
    ``token_ids``, which can still hold the stop string, and a stop string that
    spans a resample boundary is never seen by generate at all.
    """
    hits = [index for index in (text.find(stop) for stop in stops if isinstance(stop, str) and stop) if index >= 0]
    return (text[: min(hits)], True) if hits else (text, False)


def continued(prompt: ModelInput, ids: Sequence[int]) -> ModelInput:
    """``prompt`` with ``ids`` after it: appended to a final text chunk, or as a text chunk of their own."""
    chunks = list(prompt.chunks)
    if not ids:
        return prompt
    if chunks and isinstance(chunks[-1], EncodedTextChunk):
        chunks[-1] = EncodedTextChunk(tokens=tuple(chunks[-1].tokens) + tuple(ids))
    else:
        chunks.append(EncodedTextChunk(tokens=tuple(ids)))
    return ModelInput(chunks=tuple(chunks))


def error_status(exc: BaseException) -> int:
    """400 for a request that cannot succeed as sent, 503 when rate limited, 502 for everything else.

    A client error the service answered (HTTP 4xx) and a request the client
    refused before sending (``ValueError``) are 400, so an agent does not retry
    them. A 429 that outlasts the client's own retries is 503, so the agent
    backs off and tries again. A transport failure or a malformed service reply
    (``requests.RequestException`` or ``WireError``, both checked before the
    ``ValueError`` they can subclass) and failures of the generation are 502.
    """
    if isinstance(exc, BadRequest):
        return 400
    if isinstance(exc, requests.exceptions.HTTPError):
        status = getattr(getattr(exc, "response", None), "status_code", None)
        if status == 429:
            return 503
        return 400 if isinstance(status, int) and 400 <= status < 500 else 502
    if isinstance(exc, (requests.exceptions.RequestException, WireError)):
        return 502
    if isinstance(exc, ValueError):
        return 400
    return 502


class ChatServer:
    """Chat completions over one running sampling job.

    ``client`` is a ``CortexTrainingClient`` (or anything with its ``generate``,
    ``poll_request`` and ``get_job``), and ``processor`` the model's Hugging
    Face processor (its ``tokenizer``, ``apply_chat_template`` and
    ``image_token`` are used).
    """

    def __init__(
        self,
        client: Any,
        job_id: str,
        processor: Any,
        *,
        model: str = DEFAULT_MODEL,
        wait_seconds: int = 30,
        concurrency: int = 1,
        max_images: int = DEFAULT_MAX_IMAGES,
        enable_thinking: bool = False,
    ):
        if concurrency <= 0 or max_images <= 0:
            raise ValueError("concurrency and max_images must be positive")
        self.client = client
        self.job_id = job_id
        self.processor = processor
        self.tokenizer = getattr(processor, "tokenizer", processor)
        self.model = model
        self.wait_seconds = wait_seconds
        self.max_images = max_images
        self.enable_thinking = enable_thinking
        self._slots = threading.BoundedSemaphore(concurrency)

    def check_raw_tokens(self) -> None:
        """Raise ``ValueError`` when raw mode would mis-tokenize a special-token string."""
        for text in RAW_SPECIAL_TOKENS:
            ids = self.tokenizer.encode(text, add_special_tokens=False)
            if len(ids) != 1:
                raise ValueError(f"the tokenizer splits {text!r} into {ids}; raw prompts would be wrong")

    def running(self) -> bool:
        return str(self.client.get_job(self.job_id).get("status", "")).lower() == "running"

    def _encode(self, text: str) -> tuple[int, ...]:
        return tuple(self.tokenizer.encode(text, add_special_tokens=False))

    def decode(self, ids: Sequence[int]) -> str:
        """``ids`` as text with special tokens kept, without a final stop token."""
        text = self.tokenizer.decode(list(ids), skip_special_tokens=False)
        for end in STOP_TEXTS:
            if text.endswith(end):
                return text[: -len(end)]
        return text

    def model_input(self, messages: Sequence[Mapping[str, Any]]) -> tuple[ModelInput, str, int]:
        """``(prompt, mode, image count)`` for OpenAI ``messages``."""
        if not isinstance(messages, list) or not messages or not all(isinstance(m, Mapping) for m in messages):
            raise BadRequest("messages must be a non-empty list of objects")
        parts = [p for m in messages for p in _parts(m.get("content"))]
        texts = [p.get("text", "") for p in parts if p.get("type") == "text"]
        pieces: list[str | bytes] = []
        if texts and texts[0].startswith(RAW_PREFIX):
            mode = "raw"
            for p in parts:
                pieces.append(image_bytes(p) if p.get("type") == "image_url" else str(p.get("text", "")))
        else:
            mode = "chat"
            images, conversation = [], []
            for m in messages:
                items = []
                for p in _parts(m.get("content")):
                    if p.get("type") == "image_url":
                        images.append(image_bytes(p))
                        items.append({"type": "image"})
                    else:
                        items.append({"type": "text", "text": str(p.get("text", ""))})
                conversation.append({"role": m.get("role", "user"), "content": items})
            text = self.processor.apply_chat_template(
                conversation, add_generation_prompt=True, tokenize=False, enable_thinking=self.enable_thinking
            )
            token = getattr(self.processor, "image_token", None) or IMAGE_PLACEHOLDER
            split = text.split(token)
            if len(split) != len(images) + 1:
                raise BadRequest(f"the chat template has {len(split) - 1} image tokens for {len(images)} images")
            for index, piece in enumerate(split):
                pieces.append(piece)
                if index < len(images):
                    pieces.append(images[index])
        chunks: list[Any] = []
        n_images = 0
        for piece in pieces:
            if isinstance(piece, bytes):
                chunks.append(ImageChunk(data=piece, format=image_format(piece)))
                n_images += 1
            elif piece:
                chunks.append(EncodedTextChunk(tokens=self._encode(piece)))
        if n_images > self.max_images:
            raise BadRequest(
                f"{n_images} images in one prompt; generate takes at most {self.max_images}. "
                "Send fewer screenshots of the history."
            )
        return ModelInput(chunks=tuple(chunks)), mode, n_images

    def _generate(self, prompt: ModelInput, params: Mapping[str, Any]) -> dict:
        with self._slots:
            handle = self.client.generate(
                self.job_id, prompts=[prompt], sampling_params=dict(params), wait_seconds=self.wait_seconds
            )
            result = getattr(handle, "result", None)
            if result is None:
                result = self.client.poll_request(self.job_id, handle.request_id)
        first = (result.get("results") or [{}])[0]
        return first if isinstance(first, dict) else {"text": str(first)}

    def generate_banned(
        self, prompt: ModelInput, params: Mapping[str, Any], ban: frozenset[int]
    ) -> tuple[dict, dict]:
        """Generate with the ids in ``ban`` never chosen; ``(result, info)``.

        Generate once. If a banned id comes at index ``k``, keep ``ids[:k]`` and
        generate again from the prompt plus those ids, with ``max_tokens``
        reduced by ``k``; repeat. At temperature above 0 each resampled position
        is then drawn from the sampler's distribution given that it is not
        banned, which is the masked distribution: exact for plain temperature
        sampling. With ``top_p`` or ``top_k`` it is approximate. A logit mask is
        applied before the nucleus is cut, while this cuts first, so the two
        differ when a banned id falls inside the nucleus. With ``top_k`` the
        kept set then has one token fewer; with ``top_p`` masking first can let
        several more tokens into the nucleus. At temperature 0 the next-best
        token cannot be had this way, so the reply is cut at ``k``; it is also
        cut after ``MAX_REJECTIONS`` resamples. A cut reply ends with
        ``finish_reason`` ``"content_filter"`` (``"length"`` when ``max_tokens``
        ran out), OpenAI's value for output a filter withheld. A result with
        text but no ``token_ids`` cannot be checked and raises ``RuntimeError``.
        The result keeps the first generate's prompt token count, since later
        prompts hold the kept ids too. Resampling also ends once the kept ids
        hold a ``stop`` string. ``info`` records the ban, the resample
        count and any cut.
        """
        result = self._generate(prompt, params)
        if not ban:
            return result, {}
        prompt_counts = {key: result[key] for key in ("prompt_token_ids", "prompt_tokens") if key in result}
        info: dict[str, Any] = {"ban": sorted(ban)}
        temperature = float(params.get("temperature", 1.0))
        stops = params.get("stop") or ()
        kept: list[int] = []
        rejections = 0
        left = int(params["max_tokens"])
        while True:
            got = [int(t) for t in result.get("token_ids") or []]
            if not got and result.get("text"):
                raise RuntimeError("generate returned text without token_ids, so the token ban cannot be checked")
            k = next((i for i, t in enumerate(got) if t in ban), None)
            if k is None:
                kept += got
                break
            kept += got[:k]
            left -= k
            if stops and cut_at_stop(self.decode(kept), stops)[1]:
                break  # a stop string now spans the kept ids; the reply is cut there
            if temperature == 0 or rejections >= MAX_REJECTIONS or left <= 0:
                info["cut"] = (
                    "temperature 0" if temperature == 0 else "max_tokens" if left <= 0 else f"{MAX_REJECTIONS} rejections"
                )
                result = dict(result, finish_reason="length" if left <= 0 else "content_filter")
                logger.info("ban: cut (%s) after %d tokens", info["cut"], len(kept))
                break
            rejections += 1
            logger.info("ban: rejection %d at token %d", rejections, len(kept))
            result = self._generate(continued(prompt, kept), dict(params, max_tokens=left))
        info["rejections"] = rejections
        result = {key: value for key, value in result.items() if key not in ("prompt_token_ids", "prompt_tokens")}
        return dict(result, token_ids=kept, text=None, **prompt_counts), info

    def complete(self, body: Mapping[str, Any]) -> dict:
        """The OpenAI chat-completion reply for ``body``."""
        if not isinstance(body, Mapping):
            raise BadRequest("the body must be a JSON object")
        if body.get("stream"):
            raise BadRequest("stream is not supported: generate-stream refuses chunked prompts")
        if body.get("n") not in (None, 1):
            raise BadRequest("only n=1 is supported")
        prompt, mode, n_images = self.model_input(body.get("messages"))
        params = sampling_params(body)
        ban = banned_ids(body)
        start = time.monotonic()
        result, info = self.generate_banned(prompt, params, ban)
        elapsed_ms = (time.monotonic() - start) * 1e3
        ids = result.get("token_ids")
        text = self.decode(ids) if ids else str(result.get("text") or "")
        text, stopped = cut_at_stop(text, params.get("stop") or ())
        if stopped:
            result = dict(result, finish_reason="stop")
        reasoning, answer = split_reasoning(text)
        prompt_ids = result.get("prompt_token_ids")
        return {
            "id": "chatcmpl-" + uuid.uuid4().hex[:12],
            "object": "chat.completion",
            "created": int(time.time()),
            "model": self.job_id,
            "choices": [
                {
                    "index": 0,
                    "finish_reason": result.get("finish_reason") or "stop",
                    "message": {"role": "assistant", "content": answer, "reasoning_content": reasoning},
                }
            ],
            "usage": {
                "completion_tokens": len(ids or []),
                "prompt_tokens": len(prompt_ids) if isinstance(prompt_ids, Sequence) else result.get("prompt_tokens"),
            },
            "generate": {"mode": mode, "images": n_images, "generate_ms": round(elapsed_ms, 1), **info},
        }


def make_handler(
    server: ChatServer,
    key: str | None,
    *,
    max_body_bytes: int = DEFAULT_MAX_BODY_BYTES,
    timeout: float = DEFAULT_SOCKET_TIMEOUT,
) -> type[BaseHTTPRequestHandler]:
    """The HTTP handler class for ``server``; with ``key``, callers send ``Authorization: Bearer <key>``.

    A body longer than ``max_body_bytes`` is refused with 413 before it is read,
    a missing, negative or non-integer ``Content-Length`` with 411. A body that
    stalls for ``timeout`` seconds gets 408, and any other socket read or write
    that stalls that long drops the connection.
    """

    class Handler(BaseHTTPRequestHandler):
        def _body_length(self) -> int | None:
            """The request's ``Content-Length``, or ``None`` after refusing the request."""
            try:
                length = int(self.headers.get("Content-Length", ""))
            except ValueError:
                length = -1
            if length < 0:
                self.close_connection = True
                self._send(411, {"error": {"message": "a non-negative integer Content-Length is required"}})
                return None
            if length > max_body_bytes:
                self.close_connection = True
                self._send(413, {"error": {"message": f"the body is {length} bytes; at most {max_body_bytes} are read"}})
                return None
            return length

        def _send(self, code: int, payload: Mapping[str, Any]) -> None:
            data = json.dumps(payload).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def _authorized(self) -> bool:
            if key and not hmac.compare_digest(self.headers.get("Authorization", ""), f"Bearer {key}"):
                self._send(401, {"error": {"message": "bad or missing key", "type": "authentication_error"}})
                return False
            return True

        def _fail(self, exc: BaseException) -> None:
            code = error_status(exc)
            error_id = uuid.uuid4().hex[:12]
            # Every error response has a timestamped traceback in the log, found by its id.
            logger.error("error %s: HTTP %d for %s", error_id, code, self.path, exc_info=exc)
            self._send(code, {"error": {"type": type(exc).__name__, "message": str(exc)[:2000], "id": error_id}})

        def do_GET(self) -> None:  # noqa: N802 - BaseHTTPRequestHandler's name
            if not self._authorized():
                return
            path = self.path.rstrip("/")
            try:
                if path == "/v1/models":
                    return self._send(
                        200, {"object": "list", "data": [{"id": server.job_id, "object": "model", "root": server.model}]}
                    )
                if path == "/health":
                    ok = server.running()
                    return self._send(200 if ok else 503, {"running": ok})
            except Exception as exc:  # report it and keep serving
                return self._fail(exc)
            self._send(404, {"error": {"message": "not found"}})

        def do_POST(self) -> None:  # noqa: N802 - BaseHTTPRequestHandler's name
            if not self._authorized():
                return
            if self.path.rstrip("/") != "/v1/chat/completions":
                return self._send(404, {"error": {"message": "not found"}})
            length = self._body_length()
            if length is None:
                return
            try:
                raw = self.rfile.read(length)
            except TimeoutError:
                self.close_connection = True
                return self._send(408, {"error": {"message": f"the body did not arrive within {timeout:g} seconds"}})
            try:
                try:
                    body = json.loads(raw)
                except json.JSONDecodeError as exc:
                    raise BadRequest(f"the body is not JSON: {exc}") from exc
                self._send(200, server.complete(body))
            except Exception as exc:  # report it and keep serving
                self._fail(exc)

        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002 - BaseHTTPRequestHandler's name
            logger.info("%s %s", self.address_string(), format % args)

    Handler.timeout = timeout  # StreamRequestHandler sets it on each connection's socket
    return Handler


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m recipes.cua_qwen4.server", description=__doc__.split("\n")[0])
    parser.add_argument("--job-id", required=True, help="a running sampling job (for example from recipes.inference.serve)")
    parser.add_argument("--connection", help="Snowflake connection profile; default: the one cortex-training login saved")
    parser.add_argument("--config", help="legacy JSON connection file, instead of --connection")
    parser.add_argument("--model", default=DEFAULT_MODEL, help="Hugging Face id of the job's model, for its processor")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=18080)
    parser.add_argument("--wait-seconds", type=int, default=30, help="generate's wait_seconds")
    parser.add_argument("--concurrency", type=int, default=1, help="generates in flight at once")
    parser.add_argument("--max-images", type=int, default=DEFAULT_MAX_IMAGES, help="images per prompt before a 400")
    parser.add_argument("--enable-thinking", action="store_true", help="chat mode: render with thinking on")
    parser.add_argument(
        "--max-body-mb", type=int, default=DEFAULT_MAX_BODY_BYTES // 2**20, help="largest request body, in MiB, before a 413"
    )
    parser.add_argument(
        "--socket-timeout", type=float, default=DEFAULT_SOCKET_TIMEOUT, help="seconds a stalled connection is kept"
    )
    parser.add_argument("--key-file", help="file holding a key that callers send as a bearer token")
    return parser


def main(argv: Sequence[str] | None = None) -> None:
    args = _parser().parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    from transformers import AutoProcessor

    from recipes.utils import make_client

    key = Path(args.key_file).expanduser().read_text().strip() if args.key_file else None
    server = ChatServer(
        make_client(args.config, args.connection),
        args.job_id,
        AutoProcessor.from_pretrained(args.model, trust_remote_code=True),
        model=args.model,
        wait_seconds=args.wait_seconds,
        concurrency=args.concurrency,
        max_images=args.max_images,
        enable_thinking=args.enable_thinking,
    )
    server.check_raw_tokens()
    logger.info("job %s running: %s", args.job_id, server.running())
    handler = make_handler(server, key, max_body_bytes=args.max_body_mb * 2**20, timeout=args.socket_timeout)
    httpd = ThreadingHTTPServer((args.host, args.port), handler)
    logger.info("serving http://%s:%d/v1", args.host, args.port)
    httpd.serve_forever()


if __name__ == "__main__":
    main()
