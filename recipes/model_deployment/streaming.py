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

"""Call a model deployment's OpenAI-compatible chat completions endpoint.

A deployment serves ``POST {base_url}/chat/completions``. With ``stream=True``
the response is server-sent events: one ``data: {chunk}`` line per delta, and
``data: [DONE]`` at the end. The endpoint takes ``max_completion_tokens`` and
rejects ``max_tokens`` (HTTP 400 ``unsupported_parameter``). Only ``requests``
is needed, so the example runs without the ``openai`` package.

A call takes its auth headers (from :mod:`cortex_training.credentials`, or
:func:`pat_headers`) and, optionally, a ``refresh`` that returns new ones: an
answer that says the token expired is retried once with them. A stream is
retried only before its first chunk.
"""

from __future__ import annotations

import itertools
import json
import time
from collections.abc import Callable
from collections.abc import Iterable
from collections.abc import Iterator
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import requests

from cortex_training.credentials import is_auth_expired

SSE_DATA_PREFIX = "data:"
SSE_DONE = "[DONE]"
# Response bodies are cut to this many characters in error messages.
ERROR_BODY_LIMIT = 500


# Returns new auth headers after an answer rejected the ones it's given as expired.
Refresh = Callable[[Mapping[str, str]], Mapping[str, str]]


def pat_headers(pat: str) -> dict[str, str]:
    """Return the auth headers that send a PAT itself."""
    return {"Authorization": f"Bearer {pat}", "X-Snowflake-Authorization-Token-Type": "PROGRAMMATIC_ACCESS_TOKEN"}


def deployment_headers(auth: Mapping[str, str]) -> dict[str, str]:
    """Return the headers for a deployment call: ``auth`` plus the JSON content type."""
    return {**auth, "Content-Type": "application/json"}


def chat_messages(prompt: str, system: str | None = None) -> list[dict[str, str]]:
    """Return an OpenAI ``messages`` list for one user prompt."""
    messages = [{"role": "system", "content": system}] if system else []
    messages.append({"role": "user", "content": prompt})
    return messages


class DeploymentCallError(RuntimeError):
    """A chat completions call failed, before or after its HTTP 200."""


def _raise_for_error_body(body: Any) -> None:
    if isinstance(body, dict) and body.get("error"):
        error = body["error"]
        message = error.get("message") if isinstance(error, dict) else error
        raise DeploymentCallError(f"chat completions returned an error: {message}")


def iter_sse_chunks(lines: Iterable[str | bytes]) -> Iterator[dict[str, Any]]:
    """Yield each JSON chunk of a server-sent-event stream until ``[DONE]``.

    Blank lines, comments (``:``), and non-``data`` fields are skipped. The
    status is already 200 when the stream starts, so a failure after that is
    raised here as :class:`DeploymentCallError`: an ``error`` chunk, a chunk
    that is not JSON, or a stream that ends without ``[DONE]``.
    """
    for raw in lines:
        line = raw.decode("utf-8") if isinstance(raw, bytes) else raw
        if not line.startswith(SSE_DATA_PREFIX):
            continue
        data = line[len(SSE_DATA_PREFIX) :].strip()
        if data == SSE_DONE:
            return
        if not data:
            continue
        try:
            chunk = json.loads(data)
        except json.JSONDecodeError as exc:
            raise DeploymentCallError(
                f"chat completions stream sent a chunk that is not JSON: {data[:ERROR_BODY_LIMIT]}"
            ) from exc
        _raise_for_error_body(chunk)
        yield chunk
    raise DeploymentCallError(f"chat completions stream ended without {SSE_DONE}")


def chunk_text(chunk: dict[str, Any]) -> str:
    """Return the content delta of the first choice in a streamed chunk."""
    choices = chunk.get("choices") or ()
    if not choices:
        return ""
    return (choices[0].get("delta") or {}).get("content") or ""


@dataclass
class ChatResult:
    """A completed chat call: its text and how long it took."""

    text: str = ""
    # Seconds from sending the request to the first content delta (streaming
    # only), and to the end of the response.
    time_to_first_token: float | None = None
    total_seconds: float = 0.0
    chunks: int = 0
    finish_reason: str | None = None
    usage: dict[str, Any] | None = None


# What each status means for a deployment call; see rest-api.md section 14.8.
_STATUS_HINTS = {
    403: "the account or deployment may not be served here (see the message)",
    404: "the deployment is unknown, not visible to you, failed, or was dropped",
    405: "the inference routes may not be enabled on this account",
    503: "the deployment is not READY yet, or is temporarily unavailable; retry shortly",
}


def _raise_for_status(response: requests.Response) -> None:
    if response.ok:
        return
    body = response.text[:ERROR_BODY_LIMIT]
    hint = _STATUS_HINTS.get(response.status_code)
    if hint:
        raise DeploymentCallError(
            f"chat completions returned HTTP {response.status_code}: {hint}: {body}"
        )
    raise DeploymentCallError(f"chat completions returned HTTP {response.status_code}: {body}")


def _body(response: requests.Response) -> Any:
    try:
        return response.json()
    except ValueError:
        return response.text


def stream_chat(
    base_url: str,
    auth: Mapping[str, str],
    *,
    model: str,
    messages: list[dict[str, str]],
    max_completion_tokens: int,
    temperature: float,
    on_delta: Any = None,
    verify_ssl: bool = True,
    timeout: float = 300.0,
    session: requests.Session | None = None,
    refresh: Refresh | None = None,
) -> ChatResult:
    """Stream one chat completion, calling ``on_delta(text)`` for each delta.

    If the answer, or its first chunk, says ``auth`` expired, the call is sent
    once more with ``refresh(auth)``.
    """
    http = session or requests.Session()
    result = ChatResult()
    deltas: list[str] = []
    started = time.monotonic()
    for retry in (False, True):
        with http.post(
            f"{base_url.rstrip('/')}/chat/completions",
            headers={**deployment_headers(auth), "Accept": "text/event-stream"},
            json={
                "model": model,
                "messages": messages,
                "max_completion_tokens": max_completion_tokens,
                "temperature": temperature,
                "stream": True,
                # Adds a final chunk with no choices that carries the token counts.
                "stream_options": {"include_usage": True},
            },
            stream=True,
            verify=verify_ssl,
            timeout=timeout,
        ) as response:
            can_retry = refresh is not None and not retry
            if not response.ok:
                if can_retry and is_auth_expired(response.status_code, response.text):
                    auth = refresh(auth)
                    continue
                _raise_for_status(response)
            lines = iter(response.iter_lines(decode_unicode=True))
            first = _first_data_line(lines)
            if can_retry and first is not None and is_auth_expired(200, _data(first)):
                auth = refresh(auth)
                continue
            rest = itertools.chain([first] if first is not None else [], lines)
            _read_stream(rest, result, deltas, on_delta, started)
            break
    result.text = "".join(deltas)
    result.total_seconds = time.monotonic() - started
    return result


def _first_data_line(lines: Iterator[str | bytes]) -> str | bytes | None:
    """The first ``data`` line of a stream, skipping blanks and comments; None if there is none."""
    for raw in lines:
        line = raw.decode("utf-8") if isinstance(raw, bytes) else raw
        if line.startswith(SSE_DATA_PREFIX):
            return raw
    return None


def _data(raw: str | bytes) -> str:
    line = raw.decode("utf-8") if isinstance(raw, bytes) else raw
    return line[len(SSE_DATA_PREFIX) :].strip()


def _read_stream(
    lines: Iterable[str | bytes], result: ChatResult, deltas: list[str], on_delta: Any, started: float
) -> None:
    for chunk in iter_sse_chunks(lines):
        result.chunks += 1
        if chunk.get("usage"):
            result.usage = chunk["usage"]
        choices = chunk.get("choices") or ()
        if choices and choices[0].get("finish_reason"):
            result.finish_reason = choices[0]["finish_reason"]
        text = chunk_text(chunk)
        if not text:
            continue
        if result.time_to_first_token is None:
            result.time_to_first_token = time.monotonic() - started
        deltas.append(text)
        if on_delta is not None:
            on_delta(text)


def complete_chat(
    base_url: str,
    auth: Mapping[str, str],
    *,
    model: str,
    messages: list[dict[str, str]],
    max_completion_tokens: int,
    temperature: float,
    verify_ssl: bool = True,
    timeout: float = 300.0,
    session: requests.Session | None = None,
    refresh: Refresh | None = None,
) -> ChatResult:
    """Run one non-streaming chat completion.

    If the answer says ``auth`` expired, the call is sent once more with ``refresh(auth)``.
    """
    http = session or requests.Session()
    started = time.monotonic()
    for retry in (False, True):
        response = http.post(
            f"{base_url.rstrip('/')}/chat/completions",
            headers=deployment_headers(auth),
            json={
                "model": model,
                "messages": messages,
                "max_completion_tokens": max_completion_tokens,
                "temperature": temperature,
            },
            verify=verify_ssl,
            timeout=timeout,
        )
        if refresh is None or retry or not is_auth_expired(response.status_code, _body(response)):
            break
        auth = refresh(auth)
    _raise_for_status(response)
    body = response.json()
    _raise_for_error_body(body)
    choice = (body.get("choices") or [{}])[0]
    text = (choice.get("message") or {}).get("content") or ""
    return ChatResult(
        text=text,
        total_seconds=time.monotonic() - started,
        finish_reason=choice.get("finish_reason"),
        usage=body.get("usage"),
    )
