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

"""Tokenize chat prompts for a Cortex Training inference endpoint."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any


def render_chat(renderer: Any, messages: list[dict[str, str]]) -> list[int]:
    conversation = []
    for message in messages:
        role = str(message.get("role") or "user")
        if role not in ("user", "assistant", "system"):
            role = "user"
        conversation.append({"role": role, "content": str(message.get("content") or "")})
    if not conversation:
        raise ValueError("cannot render an empty chat")
    token_ids = [int(token) for token in renderer.build_generation_prompt(conversation).to_ints()]
    if not token_ids:
        raise ValueError("renderer produced an empty generation prompt")
    return token_ids


def render_user_prompt(renderer: Any, prompt: str) -> list[int]:
    return render_chat(renderer, [{"role": "user", "content": prompt}])


def completion_text(result: Any, tokenizer: Any | None = None, *, stop_token_ids: Sequence[int] = ()) -> str:
    """Extract generated text from a Cortex Training generate item.

    By default this is the result's ``text``, which is decoded without special
    tokens, so a reasoning model's end-of-thinking marker (``</think>``) is not
    in it. With ``tokenizer`` (the model's Hugging Face tokenizer), a result
    that has ``token_ids`` is decoded from them with special tokens kept,
    after dropping trailing ids in ``stop_token_ids``; one without ids falls
    back to ``text``.
    """
    if tokenizer is not None and isinstance(result, dict) and result.get("token_ids"):
        ids = [int(token) for token in result["token_ids"]]
        stops = {int(token) for token in stop_token_ids}
        while ids and ids[-1] in stops:
            ids.pop()
        return tokenizer.decode(ids, skip_special_tokens=False)
    if not isinstance(result, dict):
        return str(result or "")
    for key in ("text", "completion", "generated_text", "output_text"):
        value = result.get(key)
        if isinstance(value, str) and value:
            return value
    return str(result.get("text") or "")


def split_reasoning(text: str, end_marker: str = "</think>") -> tuple[str | None, str]:
    """Return ``(reasoning, answer)`` split at the first ``end_marker``.

    ``reasoning`` is ``None`` when the marker is absent (thinking off, or a
    thought cut off by ``max_tokens``), and then ``answer`` is all of ``text``.
    An empty thought gives ``""``. A leading ``<think>`` is dropped from the
    reasoning, and whitespace around the answer is kept as generated.
    """
    reasoning, sep, answer = text.partition(end_marker)
    if not sep:
        return None, text
    if reasoning.lstrip().startswith("<think>"):
        reasoning = reasoning.lstrip()[len("<think>"):]
    return reasoning, answer
