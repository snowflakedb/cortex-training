# Copyright 2025 Snowflake Inc.
# SPDX-License-Identifier: Apache-2.0

"""Inkling 2's chat codec, shared by the recipes: its token ids, the image token count and the chat template's ids
for rows whose images are files.

Inkling 2 expands an image the way Hugging Face's ``Inkling2Processor`` does: the marker ``<|content_image|>`` then
one ``<|unused_200054|>`` per 40x40 tile.
"""

from __future__ import annotations

import copy
import hashlib
import json
import math
import struct
from typing import Any

IMAGE_MARKER_ID = 200005  # <|content_image|>
IMAGE_PAD_ID = 200054  # <|unused_200054|>
MESSAGE_MODEL_ID = 200001  # <|message_model|>
EOS_ID = 200006  # <|content_model_end_sampling|>
TILE = 40

_IMAGE_TYPES = ("image", "input_image", "image_url")
_IMAGE_ROLES = ("user", "tool")
_PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"


def is_inkling_2(model: str) -> bool:
    """Whether *model* (a hub id or a directory) names an Inkling 2 checkpoint: ``inkling-2``, ``inkling_2`` or
    ``inkling2`` in it, any case."""
    name = str(model).lower().replace("_", "-")
    return "inkling-2" in name or "inkling2" in name


def _png_size(png: bytes) -> tuple[int, int]:
    """``(width, height)`` from the PNG's IHDR chunk."""
    if len(png) < 24 or png[:8] != _PNG_SIGNATURE or png[12:16] != b"IHDR":
        raise ValueError("not a PNG image")
    width, height = struct.unpack(">II", png[16:24])
    return width, height


def tiles(png: bytes) -> int:
    """The image's 40x40 tile count, ``ceil(H/40) * ceil(W/40)``: its number of image tokens."""
    width, height = _png_size(png)
    return tile_count(width, height)


def tile_count(width: int, height: int) -> int:
    """A ``width`` x ``height`` image's 40x40 tile count, ``ceil(H/40) * ceil(W/40)``."""
    return math.ceil(height / TILE) * math.ceil(width / TILE)


# ─── Template ─────────────────────────────────────────────────────────────────


def is_image_part(part: Any) -> bool:
    return isinstance(part, dict) and part.get("type") in _IMAGE_TYPES


def _content_parts(message: dict) -> list:
    content = message.get("content")
    return content if isinstance(content, list) else []


def _check_images(messages: list[dict]) -> None:
    for index, message in enumerate(messages):
        role = message.get("role")
        if role not in _IMAGE_ROLES and any(is_image_part(part) for part in _content_parts(message)):
            article = "an" if str(role)[:1] in "aeiou" else "a"
            raise ValueError(
                f"message {index}: an image in {article} {role} message is not supported (only user and tool)"
            )


def _canonical(messages: list[dict]) -> list[dict]:
    """A copy with each tool call's ``arguments`` as an object, the form the template takes."""
    out = []
    for message in messages:
        message = copy.deepcopy(message)
        for call in message.get("tool_calls") or []:
            fn = call.get("function") or {}
            args = fn.get("arguments")
            if isinstance(args, str):
                try:
                    fn["arguments"] = json.loads(args) if args.strip() else {}
                except json.JSONDecodeError as err:
                    raise ValueError(f"tool call arguments are not JSON: {err}") from None
        out.append(message)
    return out


def _template_ids(messages: list[dict], tokenizer, tools, reasoning_effort) -> list[int]:
    _check_images(messages)
    if not messages:
        return []  # an empty conversation is the prefix of every conversation
    text = tokenizer.apply_chat_template(
        _canonical(messages),
        tools=tools,
        tokenize=False,
        add_generation_prompt=False,
        reasoning_effort=reasoning_effort,
    )
    return list(tokenizer.encode(text, add_special_tokens=False))


# ─── Assistant messages ───────────────────────────────────────────────────────


def _token_id(tokenizer, token: str) -> int:
    token_id = tokenizer.convert_tokens_to_ids(token)
    if token_id is None or token_id == tokenizer.unk_token_id:
        raise ValueError(f"tokenizer has no {token}")
    return token_id


def parse_assistant(token_ids: list[int], tokenizer) -> dict:
    """The sampled span ``<|message_model|> ... <|content_model_end_sampling|>`` as an OpenAI assistant
    message: ``content`` (a string, a list of text parts when there are several, or None) and
    ``tool_calls`` with ``arguments`` as a JSON string. Raises ``ValueError`` on a malformed span."""
    ids = list(token_ids)
    end_message = _token_id(tokenizer, "<|end_message|>")
    kinds = {
        _token_id(tokenizer, "<|content_text|>"): "text",
        _token_id(tokenizer, "<|content_thinking|>"): "thinking",
        _token_id(tokenizer, "<|content_invoke_tool_json|>"): "tool",
    }
    if not ids or ids[-1] != EOS_ID:
        raise ValueError("assistant span does not end with <|content_model_end_sampling|>")
    body = ids[:-1]
    segments: list[list[int]] = []
    while body:
        if end_message not in body:
            raise ValueError("assistant span has an unterminated segment")
        cut = body.index(end_message)
        segments.append(body[:cut])
        body = body[cut + 1 :]
    if not segments:
        raise ValueError("assistant span is empty")

    def decode(part: list[int]) -> str:
        return tokenizer.decode(part, skip_special_tokens=False)

    texts: list[str] = []
    thinking: list[str] = []
    calls: list[dict] = []
    names: set[str] = set()
    digest = hashlib.sha1(json.dumps(ids).encode()).hexdigest()[:12]
    for segment in segments:
        if not segment or segment[0] != MESSAGE_MODEL_ID:
            raise ValueError("assistant segment does not start with <|message_model|>")
        kind_at = next((i for i, token in enumerate(segment) if token in kinds), None)
        if kind_at is None:
            raise ValueError("assistant segment has no content type")
        header = decode(segment[1:kind_at])
        kind = kinds[segment[kind_at]]
        payload = decode(segment[kind_at + 1 :])
        if kind == "text":
            texts.append(payload)
            if header:
                names.add(header)
        elif kind == "thinking":
            thinking.append(payload)
        else:
            try:
                invoke = json.loads(payload)
            except json.JSONDecodeError as err:
                raise ValueError(f"tool call is not JSON: {err}") from None
            if (
                not isinstance(invoke, dict)
                or not isinstance(invoke.get("name"), str)
                or not isinstance(invoke.get("args", {}), dict)
            ):
                raise ValueError("tool call is not {name, args}")
            if header and header != invoke["name"]:
                raise ValueError(f"tool call header {header!r} does not match its name {invoke['name']!r}")
            calls.append(
                {
                    "id": f"call_{digest}_{len(calls)}",
                    "type": "function",
                    "function": {
                        "name": invoke["name"],
                        "arguments": json.dumps(invoke.get("args", {}), ensure_ascii=False, separators=(",", ":")),
                    },
                }
            )
    if len(thinking) > 1:
        raise ValueError("assistant span has more than one thinking segment")
    message: dict[str, Any] = {"role": "assistant"}
    if len(texts) == 1:
        message["content"] = texts[0]
    elif texts:
        message["content"] = [{"type": "text", "text": text} for text in texts]
    else:
        message["content"] = None
    if thinking:
        message["reasoning_content"] = thinking[0]
    if len(names) == 1:
        message["name"] = names.pop()
    elif names:
        raise ValueError("assistant span has text segments under different names")
    if calls:
        message["tool_calls"] = calls
    return message


def format_assistant(message: dict, tokenizer) -> list[int]:
    """The template's ids for ``message`` as it follows a user turn: its role token through the eos."""
    if message.get("role", "assistant") != "assistant":
        raise ValueError("format_assistant takes an assistant message")
    message = {**message, "role": "assistant"}
    user = [{"role": "user", "content": "."}]
    before = _template_ids(user, tokenizer, None, "none")
    after = _template_ids(user + [message], tokenizer, None, "none")
    if after[: len(before)] != before:
        raise ValueError("the assistant message changed the ids before it")
    return after[len(before) :]


# ─── Rows with their own images ───────────────────────────────────────────────


def training_ids_with_tiles(
    messages: list[dict], tokenizer, image_tiles: list[int], *, tools=None, reasoning_effort="none"
) -> list[int]:
    """The chat template's ids for messages whose image parts are not data URLs (file paths, say): the
    ``i``-th image the template renders gets ``image_tiles[i]`` pads, in order of appearance."""
    ids = _template_ids(messages, tokenizer, tools, reasoning_effort)
    out: list[int] = []
    seen = 0
    for position, token in enumerate(ids):
        if token == IMAGE_PAD_ID and position > 0 and ids[position - 1] == IMAGE_MARKER_ID:
            if seen >= len(image_tiles):
                raise ValueError("the template rendered more images than the row carries")
            out.extend([IMAGE_PAD_ID] * image_tiles[seen])
            seen += 1
        else:
            out.append(token)
    if seen != len(image_tiles):
        raise ValueError(f"the template rendered {seen} images, the row carries {len(image_tiles)}")
    return out


# ─── Rows with video as frames ────────────────────────────────────────────────

_VIDEO_TYPES = ("video", "input_video", "video_url")


def _is_video_part(part: Any) -> bool:
    return isinstance(part, dict) and part.get("type") in _VIDEO_TYPES


def training_ids_with_frames(
    messages: list[dict], tokenizer, media: list[int | list[int]], *, tools=None, reasoning_effort="none"
) -> list[int]:
    """``training_ids`` for messages with video parts (Inkling 2 sees a video as timestamped frames).

    ``media`` holds one entry per image or video part, in order of appearance: an image's tile count, or a video's
    frame block (``cortex_training.media.video_as_frames(clip).input_ids``). A video part renders where an image
    part would, its role token, then the frame block in place of the image's marker and pad, then
    ``<|end_message|>``: the frame block's ids appear as given, with no template tokens inside it. Videos go in
    user and tool messages only.
    """
    rendered = []
    for index, message in enumerate(messages):
        parts = _content_parts(message)
        if any(_is_video_part(part) for part in parts):
            if message.get("role") not in _IMAGE_ROLES:
                raise ValueError(
                    f"message {index}: a video in a {message.get('role')} message is not supported (only user and tool)"
                )
            message = {**message, "content": [{"type": "image"} if _is_video_part(part) else part for part in parts]}
        rendered.append(message)
    ids = _template_ids(rendered, tokenizer, tools, reasoning_effort)
    out: list[int] = []
    seen = 0
    position = 0
    while position < len(ids):
        token = ids[position]
        if token == IMAGE_MARKER_ID and position + 1 < len(ids) and ids[position + 1] == IMAGE_PAD_ID:
            if seen >= len(media):
                raise ValueError("the template rendered more images and videos than the row carries")
            item = media[seen]
            if isinstance(item, int):
                out.extend([IMAGE_MARKER_ID] + [IMAGE_PAD_ID] * item)
            else:
                out.extend(int(t) for t in item)
            seen += 1
            position += 2
        else:
            out.append(token)
            position += 1
    if seen != len(media):
        raise ValueError(f"the template rendered {seen} images and videos, the row carries {len(media)}")
    return out
