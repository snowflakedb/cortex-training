# Copyright 2025 Snowflake Inc.
# SPDX-License-Identifier: Apache-2.0

"""Inkling 2's chat codec, shared by the recipes: its token ids, the image token count and the chat template's ids
for rows whose images are files.

Inkling 2 expands an image the way Hugging Face's ``Inkling2Processor`` does: the marker ``<|content_image|>`` then
one ``<|unused_200054|>`` per 40x40 tile.
"""

from __future__ import annotations

import copy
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
