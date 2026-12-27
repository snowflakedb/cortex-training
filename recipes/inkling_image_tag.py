# Copyright 2025 Snowflake Inc.
# SPDX-License-Identifier: Apache-2.0

"""The serving image an Inkling 2 recipe runs on: refused before any job when it cannot take Inkling 2 image
chunks."""

from __future__ import annotations

from recipes.inkling_chat import is_inkling_2

# The Qwen vision examples' serving image (Geometry3K's EXAMPLE_IMAGE_TAG): its server refuses Inkling 2 image
# chunks.
QWEN_IMAGE_TAG = "release_20261211_103616_632bd207193"


def check_inkling_image_tag(model: str, debug_image_tag: str | None) -> None:
    """Refuse an Inkling 2 run that names no image of its own: on ``QWEN_IMAGE_TAG``, whose server refuses
    Inkling 2 image chunks, or on no tag at all. Any other model passes."""
    if not is_inkling_2(model):
        return
    if debug_image_tag == QWEN_IMAGE_TAG:
        raise ValueError(
            f"{model} needs a serving image with Inkling 2 image support: {QWEN_IMAGE_TAG} is the Qwen examples' "
            "image and refuses Inkling 2 image chunks. Pass debug_image_tag=<image tag> to name one."
        )
    if not debug_image_tag:
        raise ValueError(
            f"{model} needs a serving image with Inkling 2 image support, and no image tag is given. "
            "Pass debug_image_tag=<image tag> to name one."
        )
