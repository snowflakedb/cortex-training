# Copyright 2025 Snowflake Inc.
# SPDX-License-Identifier: Apache-2.0

"""One frame as the one-sample pi0.5 batch the recipe trains on, without a LeRobot dataset.

:func:`build_batch` takes a frame already read from its dataset (camera images, state, task,
its 50-step action chunk and the dataset's quantiles) and runs it through
:func:`~recipes.sft_quickstart.pi05_libero.task.build_sample`, the function the training
batches come from, so a check of these batches is a check of the training path.
"""

from __future__ import annotations

from functools import lru_cache
from typing import Any

import numpy as np
import torch

from recipes.sft_quickstart.pi05_libero.task import ACTION_KEY
from recipes.sft_quickstart.pi05_libero.task import BATCH_KEYS
from recipes.sft_quickstart.pi05_libero.task import CHUNK_SIZE
from recipes.sft_quickstart.pi05_libero.task import DEFAULT_IMAGE_DTYPE
from recipes.sft_quickstart.pi05_libero.task import IMAGE_DTYPES
from recipes.sft_quickstart.pi05_libero.task import IMAGE_RESIZES
from recipes.sft_quickstart.pi05_libero.task import MAX_TEXT_TOKENS
from recipes.sft_quickstart.pi05_libero.task import MAX_CAMERA_SLOTS
from recipes.sft_quickstart.pi05_libero.task import STATE_KEY
from recipes.sft_quickstart.pi05_libero.task import build_sample
from recipes.sft_quickstart.pi05_libero.task import load_tokenizer

# The statistics' feature names: LeRobot's, or the short ones.
STATS_NAMES = {"state": (STATE_KEY, "state"), "actions": (ACTION_KEY, "actions")}


@lru_cache(maxsize=4)
def _tokenizer(tokenizer_dir: str) -> Any:
    return load_tokenizer(tokenizer_dir)


def _quantiles(stats: dict[str, dict], feature: str, width: int) -> tuple[torch.Tensor, torch.Tensor]:
    name = next((name for name in STATS_NAMES[feature] if name in stats), None)
    if name is None or "q01" not in stats[name] or "q99" not in stats[name]:
        raise ValueError(f"stats has no q01 and q99 for {feature} (as any of {list(STATS_NAMES[feature])})")
    q01, q99 = (torch.as_tensor(stats[name][key], dtype=torch.float32).reshape(-1) for key in ("q01", "q99"))
    if q01.shape[-1] != width or q99.shape[-1] != width:
        raise ValueError(f"{feature} has {width} dimensions but its statistics have {q01.shape[-1]}")
    return q01, q99


def build_batch(
    frames: dict[str, Any],
    tokenizer_dir: str,
    *,
    action_horizon: int = CHUNK_SIZE,
    image_resize: str = "lerobot",
    image_dtype: str = DEFAULT_IMAGE_DTYPE,
    max_text_tokens: int = MAX_TEXT_TOKENS,
) -> dict[str, torch.Tensor]:
    """The training batch of one frame: each of :data:`BATCH_KEYS` with a batch dimension of 1.

    ``frames`` holds ``images`` (camera name to uint8 ``[H, W, 3]``), ``slots`` (the camera name
    of each of 1 to 3 slots, as many as the training batches have: two for the recipe's default
    ``cameras``), ``present`` (whether each slot has a camera), ``state`` ``[d]``,
    ``task``, ``actions`` ``[50, d]`` (the raw chunk), ``action_is_pad`` ``[50]`` (the steps past
    the episode's end) and ``stats`` (``q01`` and ``q99`` per feature). The settings default to
    the recipe's (``train.Config``).

    Raises:
        ValueError: ``frames`` is not a frame pi0.5 can take.
    """
    if action_horizon < 1 or action_horizon > CHUNK_SIZE:
        raise ValueError(f"action_horizon must be 1 to {CHUNK_SIZE}, got {action_horizon}")
    if image_resize not in IMAGE_RESIZES or image_dtype not in IMAGE_DTYPES:
        raise ValueError(f"image_resize must be one of {list(IMAGE_RESIZES)} and image_dtype one of {sorted(IMAGE_DTYPES)}")
    slots, present = list(frames["slots"]), [bool(value) for value in frames["present"]]
    if not 1 <= len(slots) <= MAX_CAMERA_SLOTS or len(present) != len(slots):
        raise ValueError(f"slots and present name the same 1 to {MAX_CAMERA_SLOTS} camera slots, got {slots} and {present}")
    if not any(present):
        raise ValueError("no camera slot is present")
    missing = [name for name, here in zip(slots, present) if here and name not in frames["images"]]
    if missing:
        raise ValueError(f"present slots {missing} have no image")
    state = torch.as_tensor(np.asarray(frames["state"]), dtype=torch.float32).reshape(-1)
    actions = torch.as_tensor(np.asarray(frames["actions"]), dtype=torch.float32)
    past_end = torch.as_tensor(np.asarray(frames["action_is_pad"]), dtype=torch.bool).reshape(-1)
    if actions.ndim != 2 or actions.shape[0] != CHUNK_SIZE or past_end.shape != (CHUNK_SIZE,):
        raise ValueError(
            f"actions must be [{CHUNK_SIZE}, d] and action_is_pad [{CHUNK_SIZE}], "
            f"got {tuple(actions.shape)} and {tuple(past_end.shape)}"
        )
    tokenizer = _tokenizer(str(tokenizer_dir))
    if getattr(tokenizer, "pad_token_id", None) is None:
        raise ValueError("the tokenizer has no pad token to right-pad the prompts with")
    sample = build_sample(
        images=[np.asarray(frames["images"][name], dtype=np.uint8) if here else None for name, here in zip(slots, present)],
        task=str(frames["task"]),
        state=state,
        actions=actions,
        past_end=past_end,
        state_quantiles=_quantiles(frames["stats"], "state", state.shape[-1]),
        action_quantiles=_quantiles(frames["stats"], "actions", actions.shape[-1]),
        tokenizer=tokenizer,
        action_horizon=action_horizon,
        max_text_tokens=max_text_tokens,
        image_dtype=image_dtype,
        image_resize=image_resize,
    )
    return {key: sample[key][None] for key in BATCH_KEYS}
