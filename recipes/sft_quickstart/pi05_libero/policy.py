# Copyright 2025 Snowflake Inc.
# SPDX-License-Identifier: Apache-2.0

"""The trained pi0.5 policy from a Cortex Training checkpoint, offline, for evaluation.

There is no sampling job for pi0.5: a job's weights-only checkpoint is downloaded and loaded here, with
transformers' ``PI05ForConditionalGeneration`` (transformers 5.25.0).

The checkpoint is a Hugging Face tree. A LoRA run's adds its adapter under ``default/``: PEFT's own format,
``adapter_config.json`` and ``adapter_model.safetensors`` with tensors named
``base_model.model.<module>.lora_A.weight`` and ``...lora_B.weight``. The root holds the base, copied from the
source checkpoint when it stayed frozen (then its config is LeRobot's, ``"type": "pi05"``). A full-weight run's
root holds the trained weights and a transformers config (``"model_type": "pi05"``).

- :func:`load_policy`: the base plus the adapter. Not ``PeftModel.from_pretrained``: at peft 0.21.3 it renames
  the adapter's tensors with transformers' pi0 conversion table before placing them (``set_peft_model_state_dict``,
  peft utils/save_and_load.py:590-598), and that table's unanchored ``action_in_proj ->
  embed_action_time.action_in_proj`` (transformers conversion_mapping.py:1344, ``"pi05"`` maps to ``"pi0"`` at
  :121) turns ``embed_action_time.action_in_proj`` into a name no module has. That adapter then stays at its
  initialization (``lora_B`` zero) with only a warning. Here every tensor is placed by its exact name and checked
  by value; a tensor with no place, or a place with no tensor, is refused.
- :func:`load_full`: a full-weight checkpoint; any missing or mismatched weight is refused.
- :func:`sample_actions`: the model's own flow-matching sampler on a batch as the recipe builds it.
"""

from __future__ import annotations

import json
import math
import os
import re
from typing import Any

import torch

# Where a weights-only checkpoint keeps a LoRA run's adapter.
ADAPTER_DIRNAME = "default"
ADAPTER_CONFIG = "adapter_config.json"
ADAPTER_WEIGHTS = "adapter_model.safetensors"
# PEFT's name for the one adapter it loads, inserted after lora_A / lora_B in the model's parameter names.
ADAPTER_NAME = "default"
PI05_TYPE = "pi05"

_ADAPTER_TENSOR = re.compile(r"^(base_model\.model\..+)\.(lora_A|lora_B)\.weight$")

# The batch keys (task.BATCH_KEYS) the sampler reads, and the model's names for them, as the training job maps
# them for the pi05_flow loss.
SAMPLE_KEYS = {
    "input_ids": "input_ids",
    "attention_mask": "attention_mask",
    "pi05_observation_images": "pixel_values",
    "pi05_observation_image_mask": "pixel_attention_mask",
}

# LeRobot config.json fields that fix the model, and must equal PI05Config's (the training job checks the same).
_LEROBOT_FIELDS = (
    "chunk_size",
    "max_action_dim",
    "num_inference_steps",
    "time_sampling_beta_alpha",
    "time_sampling_beta_beta",
    "time_sampling_scale",
    "time_sampling_offset",
    "min_period",
    "max_period",
)
_LEROBOT_VARIANTS = {"paligemma_variant": "gemma_2b", "action_expert_variant": "gemma_300m"}


def pi05_config(model_dir: str) -> Any:
    """The ``PI05Config`` of a transformers or LeRobot pi0.5 checkpoint directory."""
    from transformers import PI05Config

    path = os.path.join(model_dir, "config.json")
    if not os.path.isfile(path):
        raise ValueError(f"{model_dir!r} has no config.json")
    with open(path) as f:
        raw = json.load(f)
    if raw.get("model_type") == PI05_TYPE:
        return PI05Config.from_pretrained(model_dir)
    if raw.get("model_type") is not None or raw.get("type") != PI05_TYPE:
        raise ValueError(
            f"{model_dir!r} is not a pi05 checkpoint: config.json has model_type={raw.get('model_type')!r},"
            f" type={raw.get('type')!r}"
        )
    # A LeRobot config: PI05Config's defaults are pi05_base's gemma_2b VLM and gemma_300m expert.
    config = PI05Config()
    mismatched = [
        f"{name}={raw[name]!r}" for name, expected in _LEROBOT_VARIANTS.items() if name in raw and raw[name] != expected
    ]
    for name in _LEROBOT_FIELDS:
        if name not in raw:
            continue
        value, expected = raw[name], getattr(config, name)
        if isinstance(expected, float):
            same = isinstance(value, (int, float)) and math.isclose(value, expected, rel_tol=0, abs_tol=1e-12)
        else:
            same = value == expected
        if not same:
            mismatched.append(f"{name}={value!r} (PI05Config is {expected!r})")
    size = config.vlm_config.vision_config.image_size
    if raw.get("image_resolution") is not None and list(raw["image_resolution"]) != [size, size]:
        mismatched.append(f"image_resolution={raw['image_resolution']!r} (PI05Config is {[size, size]})")
    if mismatched:
        raise ValueError(f"LeRobot pi05 config at {model_dir!r} disagrees with PI05Config: " + "; ".join(mismatched))
    return config


def _from_pretrained(model_dir: str, dtype: torch.dtype) -> tuple[Any, dict[str, list[str]]]:
    from transformers import PI05ForConditionalGeneration

    model, info = PI05ForConditionalGeneration.from_pretrained(
        model_dir, config=pi05_config(model_dir), dtype=dtype, output_loading_info=True
    )
    report = {kind: sorted(str(key) for key in info.get(kind) or ()) for kind in ("missing_keys", "unexpected_keys")}
    mismatched = sorted(str(key) for key in info.get("mismatched_keys") or ())
    if report["missing_keys"] or mismatched:
        raise ValueError(
            f"pi05 checkpoint {model_dir!r} does not fit PI05ForConditionalGeneration:"
            f" missing {report['missing_keys'][:5]}, mismatched {mismatched[:5]}"
        )
    return model.eval(), report


def adapter_directory(path: str) -> str:
    """``path`` if it holds an adapter, else its ``default/`` (a weights-only checkpoint's root)."""
    if os.path.isfile(os.path.join(path, ADAPTER_CONFIG)):
        return path
    nested = os.path.join(path, ADAPTER_DIRNAME)
    if os.path.isfile(os.path.join(nested, ADAPTER_CONFIG)):
        return nested
    raise ValueError(f"no LoRA adapter at {path!r}: expected {ADAPTER_CONFIG} there or under {ADAPTER_DIRNAME}/")


def bind_adapter(peft_model: Any, saved: dict[str, torch.Tensor]) -> dict[str, str]:
    """Copy each saved adapter tensor into its parameter by exact name; return {saved name: parameter name}.

    Refuses a tensor that is not a LoRA A or B weight, that names no parameter or another shape, and a LoRA
    parameter that no tensor fills.
    """
    params = dict(peft_model.named_parameters())
    slots = {name for name in params if ".lora_A." in name or ".lora_B." in name}
    places: dict[str, str] = {}
    unknown: list[str] = []
    for name in saved:
        match = _ADAPTER_TENSOR.match(name)
        if match is None:
            unknown.append(name)
            continue
        target = f"{match.group(1)}.{match.group(2)}.{ADAPTER_NAME}.weight"
        if target not in slots:
            unknown.append(name)
            continue
        places[name] = target
    empty = sorted(slots - set(places.values()))
    if unknown or empty:
        raise ValueError(f"pi05 adapter does not fit the model: unplaced {sorted(unknown)}, unfilled {empty}")
    shapes = [
        f"{name} {tuple(saved[name].shape)} vs {tuple(params[target].shape)}"
        for name, target in places.items()
        if saved[name].shape != params[target].shape
    ]
    if shapes:
        raise ValueError(f"pi05 adapter tensors of the wrong shape: {shapes}")
    with torch.no_grad():
        for name, target in places.items():
            params[target].copy_(saved[name])
    unequal = [name for name, target in places.items() if not torch.equal(params[target], saved[name].to(params[target]))]
    if unequal:
        raise ValueError(f"pi05 adapter tensors not placed by value: {unequal}")
    return places


def load_policy(base_dir: str, adapter_dir: str, *, dtype: torch.dtype = torch.float32) -> Any:
    """The base policy at ``base_dir`` with the LoRA adapter a Cortex Training job saved at ``adapter_dir``.

    ``adapter_dir`` is the adapter directory or the checkpoint root above its ``default/``. The adapter is
    unmerged and in inference mode; the result is a ``PeftModel`` that :func:`sample_actions` takes.

    Args:
        base_dir: The base checkpoint directory (a local snapshot of ``lerobot/pi05_base``, or the job
            checkpoint's root).
        adapter_dir: The adapter, or the checkpoint root that holds it under ``default/``.
        dtype: The weights' dtype.

    Returns:
        The policy, every adapter tensor in place.

    Raises:
        ValueError: The adapter is not LoRA, or a tensor has no place in the model, or a place no tensor.
    """
    from peft import LoraConfig
    from peft import get_peft_model
    from safetensors.torch import load_file

    base_dir, adapter_dir = os.path.expanduser(base_dir), adapter_directory(os.path.expanduser(adapter_dir))
    with open(os.path.join(adapter_dir, ADAPTER_CONFIG)) as f:
        raw = json.load(f)
    if str(raw.get("peft_type", "")).upper() != "LORA":
        raise ValueError(f"pi05 adapter {adapter_dir!r} is not LoRA: peft_type {raw.get('peft_type')!r}")
    config = LoraConfig.from_pretrained(adapter_dir)
    config.inference_mode = True
    # A ``task_type`` such as ``CAUSAL_LM`` would wrap the policy in a causal-LM PeftModel; it is not one.
    config.task_type = None
    base, _ = _from_pretrained(base_dir, dtype)
    model = get_peft_model(base, config, adapter_name=ADAPTER_NAME)
    try:
        bind_adapter(model, load_file(os.path.join(adapter_dir, ADAPTER_WEIGHTS)))
    except ValueError as error:
        raise ValueError(f"{adapter_dir!r}: {error}") from None
    model.requires_grad_(False)
    return model.eval()


def load_full(ckpt_dir: str, *, dtype: torch.dtype = torch.float32) -> tuple[Any, dict[str, list[str]]]:
    """The policy of a full-weight checkpoint, and its load report.

    Args:
        ckpt_dir: The checkpoint's root.
        dtype: The weights' dtype.

    Returns:
        The model and ``{"missing_keys": [...], "unexpected_keys": [...]}``; missing keys are refused, so that
        list is empty.

    Raises:
        ValueError: A weight is missing or of another shape, or the checkpoint carries a LoRA adapter.
    """
    ckpt_dir = os.path.expanduser(ckpt_dir)
    if os.path.isfile(os.path.join(ckpt_dir, ADAPTER_DIRNAME, ADAPTER_CONFIG)):
        raise ValueError(
            f"{ckpt_dir!r} carries a LoRA adapter under {ADAPTER_DIRNAME}/, which its root's weights do not include;"
            " load it with load_policy"
        )
    return _from_pretrained(ckpt_dir, dtype)


def sample_actions(model: Any, batch: dict[str, torch.Tensor], noise: torch.Tensor | None = None, **kwargs) -> torch.Tensor:
    """Actions for ``batch``, by the model's own sampler (``PI05ForConditionalGeneration.sample_actions``,
    transformers 5.25.0 models/pi05/modeling_pi05.py:642-704: the prefix cached once, then
    ``num_inference_steps`` Euler steps of the predicted velocity from ``noise`` at t=1 to t=0).

    Args:
        model: A model from :func:`load_policy` or :func:`load_full`.
        batch: The recipe's batch (``Pi05Batcher.batch``, ``rows.build_batch``): ``input_ids``,
            ``attention_mask``, ``pi05_observation_images`` and ``pi05_observation_image_mask`` with a batch
            dimension. The other keys (``pi05_actions``, ``pi05_action_is_pad``) are not read. Build it with the
            training run's ``cameras``, so the same cameras fill the same slots; an empty slot is not read.
        noise: ``[B, chunk_size, max_action_dim]`` starting noise; drawn from a standard normal when None.
        **kwargs: Passed on, such as ``num_steps``.

    Returns:
        ``[B, chunk_size, max_action_dim]`` actions in the batch's normalized space ([-1, 1] by the dataset's
        quantiles, zero-padded past the robot's action width), for the evaluation to map back.

    Raises:
        ValueError: A key is missing or has no batch dimension.
    """
    missing = sorted(key for key in SAMPLE_KEYS if key not in batch)
    if missing:
        raise ValueError(f"the batch has no {missing}")
    if batch["input_ids"].ndim != 2:
        raise ValueError(f"input_ids must be [B, L], got {tuple(batch['input_ids'].shape)}")
    policy = model.get_base_model() if hasattr(model, "get_base_model") else model
    parameter = next(policy.parameters())
    inputs = {name: batch[key].to(parameter.device) for key, name in SAMPLE_KEYS.items()}
    inputs["pixel_values"] = inputs["pixel_values"].to(parameter.dtype)
    inputs["pixel_attention_mask"] = inputs["pixel_attention_mask"].bool()
    if noise is not None:
        noise = noise.to(device=parameter.device, dtype=parameter.dtype)
    return policy.sample_actions(**inputs, noise=noise, **kwargs)
