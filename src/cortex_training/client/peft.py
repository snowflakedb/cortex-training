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

"""Canonical validation for LoRA configs used by Cortex Training weight sync."""

from __future__ import annotations

from typing import Any

PEFT_LORA_DEFAULT_R = 8
PEFT_LORA_DEFAULT_ALPHA = 8
PEFT_LORA_DEFAULT_DROPOUT = 0.0
PEFT_LORA_DEFAULT_BIAS = "none"
SUPPORTED_LORA_PEFT_CONFIG_KEYS = frozenset(
    {
        "peft_type",
        "task_type",
        "r",
        "lora_alpha",
        "lora_dropout",
        "bias",
        "target_modules",
        "target_parameters",
    }
)


def normalize_lora_peft_config(
    peft_config: dict[str, Any],
    *,
    location: str = "peft_config",
) -> dict[str, Any]:
    """Validate and normalize the LoRA subset supported by weight sync."""
    if not isinstance(peft_config, dict):
        raise ValueError(f"{location} must be an object, got {peft_config!r}")

    unsupported = sorted(set(peft_config) - SUPPORTED_LORA_PEFT_CONFIG_KEYS)
    if unsupported:
        raise ValueError(
            f"{location} contains unsupported field(s): {unsupported}. "
            f"Supported fields: {sorted(SUPPORTED_LORA_PEFT_CONFIG_KEYS)}"
        )

    peft_type = peft_config.get("peft_type")
    if peft_type != "Lora":
        raise ValueError(f"{location}.peft_type must be 'Lora', got {peft_type!r}")

    task_type = peft_config.get("task_type", "CAUSAL_LM")
    if task_type != "CAUSAL_LM":
        raise ValueError(f"{location}.task_type must be 'CAUSAL_LM', got {task_type!r}")

    rank = peft_config.get("r", PEFT_LORA_DEFAULT_R)
    if not isinstance(rank, int) or isinstance(rank, bool) or rank <= 0:
        raise ValueError(f"{location}.r must be a positive integer, got {rank!r}")

    lora_alpha = peft_config.get("lora_alpha", PEFT_LORA_DEFAULT_ALPHA)
    if not isinstance(lora_alpha, int) or isinstance(lora_alpha, bool) or lora_alpha < 0:
        raise ValueError(f"{location}.lora_alpha must be a non-negative integer, got {lora_alpha!r}")

    lora_dropout = peft_config.get("lora_dropout", PEFT_LORA_DEFAULT_DROPOUT)
    if not isinstance(lora_dropout, (int, float)) or isinstance(lora_dropout, bool) or not 0 <= lora_dropout <= 1:
        raise ValueError(f"{location}.lora_dropout must be a number in [0, 1], got {lora_dropout!r}")

    bias = peft_config.get("bias", PEFT_LORA_DEFAULT_BIAS)
    if bias not in {"none", "all", "lora_only"}:
        raise ValueError(f"{location}.bias must be one of 'none', 'all', or 'lora_only', got {bias!r}")
    if bias != "none":
        raise ValueError(f"{location}.bias={bias!r} is not supported by vLLM 0.26 LoRA. Use bias='none'.")

    target_modules = peft_config.get("target_modules", [])
    if isinstance(target_modules, str):
        if not target_modules:
            raise ValueError(f"{location}.target_modules cannot be empty")
    elif isinstance(target_modules, list):
        if any(not isinstance(value, str) or not value for value in target_modules):
            raise ValueError(f"{location}.target_modules must contain only non-empty strings")
        target_modules = list(target_modules)
    else:
        raise ValueError(f"{location}.target_modules must be a string or list of strings, got {target_modules!r}")

    target_parameters = peft_config.get("target_parameters", [])
    if not isinstance(target_parameters, list) or any(
        not isinstance(value, str) or not value for value in target_parameters
    ):
        raise ValueError(f"{location}.target_parameters must be a list of non-empty strings")
    target_parameters = list(target_parameters)

    if not target_modules and not target_parameters:
        raise ValueError(f"{location} must specify target_modules, target_parameters, or both")

    return {
        "peft_type": "Lora",
        "task_type": "CAUSAL_LM",
        "r": rank,
        "lora_alpha": lora_alpha,
        "lora_dropout": float(lora_dropout),
        "bias": bias,
        "target_modules": target_modules,
        "target_parameters": target_parameters,
    }


# Served expert weights of the Inkling 2 checkpoints whose sampler cannot apply expert LoRA, as each
# checkpoint's config.json ``quantization_config`` gives them. vLLM's Inkling 2 experts take no LoRA when
# they are served quantized, so an adapter on them would be trained and never sampled.
INKLING2_SERVED_QUANTIZATION: dict[str, dict[str, Any]] = {
    "thinkingmachines/Inkling-2-Small-MXFP8": {
        "quant_method": "fp8",
        "activation_scheme": "dynamic",
        "weight_block_size": [1, 32],
        "scale_fmt": "ue8m0",
        "modules_to_not_convert": ["model.llm.unembed", "model.visual", "model.llm.layers.*.attn.*"],
    },
    # NVFP4 experts with some MXFP8 layers (its hf_quant_config.json); config.json declares NVFP4.
    "thinkingmachines/Inkling-2-Small": {"quant_method": "modelopt", "quant_algo": "NVFP4"},
}

# Inkling 2's routed expert parameters as the trainer names them, model.layers.<i>.mlp.experts.w1/w2/w3 (None: the
# layer index).
_EXPERT_PARAMETER_PATH = ("model", "layers", None, "mlp", "experts")
_EXPERT_PARAMETER_LEAVES = ("w1", "w2", "w3")


def expert_precision_from_quantization(quantization: dict[str, Any] | None) -> str | None:
    """The 8-bit format of the experts a ``quantization_config`` describes, or ``None`` for BF16 experts."""
    if not quantization:
        return None
    method = quantization.get("quant_method")
    if (
        method == "fp8"
        and list(quantization.get("weight_block_size") or []) == [1, 32]
        and quantization.get("scale_fmt") == "ue8m0"
    ):
        return "MXFP8"
    if method == "modelopt" and str(quantization.get("quant_algo", "")).upper() == "NVFP4":
        return "NVFP4"
    return None


def served_expert_precision(model_name: Any) -> str | None:
    """MXFP8 or NVFP4 when *model_name* is an Inkling 2 whose sampler serves its experts in 8 bits."""
    if not isinstance(model_name, str) or model_name not in INKLING2_SERVED_QUANTIZATION:
        return None
    return expert_precision_from_quantization(INKLING2_SERVED_QUANTIZATION[model_name])


def _names_experts(target: str) -> bool:
    return any(part.startswith("experts") for part in target.split("."))


def _takes_expert_parameter(target: str) -> bool:
    """Whether PEFT's ``target_parameters`` matching (a parameter name equal to *target*, or ending in ``"." +
    target``) takes an Inkling 2 routed expert: ``w1``, ``experts.w1``, ``layers.3.mlp.experts.w1`` and so on."""
    *path, leaf = target.split(".")
    if leaf not in _EXPERT_PARAMETER_LEAVES or len(path) > len(_EXPERT_PARAMETER_PATH):
        return False
    tail = _EXPERT_PARAMETER_PATH[len(_EXPERT_PARAMETER_PATH) - len(path) :]
    return all(part.isdigit() if want is None else part == want for want, part in zip(tail, path))


def lora_expert_targets(peft_config: dict[str, Any]) -> list[str]:
    """The ``target_parameters`` and ``target_modules`` of *peft_config* that name the MoE experts."""
    parameters = [target for target in peft_config.get("target_parameters") or [] if isinstance(target, str)]
    modules = peft_config.get("target_modules") or []
    modules = [modules] if isinstance(modules, str) else [target for target in modules if isinstance(target, str)]
    return [target for target in parameters if _names_experts(target) or _takes_expert_parameter(target)] + [
        target for target in modules if _names_experts(target)
    ]


def check_expert_lora_servable(model_name: Any, peft_config: Any, *, location: str = "peft_config") -> None:
    """Refuse a sampler's LoRA on the experts of an Inkling 2 whose sampler serves them in 8 bits.

    An early refusal for the names in ``INKLING2_SERVED_QUANTIZATION``: the service's check of the model it
    serves is the authority, so any other name passes here."""
    precision = served_expert_precision(model_name)
    if precision is None or not isinstance(peft_config, dict):
        return
    expert_targets = lora_expert_targets(peft_config)
    if expert_targets:
        raise ValueError(
            f"{location} targets the experts of {model_name} ({expert_targets}), whose sampler serves its "
            f"experts in {precision}: vLLM cannot apply LoRA to {precision} experts, so the adapter would be "
            "trained and never sampled. Expert LoRA needs BF16-served experts; attention-only targets "
            "(target_modules) are accepted."
        )
