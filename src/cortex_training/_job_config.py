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

"""Build job configurations from the bundled model catalog or JSON files."""

from __future__ import annotations

import json
import logging
import os
from collections.abc import Mapping
from collections.abc import Sequence
from copy import deepcopy
from dataclasses import dataclass
from numbers import Integral
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)


def resolve_cortex_training_config_path(path: str, *, search_dirs: Sequence[Path] = ()) -> Path:
    """Resolve ``job_config=`` to an existing JSON file."""
    raw = Path(path).expanduser()
    candidates = [raw]
    if not raw.is_absolute():
        for directory in search_dirs:
            root = Path(directory)
            candidates.extend((root / raw, root / raw.name))
            if raw.suffix == "":
                candidates.append(root / f"{raw.name}.json")
    for candidate in candidates:
        if candidate.is_file():
            return candidate.resolve()
    raise FileNotFoundError(f"cortex_training config file not found: {path}")


def load_job_body(
    path: str,
    *,
    search_dirs: Sequence[Path] = (),
) -> dict[str, Any]:
    """Load a create-job JSON file as a dict."""
    resolved = resolve_cortex_training_config_path(path, search_dirs=search_dirs)
    try:
        parsed = json.loads(resolved.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"{resolved} is not valid JSON") from exc
    if not isinstance(parsed, dict):
        raise ValueError(f"{resolved} must be a JSON object")
    return deepcopy(parsed)


GIB_BYTES = 1024**3
ROUTER_REPLAY_DTYPE_BYTES = 1
ROUTER_REPLAY_WIDE_DTYPE_BYTES = 2
MAX_ROUTER_REPLAY_EXPERTS = 1 << (8 * ROUTER_REPLAY_WIDE_DTYPE_BYTES)


_EXPERT_COUNT_FIELDS = (
    "num_local_experts",
    "n_routed_experts",
    "num_experts",
    "moe_num_experts",
)


def _positive_int(name: str, value: Any) -> int:
    if isinstance(value, bool) or not isinstance(value, Integral):
        raise TypeError(f"{name} must be a positive integer, got {value!r}")
    result = int(value)
    if result <= 0:
        raise ValueError(f"{name} must be positive, got {value!r}")
    return result


@dataclass(frozen=True)
class MoEGeometry:
    """Per-layer routing geometry read from a model config."""

    num_moe_layers: int
    topk: int
    dtype_bytes: int = ROUTER_REPLAY_DTYPE_BYTES

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "num_moe_layers",
            _positive_int("num_moe_layers", self.num_moe_layers),
        )
        topk = _positive_int("topk", self.topk)
        if topk > MAX_ROUTER_REPLAY_EXPERTS:
            raise ValueError(
                f"topk ({topk}) must not exceed {MAX_ROUTER_REPLAY_EXPERTS}; "
                "router-replay expert IDs are stored as uint8 or uint16"
            )
        object.__setattr__(self, "topk", topk)
        dtype_bytes = _positive_int("dtype_bytes", self.dtype_bytes)
        if dtype_bytes not in {
            ROUTER_REPLAY_DTYPE_BYTES,
            ROUTER_REPLAY_WIDE_DTYPE_BYTES,
        }:
            raise ValueError(
                "dtype_bytes must match a supported router-replay capture width "
                f"({ROUTER_REPLAY_DTYPE_BYTES} or {ROUTER_REPLAY_WIDE_DTYPE_BYTES}), "
                f"got {dtype_bytes}"
            )
        object.__setattr__(self, "dtype_bytes", dtype_bytes)

    def entry_bytes(
        self,
        seq_len: int,
        *,
        dtype_bytes: int | None = None,
    ) -> int:
        """Return bytes in one full-sequence router-replay capture."""
        sequence_length = _positive_int("seq_len", seq_len)
        element_bytes = (
            self.dtype_bytes
            if dtype_bytes is None
            else _positive_int("dtype_bytes", dtype_bytes)
        )
        return sequence_length * self.num_moe_layers * self.topk * element_bytes


def _config_value(config: Any, key: str) -> Any:
    if isinstance(config, dict):
        return config.get(key)
    return getattr(config, key, None)


def _nested_config_items(config: Any, key: str) -> list[tuple[str, Any]]:
    if config is None:
        return []
    items = []
    value = _config_value(config, key)
    if value is not None:
        items.append((key, value))
    text_config = _config_value(config, "text_config")
    if text_config is not None:
        value = _config_value(text_config, key)
        if value is not None:
            items.append((f"text_config.{key}", value))
    return items


def _nested_config_value(config: Any, key: str) -> Any:
    items = _nested_config_items(config, key)
    if not items:
        return None
    first_value = items[0][1]
    if any(value != first_value for _, value in items[1:]):
        values = ", ".join(f"{name}={value!r}" for name, value in items)
        raise ValueError(f"Model config has conflicting {key} values: {values}")
    return first_value


def moe_geometry_from_config(
    config: Any,
    *,
    num_moe_layers_override: int | None = None,
    topk_override: int | None = None,
    num_experts_override: int | None = None,
) -> MoEGeometry:
    """Extract MoE routing geometry from an already-loaded model config."""
    num_layers = num_moe_layers_override
    topk = topk_override
    if num_layers is None:
        num_layers = _nested_config_value(config, "num_hidden_layers")
    if topk is None:
        topk = _nested_config_value(config, "num_experts_per_tok")
    if num_layers is None or topk is None:
        raise ValueError(
            "Model config is missing MoE routing geometry "
            f"(num_hidden_layers={num_layers!r}, num_experts_per_tok={topk!r}). "
            "Pass num_moe_layers_override and topk_override explicitly."
        )
    if config is None and num_experts_override is None:
        raise ValueError(
            "num_experts_override is required when explicit MoE layer and "
            "top-k overrides are used without a model config"
        )
    geometry = MoEGeometry(num_moe_layers=num_layers, topk=topk)
    expert_counts = {}
    for field_name in _EXPERT_COUNT_FIELDS:
        for qualified_name, expert_count in _nested_config_items(config, field_name):
            expert_counts[qualified_name] = expert_count
    if num_experts_override is not None:
        expert_counts["num_experts_override"] = num_experts_override
    if not expert_counts:
        raise ValueError(
            "Model config is missing a recognized expert count "
            f"({_EXPERT_COUNT_FIELDS!r}). Pass num_experts_override explicitly."
        )
    validated_expert_counts = {}
    for field_name, expert_count in expert_counts.items():
        validated_count = _positive_int(field_name, expert_count)
        validated_expert_counts[field_name] = validated_count
        if validated_count > MAX_ROUTER_REPLAY_EXPERTS:
            raise ValueError(
                f"{field_name} ({validated_count}) must not exceed "
                f"{MAX_ROUTER_REPLAY_EXPERTS}; router-replay expert IDs are "
                "stored as uint8 or uint16"
            )
        if geometry.topk > validated_count:
            raise ValueError(
                f"topk ({geometry.topk}) must not exceed {field_name} "
                f"({validated_count})"
            )
    if len(set(validated_expert_counts.values())) > 1:
        counts = ", ".join(
            f"{field_name}={expert_count}"
            for field_name, expert_count in validated_expert_counts.items()
        )
        raise ValueError(f"Model config has conflicting expert counts: {counts}")
    expert_count = next(iter(validated_expert_counts.values()))
    dtype_bytes = (
        ROUTER_REPLAY_DTYPE_BYTES
        if expert_count <= 1 << (8 * ROUTER_REPLAY_DTYPE_BYTES)
        else ROUTER_REPLAY_WIDE_DTYPE_BYTES
    )
    return MoEGeometry(
        num_moe_layers=geometry.num_moe_layers,
        topk=geometry.topk,
        dtype_bytes=dtype_bytes,
    )


def resolve_model_moe_geometry(
    model_name: str,
    *,
    num_moe_layers_override: int | None = None,
    topk_override: int | None = None,
    num_experts_override: int | None = None,
    trust_remote_code: bool = False,
) -> MoEGeometry:
    """Resolve MoE geometry from explicit overrides or a Hugging Face config."""
    if num_moe_layers_override is not None and topk_override is not None:
        return moe_geometry_from_config(
            None,
            num_moe_layers_override=num_moe_layers_override,
            topk_override=topk_override,
            num_experts_override=num_experts_override,
        )
    if not isinstance(model_name, str) or not model_name.strip():
        raise ValueError("model_name must be a non-empty string")
    if not isinstance(trust_remote_code, bool):
        raise TypeError(
            "trust_remote_code must be a boolean, " f"got {trust_remote_code!r}"
        )

    try:
        from transformers import AutoConfig
    except ImportError as exc:
        raise ImportError(
            "Resolving router-replay geometry from a model requires transformers. "
            "Install transformers or set both geometry overrides."
        ) from exc

    try:
        config = AutoConfig.from_pretrained(
            model_name,
            trust_remote_code=trust_remote_code,
        )
    except Exception as exc:
        raise ValueError(
            f"Could not load model config for {model_name!r}: {exc}. "
            "Set num_moe_layers_override and topk_override explicitly."
        ) from exc

    return moe_geometry_from_config(
        config,
        num_moe_layers_override=num_moe_layers_override,
        topk_override=topk_override,
        num_experts_override=num_experts_override,
    )


def derive_dp_size(
    *,
    training_gpus: int | None,
    sp_size: int | None,
) -> int:
    """Derive the training row-sharding degree as ``training_gpus // sp_size``."""
    sequence_parallel_size = 1 if sp_size is None else _positive_int("sp_size", sp_size)
    if training_gpus is None:
        return 1
    gpu_count = _positive_int("training_gpus", training_gpus)
    if gpu_count % sequence_parallel_size:
        raise ValueError("training_gpus must be divisible by sp_size")
    return gpu_count // sequence_parallel_size


def _sampling_replica_width(
    sampling_tensor_parallel_size: int | None,
    sampling_pipeline_parallel_size: int | None,
) -> int:
    tensor_parallel_size = (
        1
        if sampling_tensor_parallel_size is None
        else _positive_int(
            "sampling_tensor_parallel_size",
            sampling_tensor_parallel_size,
        )
    )
    pipeline_parallel_size = (
        1
        if sampling_pipeline_parallel_size is None
        else _positive_int(
            "sampling_pipeline_parallel_size",
            sampling_pipeline_parallel_size,
        )
    )
    return tensor_parallel_size * pipeline_parallel_size


def derive_num_sampling_workers(
    *,
    sampling_gpus: int | None,
    sampling_tensor_parallel_size: int | None,
    sampling_pipeline_parallel_size: int | None = None,
    override: int | None = None,
) -> int:
    """Derive a safe planning divisor from sampling replica topology."""
    replica_width = _sampling_replica_width(sampling_tensor_parallel_size, sampling_pipeline_parallel_size)
    if sampling_gpus is None:
        return 1 if override is None else _positive_int("override", override)
    gpu_count = _positive_int("sampling_gpus", sampling_gpus)
    if gpu_count % replica_width:
        raise ValueError(
            "sampling_gpus must be divisible by the product of "
            "sampling_tensor_parallel_size and sampling_pipeline_parallel_size"
        )
    replicas = gpu_count // replica_width
    if override is None:
        return replicas
    planning_workers = _positive_int("override", override)
    if planning_workers > replicas:
        raise ValueError(
            "override must not exceed the sampling replica count derived from "
            "sampling_gpus and tensor/pipeline parallelism "
            f"({planning_workers} > {replicas})"
        )
    return planning_workers


# Editable installs read the same catalog tree that wheel builds package.
CATALOG_DIR = Path(__file__).resolve().with_name("_catalog_data")
if not CATALOG_DIR.is_dir():
    CATALOG_DIR = Path(__file__).resolve().parents[2] / "model-catalog" / "models"

CATALOG_CONTEXTS = ("standard", "long")
CATALOG_HARDWARE = ("h200", "b200", "b300")


def model_slug(model_id: str) -> str:
    """Catalog folder of a model: the lowercased last segment of its model ID."""
    return model_id.rsplit("/", 1)[-1].lower()


def catalog_file_name(hardware: str, kind: str, lora: bool, variant: str | None = None) -> str:
    """``<hw>-<kind>-<lora|full>.json`` for a catalog job file, or ``<hw>-<kind>-<variant>-<lora|full>.json`` for a
    job of another part of the model (``variant`` ``"generator"``: its generation tower)."""
    mode = "lora" if lora else "full"
    return f"{hardware}-{kind}-{mode}.json" if variant is None else f"{hardware}-{kind}-{variant}-{mode}.json"


DEFAULT_ROUTER_REPLAY_TRAINING_CACHE_BYTES = 5 * GIB_BYTES
DEFAULT_ROUTER_REPLAY_SAMPLING_CACHE_BYTES = 20 * GIB_BYTES


def _catalog_models(catalog_dir: Path) -> list[str]:
    models = []
    for path in sorted(catalog_dir.glob("*/model.json")):
        try:
            models.append(str(json.loads(path.read_text(encoding="utf-8"))["model_id"]))
        except (OSError, ValueError, KeyError, TypeError):
            continue
    return models


def load_catalog_model(model: str, catalog_dir: str | os.PathLike | None = None) -> tuple[Path, dict[str, Any]]:
    """Return ``(model folder, model.json)`` for the exact model ID ``model``."""
    catalog = Path(catalog_dir) if catalog_dir is not None else CATALOG_DIR
    folder = catalog / model_slug(model)
    info_path = folder / "model.json"
    if not info_path.is_file():
        raise FileNotFoundError(
            f"{model!r} is not in the model catalog; it has: {', '.join(_catalog_models(catalog)) or 'no models'}"
        )
    info = json.loads(info_path.read_text(encoding="utf-8"))
    if info.get("model_id") != model:
        raise FileNotFoundError(
            f"{model!r} is not in the model catalog; did you mean {info.get('model_id')!r}? "
            "Pass the exact model ID."
        )
    return folder, info


class _CatalogJobUnavailable(FileNotFoundError):
    def __init__(self, message: str, folder: Path):
        super().__init__(message)
        self.folder = folder


def _catalog_job_file(
    model: str,
    folder: Path,
    context: str,
    hardware: str,
    kind: str,
    lora: bool,
    variant: str | None = None,
) -> Path:
    path = folder / context / catalog_file_name(hardware, kind, lora, variant)
    if not path.is_file():
        existing = sorted(found.relative_to(folder).as_posix() for found in folder.glob("*/*.json"))
        raise _CatalogJobUnavailable(
            f"{model} has no {context}/{path.name} in the model catalog; its files are: "
            f"{', '.join(existing) or 'none'}",
            folder,
        )
    return path


def _merge_mappings(base: Mapping[str, Any], override: Mapping[str, Any]) -> dict[str, Any]:
    merged = deepcopy(dict(base))
    for key, value in override.items():
        if value is None:
            merged.pop(key, None)
        elif isinstance(value, Mapping):
            current = merged.get(key)
            merged[key] = _merge_mappings(current if isinstance(current, Mapping) else {}, value)
        else:
            merged[key] = deepcopy(value)
    return merged


def _merge_sub_jobs(base: Any, override: Any) -> list[Any]:
    if not isinstance(override, list):
        raise ValueError("an override's sub_job_configs must be a list of sub-jobs, matched by job_type")
    merged = deepcopy(list(base or ()))
    seen: set[str] = set()
    for index, entry in enumerate(override):
        job_type = entry.get("job_type") if isinstance(entry, Mapping) else None
        if not isinstance(job_type, str):
            raise ValueError(f"override sub_job_configs[{index}] needs a job_type to match a sub-job")
        if job_type in seen:
            raise ValueError(f"override sub_job_configs lists job_type {job_type!r} twice")
        seen.add(job_type)
        matches = [i for i, sub_job in enumerate(merged) if isinstance(sub_job, Mapping) and sub_job.get("job_type") == job_type]
        present = sorted({str(sub_job.get("job_type")) for sub_job in merged if isinstance(sub_job, Mapping)})
        if not matches:
            raise ValueError(
                f"override sub_job_configs[{index}] has job_type {job_type!r}, which matches no sub-job "
                f"(the job has {present})"
            )
        if len(matches) > 1:
            raise ValueError(f"override job_type {job_type!r} matches {len(matches)} sub-jobs; it must match one")
        merged[matches[0]] = _merge_mappings(merged[matches[0]], entry)
    return merged


def merge_job_config(base: Mapping[str, Any], override: Mapping[str, Any]) -> dict[str, Any]:
    """Apply one override to a create-job body and return the result.

    - Dictionaries merge key by key, and ``None`` (JSON ``null``) removes a key.
    - ``sub_job_configs`` entries are matched by ``job_type`` and merged, so an
      override can change one sub-job without restating the others. An entry
      whose ``job_type`` repeats, or matches no sub-job, raises ``ValueError``.
    - All other lists are replaced whole.

    Neither argument is modified.
    """
    if not isinstance(override, Mapping):
        raise ValueError("an override must be a JSON object")
    merged = _merge_mappings(base, {key: value for key, value in override.items() if key != "sub_job_configs"})
    if "sub_job_configs" in override:
        if override["sub_job_configs"] is None:
            merged.pop("sub_job_configs", None)
        else:
            merged["sub_job_configs"] = _merge_sub_jobs(base.get("sub_job_configs"), override["sub_job_configs"])
    return merged


def _strip_comments(value: Any) -> Any:
    """Return ``value`` with every ``"_comment"`` key dropped, at any depth.

    ``overrides.json`` is merged into the job body, and JSON has no comments, so
    a reserved ``"_comment"`` key (a free-text string or list of strings) carries
    a human note that must never reach the built job. It is dropped, not merged;
    it may sit at the top level or inside a ``sub_job_configs`` entry. Returns a
    new structure, so the caller's override dict is left unchanged.
    """
    if isinstance(value, Mapping):
        return {key: _strip_comments(item) for key, item in value.items() if key != "_comment"}
    if isinstance(value, list):
        return [_strip_comments(item) for item in value]
    return value


def _load_override(source: str | os.PathLike | Mapping[str, Any]) -> Mapping[str, Any]:
    if isinstance(source, Mapping):
        return _strip_comments(source)
    path = Path(source).expanduser()
    try:
        parsed = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError as exc:
        raise FileNotFoundError(f"override file not found: {path}") from exc
    except json.JSONDecodeError as exc:
        raise ValueError(f"override {path} is not valid JSON: {exc}") from exc
    if not isinstance(parsed, dict):
        raise ValueError(f"override {path} must be a JSON object")
    return _strip_comments(parsed)


def _only_sub_job(body: Mapping[str, Any], job_type: str, label: str) -> dict[str, Any]:
    sub_jobs = body.get("sub_job_configs")
    if (
        not isinstance(sub_jobs, list)
        or len(sub_jobs) != 1
        or not isinstance(sub_jobs[0], dict)
        or sub_jobs[0].get("job_type") != job_type
    ):
        raise ValueError(f"{label} must hold exactly one {job_type} sub-job to build an RL job")
    return sub_jobs[0]


def _combine_rl_job(
    training_body: Mapping[str, Any],
    inference_body: Mapping[str, Any],
    *,
    training_label: str,
    inference_label: str,
) -> dict[str, Any]:
    training_sub = _only_sub_job(training_body, "training", training_label)
    sampling_sub = _only_sub_job(inference_body, "sampling", inference_label)
    training_hardware = str(training_body.get("hardware") or "H200").upper()
    inference_hardware = str(inference_body.get("hardware") or "H200").upper()
    if training_hardware != inference_hardware:
        raise ValueError(
            "hardware is set once per job, so both RL sub-jobs need the same hardware: "
            f"{training_label} is {training_hardware} but {inference_label} is {inference_hardware}"
        )
    combined = deepcopy(dict(training_body))
    for key, value in inference_body.items():
        if key in ("sub_job_configs", "hardware"):
            continue
        if key in combined and combined[key] != value:
            raise ValueError(f"{training_label} and {inference_label} disagree on {key}")
        combined.setdefault(key, deepcopy(value))
    if "hardware" in training_body or "hardware" in inference_body:
        combined["hardware"] = training_body.get("hardware") or inference_body.get("hardware")
    combined["sub_job_configs"] = [deepcopy(training_sub), deepcopy(sampling_sub)]
    return combined


def _sub_job_config(body: Mapping[str, Any], job_type: str, config_key: str) -> dict[str, Any]:
    for sub_job in body.get("sub_job_configs") or ():
        if isinstance(sub_job, dict) and sub_job.get("job_type") == job_type:
            config = sub_job.get(config_key)
            if not isinstance(config, dict):
                raise ValueError(f"the {job_type} sub-job needs a {config_key} object")
            return config
    raise ValueError(f"the job has no {job_type} sub-job")


def moe_geometry_from_catalog(info: Mapping[str, Any]) -> MoEGeometry:
    """Router-replay geometry from a model.json ``moe`` entry."""
    moe = info.get("moe")
    if info.get("architecture") != "moe" or not isinstance(moe, Mapping):
        raise ValueError(
            f"router replay needs an MoE model; the catalog lists {info.get('model_id')!r} as "
            f"{info.get('architecture')!r} with no moe geometry"
        )
    return moe_geometry_from_config(
        None,
        num_moe_layers_override=moe.get("num_moe_layers"),
        topk_override=moe.get("topk"),
        num_experts_override=moe.get("num_experts"),
    )


def _apply_router_replay_defaults(
    body: dict[str, Any],
    *,
    geometry,
) -> None:
    training = _sub_job_config(body, "training", "training_config")
    sampling = _sub_job_config(body, "sampling", "inference_config")
    settings = {"training": training.get("router_replay"), "sampling": sampling.get("router_replay")}
    for name, value in settings.items():
        if value is not None and not isinstance(value, Mapping):
            raise ValueError(f"the {name} sub-job's router_replay must be an object, got {value!r}")
    # enabled is set once per job: router replay runs (or not) across both sub-jobs
    # together. enabled:false on either sub-job turns it off; a pair that sets one
    # side true and the other false is contradictory and is rejected, rather than
    # silently leaving the true side on while the runner treats the job as replaying.
    explicit = {
        name: value["enabled"]
        for name, value in settings.items()
        if isinstance(value, Mapping) and "enabled" in value
    }
    if any(enabled is False for enabled in explicit.values()) and any(
        enabled is True for enabled in explicit.values()
    ):
        raise ValueError(
            "router replay is enabled on one sub-job and disabled on the other; set the same "
            "enabled value on both sub-jobs (enabled:false on either turns router replay off)"
        )
    if any(enabled is False for enabled in explicit.values()):
        logger.info("router replay is turned off by an override; leaving router_replay unset")
        return
    # Only an MoE model has routing to replay, so resolve its geometry even when
    # the overrides set both caps; a dense model raises here.
    geometry()
    # The caps are fixed, not planned, but router replay still runs per worker, so
    # an MoE RL job needs a valid training and sampling topology; validate the same
    # divisibility the planner used to enforce.
    derive_dp_size(training_gpus=training.get("n_gpus"), sp_size=training.get("sp_size"))
    vllm_config = sampling.get("vllm_config") or {}
    derive_num_sampling_workers(
        sampling_gpus=sampling.get("n_gpus"),
        sampling_tensor_parallel_size=vllm_config.get("tensor_parallel_size"),
        sampling_pipeline_parallel_size=vllm_config.get("pipeline_parallel_size"),
    )
    training_replay = dict(settings["training"] or {})
    sampling_replay = dict(settings["sampling"] or {})
    # A sampling sub-job's router_replay carries no mode -- the service rejects a
    # non-strict sampling mode -- so an override that sets one is rejected here
    # rather than passing a dry-run and failing on real submit. A training-side
    # mode (strict, best_effort) is still honored below.
    if "mode" in sampling_replay:
        raise ValueError(
            f"the sampling sub-job's router_replay must not set a mode (got {sampling_replay['mode']!r}); "
            "mode applies only to the training sub-job"
        )
    training_replay.setdefault("enabled", True)
    training_replay.setdefault("mode", "strict")
    sampling_replay.setdefault("enabled", True)
    # Fixed default caps; an explicit max_cache_bytes in an override still wins.
    training_replay.setdefault("max_cache_bytes", DEFAULT_ROUTER_REPLAY_TRAINING_CACHE_BYTES)
    sampling_replay.setdefault("max_cache_bytes", DEFAULT_ROUTER_REPLAY_SAMPLING_CACHE_BYTES)
    training["router_replay"] = training_replay
    sampling["router_replay"] = sampling_replay


def _router_replay_enabled(body: Mapping[str, Any]) -> bool:
    """Whether a sub-job of ``body`` turns router replay on (the service default is off)."""
    for sub_job in body.get("sub_job_configs") or ():
        for key in ("training_config", "inference_config"):
            config = sub_job.get(key) if isinstance(sub_job, Mapping) else None
            replay = config.get("router_replay") if isinstance(config, Mapping) else None
            if isinstance(replay, Mapping) and replay.get("enabled"):
                return True
    return False


def _rl_model_name(body: Mapping[str, Any]) -> str:
    """The model an RL job trains and samples; both sub-jobs must name it."""
    names: dict[str, Any] = {}
    for sub_job in body.get("sub_job_configs") or ():
        if isinstance(sub_job, Mapping) and sub_job.get("job_type") in ("training", "sampling"):
            names.setdefault(sub_job["job_type"], sub_job.get("model_name"))
    training, sampling = names.get("training"), names.get("sampling")
    if not isinstance(training, str) or not training:
        raise ValueError("the RL job's training sub-job needs a model_name")
    if training != sampling:
        raise ValueError(
            "an RL job's training and sampling sub-jobs must name the same model; the job has training "
            f"{training!r} and sampling {sampling!r}"
        )
    return training


def _check_rl_windows(body: Mapping[str, Any]) -> None:
    """Reject an RL job whose sampling window exceeds its training window.

    The runner collates each rollout at the training ``max_seq_len``, so a
    sampling window above it admits a rollout that overflows training and fails
    at collation after GPUs are allocated and generation has run. A sampling
    window at or below the training window is safe -- the sampler just caps
    shorter -- so only sampling > training is rejected.
    """
    windows: dict[str, Any] = {}
    for sub_job in body.get("sub_job_configs") or ():
        if not isinstance(sub_job, Mapping):
            continue
        config_key = {"training": "training_config", "sampling": "inference_config"}.get(sub_job.get("job_type"))
        config = sub_job.get(config_key) if config_key else None
        if isinstance(config, Mapping):
            windows[sub_job["job_type"]] = config.get("max_seq_len")
    training, sampling = windows.get("training"), windows.get("sampling")
    if (
        isinstance(training, int)
        and not isinstance(training, bool)
        and isinstance(sampling, int)
        and not isinstance(sampling, bool)
        and sampling > training
    ):
        raise ValueError(
            f"the RL job's sampling max_seq_len {sampling} exceeds its training max_seq_len {training}; "
            "the rollout is collated at the training window, so a larger sampling window overflows it. "
            "Lower the sampling max_seq_len to at most the training window."
        )


def _catalog_architecture(model_name: str, catalog_dir: str | os.PathLike | None) -> str | None:
    try:
        _, info = load_catalog_model(model_name, catalog_dir)
    except FileNotFoundError:
        return None
    return info.get("architecture")


def _model_geometry(model_name: str, catalog_dir: str | os.PathLike | None) -> MoEGeometry:
    """Router-replay geometry for a model: its model.json, or its model config when the catalog lacks it."""
    try:
        _, info = load_catalog_model(model_name, catalog_dir)
    except FileNotFoundError:
        return resolve_model_moe_geometry(model_name)
    return moe_geometry_from_catalog(info)


def make_config(
    model: str | None = None,
    context: str | None = None,
    *,
    hardware: str | None = None,
    lora: bool = False,
    inference: bool = False,
    rl: bool = False,
    training_config: str | os.PathLike | None = None,
    inference_config: str | os.PathLike | None = None,
    overrides: Sequence[str | os.PathLike | Mapping[str, Any]] = (),
    router_replay: bool | None = None,
    rollout_batch_size: int | None = None,
    catalog_dir: str | os.PathLike | None = None,
    variant: str | None = None,
) -> dict[str, Any]:
    """Build a create-job body from the model catalog or from explicit files.

    Pick catalog files with ``model`` (the exact model ID), ``context``
    (``standard`` or ``long``), ``hardware`` (``h200``, the server default,
    ``b200`` or ``b300``) and ``lora``, which select
    ``model-catalog/models/<slug>/<context>/<hw>-training-{lora,full}.json`` and
    ``<hw>-inference-{lora,full}.json``. Or pass explicit ``training_config``
    and ``inference_config`` paths instead. ``variant`` (``"generator"``)
    selects ``<hw>-<kind>-<variant>-{lora,full}.json`` instead, the files of
    another part of the model (its generation tower); ``None`` keeps the
    default files.

    It returns the training job by default, the inference job with
    ``inference=True``, and with ``rl=True`` one job holding the training and
    sampling sub-jobs unchanged. Both RL sub-jobs must name the same hardware.
    A combination the catalog lacks raises ``FileNotFoundError`` naming the
    files that exist.

    ``overrides`` are JSON files or dicts applied in order with
    :func:`merge_job_config`. An RL job whose sub-jobs then name different
    models raises ``ValueError``. Afterwards, for ``rl=True`` on an MoE model
    (the final job's model has ``architecture`` ``moe`` in model.json, or
    ``router_replay=True`` with explicit paths), router replay is filled in on
    both sub-jobs: the training sub-job gets ``{"enabled": true, "mode":
    "strict", "max_cache_bytes": 5 GiB}`` and the sampling sub-job
    ``{"enabled": true, "max_cache_bytes": 20 GiB}``. Those caps are the fixed
    defaults :data:`DEFAULT_ROUTER_REPLAY_TRAINING_CACHE_BYTES` and
    :data:`DEFAULT_ROUTER_REPLAY_SAMPLING_CACHE_BYTES`, not derived from the
    rollout batch; :func:`plan_router_replay_caps` and the ``plan_*_cache_bytes``
    functions stay for sizing a cap by hand. Only keys the overrides did not set
    are filled in, and ``"router_replay": {"enabled": false}`` in an override
    turns it off. Nothing else is added. Router replay needs an MoE model: with
    ``router_replay=True`` the model's geometry is resolved even when the
    overrides set both caps, so a dense model raises ``ValueError``, and so does
    an override that turns router replay on for a model the catalog lists as
    dense. ``rollout_batch_size`` is accepted for backward compatibility but no
    longer sizes the fixed caps.
    """
    if inference and rl:
        raise ValueError("pass inference=True or rl=True, not both")
    if isinstance(overrides, (str, os.PathLike, Mapping)):
        raise TypeError("overrides must be a list of JSON files or dicts")
    if not rl and (router_replay is not None or rollout_batch_size is not None):
        raise ValueError("router_replay and rollout_batch_size only apply with rl=True")
    if rollout_batch_size is not None and (
        isinstance(rollout_batch_size, bool) or not isinstance(rollout_batch_size, int) or rollout_batch_size <= 0
    ):
        raise ValueError(f"rollout_batch_size must be a positive integer, got {rollout_batch_size!r}")

    explicit = training_config is not None or inference_config is not None
    info: dict[str, Any] | None = None
    if explicit:
        if model is not None or context is not None or hardware is not None or lora or variant is not None:
            raise ValueError(
                "pick catalog files with model, context, hardware and lora, or pass "
                "training_config and inference_config paths, not both"
            )
        if rl and (training_config is None or inference_config is None):
            raise ValueError("rl=True needs both training_config and inference_config")
        if inference and (inference_config is None or training_config is not None):
            raise ValueError("inference=True takes inference_config only")
        if not rl and not inference and (training_config is None or inference_config is not None):
            raise ValueError("the training job takes training_config only; add rl=True to use inference_config")
        training_body = load_job_body(str(training_config)) if training_config is not None else None
        inference_body = load_job_body(str(inference_config)) if inference_config is not None else None
        training_label, inference_label = str(training_config), str(inference_config)
    else:
        if model is None or context is None:
            raise ValueError("make_config needs a model and a context, or training_config and inference_config paths")
        if context not in CATALOG_CONTEXTS:
            raise ValueError(f"context must be one of {list(CATALOG_CONTEXTS)}, got {context!r}")
        hardware = (hardware or "h200").lower()
        if hardware not in CATALOG_HARDWARE:
            raise ValueError(f"hardware must be one of {list(CATALOG_HARDWARE)}, got {hardware!r}")
        folder, info = load_catalog_model(model, catalog_dir)
        training_body = inference_body = None
        if not inference:
            path = _catalog_job_file(model, folder, context, hardware, "training", lora, variant)
            training_body = load_job_body(str(path))
            training_label = path.relative_to(folder.parent).as_posix()
        if inference or rl:
            path = _catalog_job_file(model, folder, context, hardware, "inference", lora, variant)
            inference_body = load_job_body(str(path))
            inference_label = path.relative_to(folder.parent).as_posix()

    if rl:
        body = _combine_rl_job(
            training_body,
            inference_body,
            training_label=training_label,
            inference_label=inference_label,
        )
    else:
        body = inference_body if inference else training_body
    for source in overrides:
        body = merge_job_config(body, _load_override(source))

    if rl:
        # Plan for the model the final job names, which an override may have changed.
        model_name = _rl_model_name(body)
        _check_rl_windows(body)

        def geometry() -> MoEGeometry:
            return _model_geometry(model_name, catalog_dir)

        if router_replay is None:
            plan_replay = info is not None and _catalog_architecture(model_name, catalog_dir) == "moe"
        else:
            plan_replay = router_replay
        if plan_replay:
            _apply_router_replay_defaults(body, geometry=geometry)
        elif _router_replay_enabled(body) and _catalog_architecture(model_name, catalog_dir) is not None:
            # An override turned router replay on; a dense catalog model raises.
            geometry()
    return body


def make_catalog_config(
    model: str, context: str, hardware: str | None, job_type: str, *, replicas: int | None = None
) -> dict[str, Any]:
    """Build a CLI job and report available flag combinations if it is absent."""
    try:
        body = make_config(model, context, hardware=hardware, inference=job_type == "sampling", rl=job_type == "rl")
    except _CatalogJobUnavailable as exc:
        kinds = {"sampling": ("inference",), "training": ("training",), "rl": ("training", "inference")}[job_type]
        available = [
            f"--context {tier} --hardware {gpu}"
            for tier in CATALOG_CONTEXTS
            for gpu in CATALOG_HARDWARE
            if all((exc.folder / tier / catalog_file_name(gpu, kind, lora=False)).is_file() for kind in kinds)
        ]
        requested = f"--context {context} --hardware {hardware or 'h200'}"
        choices = ", ".join(available) or "none"
        raise ValueError(f"{model} has no {job_type} job for {requested}. Available options: {choices}.") from None
    if replicas is not None:
        sampling = _sub_job_config(body, "sampling", "inference_config")
        vllm_config = sampling.get("vllm_config") or {}
        sampling["n_gpus"] = replicas * _sampling_replica_width(
            vllm_config.get("tensor_parallel_size"), vllm_config.get("pipeline_parallel_size")
        )
    return body
