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

"""Model deployment spec and constants for ``cortex-training model-deployment``.

Spec keys, job fields and statuses, deployment statuses, and the keys of the
metadata the client returns, in one place. The client imports this module, so
it must not import the client at module level. See
``docs/reference/rest-api.md`` section 14.
"""

from __future__ import annotations

import copy
import re
from dataclasses import dataclass, field
from typing import Any

from cortex_training import model_registry as _registry
from cortex_training._job_config import _sampling_replica_width

__all__ = [
    "ModelDeploymentSpec",
]

# The default deployment class. EVALUATION serves any source; PRODUCTION serves
# a registered Model Registry version (register a checkpoint first).
MODEL_DEPLOYMENT_CLASS = "EVALUATION"
PRODUCTION_DEPLOYMENT_CLASS = "PRODUCTION"
MODEL_DEPLOYMENT_CLASSES = (MODEL_DEPLOYMENT_CLASS, PRODUCTION_DEPLOYMENT_CLASS)
# Public deployment IDs are sf-ct-<backing job UUID>.
MODEL_DEPLOYMENT_ID_PREFIX = "sf-ct-"
# Allowed GPUs per replica (tensor x pipeline parallel size). This copies a
# server hardware-placement rule so a bad GPU shape fails in the CLI; update it
# together with the server. Which models are supported, and the GPUs each
# needs, is left to the server.
MODEL_DEPLOYMENT_GPU_WIDTHS = frozenset({1, 2, 4, 8})
# Duplicated from ``client.Hardware``, which this module cannot import (the
# client imports it); a test keeps the two copies from drifting apart.
MODEL_DEPLOYMENT_GPU_TYPES = ("H200", "B200", "B300")

# Keys of the customer deployment spec (the JSON passed to ``create``).
SPEC_DEPLOYMENT = "deployment"
SPEC_SOURCE = "source"
SPEC_INFERENCE = "inference"
SPEC_DEBUG = "debug"
# Keys inside spec.deployment: the deployment's class and capacity.
DEPLOYMENT_CLASS = "class"
DEPLOYMENT_MIN_REPLICAS = "min_replicas"
DEPLOYMENT_GPUS_PER_REPLICA = "gpus_per_replica"
DEPLOYMENT_GPU_TYPE = "gpu_type"
# The name of a PRODUCTION deployment (its MODEL DEPLOYMENT record), which
# every PRODUCTION deployment needs. The server takes only an unquoted SQL
# identifier of at most 255 characters; this copies that rule so a bad name
# fails before any request is sent.
DEPLOYMENT_NAME = "name"
DEPLOYMENT_NAME_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_$]*")
MAX_DEPLOYMENT_NAME_LENGTH = 255
# Keys inside spec.source, and its four source types. A checkpoint source names
# no model: the server already knows the source job's model, so the client
# reads it. A registry_model source names a registered Model Registry version
# by model ([[database.]schema.]name) and version; the server reads its base
# model from the version. An external source names weights imported from a
# stage and the base model they were trained from.
SOURCE_TYPE = "type"
SOURCE_MODEL = "model"
SOURCE_VERSION = "version"
SOURCE_JOB_ID = "job_id"
SOURCE_CHECKPOINT_ID = "checkpoint_id"
SOURCE_STAGE_PATH = "stage_path"
SOURCE_TYPE_BASE_MODEL = "base_model"
SOURCE_TYPE_CHECKPOINT = "checkpoint"
SOURCE_TYPE_REGISTRY_MODEL = "registry_model"
SOURCE_TYPE_EXTERNAL = "external"
SOURCE_TYPES = (
    SOURCE_TYPE_BASE_MODEL,
    SOURCE_TYPE_CHECKPOINT,
    SOURCE_TYPE_REGISTRY_MODEL,
    SOURCE_TYPE_EXTERNAL,
)
# Keys inside spec.inference.
INFERENCE_MAX_SEQ_LEN = "max_seq_len"
# Optional engine options, sent in the deployment's vllm_config.
INFERENCE_VLLM_CONFIG = "vllm_config"
# Keys of the sampling sub-job the server stores for a deployment.
WIRE_INFERENCE_CONFIG = "inference_config"
WIRE_NUM_REPLICAS = "num_replicas"
WIRE_N_GPUS = "n_gpus"
WIRE_VLLM_CONFIG = "vllm_config"
WIRE_TENSOR_PARALLEL_SIZE = "tensor_parallel_size"
WIRE_PIPELINE_PARALLEL_SIZE = "pipeline_parallel_size"
WIRE_MAX_MODEL_LEN = "max_model_len"
# Engine environment variables, an object of strings.
VLLM_CONFIG_EXTRA_ENV = "extra_env"
WIRE_SOURCE_CHECKPOINT_INFO = "source_checkpoint_info"
WIRE_SOURCE_JOB_ID = "source_job_id"
# Set by the server on a deployment that serves a registered Model Registry
# version: the version's folders (not its name).
WIRE_MODEL_REGISTRY = "model_registry"
# ``POST /deployments`` source keys: a registry_model source's version, and a
# checkpoint source's job and checkpoint.
WIRE_REGISTRY_MODEL = "registry_model"
WIRE_CHECKPOINT = "checkpoint"
WIRE_REGISTRY_MODEL_NAME = "name"
WIRE_REGISTRY_MODEL_VERSION = "version"
WIRE_CHECKPOINT_ID = "checkpoint_id"
WIRE_DEPLOYMENT_CLASS = "deployment_class"
WIRE_MAX_SEQ_LEN = "max_seq_len"
# Customer-facing deployment statuses.
DEPLOYMENT_STATUS_PENDING = "PENDING"
DEPLOYMENT_STATUS_INITIALIZING = "INITIALIZING"
DEPLOYMENT_STATUS_READY = "READY"
DEPLOYMENT_STATUS_FAILED = "FAILED"
DEPLOYMENT_STATUS_DROPPING = "DROPPING"
DEPLOYMENT_STATUS_DROPPED = "DROPPED"
DEPLOYMENT_STATUS_TERMINATED = "TERMINATED"
DEPLOYMENT_STATUS_UNKNOWN = "UNKNOWN"
DEPLOYMENT_STATUSES = (
    DEPLOYMENT_STATUS_PENDING,
    DEPLOYMENT_STATUS_INITIALIZING,
    DEPLOYMENT_STATUS_READY,
    DEPLOYMENT_STATUS_FAILED,
    DEPLOYMENT_STATUS_DROPPING,
    DEPLOYMENT_STATUS_DROPPED,
    DEPLOYMENT_STATUS_TERMINATED,
    DEPLOYMENT_STATUS_UNKNOWN,
)
# Statuses in which the deployment no longer serves, so no base_url is shown.
DEPLOYMENT_STATUSES_WITHOUT_ENDPOINT = frozenset(
    {
        DEPLOYMENT_STATUS_FAILED,
        DEPLOYMENT_STATUS_DROPPING,
        DEPLOYMENT_STATUS_DROPPED,
        DEPLOYMENT_STATUS_TERMINATED,
    }
)
# Fields read from a job response.
JOB_FIELD_JOB_ID = "job_id"
JOB_FIELD_HARDWARE = "hardware"
JOB_FIELD_STATUS = "status"
# ``reason`` is a stable token (e.g. ``sub_job_failed``) and
# ``reason_details`` an optional display sentence about it; only the token is
# meant to be matched on.
JOB_FIELD_REASON = "reason"
JOB_FIELD_REASON_DETAILS = "reason_details"
JOB_FIELD_CREATED_AT = "created_at"
JOB_FIELD_OWNER_ROLE = "owner_role"
JOB_FIELD_SUBMITTED_BY = "submitted_by"
# The server's reason for a job cancelled through the API, i.e. a drop. The
# DROPPING / DROPPED status already says this, so it is not repeated as
# status_reason.
JOB_REASON_CANCELLED_BY_CLIENT = "cancelled_by_client"
# Keys of the deployment metadata this client returns. ``deployment`` holds
# whatever identifies the deployment; today that is its sf-ct-<UUID> ID.
OUT_DEPLOYMENT = "deployment"
OUT_DEPLOYMENT_CLASS = "deployment_class"
OUT_MAX_SEQ_LEN = "max_seq_len"
OUT_GPUS_PER_REPLICA = "gpus_per_replica"
OUT_GPU_TYPE = "gpu_type"
OUT_STATUS = "status"
OUT_STATUS_REASON = "status_reason"
OUT_STATUS_DETAILS = "status_details"
OUT_MODEL_SOURCE = "model_source"
OUT_REPLICAS = "replicas"
OUT_CREATED_AT = "created_at"
OUT_OWNER_ROLE = "owner_role"
OUT_CREATOR = "creator"
OUT_FAILURE = "failure"
OUT_FAILURE_CODE = "code"
OUT_FAILURE_MESSAGE = "message"
OUT_BASE_URL = "base_url"
# A PRODUCTION deployment is called through an AI Gateway, not base_url's
# schema route: ``model`` is its fully qualified name, and ``note`` says how to
# find the gateway's address, which the client cannot know.
OUT_MODEL = "model"
OUT_NOTE = "note"
OUT_NAME = "name"
OUT_DROPPED = "dropped"
OUT_LOGS = "logs"
OUT_METRICS = "metrics"
# Extra keys ``describe`` adds: the scope it was read from, and the deployment's
# configuration grouped under ``spec`` (a read view, not a create input).
OUT_DATABASE = "database"
OUT_SCHEMA = "schema"
OUT_SPEC = "spec"
# Job statuses, in the short form ``CortexTrainingClient._normalize_job_status``
# returns (``JOB_STATE_RUNNING`` -> ``running``).
JOB_STATUS_PENDING = "pending"
JOB_STATUS_PLACING = "placing"
JOB_STATUS_INITIALIZING = "initializing"
JOB_STATUS_RUNNING = "running"
JOB_STATUS_FAILED = "failed"
JOB_STATUS_CANCELLING = "cancelling"
JOB_STATUS_CANCELLED = "cancelled"
JOB_STATUS_DONE = "done"
JOB_STATUS_TERMINATED = "terminated"
# How each job status is shown for a deployment. A job moves to running only
# once all its sub-jobs are ready, so running is READY.
JOB_STATUS_TO_DEPLOYMENT_STATUS = {
    JOB_STATUS_PENDING: DEPLOYMENT_STATUS_PENDING,
    JOB_STATUS_PLACING: DEPLOYMENT_STATUS_INITIALIZING,
    JOB_STATUS_INITIALIZING: DEPLOYMENT_STATUS_INITIALIZING,
    JOB_STATUS_RUNNING: DEPLOYMENT_STATUS_READY,
    JOB_STATUS_FAILED: DEPLOYMENT_STATUS_FAILED,
    JOB_STATUS_CANCELLING: DEPLOYMENT_STATUS_DROPPING,
    JOB_STATUS_CANCELLED: DEPLOYMENT_STATUS_DROPPED,
    JOB_STATUS_DONE: DEPLOYMENT_STATUS_DROPPED,
    JOB_STATUS_TERMINATED: DEPLOYMENT_STATUS_TERMINATED,
}


def _strict_object(
    value: Any,
    *,
    location: str,
    required: set[str],
    allowed: set[str] | None = None,
) -> dict[str, Any]:
    """Require ``value`` to be an object with every ``required`` key.

    Keys outside ``allowed`` (default: ``required``) are rejected.

    Returns:
        `value`.

    Raises:
        ValueError: If `value` is not an object, or has missing or unsupported keys.
    """
    if not isinstance(value, dict):
        raise ValueError(f"{location} must be an object")
    allowed = allowed or required
    # Report unknown keys alongside missing ones, so a typo such as
    # "min_replica" names the mistyped key, not only the one it replaced.
    problems = []
    unknown = sorted(value.keys() - allowed)
    if unknown:
        problems.append(f"contains unsupported field(s): {', '.join(unknown)}")
    missing = sorted(required - value.keys())
    if missing:
        problems.append(f"is missing required field(s): {', '.join(missing)}")
    if problems:
        raise ValueError(f"{location} {' and '.join(problems)}")
    return value


@dataclass(frozen=True)
class ModelDeploymentSpec:
    """The validated settings of a model deployment.

    Use `ModelDeploymentSpec.from_dict` to build one from the JSON form, which has `deployment`,
    `source`, and `inference` fields. Pass it to `CortexTrainingClient.create_model_deployment`.

    Attributes:
        model_name: The base model to serve. `None` for a checkpoint source until the deployment
            is created. A registered source also leaves this as `None`.
        min_replicas: The number of replicas.
        gpus_per_replica: The number of GPUs in each replica: 1, 2, 4, or 8.
        max_seq_len: The maximum sequence length that the deployment serves.
        source_type: `"base_model"`, `"checkpoint"`, `"registry_model"`, or `"external"`.
        gpu_type: The GPU type: `"H200"`, `"B200"`, or `"B300"`.
        source_job_id: For a checkpoint source, the job that the checkpoint belongs to.
        checkpoint_id: For a checkpoint source, the checkpoint to serve. It must be a completed
            `weights-only` checkpoint.
        deployment_class: The deployment class: `"EVALUATION"` or `"PRODUCTION"`.
        registry_model: For a registered source, the model name, optionally qualified
            with its schema and database.
        registry_version: For a registered source, the model version name.
        deployment_name: The name of a PRODUCTION deployment. `None` for an EVALUATION
            deployment.
        stage_path: For an external source, the stage folder that holds the weights.
        vllm_config: Engine options sent with the deployment, or `None`. When it sets
            `tensor_parallel_size` or `pipeline_parallel_size`, their product (the other 1
            if unset) is `gpus_per_replica`; its `max_model_len`, if set, is `max_seq_len`.
            Its `extra_env`, if set, holds engine environment variables: an object of string
            values whose names are non-empty and can't contain `=` or NUL, and whose values
            can't contain NUL. Don't put secrets in `extra_env`:
            `CortexTrainingClient.describe_model_deployment` shows it as stored. The full
            rules are in the deployment spec reference:
            https://github.com/snowflakedb/cortex-training/blob/main/docs/reference/rest-api.md#142-deployment-spec
        debug: Internal directives sent as the request's `debug`, or `None`. The server
            refuses them unless they're enabled for the account.
    """

    # None for a checkpoint source until create reads it from the source job.
    model_name: str | None
    min_replicas: int
    gpus_per_replica: int
    max_seq_len: int
    source_type: str
    gpu_type: str = "H200"
    source_job_id: str | None = None
    checkpoint_id: str | None = None
    deployment_class: str = MODEL_DEPLOYMENT_CLASS
    # A registry_model source's model ([[database.]schema.]name) and version.
    registry_model: str | None = None
    registry_version: str | None = None
    # A PRODUCTION deployment's name; None for EVALUATION.
    deployment_name: str | None = None
    # An external source's stage folder.
    stage_path: str | None = None
    vllm_config: dict[str, Any] | None = field(default=None, hash=False)
    debug: dict[str, dict[str, str]] | None = field(default=None, hash=False)

    @classmethod
    def from_dict(cls, value: Any) -> "ModelDeploymentSpec":
        """Check a deployment spec and return it as a `ModelDeploymentSpec`.

        Args:
            value: The spec, as a dictionary with `deployment`, `source`, and `inference` fields:

                ```json
                {
                  "deployment": {"class": "EVALUATION", "min_replicas": 1, "gpus_per_replica": 1,
                                 "gpu_type": "H200"},
                  "source": {"type": "base_model", "model": "Qwen/Qwen3-1.7B"},
                  "inference": {"max_seq_len": 8192}
                }
                ```

                `deployment.gpu_type` is `H200`, `B200`, or `B300`, and case doesn't matter.
                `deployment.gpus_per_replica` is 1, 2, 4, or 8. `min_replicas` times
                `gpus_per_replica` must be at most 8 or a multiple of 8. A `source` of type
                `checkpoint` has `job_id` and `checkpoint_id` instead of `model`, and the
                checkpoint must be a completed `weights-only` checkpoint. A `registry_model`
                source has `model` and `version`. An `external` source has `model`, the base
                model the weights were trained from, and `stage_path`, the stage folder that
                holds them. PRODUCTION needs a registered source and a `deployment.name`.
                The name is a letter or underscore, then letters, digits, underscores, or
                `$`, at most 255 characters, with no quotes. `inference.vllm_config` holds
                engine options. If it sets `tensor_parallel_size` or `pipeline_parallel_size`,
                their product (the other 1 if unset) must equal `gpus_per_replica`; if it sets
                neither, `tensor_parallel_size` is `gpus_per_replica`. Its `max_model_len`, if
                set, must equal `max_seq_len`. Its `extra_env`, if set, must be an object of
                string values whose names are non-empty and can't contain `=` or NUL, and
                whose values can't contain NUL. Don't put secrets in `extra_env`:
                `CortexTrainingClient.describe_model_deployment` shows it as stored. The full
                rules are in the deployment spec reference:
                https://github.com/snowflakedb/cortex-training/blob/main/docs/reference/rest-api.md#142-deployment-spec

        Returns:
            The validated spec.

        Raises:
            ValueError: If the spec isn't valid.
        """
        if not isinstance(value, dict):
            raise ValueError("deployment specification must be an object")
        spec = _strict_object(
            value,
            location="deployment specification",
            required={SPEC_DEPLOYMENT, SPEC_SOURCE, SPEC_INFERENCE},
            allowed={SPEC_DEPLOYMENT, SPEC_SOURCE, SPEC_INFERENCE, SPEC_DEBUG},
        )
        deployment = _strict_object(
            spec[SPEC_DEPLOYMENT],
            location=SPEC_DEPLOYMENT,
            required={
                DEPLOYMENT_CLASS,
                DEPLOYMENT_MIN_REPLICAS,
                DEPLOYMENT_GPUS_PER_REPLICA,
                DEPLOYMENT_GPU_TYPE,
            },
            allowed={
                DEPLOYMENT_CLASS,
                DEPLOYMENT_MIN_REPLICAS,
                DEPLOYMENT_GPUS_PER_REPLICA,
                DEPLOYMENT_GPU_TYPE,
                DEPLOYMENT_NAME,
            },
        )
        deployment_class = deployment[DEPLOYMENT_CLASS]
        if deployment_class not in MODEL_DEPLOYMENT_CLASSES:
            raise ValueError(
                f"{SPEC_DEPLOYMENT}.{DEPLOYMENT_CLASS} must be "
                + " or ".join(f'"{c}"' for c in MODEL_DEPLOYMENT_CLASSES)
            )
        production = deployment_class == PRODUCTION_DEPLOYMENT_CLASS
        deployment_name = deployment.get(DEPLOYMENT_NAME)
        if deployment_name is not None:
            if not production:
                raise ValueError(
                    f"{SPEC_DEPLOYMENT}.{DEPLOYMENT_NAME} is only for "
                    f"{PRODUCTION_DEPLOYMENT_CLASS} deployments"
                )
            if (
                not isinstance(deployment_name, str)
                or len(deployment_name) > MAX_DEPLOYMENT_NAME_LENGTH
                or not DEPLOYMENT_NAME_RE.fullmatch(deployment_name)
            ):
                raise ValueError(
                    f"{SPEC_DEPLOYMENT}.{DEPLOYMENT_NAME} must be an unquoted identifier: a "
                    "letter or underscore, then letters, digits, underscores, or $, at most "
                    f"{MAX_DEPLOYMENT_NAME_LENGTH} characters"
                )

        source = _strict_object(
            spec[SPEC_SOURCE],
            location=SPEC_SOURCE,
            required={SOURCE_TYPE},
            allowed={
                SOURCE_TYPE,
                SOURCE_MODEL,
                SOURCE_VERSION,
                SOURCE_JOB_ID,
                SOURCE_CHECKPOINT_ID,
                SOURCE_STAGE_PATH,
            },
        )
        source_type = source[SOURCE_TYPE]
        if source_type == SOURCE_TYPE_BASE_MODEL:
            _strict_object(
                source,
                location=SPEC_SOURCE,
                required={SOURCE_TYPE, SOURCE_MODEL},
            )
            string_fields = {SOURCE_MODEL: source[SOURCE_MODEL]}
        elif source_type == SOURCE_TYPE_CHECKPOINT:
            _strict_object(
                source,
                location=SPEC_SOURCE,
                required={SOURCE_TYPE, SOURCE_JOB_ID, SOURCE_CHECKPOINT_ID},
            )
            string_fields = {
                key: source[key] for key in (SOURCE_JOB_ID, SOURCE_CHECKPOINT_ID)
            }
        elif source_type == SOURCE_TYPE_REGISTRY_MODEL:
            _strict_object(
                source,
                location=SPEC_SOURCE,
                required={SOURCE_TYPE, SOURCE_MODEL, SOURCE_VERSION},
            )
            string_fields = {key: source[key] for key in (SOURCE_MODEL, SOURCE_VERSION)}
        elif source_type == SOURCE_TYPE_EXTERNAL:
            _strict_object(
                source,
                location=SPEC_SOURCE,
                required={SOURCE_TYPE, SOURCE_MODEL, SOURCE_STAGE_PATH},
            )
            string_fields = {key: source[key] for key in (SOURCE_MODEL, SOURCE_STAGE_PATH)}
        else:
            raise ValueError(
                f"{SPEC_SOURCE}.{SOURCE_TYPE} must be one of "
                + ", ".join(f"'{t}'" for t in SOURCE_TYPES)
            )
        # Every source field must be a non-empty string; the error names the field.
        for key, field_value in string_fields.items():
            if not isinstance(field_value, str) or not field_value.strip():
                raise ValueError(f"{SPEC_SOURCE}.{key} must be a non-empty string")
        # The base model comes from the checkpoint's job or from the version.
        registry = source_type == SOURCE_TYPE_REGISTRY_MODEL
        if production and source_type != SOURCE_TYPE_REGISTRY_MODEL:
            hint = ""
            if source_type == SOURCE_TYPE_CHECKPOINT:
                job_id, checkpoint_id = string_fields[SOURCE_JOB_ID], string_fields[SOURCE_CHECKPOINT_ID]
                hint = (
                    ": register the checkpoint first with `cortex-training model register "
                    f"--job {job_id} --checkpoint {checkpoint_id} --wait` (in Python, "
                    "register_checkpoint, then wait_for_registration), then use source "
                    f'{{"type": "{SOURCE_TYPE_REGISTRY_MODEL}", '
                    f'"model": "{_registry.default_model_name(job_id)}", '
                    f'"version": "{_registry.default_version_name(checkpoint_id)}"}}'
                )
            raise ValueError(
                f"a {PRODUCTION_DEPLOYMENT_CLASS} deployment needs a "
                f"'{SOURCE_TYPE_REGISTRY_MODEL}' source{hint}"
            )
        if production and deployment_name is None:
            raise ValueError(
                f"{SPEC_DEPLOYMENT}.{DEPLOYMENT_NAME} is required for "
                f"{PRODUCTION_DEPLOYMENT_CLASS} deployments"
            )
        model_name = None if registry else string_fields.get(SOURCE_MODEL)
        registry_model = string_fields.get(SOURCE_MODEL) if registry else None
        registry_version = string_fields.get(SOURCE_VERSION) if registry else None
        source_job_id = string_fields.get(SOURCE_JOB_ID)
        checkpoint_id = string_fields.get(SOURCE_CHECKPOINT_ID)
        stage_path = string_fields.get(SOURCE_STAGE_PATH)
        # Which models can be deployed (and how many GPUs each needs) is left to
        # the server, as for ordinary sampling jobs, so new models need no
        # client release.

        raw_min_replicas = deployment[DEPLOYMENT_MIN_REPLICAS]
        raw_gpus_per_replica = deployment[DEPLOYMENT_GPUS_PER_REPLICA]
        raw_gpu_type = deployment[DEPLOYMENT_GPU_TYPE]
        min_replicas_location = f"{SPEC_DEPLOYMENT}.{DEPLOYMENT_MIN_REPLICAS}"
        gpus_per_replica_location = f"{SPEC_DEPLOYMENT}.{DEPLOYMENT_GPUS_PER_REPLICA}"
        gpu_type_location = f"{SPEC_DEPLOYMENT}.{DEPLOYMENT_GPU_TYPE}"
        inference = _strict_object(
            spec[SPEC_INFERENCE],
            location=SPEC_INFERENCE,
            required={INFERENCE_MAX_SEQ_LEN},
            allowed={INFERENCE_MAX_SEQ_LEN, INFERENCE_VLLM_CONFIG},
        )
        max_seq_len_location = f"{SPEC_INFERENCE}.{INFERENCE_MAX_SEQ_LEN}"
        # Counts must be positive integers. bool is excluded because Python treats
        # True/False as 1/0.
        for location, field_value in (
            (min_replicas_location, raw_min_replicas),
            (gpus_per_replica_location, raw_gpus_per_replica),
            (max_seq_len_location, inference[INFERENCE_MAX_SEQ_LEN]),
        ):
            if (
                isinstance(field_value, bool)
                or not isinstance(field_value, int)
                or field_value <= 0
            ):
                raise ValueError(f"{location} must be a positive integer")
        min_replicas = raw_min_replicas
        gpus_per_replica = raw_gpus_per_replica
        max_seq_len = inference[INFERENCE_MAX_SEQ_LEN]
        if not isinstance(raw_gpu_type, str) or not raw_gpu_type.strip():
            raise ValueError(f"{gpu_type_location} must be a non-empty string")
        # Case-insensitive ("h200" works); the error names the spec field.
        gpu_type = raw_gpu_type.strip().upper()
        if gpu_type not in MODEL_DEPLOYMENT_GPU_TYPES:
            raise ValueError(
                f"{gpu_type_location} must be one of "
                f"{', '.join(MODEL_DEPLOYMENT_GPU_TYPES)}, got {raw_gpu_type!r}"
            )
        if max_seq_len > 2_147_483_647:
            raise ValueError(f"{max_seq_len_location} must be at most 2147483647")
        # Same hardware-placement rules as the server, checked here so a bad GPU
        # shape fails before anything is sent.
        if gpus_per_replica not in MODEL_DEPLOYMENT_GPU_WIDTHS:
            raise ValueError(f"{gpus_per_replica_location} must be one of 1, 2, 4, or 8")
        total_gpus = min_replicas * gpus_per_replica
        if total_gpus > 8 and total_gpus % 8 != 0:
            raise ValueError(
                f"{min_replicas_location} * {gpus_per_replica_location} must be at most 8 or "
                "a positive multiple of 8"
            )
        vllm_config = None
        if INFERENCE_VLLM_CONFIG in inference:
            vllm_config = _engine_options(
                inference[INFERENCE_VLLM_CONFIG],
                gpus_per_replica=gpus_per_replica,
                max_seq_len=max_seq_len,
            )
        debug = _debug_options(spec[SPEC_DEBUG]) if SPEC_DEBUG in spec else None

        return cls(
            model_name=model_name,
            min_replicas=min_replicas,
            gpus_per_replica=gpus_per_replica,
            max_seq_len=max_seq_len,
            source_type=source_type,
            gpu_type=gpu_type,
            source_job_id=source_job_id,
            checkpoint_id=checkpoint_id,
            deployment_class=deployment_class,
            registry_model=registry_model,
            registry_version=registry_version,
            deployment_name=deployment_name,
            stage_path=stage_path,
            vllm_config=vllm_config,
            debug=debug,
        )

    @property
    def total_gpus(self) -> int:
        """The total number of GPUs across all replicas."""
        return self.min_replicas * self.gpus_per_replica

    def source_to_wire(self) -> dict[str, Any]:
        """Return the model source in its JSON form.

        Returns:
            A dictionary with the source `type` and its `model`, its `job_id` and
                `checkpoint_id`, its registered `model` and `version`, or its `model`
                and `stage_path`.
        """
        if self.source_type == SOURCE_TYPE_CHECKPOINT:
            return {
                SOURCE_TYPE: SOURCE_TYPE_CHECKPOINT,
                SOURCE_JOB_ID: self.source_job_id,
                SOURCE_CHECKPOINT_ID: self.checkpoint_id,
            }
        if self.source_type == SOURCE_TYPE_REGISTRY_MODEL:
            return {
                SOURCE_TYPE: SOURCE_TYPE_REGISTRY_MODEL,
                SOURCE_MODEL: self.registry_model,
                SOURCE_VERSION: self.registry_version,
            }
        if self.source_type == SOURCE_TYPE_EXTERNAL:
            return {
                SOURCE_TYPE: SOURCE_TYPE_EXTERNAL,
                SOURCE_MODEL: self.model_name,
                SOURCE_STAGE_PATH: self.stage_path,
            }
        return {SOURCE_TYPE: self.source_type, SOURCE_MODEL: self.model_name}

    def _source_read_view(self) -> dict[str, Any]:
        """The source as reads report it: the server never returns an external source's stage path."""
        if self.source_type == SOURCE_TYPE_EXTERNAL:
            return {SOURCE_TYPE: SOURCE_TYPE_EXTERNAL, SOURCE_MODEL: self.model_name}
        return self.source_to_wire()

    def to_public_spec(self) -> dict[str, Any]:
        """Return the spec in the JSON form that `from_dict` accepts.

        Returns:
            A dictionary with `deployment`, `source`, and `inference` fields, and `debug`
                when set.
        """
        deployment = {
            DEPLOYMENT_CLASS: self.deployment_class,
            DEPLOYMENT_MIN_REPLICAS: self.min_replicas,
            DEPLOYMENT_GPUS_PER_REPLICA: self.gpus_per_replica,
            DEPLOYMENT_GPU_TYPE: self.gpu_type,
        }
        if self.deployment_name:
            deployment[DEPLOYMENT_NAME] = self.deployment_name
        inference: dict[str, Any] = {INFERENCE_MAX_SEQ_LEN: self.max_seq_len}
        if self.vllm_config is not None:
            inference[INFERENCE_VLLM_CONFIG] = copy.deepcopy(self.vllm_config)
        public = {
            SPEC_DEPLOYMENT: deployment,
            SPEC_SOURCE: self.source_to_wire(),
            SPEC_INFERENCE: inference,
        }
        if self.debug is not None:
            public[SPEC_DEBUG] = copy.deepcopy(self.debug)
        return public

    def _to_deployments_body(self) -> dict[str, Any]:
        """Build the ``POST /deployments`` body."""
        if self.source_type == SOURCE_TYPE_REGISTRY_MODEL:
            source: dict[str, Any] = {
                SOURCE_TYPE: SOURCE_TYPE_REGISTRY_MODEL,
                WIRE_REGISTRY_MODEL: {
                    WIRE_REGISTRY_MODEL_NAME: self.registry_model,
                    WIRE_REGISTRY_MODEL_VERSION: self.registry_version,
                },
            }
        else:
            if not self.model_name:
                raise ValueError(
                    "model_name is required; for a checkpoint source, create_model_deployment "
                    "reads it from the source job"
                )
            source = {SOURCE_TYPE: self.source_type, SOURCE_MODEL: self.model_name}
            if self.source_type == SOURCE_TYPE_CHECKPOINT:
                source[WIRE_CHECKPOINT] = {
                    SOURCE_JOB_ID: self.source_job_id,
                    SOURCE_CHECKPOINT_ID: self.checkpoint_id,
                }
            elif self.source_type == SOURCE_TYPE_EXTERNAL:
                source[SOURCE_STAGE_PATH] = self.stage_path
        deployment = {
            DEPLOYMENT_CLASS: self.deployment_class,
            DEPLOYMENT_MIN_REPLICAS: self.min_replicas,
            DEPLOYMENT_GPU_TYPE: self.gpu_type,
        }
        if self.deployment_name:
            deployment[DEPLOYMENT_NAME] = self.deployment_name
        inference = {
            INFERENCE_MAX_SEQ_LEN: self.max_seq_len,
            WIRE_VLLM_CONFIG: self._engine_options_to_wire(),
        }
        body = {SPEC_DEPLOYMENT: deployment, SPEC_SOURCE: source, SPEC_INFERENCE: inference}
        if self.debug is not None:
            body[SPEC_DEBUG] = copy.deepcopy(self.debug)
        return body

    def _engine_options_to_wire(self) -> dict[str, Any]:
        """The caller's engine options, with the sizes ``gpus_per_replica`` and ``max_seq_len`` imply."""
        options = copy.deepcopy(self.vllm_config or {})
        if WIRE_TENSOR_PARALLEL_SIZE not in options and WIRE_PIPELINE_PARALLEL_SIZE not in options:
            options[WIRE_TENSOR_PARALLEL_SIZE] = self.gpus_per_replica
        options[WIRE_MAX_MODEL_LEN] = self.max_seq_len
        return options


def _debug_options(value: Any) -> dict[str, dict[str, str]]:
    """Check the spec's ``debug`` directives.

    Returns:
        A copy of `value`.

    Raises:
        ValueError: If `value` isn't an object of `job` and `sub_job`, each an object of strings.
    """
    _strict_object(value, location=SPEC_DEBUG, required=set(), allowed={"job", "sub_job"})
    for key, directives in value.items():
        if not isinstance(directives, dict) or not all(
            isinstance(v, str) for v in directives.values()
        ):
            raise ValueError(f"{SPEC_DEBUG}.{key} must be an object of strings")
    return copy.deepcopy(value)


# Keeps an error with a long name on one readable line.
_SHOWN_NAME_LIMIT = 64


def _shown_name(name: str, *, location: str) -> str:
    """Show `name` in an error, after `location`, without any value it holds.

    Returns:
        `location['NAME']` if the name has no "=" or NUL and is at most `_SHOWN_NAME_LIMIT`
        characters; otherwise `location name starting 'START'`, where START is the name up
        to its first "=" or NUL, capped, or "with '='" or "with NUL" if that's empty.
    """
    start = name.split("=", 1)[0].split("\0", 1)[0]
    if start == name and len(name) <= _SHOWN_NAME_LIMIT:
        return f"{location}[{name!r}]"
    if not start:
        first = "'='" if name[0] == "=" else "NUL"
        return f"{location} name starting with {first}"
    return f"{location} name starting {start[:_SHOWN_NAME_LIMIT]!r}"


def _check_extra_env(value: Any, *, location: str) -> None:
    """Check that ``extra_env`` is an object of strings the OS accepts as environment variables.

    Errors name the received type, never a value, which might be a secret. A name is shown
    only up to its first "=" or NUL, since a `NAME=value` mistake puts the value in the
    name, and quoted so a newline or control character can't break the message.

    Raises:
        ValueError: If `value` isn't an object, a name is empty or holds "=" or NUL, or a
            value isn't a string or holds NUL.
    """
    if not isinstance(value, dict):
        raise ValueError(f"{location} must be an object, got {type(value).__name__}")
    for name, setting in value.items():
        if not isinstance(name, str):
            raise ValueError(f"{location} names must be strings, got {type(name).__name__}")
        if not name:
            raise ValueError(f"{location} name must not be empty")
        shown = _shown_name(name, location=location)
        if "=" in name or "\0" in name:
            raise ValueError(f"{shown} must not contain '=' or NUL")
        if not isinstance(setting, str):
            raise ValueError(f"{shown} must be a string, got {type(setting).__name__}")
        if "\0" in setting:
            raise ValueError(f"{shown} must not contain NUL")


def _engine_options(value: Any, *, gpus_per_replica: int, max_seq_len: int) -> dict[str, Any]:
    """Check ``inference.vllm_config`` against the spec's sizes.

    The server checks the other options; only the client knows ``gpus_per_replica``. The
    client checks only the shape and characters of ``extra_env`` (names can't be empty
    or contain ``=`` or NUL, and values can't contain NUL); ``docs/reference/rest-api.md``
    section 14.2 says how the server treats the names and values.

    Returns:
        A copy of `value`.

    Raises:
        ValueError: If `value` isn't an object, `extra_env` breaks a rule of
            `_check_extra_env`, a size isn't a positive integer, or the sizes contradict
            `gpus_per_replica` or `max_seq_len`.
    """
    location = f"{SPEC_INFERENCE}.{INFERENCE_VLLM_CONFIG}"
    if not isinstance(value, dict):
        raise ValueError(f"{location} must be an object")
    if VLLM_CONFIG_EXTRA_ENV in value:
        _check_extra_env(value[VLLM_CONFIG_EXTRA_ENV], location=f"{location}.{VLLM_CONFIG_EXTRA_ENV}")
    sizes = {}
    for key in (WIRE_TENSOR_PARALLEL_SIZE, WIRE_PIPELINE_PARALLEL_SIZE, WIRE_MAX_MODEL_LEN):
        if key in value:
            size = value[key]
            if isinstance(size, bool) or not isinstance(size, int) or size <= 0:
                raise ValueError(f"{location}.{key} must be a positive integer")
            sizes[key] = size
    if WIRE_TENSOR_PARALLEL_SIZE in sizes or WIRE_PIPELINE_PARALLEL_SIZE in sizes:
        tensor = sizes.get(WIRE_TENSOR_PARALLEL_SIZE)
        pipeline = sizes.get(WIRE_PIPELINE_PARALLEL_SIZE)
        width = _sampling_replica_width(tensor, pipeline)
        if width != gpus_per_replica:
            raise ValueError(
                f"{location}.{WIRE_TENSOR_PARALLEL_SIZE} {tensor or 1} x {WIRE_PIPELINE_PARALLEL_SIZE} "
                f"{pipeline or 1} = {width}, but {SPEC_DEPLOYMENT}.{DEPLOYMENT_GPUS_PER_REPLICA} "
                f"is {gpus_per_replica}"
            )
    if sizes.get(WIRE_MAX_MODEL_LEN, max_seq_len) != max_seq_len:
        raise ValueError(
            f"{location}.{WIRE_MAX_MODEL_LEN} {sizes[WIRE_MAX_MODEL_LEN]} must equal "
            f"{SPEC_INFERENCE}.{INFERENCE_MAX_SEQ_LEN} {max_seq_len}"
        )
    return copy.deepcopy(value)


def _check_gateway_option(spec: ModelDeploymentSpec, gateway: str | None) -> None:
    """Refuse a gateway for a deployment that isn't ``PRODUCTION`` (raises ValueError)."""
    if gateway is not None and spec.deployment_class != PRODUCTION_DEPLOYMENT_CLASS:
        raise ValueError(f"gateway is only for {PRODUCTION_DEPLOYMENT_CLASS} deployments")
