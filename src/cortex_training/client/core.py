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

"""HTTP client for the Cortex Training REST API.

Single-purpose, production-shaped client:

- Snowflake connection profiles — see
  ``CortexTrainingClient.from_connection_name``.
- Direct Programmatic Access Token (PAT) compatibility — see
  ``CortexTrainingClient.from_pat``.
- One CreateJob shape: a list of typed :class:`SubJobConfig` (each carries either
  a :class:`TrainingConfig` or an :class:`InferenceConfig`). The client-side
  validators mirror the server's own required-field checks so an invalid job
  fails locally instead of after a round trip.
- One wire format: ``{job_id?, sub_job_configs:[SubJobConfig]}`` with per-sub-job
  ``training_config`` / ``inference_config`` blocks. See
  ``docs/reference/rest-api.md`` for the full schema.

The server keeps the config blocks open (``additionalProperties``), so unknown
keys pass through unchanged. The strict, typed shape lives here in the client;
use the ``extra`` fields for anything the typed layer does not model yet.
"""

from __future__ import annotations

import base64
import contextlib
import copy
import email.utils
import functools
import gzip
import hashlib
import inspect
import json
import logging
import math
import os
import re
import shutil
import ssl
import tempfile
import threading
import time
import warnings
import uuid
from collections import OrderedDict
from collections import deque
from collections.abc import Callable
from collections.abc import Iterable
from collections.abc import Iterator
from collections.abc import Mapping
from collections.abc import Sequence
from dataclasses import dataclass
from dataclasses import field
from concurrent.futures import Future
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from datetime import date
from datetime import datetime
from datetime import timezone
from enum import Enum
from pathlib import Path
from pathlib import PurePosixPath
from typing import Any
from typing import TypeVar
from typing import overload
from urllib.parse import quote
from urllib.parse import unquote

from pydantic import BaseModel
from pydantic import ConfigDict
from pydantic import Field as PydanticField
from pydantic import model_validator

import requests
from requests.adapters import HTTPAdapter
from tenacity import Retrying
from tenacity import retry_if_exception
from tenacity import stop_after_attempt
from tenacity import wait_exponential_jitter
from urllib3.exceptions import NewConnectionError

from cortex_training import _artifact_download
from cortex_training import _database_setup
from cortex_training import _training_log
from cortex_training import wire
from cortex_training._artifact_download import DownloadCancelled
from cortex_training._artifact_download import NoChunksError
from cortex_training.client import _account_jobs
from cortex_training.client import custom_loss
from cortex_training.client import errors as _errors
from cortex_training.client.errors import bounded_server_message as _bounded_server_message
from cortex_training.client.errors import is_auth_expired as _is_auth_expired
from cortex_training.client.errors import iter_error_dicts as _iter_error_dicts
from cortex_training.client.errors import redact_secrets as _redact_secrets
from cortex_training.client.errors import response_snowflake_request_id as _response_snowflake_request_id
from cortex_training.client.auth import SnowflakeProfileAuth
from cortex_training.client.auth import SnowflakeProfileError
from cortex_training.client.auth import SnowflakeTelemetryTokenProvider
from cortex_training.client.auth import rest_host
from cortex_training.client.optimizer import normalize_optimizer_config
from cortex_training.client.peft import normalize_lora_peft_config
from cortex_training.client.telemetry import CachedSessionTokenProvider
from cortex_training.client.telemetry import OtlpMetricEmitter
from cortex_training.model_input import BYTE_FIELDS
from cortex_training.model_input import EncodedTextChunk
from cortex_training.model_input import ModelInput
from cortex_training import model_registry as _registry
from cortex_training.model_deployment import DEPLOYMENT_CLASS
from cortex_training.model_deployment import DEPLOYMENT_GPUS_PER_REPLICA
from cortex_training.model_deployment import DEPLOYMENT_GPU_TYPE
from cortex_training.model_deployment import DEPLOYMENT_MIN_REPLICAS
from cortex_training.model_deployment import DEPLOYMENT_STATUSES
from cortex_training.model_deployment import DEPLOYMENT_NAME_RE
from cortex_training.model_deployment import DEPLOYMENT_STATUSES_WITHOUT_ENDPOINT
from cortex_training.model_deployment import DEPLOYMENT_STATUS_DROPPED
from cortex_training.model_deployment import DEPLOYMENT_STATUS_DROPPING
from cortex_training.model_deployment import DEPLOYMENT_STATUS_FAILED
from cortex_training.model_deployment import DEPLOYMENT_STATUS_PENDING
from cortex_training.model_deployment import DEPLOYMENT_STATUS_READY
from cortex_training.model_deployment import DEPLOYMENT_STATUS_TERMINATED
from cortex_training.model_deployment import DEPLOYMENT_STATUS_UNKNOWN
from cortex_training.model_deployment import INFERENCE_MAX_SEQ_LEN
from cortex_training.model_deployment import INFERENCE_VLLM_CONFIG
from cortex_training.model_deployment import JOB_FIELD_CREATED_AT
from cortex_training.model_deployment import JOB_FIELD_HARDWARE
from cortex_training.model_deployment import JOB_FIELD_JOB_ID
from cortex_training.model_deployment import JOB_FIELD_OWNER_ROLE
from cortex_training.model_deployment import JOB_FIELD_REASON
from cortex_training.model_deployment import JOB_FIELD_REASON_DETAILS
from cortex_training.model_deployment import JOB_FIELD_STATUS
from cortex_training.model_deployment import JOB_FIELD_SUBMITTED_BY
from cortex_training.model_deployment import JOB_REASON_CANCELLED_BY_CLIENT
from cortex_training.model_deployment import JOB_STATUS_TO_DEPLOYMENT_STATUS
from cortex_training.model_deployment import MODEL_DEPLOYMENT_CLASS
from cortex_training.model_deployment import MODEL_DEPLOYMENT_CLASSES
from cortex_training.model_deployment import PRODUCTION_DEPLOYMENT_CLASS
from cortex_training.model_deployment import MODEL_DEPLOYMENT_ID_PREFIX
from cortex_training.model_deployment import ModelDeploymentSpec
from cortex_training.model_deployment import _check_gateway_option
from cortex_training.model_deployment import OUT_BASE_URL
from cortex_training.model_deployment import OUT_CREATED_AT
from cortex_training.model_deployment import OUT_CREATOR
from cortex_training.model_deployment import OUT_DATABASE
from cortex_training.model_deployment import OUT_DEPLOYMENT
from cortex_training.model_deployment import OUT_DEPLOYMENT_CLASS
from cortex_training.model_deployment import OUT_DROPPED
from cortex_training.model_deployment import OUT_FAILURE
from cortex_training.model_deployment import OUT_FAILURE_CODE
from cortex_training.model_deployment import OUT_FAILURE_MESSAGE
from cortex_training.model_deployment import OUT_GPUS_PER_REPLICA
from cortex_training.model_deployment import OUT_GPU_TYPE
from cortex_training.model_deployment import OUT_LOGS
from cortex_training.model_deployment import OUT_MAX_SEQ_LEN
from cortex_training.model_deployment import OUT_METRICS
from cortex_training.model_deployment import OUT_MODEL
from cortex_training.model_deployment import OUT_MODEL_SOURCE
from cortex_training.model_deployment import OUT_NOTE
from cortex_training.model_deployment import OUT_NAME
from cortex_training.model_deployment import OUT_OWNER_ROLE
from cortex_training.model_deployment import OUT_REPLICAS
from cortex_training.model_deployment import OUT_SCHEMA
from cortex_training.model_deployment import OUT_SPEC
from cortex_training.model_deployment import OUT_STATUS
from cortex_training.model_deployment import OUT_STATUS_DETAILS
from cortex_training.model_deployment import OUT_STATUS_REASON
from cortex_training.model_deployment import SOURCE_CHECKPOINT_ID
from cortex_training.model_deployment import SOURCE_JOB_ID
from cortex_training.model_deployment import SOURCE_MODEL
from cortex_training.model_deployment import SOURCE_TYPE
from cortex_training.model_deployment import SOURCE_TYPE_BASE_MODEL
from cortex_training.model_deployment import SOURCE_TYPE_CHECKPOINT
from cortex_training.model_deployment import SOURCE_TYPE_EXTERNAL
from cortex_training.model_deployment import SOURCE_TYPE_REGISTRY_MODEL
from cortex_training.model_deployment import WIRE_MODEL_REGISTRY
from cortex_training.model_deployment import SPEC_DEPLOYMENT
from cortex_training.model_deployment import SPEC_INFERENCE
from cortex_training.model_deployment import SPEC_SOURCE
from cortex_training.model_deployment import WIRE_CHECKPOINT_ID
from cortex_training.model_deployment import WIRE_DEPLOYMENT_CLASS
from cortex_training.model_deployment import WIRE_INFERENCE_CONFIG
from cortex_training.model_deployment import WIRE_MAX_MODEL_LEN
from cortex_training.model_deployment import WIRE_MAX_SEQ_LEN
from cortex_training.model_deployment import WIRE_NUM_REPLICAS
from cortex_training.model_deployment import WIRE_N_GPUS
from cortex_training.model_deployment import WIRE_PIPELINE_PARALLEL_SIZE
from cortex_training.model_deployment import WIRE_SOURCE_CHECKPOINT_INFO
from cortex_training.model_deployment import WIRE_SOURCE_JOB_ID
from cortex_training.model_deployment import WIRE_TENSOR_PARALLEL_SIZE
from cortex_training.model_deployment import WIRE_VLLM_CONFIG

# tenacity renamed wait_exponential_jitter's `initial` to `multiplier` (and warns on
# `initial`); the oldest supported tenacity has only `initial`.
_JITTER_START = "multiplier" if "multiplier" in inspect.signature(wait_exponential_jitter).parameters else "initial"

logger = logging.getLogger(__name__)

# What the client package re-exports; Ruff reads it to tell public API from internal code.
__all__ = [
    "DEBUG_OPTIONS_ENV",
    "DISABLE_TELEMETRY_ENV",
    "DISABLE_TENSOR_PROMPTS_ENV",
    "ENABLE_SUCCESS_TELEMETRY_ENV",
    "CLI_SURFACE",
    "SDK_SURFACE",
    "SURFACE_ATTRIBUTE",
    "TUI_SURFACE",
    "ChunkGroupConflictError",
    "ChunkGroupError",
    "ChunkGroupRestartError",
    "CortexTrainingClient",
    "DatabaseAccessError",
    "GenerateHandle",
    "Hardware",
    "InferenceConfig",
    "JobType",
    "ModelDeploymentWaitError",
    "ModelDeploymentWaitTimeout",
    "SubJobConfig",
    "TrainingConfig",
    "build_forward_backward_kwargs",
    "build_forward_backward_payload",
    "create_job_body_from_job",
    "serialize_forward_backward_args",
]

_STDOUT_CHUNK_RE = re.compile(
    r"^console\.(?P<timestamp>\d{8}-\d{6})\.(?P<suffix>[^./\\]+)\.gz$"
)
_GPU_METRICS_CHUNK_RE = re.compile(
    r"^gpu\.(?P<timestamp>\d{8}-\d{6})\.(?P<suffix>[^./\\]+)\.gz$"
)
# Training metrics share the ``_metrics/`` root with the GPU chunks but are their
# own stream: the training runtime writes them to a file of its own, which is
# staged and reconstructed separately. They must never be matched with the GPU
# chunks, which would concatenate the two kinds of rows into one file.
_TRAINING_METRICS_CHUNK_RE = re.compile(
    r"^training\.(?P<timestamp>\d{8}-\d{6})\.(?P<suffix>[^./\\]+)\.gz$"
)
# A sub-job id that can be listed under its own prefix (see _scoped_sub_jobs): a
# LIST path is taken literally (``%3A`` does not mean ``:``), and an id with other
# characters is listed with the rest of its root instead.
_SCOPED_LIST_SUB_JOB_RE = re.compile(r"[A-Za-z0-9_.:-]+")
_STREAM_COPY_BUFFER_BYTES = 1024 * 1024
# How long a chunked download whose first listing failed waits for its other listing, which
# runs on the same session, before that session is closed (never kept) under it.
_SIDE_LISTING_WAIT_SECONDS = 10.0
# How many jobs' experiment runs a client, and the clients for_job makes from it, remember.
_EXPERIMENT_RUNS_KEPT = 256

# Env var that unlocks create-job debug options. These are an internal-only
# capability and are deliberately not documented for external use: the client
# refuses to forward a create-job request carrying a `debug` block unless this
# is set to a truthy value. The server gates them independently. A deployment
# spec's `debug` relies on the server's per-account gate alone.
DEBUG_OPTIONS_ENV = "CORTEX_TRAINING_ENABLE_DEBUG_OPTIONS"
DISABLE_TELEMETRY_ENV = "CORTEX_TRAINING_DISABLE_TELEMETRY"
ENABLE_SUCCESS_TELEMETRY_ENV = "CORTEX_TRAINING_ENABLE_SUCCESS_TELEMETRY"

# Escape hatch for the tensor encoding of pre-tokenized prompts. Prompts are
# packed as tensors by default because every server accepts both encodings.
# Setting this puts the token ids back in the frame's JSON header; it does not
# change the request body, which is a DSSST1 frame either way.
DISABLE_TENSOR_PROMPTS_ENV = "CORTEX_TRAINING_DISABLE_TENSOR_PROMPTS"

# The sampling engine settings that change how media is decoded and processed,
# which a training batch's media_processing carries to the training job.
MEDIA_PROCESSING_KEYS = (
    "media_io_kwargs",
    "mm_processor_kwargs",
    "hf_overrides",
    "video_pruning_rate",
    "trust_remote_code",
)

def _env_flag_enabled(name: str) -> bool:
    return os.environ.get(name, "").strip().lower() in {
        "1",
        "true",
        "yes",
        "on",
    }


def _debug_options_enabled() -> bool:
    """True when create-job debug options are explicitly enabled via env var."""
    return _env_flag_enabled(DEBUG_OPTIONS_ENV)


def _telemetry_disabled() -> bool:
    """True when OTLP client metrics are explicitly disabled via env var."""
    return _env_flag_enabled(DISABLE_TELEMETRY_ENV)


# Downloads are rare, long, and user-visible, so their successful outcomes (with
# timings) are emitted unless the environment says otherwise. Other operations
# can run thousands of times per job and stay failure-only by default.
_SUCCESS_TELEMETRY_BY_DEFAULT = frozenset(
    {
        "download_stdout_logs",
        "download_metrics",
        "download_training_metrics",
        "download_execution_logs",
        "fetch_execution_logs",
    }
)

# Which program made a client's calls, sent on every metric as ``client.surface``.
# A client is "sdk" until an entry point says otherwise: the ``cortex-training``
# commands set "cli" and ``cortex-training tui`` sets "tui" on the clients they build.
SURFACE_ATTRIBUTE = "client.surface"
SDK_SURFACE = "sdk"
CLI_SURFACE = "cli"
TUI_SURFACE = "tui"
# A TUI client's calls are the waits its user sees, and timing them is the point,
# so it emits every successful outcome by default. The busiest are a running job's
# log tail (up to about once a second while its Logs tab is on screen and the log
# moves, every 6 s once quiet, faster while catching up) and the job list (a page
# per 100 jobs, every 60 s while shown); a live job's tabs refresh every 30-60 s.
_SUCCESS_TELEMETRY_SURFACES = frozenset({TUI_SURFACE})


def _success_telemetry_enabled(
    operation: str | None = None, surface: str | None = None
) -> bool:
    """True when successful automatic operation outcomes should be emitted.

    An explicit ``CORTEX_TRAINING_ENABLE_SUCCESS_TELEMETRY`` value wins for every
    operation and surface; unset, the operations in ``_SUCCESS_TELEMETRY_BY_DEFAULT``
    emit successes, and so does every operation of a client whose surface is in
    ``_SUCCESS_TELEMETRY_SURFACES``.

    Returns:
        Whether to emit this outcome.
    """
    if os.environ.get(ENABLE_SUCCESS_TELEMETRY_ENV, "").strip():
        return _env_flag_enabled(ENABLE_SUCCESS_TELEMETRY_ENV)
    return (
        operation in _SUCCESS_TELEMETRY_BY_DEFAULT
        or surface in _SUCCESS_TELEMETRY_SURFACES
    )


def _expected_failure(
    operation: str, error: BaseException, values: Mapping[str, Any]
) -> bool:
    """True when a failed call failed the way its callers expect, not as a fault.

    Two do: a download with nothing uploaded yet (``NoChunksError``), and a log
    tail answered that its session isn't there (404, 409 or 410) for a job that
    has ended or isn't running yet (the ``job_ended`` and ``job_status`` values
    :meth:`CortexTrainingClient.tail_logs` records). A tail that fails while its
    job runs, fails another way after such an answer (a reset, a timeout, no
    token, a 429 or 5xx), or names a sub-job its job doesn't have, is a real
    failure. Expected failures still report ``success`` false, with ``expected``
    true, and are counted under the ``expected_failure`` outcome, so failure
    rates leave them out.

    Returns:
        True for an expected failure, false for a real one.
    """
    if isinstance(error, NoChunksError):
        return True
    if operation != "tail_logs" or getattr(error, "sub_job_missing", False):
        return False
    response = getattr(error, "response", None)
    if getattr(response, "status_code", None) not in _TAIL_SESSION_GONE_STATUSES:
        return False
    status = values.get("job_status")
    return bool(values.get("job_ended")) or (
        isinstance(status, str) and bool(status) and status != "running"
    )


def _package_version() -> str | None:
    """This package's version, which telemetry sends as ``service.version``."""
    try:
        from cortex_training import __version__
    except Exception:  # noqa: BLE001 - a version must never stop a client
        return None
    return __version__


# HTTP statuses worth retrying: the request was well-formed, so the same call
# may succeed once transient load/infra conditions clear.
#   429 Too Many Requests   - rate limited; back off and retry
#   500 Internal Server Err - transient server-side failure
#   502 Bad Gateway         - upstream/proxy hiccup in front of the backend
#   503 Service Unavailable - server temporarily overloaded or restarting
#   504 Gateway Timeout     - upstream didn't respond in time
#   409 Conflict            - the target zone is restarting
#   307/308 Redirect        - a leaked internal redirect; retried on the original
#                             URL, and `Location` is never followed.
#   404 Not Found           - a just-created job may not be visible yet, so a
#                             valid id can 404 briefly and succeed on retry.
#                             A 404 that names the job as not found (code
#                             517601) is final unless this client created that
#                             job moments ago (see `_definitive_not_found`), so
#                             a mistyped id fails at once. Other 404s, such as
#                             a gateway's, are still retried.
# Every other 4xx is excluded because it signals a client/config error that
# won't fix itself.
_TRANSIENT_STATUSES = {429, 500, 502, 503, 504, 404, 409, 307, 308}
_JOB_NOT_FOUND_CODE = "517601"
# A tail-logs answer that says the sub-job's session isn't there (see _tail_hint).
_TAIL_SESSION_GONE_STATUSES = frozenset({404, 409, 410})
# Job states after which nothing more runs, and a sub-job's pods (and so its
# live logs) are gone. The API reports `cancelled`, `terminated` and `failed`;
# the other spellings are accepted for robustness.
_ENDED_JOB_STATES = frozenset(
    {"failed", "cancelled", "canceled", "terminated", "done", "completed", "succeeded"}
)
# A job this client created is retried on "not found" for this long, to ride
# out the service's read-after-create window.
_RECENTLY_CREATED_SECONDS = 120.0
# Final request states, in the short form _normalize_request_status() returns.
_SUCCEEDED_REQUEST_STATES = frozenset({"completed", "done", "succeeded"})
_FAILED_REQUEST_STATES = frozenset({"failed", "cancelled", "canceled"})
_TERMINAL_REQUEST_STATES = _SUCCEEDED_REQUEST_STATES | _FAILED_REQUEST_STATES
_CHUNK_GROUP_RESTART_REQUIRED = "chunk_group_restart_required"
_CHUNK_GROUP_ERROR_CODES = {
    _CHUNK_GROUP_RESTART_REQUIRED,
    "chunk_group_conflict",
    "chunk_group_missing_chunks",
}

# Values `step()` takes for ``grad_accumulation_normalization``.
GRAD_ACCUMULATION_NORMALIZATIONS = ("num_loss_tokens", "num_sequences", "none")


def _check_grad_accumulation_normalization(value: Any) -> None:
    if value is not None and (not isinstance(value, str) or value not in GRAD_ACCUMULATION_NORMALIZATIONS):
        raise ValueError(
            f"grad_accumulation_normalization must be one of {', '.join(GRAD_ACCUMULATION_NORMALIZATIONS)}, "
            f"got {value!r}"
        )

# Opt-in forward_backward upload knobs. Each has a client argument and an environment
# variable read when the client is built (the argument wins); unset means main's
# behaviour (60 MiB chunks, the client's request_timeout and max_retries).
_FWD_BWD_CHUNK_BYTES_ENV = "CORTEX_TRAINING_FWD_BWD_CHUNK_BYTES"
_FWD_BWD_MIN_UPLOAD_BYTES_PER_S_ENV = "CORTEX_TRAINING_FWD_BWD_MIN_UPLOAD_BYTES_PER_S"
_FWD_BWD_CHUNK_RETRIES_ENV = "CORTEX_TRAINING_FWD_BWD_CHUNK_RETRIES"
# A chunk frame must be larger than the DSSST1 chunk header allowance.
_MIN_FWD_BWD_CHUNK_BYTES = 16 * 1024


@dataclass(frozen=True)
class _UploadPolicy:
    chunk_bytes: int | None = None
    min_upload_bytes_per_s: float | None = None
    chunk_retries: int | None = None


def _upload_knob(value: Any, env: str, cast: Callable[[str], Any], name: str) -> Any:
    if value is None:
        raw = os.environ.get(env, "").strip()
        if not raw:
            return None
        try:
            value = cast(raw)
        except ValueError:
            raise ValueError(f"{env} must be a number, got {raw!r}") from None
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a number, got {value!r}")
    return value


def _resolve_upload_policy(
    chunk_bytes: int | None,
    min_upload_bytes_per_s: float | None,
    chunk_retries: int | None,
) -> _UploadPolicy:
    chunk_bytes = _upload_knob(chunk_bytes, _FWD_BWD_CHUNK_BYTES_ENV, int, "fwd_bwd_chunk_bytes")
    min_upload_bytes_per_s = _upload_knob(
        min_upload_bytes_per_s, _FWD_BWD_MIN_UPLOAD_BYTES_PER_S_ENV, float, "fwd_bwd_min_upload_bytes_per_s"
    )
    chunk_retries = _upload_knob(chunk_retries, _FWD_BWD_CHUNK_RETRIES_ENV, int, "fwd_bwd_chunk_retries")
    if chunk_bytes is not None and (int(chunk_bytes) != chunk_bytes or chunk_bytes < _MIN_FWD_BWD_CHUNK_BYTES):
        raise ValueError(f"fwd_bwd_chunk_bytes must be an integer >= {_MIN_FWD_BWD_CHUNK_BYTES}, got {chunk_bytes!r}")
    if min_upload_bytes_per_s is not None and not float(min_upload_bytes_per_s) > 0:
        raise ValueError(f"fwd_bwd_min_upload_bytes_per_s must be > 0, got {min_upload_bytes_per_s!r}")
    if chunk_retries is not None and (int(chunk_retries) != chunk_retries or chunk_retries < 0):
        raise ValueError(f"fwd_bwd_chunk_retries must be an integer >= 0, got {chunk_retries!r}")
    return _UploadPolicy(
        chunk_bytes=None if chunk_bytes is None else int(chunk_bytes),
        min_upload_bytes_per_s=None if min_upload_bytes_per_s is None else float(min_upload_bytes_per_s),
        chunk_retries=None if chunk_retries is None else int(chunk_retries),
    )


# Ceiling on one ``/operation`` JSON request body. A binary payload is
# base64-encoded and inflated 4/3, so this default is conservative relative
# to the 60 MiB octet-stream budget. Raise it via the env var once the real
# ceiling is measured.
_OPERATION_MAX_JSON_BYTES_ENV = "CORTEX_TRAINING_FORWARD_OPERATION_MAX_JSON_BYTES"
_DEFAULT_OPERATION_MAX_JSON_BYTES = 16 * 1024 * 1024
_MIN_OPERATION_MAX_JSON_BYTES = 16 * 1024

# Headroom for everything in the envelope that is not the base64 payload:
# ``operation_type``, the routing hints, the JSON punctuation and key names.
_OPERATION_ENVELOPE_OVERHEAD_BYTES = 4096

# Server's default cap on total image and video chunks across all prompts in one
# /generate request (see docs/reference/rest-api.md section 6.6).
_DEFAULT_MAX_MEDIA_ITEMS_PER_GENERATE = 256


def _operation_max_json_bytes() -> int:
    """Read the per-request ``/operation`` JSON body ceiling from the env."""
    raw = os.environ.get(_OPERATION_MAX_JSON_BYTES_ENV, "").strip()
    if not raw:
        return _DEFAULT_OPERATION_MAX_JSON_BYTES
    try:
        value = int(raw)
    except ValueError as exc:
        raise ValueError(
            f"{_OPERATION_MAX_JSON_BYTES_ENV} must be an integer, got {raw!r}"
        ) from exc
    if value < _MIN_OPERATION_MAX_JSON_BYTES:
        raise ValueError(
            f"{_OPERATION_MAX_JSON_BYTES_ENV} must be at least "
            f"{_MIN_OPERATION_MAX_JSON_BYTES} bytes"
        )
    return value


def _operation_chunk_max_bytes(max_json_bytes: int) -> int:
    """Raw frame bytes that fit one ``/operation`` body once base64-inflated."""
    return max(1, (max_json_bytes - _OPERATION_ENVELOPE_OVERHEAD_BYTES) * 3 // 4)


def _operation_body_json_bytes(body: dict) -> int:
    """Encoded size of an operation body without re-serializing its payload.

    ``json.dumps`` on a body holding a multi-megabyte base64 string copies that
    string. The base64 alphabet needs no JSON escaping and is single-byte in
    UTF-8, so the payload's encoded length is its character count: measure the
    envelope around an empty placeholder and add that count back.

    Returns:
        The size in bytes.
    """
    payload = body.get("payload")
    raw = payload.get("payload_b64") if isinstance(payload, dict) else None
    if not isinstance(raw, str):
        return len(json.dumps(body).encode("utf-8"))
    skeleton = {**body, "payload": {**payload, "payload_b64": ""}}
    return len(json.dumps(skeleton).encode("utf-8")) + len(raw)


def _log_safe_operation_body(body: dict) -> dict:
    """Replace an operation body's base64 payload with its length for logging."""
    payload = body.get("payload")
    if not isinstance(payload, dict) or not isinstance(payload.get("payload_b64"), str):
        return body
    return {
        **body,
        "payload": {
            **payload,
            "payload_b64": f"<{len(payload['payload_b64'])} base64 chars>",
        },
    }


class ChunkGroupError(requests.exceptions.HTTPError):
    """Raised when a large request that the client sends in several parts fails.

    It's a `requests.HTTPError`. The `detail` attribute holds the details of the failure as a
    dictionary.
    """

    def __init__(self, message: str, *, response: requests.Response, detail: dict):
        """Create the error.

        Args:
            message: The error message.
            response: The response that reported the failure.
            detail: The details of the failure.
        """
        super().__init__(
            message,
            response=response,
            request=getattr(response, "request", None),
        )
        self.detail = detail
        _errors.carry(self)


class ChunkGroupRestartError(ChunkGroupError):
    """Raised when the service lost a large request's parts and sending them again also failed."""


class ChunkGroupConflictError(ChunkGroupError):
    """Raised when the parts of a large request conflict with parts already sent for it."""


class DatabaseAccessError(requests.exceptions.HTTPError, RuntimeError):
    """Raised when the client's database or schema can't be found by the current role.

    It means that the database or schema doesn't exist, or that the role can't use it. The client
    never creates a database. The error message says how to create one, get access, or use
    another. It's a `requests.HTTPError` and a `RuntimeError`.

    Attributes:
        kind: The kind of object that wasn't found, `"schema"`.
        name: The name that wasn't found, as `DATABASE.SCHEMA`.
        role: The role of the session, or `None` when it can't be determined, as for a
            programmatic access token.
        statement: The `CREATE DATABASE` and `CREATE SCHEMA` statements that would set it up,
            separated by `; `.
    """

    def __init__(
        self,
        message: str,
        *,
        response: requests.Response,
        kind: str,
        name: str,
        role: str | None,
        statement: str,
    ):
        """Create the error.

        Args:
            message: The error message.
            response: The response that reported the failure.
            kind: The kind of object that wasn't found.
            name: The name that wasn't found.
            role: The role of the session, or `None` when it can't be determined.
            statement: The statements that would set it up.
        """
        super().__init__(message, response=response, request=getattr(response, "request", None))
        self.kind = kind
        self.name = name
        self.role = role
        self.statement = statement


# Fast control-plane calls such as GetCapacity apply a smaller bound than the
# client's request_timeout (default (30.0, 600.0), whose read leg accommodates
# long-running data-plane calls).
_CAPACITY_REQUEST_TIMEOUT = (10.0, 30.0)


def _validated_request_timeout(
    request_timeout: float | tuple[float, float],
) -> tuple[float, float]:
    values = (
        request_timeout
        if isinstance(request_timeout, tuple)
        else (request_timeout, request_timeout)
    )
    if len(values) != 2 or any(
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(value)
        or value <= 0
        for value in values
    ):
        raise ValueError(
            "request_timeout must be a positive finite number of seconds, or a "
            f"(connect, read) pair of them; got {request_timeout!r}"
        )
    return float(values[0]), float(values[1])


class _DefaultTimeoutSession(requests.Session):
    """Apply a default timeout to every request that does not provide one.

    Redirects are never followed: a leaked internal redirect points at an
    address the client cannot reach, so the original URL is retried instead.
    """

    def __init__(self, default_timeout: tuple[float, float]):
        super().__init__()
        self.default_timeout = default_timeout

    def request(
        self,
        *args: Any,
        timeout: Any = None,
        **kwargs: Any,
    ) -> requests.Response:  # type: ignore[override]
        # Session.get() injects allow_redirects=True before it calls request().
        kwargs["allow_redirects"] = False
        return super().request(
            *args,
            timeout=self.default_timeout if timeout is None else timeout,
            **kwargs,
        )


def _is_certificate_verification_error(exc: BaseException) -> bool:
    """Return whether a certificate check failure is anywhere in ``exc``'s chain.

    The ``ssl`` error rarely reaches the caller directly: ``requests`` and
    ``urllib3`` nest it in exception arguments, in ``MaxRetryError.reason``, and
    in ``__cause__``/``__context__``, so all of those are searched.
    """
    pending: list[Any] = [exc]
    seen: set[int] = set()
    while pending:
        current = pending.pop()
        if not isinstance(current, BaseException) or id(current) in seen:
            continue
        seen.add(id(current))
        if isinstance(current, ssl.SSLCertVerificationError):
            return True
        pending.extend(current.args)
        pending.extend(
            (getattr(current, "reason", None), current.__cause__, current.__context__)
        )
    return False


def _is_transient(exc: BaseException) -> bool:
    # SSLError is a ConnectionError. Retrying cannot fix a certificate the
    # client rejects, but a handshake cut short by a reset or an EOF is
    # usually a passing network fault.
    if isinstance(exc, requests.exceptions.SSLError) and _is_certificate_verification_error(
        exc
    ):
        return False
    if isinstance(exc, (requests.exceptions.ConnectionError, requests.exceptions.Timeout)):
        return True
    if isinstance(exc, requests.exceptions.HTTPError):
        resp = exc.response
        return resp is not None and resp.status_code in _TRANSIENT_STATUSES
    return False


def _is_job_not_found_response(response: requests.Response | None) -> bool:
    """Return whether the server reported that the job definitely does not exist."""
    if response is None or response.status_code != 404:
        return False
    try:
        body = response.json()
    except Exception:
        return False
    return any(
        str(candidate.get("code") or candidate.get("error_code")) == _JOB_NOT_FOUND_CODE
        for candidate in _iter_error_dicts(body)
    )


def _is_transient_unless_job_not_found(exc: BaseException) -> bool:
    """Like ``_is_transient``, but the server's permanent job-not-found 404 is final.

    404 stays retryable in general because routing can briefly return it for a
    job that exists; only the explicit job-not-found error code stops retries.

    Returns:
        Whether to retry.
    """
    if isinstance(exc, requests.exceptions.HTTPError) and _is_job_not_found_response(
        exc.response
    ):
        return False
    return _is_transient(exc)


def _is_session_auth_expired_response(response: requests.Response) -> bool:
    """Return whether the API explicitly rejected an expired session token (see errors.is_auth_expired)."""
    try:
        body = response.json()
    except Exception:
        body = None
    return _is_auth_expired(response.status_code, body)


def _format_artifact_bytes(nbytes: int) -> str:
    """``1.1 MiB``-style size, with the unit chosen to fit."""
    value = float(nbytes)
    for unit in ("B", "KiB", "MiB", "GiB"):
        if value < 1024 or unit == "GiB":
            return f"{int(value)} B" if unit == "B" else f"{value:.1f} {unit}"
        value /= 1024
    return f"{value:.1f} GiB"


def _write_private_json(path: Path, doc: Mapping[str, Any]) -> None:
    """Atomically replace ``path`` with ``doc`` as JSON, readable only by its owner."""
    fd, tmp = tempfile.mkstemp(dir=str(path.parent), prefix=path.name + "-", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(doc, handle, sort_keys=True)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp, path)
    except BaseException:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise


class _LogEnded(Exception):
    """Internal: the job ended while ``stream_logs`` was reading its log."""


def _sql_error_code(exc: BaseException) -> str | None:
    """The Snowflake error code of a failed SQL statement, from the SQL API or the Connector."""
    if isinstance(exc, requests.HTTPError):
        return _response_error_code(exc.response)
    return _registry.error_code(exc)


def _response_error_code(response: requests.Response | None) -> str | None:
    """The first structured service error code in ``response``'s JSON body."""
    if response is None:
        return None
    try:
        body = response.json()
    except Exception:
        return None
    for candidate in _iter_error_dicts(body):
        code = candidate.get("code") or candidate.get("error_code")
        if code is not None:
            return str(code)
    return None


def _is_schema_not_found(response: requests.Response | None) -> bool:
    """Whether ``response`` says the URL's schema can't be found (see ``errors.EXPLANATIONS``)."""
    found = _errors.explain(_errors.read_server_error(response))
    return found is not None and found.topic == _errors.SCHEMA_NOT_FOUND


def _chunk_group_error_detail(response: requests.Response | None) -> dict | None:
    if response is None:
        return None
    try:
        body = response.json()
    except Exception:
        return None
    for candidate in _iter_error_dicts(body):
        if candidate.get("code") in _CHUNK_GROUP_ERROR_CODES:
            return candidate
        message = str(candidate.get("message") or "")
        if candidate.get("chunk_group_id") and message == "request chunk group is missing chunks":
            return {
                **candidate,
                "code": "chunk_group_missing_chunks",
            }
    return None


_METRIC_IDENTITY_FIELDS = (
    "job_id",
    "sub_job_id",
    "sub_job_type",
    "source_job_id",
    "source_sub_job_id",
    "target_sub_job_id",
    "target_sub_job_ids",
    "request_id",
    "checkpoint_id",
)
_REQUEST_ID_RESULT_OPERATIONS = {
    "forward_backward",
    "forward",
    "generate",
    "generate_stream",
    "step",
    "save",
    "load",
    "weight_sync",
    "bootstrap_router_replay",
    "router_replay_discard",
    "reset_prefix_cache",
    "cancel_request",
}
_METRIC_ERROR_MESSAGE_LIMIT = 512


def _safe_metric_error_message(exc: BaseException) -> str:
    """Return a bounded, single-line error message with obvious secrets redacted."""
    message = " ".join(str(exc).split())
    message = _redact_secrets(message)
    return message[:_METRIC_ERROR_MESSAGE_LIMIT]


# Bound per-operation history so long polls (wait_for_job) stay cheap.
_MAX_TRACKED_SNOWFLAKE_REQUEST_IDS = 10


def _add_snowflake_request_id_to_error(
    exc: BaseException, request_id: str | None
) -> None:
    """Prefix the Snowflake request id to an error message so tracebacks carry it.

    The id goes first so it survives truncation of long messages, e.g. the
    512-character telemetry ``error_message``.
    """
    if not request_id or not exc.args or not isinstance(exc.args[0], str):
        return
    if request_id in exc.args[0]:
        return
    exc.args = (
        f"[snowflake request id: {request_id}] {exc.args[0]}",
        *exc.args[1:],
    )


def _snowflake_request_attributes(
    error: BaseException | None,
    request_ids: list[str],
) -> dict[str, Any]:
    """Snowflake request id attributes for an operation outcome.

    ``error.snowflake_request_id`` is the failing response's id, set only when
    that response carried the header. ``snowflake.request_ids`` is the
    operation's recent Snowflake request ids, newest last; no entry in it is
    implied to have failed.

    Returns:
        The attributes to record.
    """
    attributes: dict[str, Any] = {}
    if error is not None:
        request_id = _response_snowflake_request_id(getattr(error, "response", None))
        if request_id is not None:
            attributes["error.snowflake_request_id"] = request_id
            # Deprecated name for the same value; remove after one release.
            attributes["snowflake.request_id"] = request_id
    if request_ids:
        attributes["snowflake.request_ids"] = list(request_ids)
    return attributes


_E = TypeVar("_E", bound=BaseException)
_SERVER_FAILURE_ATTR = "_snowflake_server_failure"


def _server_failure(exc: _E, failed: bool = True) -> _E:
    """Mark ``exc`` as caused by a server outcome when ``failed`` is true.

    Marked errors (a request or job that ended ``failed``, a poll that timed
    out, a response payload that could not be decoded) carry no response of
    their own, so :func:`_log_untagged_request_id` names the operation's last
    Snowflake request id for them.

    Returns:
        `exc`, marked when `failed` is true.
    """
    if failed:
        try:
            setattr(exc, _SERVER_FAILURE_ATTR, True)
        except Exception:
            pass
    return exc


@contextlib.contextmanager
def _server_payload() -> Iterator[None]:
    """Treat decode errors in the enclosed code as server failures."""
    try:
        yield
    except ValueError as exc:
        raise _server_failure(exc)


def _log_untagged_request_id(
    operation: str,
    exc: BaseException,
    request_ids: list[str],
) -> None:
    """Log the last Snowflake request id for a server-side failure with no response.

    This is the fallback for :func:`_add_snowflake_request_id_to_error`, which
    tags any error that has a response. It covers:

    - transport errors with no response, such as a connection error or
      timeout after retries;
    - errors marked by :func:`_server_failure`: a request or job that ended
      ``failed``, a poll that timed out, or an undecodable response payload.

    It logs ``request_ids[-1]`` labeled "last" because that request did not
    necessarily fail. It logs nothing when the operation made no Snowflake
    requests, when the error has a response (already tagged, or the response
    lacked the header), or for any other error, such as client-side
    validation or a job that reached ``done`` or ``cancelled``. Telemetry
    still records ``snowflake.request_ids`` for those.
    """
    try:
        if getattr(exc, "response", None) is not None or not request_ids:
            return
        if not (
            isinstance(exc, requests.exceptions.RequestException)
            or getattr(exc, _SERVER_FAILURE_ATTR, False)
        ):
            return
        request_id = request_ids[-1]
        if request_id in str(exc):
            return
        logger.warning(
            "[last snowflake request id: %s] %s failed: %s",
            request_id,
            operation,
            _safe_metric_error_message(exc),
        )
    except Exception:
        logger.debug("client operation request id logging failed", exc_info=True)


def _metric_error_attributes(exc: BaseException) -> dict[str, Any]:
    attributes: dict[str, Any] = {"error.type": type(exc).__name__}
    response = getattr(exc, "response", None)
    if response is None:
        return attributes
    status_code = getattr(response, "status_code", None)
    if isinstance(status_code, int):
        attributes["error.http_status"] = status_code
    code = _response_error_code(response)
    if code is not None:
        attributes["error.code"] = code
    return attributes


def _metric_identity(
    operation: str,
    arguments: Mapping[str, Any],
    result: Any = None,
) -> dict[str, Any]:
    attributes = {}
    for field in _METRIC_IDENTITY_FIELDS:
        value = arguments.get(field)
        if value is not None:
            attributes[field] = (
                list(value) if isinstance(value, (list, tuple)) else value
            )
    if operation == "create_job" and "job_id" not in attributes:
        if isinstance(result, str):
            attributes["job_id"] = result
        elif isinstance(result, dict) and result.get("job_id") is not None:
            attributes["job_id"] = result["job_id"]
    if operation in _REQUEST_ID_RESULT_OPERATIONS and "request_id" not in attributes:
        if isinstance(result, str):
            attributes["request_id"] = result
        elif isinstance(result, dict) and result.get("request_id") is not None:
            attributes["request_id"] = result["request_id"]
        elif isinstance(getattr(result, "request_id", None), str):
            # Set on a waited generate's handle, and on the error raised for a failed request.
            attributes["request_id"] = result.request_id
    return attributes


def _track_operation(operation: str):
    """Record one outcome metric around a public client operation."""

    def decorate(method):
        signature = inspect.signature(method)

        @functools.wraps(method)
        def wrapped(self, *args, **kwargs):
            state = getattr(self, "_operation_metric_state", None)
            if state is None:
                return method(self, *args, **kwargs)
            active = getattr(state, "active", set())
            if active:
                return method(self, *args, **kwargs)
            # Snowflake request ids are tracked even with telemetry off so a
            # failure can still be logged with the id; only metrics need the
            # arguments.
            arguments = None
            if getattr(self, "_metric_emitter", None) is not None:
                try:
                    bound = signature.bind(self, *args, **kwargs)
                    bound.apply_defaults()
                    arguments = bound.arguments
                except TypeError:
                    return method(self, *args, **kwargs)
                except Exception:
                    logger.debug("client operation metric setup failed", exc_info=True)
                    return method(self, *args, **kwargs)
            active = set()
            active.add(operation)
            state.active = active
            state.attempt_count = 0
            state.request_count = 0
            state.snowflake_request_ids = []
            state.values = {}
            started = time.monotonic()
            try:
                result = method(self, *args, **kwargs)
            except (DownloadCancelled, KeyboardInterrupt):
                # The caller asked to stop: not a failure.
                if arguments is not None:
                    self._emit_operation_outcome(
                        operation, started, arguments, cancelled=True
                    )
                raise
            except Exception as exc:
                # Errors wrapped after _send (e.g. chunk-group errors) still
                # carry the failing response.
                _add_snowflake_request_id_to_error(
                    exc, _response_snowflake_request_id(getattr(exc, "response", None))
                )
                if getattr(exc, "response", None) is not None:
                    try:  # any error raised in place of an HTTP error still says what the answer said
                        _errors.carry(exc)
                    except Exception:  # noqa: BLE001 - never replace the error being raised
                        logger.debug("could not add the server's error fields to an error", exc_info=True)
                _log_untagged_request_id(operation, exc, state.snowflake_request_ids)
                if arguments is not None:
                    self._emit_operation_outcome(
                        operation,
                        started,
                        arguments,
                        error=exc,
                    )
                raise
            else:
                if arguments is not None:
                    self._emit_operation_outcome(
                        operation,
                        started,
                        arguments,
                        result=result,
                    )
                return result
            finally:
                state.active = set()
                state.attempt_count = 0
                state.request_count = 0
                state.snowflake_request_ids = []
                state.values = {}

        return wrapped

    return decorate


def _is_chunk_post_transient(exc: BaseException) -> bool:
    if isinstance(exc, requests.exceptions.HTTPError):
        if _chunk_group_error_detail(exc.response) is not None:
            return False
    return _is_transient(exc)


def _is_account_list_transient(exc: BaseException) -> bool:
    # The account-level job list answers 404 when it is not enabled for the
    # account, which no retry fixes.
    if isinstance(exc, requests.exceptions.HTTPError):
        if exc.response is not None and exc.response.status_code == 404:
            return False
    return _is_transient(exc)


# ─── Account-level job list: one page at a time ──────────────────────────


def _account_list_error(
    exc: requests.exceptions.HTTPError, *, page_token_sent: bool
) -> requests.exceptions.HTTPError | None:
    """The typed error for an account-list page failure, or None to raise ``exc`` as is."""
    response = exc.response
    if response is None:
        return None
    try:
        body = response.json()
    except Exception:
        body = None
    messages = [
        candidate["message"]
        for candidate in _iter_error_dicts(body)
        if isinstance(candidate.get("message"), str)
    ]
    error = _account_jobs.page_error(
        response, exc.request, messages=messages, page_token_sent=page_token_sent
    )
    if error is not None:
        _add_snowflake_request_id_to_error(error, _response_snowflake_request_id(response))
        _errors.carry(error)
    return error


def _is_connect_error(exc: BaseException) -> bool:
    """Only failures proving the request never reached the server (safe for create_job)."""
    if isinstance(exc, requests.exceptions.ConnectTimeout):
        return True
    if isinstance(exc, requests.exceptions.ConnectionError):
        cause = exc.args[0] if exc.args else None
        reason = getattr(cause, "reason", None)
        return isinstance(cause, NewConnectionError) or isinstance(reason, NewConnectionError)
    return False


# Statuses that turn a generate away before any generation starts (see
# _TRANSIENT_STATUSES), so resending one cannot run it twice.
_WAITING_GENERATE_RETRY_STATUSES = frozenset({429, 404, 409, 307, 308})


def _is_waiting_generate_retryable(exc: BaseException) -> bool:
    """Whether a waiting generate may be retried after this failure.

    Only failures that come before it starts qualify: a connection that was never opened
    (not a TLS failure), or a status above.

    A read timeout, a reset after send, or any 5xx is raised rather than resent:
    the service may already be generating, and a gateway can answer 503 or 504
    after the backend accepted the call. A job-not-found 404 is final, except
    within the 120 s grace for a job this client just created (see
    ``_definitive_not_found``).

    Returns:
        True when the failure may be retried.
    """
    if isinstance(exc, requests.exceptions.HTTPError):
        resp = exc.response
        if resp is None or resp.status_code not in _WAITING_GENERATE_RETRY_STATUSES:
            return False
        return _chunk_group_error_detail(resp) is None
    return _is_connect_error(exc)


# ─── Canonical types ─────────────────────────────────────────────────────


@dataclass(frozen=True)
class GenerateHandle:
    """The result of a `generate` call that waits for the generation.

    Attributes:
        request_id: The ID of the generate request. Pass it to `poll_request` when `result` is
            `None`.
        result: The complete result, as `poll_request` would return it, if the generation
            finished successfully while the server held the call. Otherwise `None`, and you poll
            for the result.
    """

    request_id: str
    # Left out of the hash, which would fail on a dict; equality still compares it.
    result: dict | None = field(hash=False)


class JobType(str, Enum):
    """The type of a sub-job.

    `LOG_PROBABILITY` is part of the schema, but you can't submit it. To get per-token log
    probabilities, use `forward` on a training sub-job.
    """

    TRAINING = "training"
    SAMPLING = "sampling"
    LOG_PROBABILITY = "log_probability"  # Schema value; submission is unsupported.


_LOG_PROBABILITY_JOB_TYPE_ALIASES = frozenset({"log_probability", "log_prob"})
_UNSUPPORTED_LOG_PROBABILITY_MESSAGE = (
    "log_probability sub-jobs are not currently supported"
)


def _normalized_job_type(job_type: Any) -> str:
    """Short-form ``job_type`` for raw bodies, which may use the enum spelling."""
    if not isinstance(job_type, str):
        return ""
    return job_type.strip().lower().removeprefix("job_type_")


def _is_log_probability_job_type(job_type: Any) -> bool:
    return _normalized_job_type(job_type) in _LOG_PROBABILITY_JOB_TYPE_ALIASES


def _reject_log_probability_sub_job(job_type: Any, *, location: str) -> None:
    if _is_log_probability_job_type(job_type):
        raise ValueError(f"{location}: {_UNSUPPORTED_LOG_PROBABILITY_MESSAGE}")


class Hardware(str, Enum):
    """The GPU type for a job or a capacity query.

    If you omit the hardware, the job or query uses `H200`. A value that isn't one of these is
    rejected before the request is sent. String values are case-sensitive: `"h200"` is rejected.
    """

    H200 = "H200"
    B200 = "B200"
    B300 = "B300"


def _hardware_wire(hardware: Hardware | str) -> str:
    """Return the wire spelling for ``hardware``."""
    if isinstance(hardware, Hardware):
        return hardware.value
    try:
        return Hardware(hardware).value
    except ValueError as exc:
        allowed = ", ".join(member.value for member in Hardware)
        raise ValueError(f"hardware must be one of {allowed}, got {hardware!r}") from exc


# ``get_capacity_breakdown`` dimensions, statuses, and the job types always
# reported under ``job_type``, in order.
_CAPACITY_BREAKDOWN_DIMENSIONS = ("job_type", "submitted_by")
_CAPACITY_BREAKDOWN_JOB_TYPES = ("TRAINING", "SAMPLING", "LOG_PROBABILITY")


def _capacity_totals(body: Mapping[str, Any]) -> dict:
    """Return the six ``/capacity`` totals, filling proto3-omitted defaults."""
    return {
        "has_reservation": bool(body.get("has_reservation", False)),
        "max_total_gpus": int(body.get("max_total_gpus", 0)),
        "reserved_gpus": int(body.get("reserved_gpus", 0)),
        "in_use_gpus": int(body.get("in_use_gpus", 0)),
        "pending_gpus": int(body.get("pending_gpus", 0)),
        "available_gpus": int(body.get("available_gpus", 0)),
    }


def _capacity_breakdown_dimensions(dimensions: Any) -> tuple[str, ...]:
    """Validate ``get_capacity_breakdown(dimensions=...)`` before any request."""
    try:
        names = tuple(dimensions)
    except TypeError:
        names = ()
    if not names or not all(
        isinstance(name, str) and name in _CAPACITY_BREAKDOWN_DIMENSIONS
        for name in names
    ):
        allowed = ", ".join(_CAPACITY_BREAKDOWN_DIMENSIONS)
        raise ValueError(
            f"dimensions must be a non-empty iterable of {allowed} "
            f"(not a string), got {dimensions!r}"
        )
    # Use our own strings: a str Enum member equal to a name formats differently.
    return tuple(
        _CAPACITY_BREAKDOWN_DIMENSIONS[_CAPACITY_BREAKDOWN_DIMENSIONS.index(name)]
        for name in names
    )


def _capacity_breakdown(
    body: Mapping[str, Any], dimensions: tuple[str, ...]
) -> dict[str, Any]:
    """Normalize ``breakdown``, trusting the data over the status label.

    Groups are kept whenever the server sends them, and ``status`` is passed
    through as sent. Only a missing status is derived: ``OK`` with groups,
    ``UNAVAILABLE`` without (also for a dimension the server left out).

    Returns:
        The normalized breakdown.
    """
    raw = body.get("breakdown")
    if not isinstance(raw, dict):
        raw = {}
    breakdown: dict[str, Any] = {
        "job_count": int(raw.get("job_count", 0)),
        "truncated": bool(raw.get("truncated", False)),
        "unsupported_dimensions": list(raw.get("unsupported_dimensions") or []),
    }
    for dimension in dict.fromkeys(dimensions):
        section = raw.get(f"by_{dimension}")
        if not isinstance(section, dict):
            section = {}
        groups = section.get("groups")
        has_groups = isinstance(groups, list) and bool(groups)
        status = section.get("status") or ("OK" if has_groups else "UNAVAILABLE")
        if not has_groups:
            rendered_groups = []
        elif dimension == "job_type":
            rendered_groups = _capacity_job_type_groups(groups)
        else:
            rendered_groups = [_capacity_submitted_by_group(group) for group in groups]
        breakdown[f"by_{dimension}"] = {"status": status, "groups": rendered_groups}
    return breakdown


def _capacity_job_type_groups(groups: list[Mapping[str, Any]]) -> list[dict]:
    """Known job types first, zero-filled and in order, then any others as sent."""
    counts = ("in_use_gpus", "pending_gpus", "sub_job_count")
    known: dict[str, dict[str, Any]] = {
        job_type: {"job_type": job_type, **dict.fromkeys(counts, 0)}
        for job_type in _CAPACITY_BREAKDOWN_JOB_TYPES
    }
    others = []
    for group in groups:
        job_type = group.get("job_type")
        row: dict[str, Any] | None = None
        if isinstance(job_type, str):
            job_type = job_type.removeprefix("JOB_TYPE_")
            row = known.get(job_type)
        if row is None:
            row = {"job_type": job_type, **dict.fromkeys(counts, 0)}
            others.append(row)
        for key in counts:
            row[key] += int(group.get(key, 0))
    return [*known.values(), *others]


def _capacity_submitted_by_group(group: Mapping[str, Any]) -> dict:
    """Normalize one ``by_submitted_by`` group; only a ``USER`` row names anyone."""
    user = group.get("kind") == "USER"
    return {
        "kind": group.get("kind"),
        "submitted_by": group.get("submitted_by") if user else None,
        "is_caller": bool(group.get("is_caller", False)) if user else False,
        "in_use_gpus": int(group.get("in_use_gpus", 0)),
        "pending_gpus": int(group.get("pending_gpus", 0)),
        "job_count": int(group.get("job_count", 0)),
    }


def _effective_primerl_config(extra: dict) -> dict:
    prime_rl = extra.get("prime_rl")
    if isinstance(prime_rl, dict):
        # The training runtime expands the nested prime_rl block over the training
        # config, so validate the same effective values here.
        return {**extra, **prime_rl}
    return extra


def _validate_primerl_lm_head_config(extra: dict, *, location: str) -> None:
    cfg = _effective_primerl_config(extra)
    fused_cross_entropy = cfg.get("fused_cross_entropy", "liger")
    if fused_cross_entropy is False:
        return

    token_chunk_size = cfg.get("fused_lm_head_token_chunk_size")
    token_chunked_lm_head = isinstance(token_chunk_size, int) and not isinstance(token_chunk_size, bool)
    if cfg.get("fp32_lm_head", False) or token_chunked_lm_head:
        raise ValueError(
            f"{location} cannot combine fused_cross_entropy with "
            "fp32_lm_head or fused_lm_head_token_chunk_size. "
            "Set fused_cross_entropy=false to use fp32/chunked LM head, "
            "or remove fp32/chunked LM-head knobs to use fused CE."
        )


class TrainingConfig(BaseModel):
    """The training settings of a training sub-job.

    The `optimizer` is checked and rewritten into a standard form when you create the object. A
    block that holds only `gradient_clipping` moves that value to the `gradient_clipping` field
    and leaves `optimizer` empty. Other fields that you pass are kept in `model_extra` and sent to
    the service, but not all unchanged. A `peft_config` is checked and rewritten into a standard
    form, and a `ds_config` that uses DeepSpeed ZeRO stage 3 is rejected. In the other fields and in
    a `prime_rl` block, `fp32_lm_head` and `fused_lm_head_token_chunk_size` are rejected unless
    `fused_cross_entropy` is `false`. An invalid value raises `pydantic.ValidationError`.

    Attributes:
        optimizer: The optimizer settings, such as `{"name": "AdamW", "lr": 1e-4}`.
        max_seq_len: The maximum sequence length for training. Must be greater than 0.
        train_batch_size: The training batch size. Must be greater than 0.
        n_gpus: The number of GPUs, which is the data-parallel size. Must be greater than 0.
        gradient_clipping: The gradient clipping threshold.
        multiplex_job_id: The sub-job, as `{job_id}:{sub_job_type}:{index}`, in another job
            whose GPUs this sub-job shares.
        load_optimizer_states: Whether to load optimizer states when you resume from a
            checkpoint. Set it to `False` when the number of GPUs changes.
    """

    optimizer: dict = PydanticField(description="Optimizer config dict (e.g. {name: AdamW, lr: 1e-4}).")
    max_seq_len: int = PydanticField(gt=0, description="Maximum sequence length for training.")
    train_batch_size: int = PydanticField(gt=0, description="Global batch size across all GPUs.")
    n_gpus: int = PydanticField(gt=0, description="Number of GPUs (data-parallel size).")
    gradient_clipping: float | None = PydanticField(default=None, description="Optional gradient clipping threshold.")
    multiplex_job_id: str | None = PydanticField(default=None, description="Optional multiplex job identifier.")
    load_optimizer_states: bool | None = PydanticField(default=None, description="Whether to load optimizer states from checkpoints. Set to False when changing DP size.")

    model_config = ConfigDict(extra="allow", validate_assignment=True)

    @model_validator(mode="before")
    @classmethod
    def _flatten_legacy_extra(cls, data: Any) -> Any:
        if isinstance(data, dict) and "extra" in data:
            extra = data.pop("extra")
            if isinstance(extra, dict):
                for k, v in extra.items():
                    data.setdefault(k, v)
        return data

    @model_validator(mode="after")
    def _check_optimizer(self) -> "TrainingConfig":
        # object.__setattr__ writes the already-normalized values without
        # re-entering assignment validation. create_job posts to_wire() of this
        # instance, so the rewrite has to land here.
        optimizer, hoisted_gradient_clipping = normalize_optimizer_config(
            self.optimizer, location="training.optimizer"
        )
        object.__setattr__(self, "optimizer", optimizer)
        if self.gradient_clipping is None and hoisted_gradient_clipping is not None:
            object.__setattr__(self, "gradient_clipping", hoisted_gradient_clipping)
        # Checked after the hoist: a clip-only block canonicalizes to ``{}`` and
        # is still a complete config, so only a block that says nothing at all
        # is an error.
        if not self.optimizer and self.gradient_clipping is None:
            raise ValueError("training.optimizer is required and must be a non-empty dict")
        extra = self.model_extra or {}
        _validate_primerl_lm_head_config(extra, location="training.extra")
        _reject_zero_stage_3(extra.get("ds_config"), location="training.extra.ds_config")
        prime_rl = extra.get("prime_rl")
        if isinstance(prime_rl, dict):
            _validate_primerl_lm_head_config(prime_rl, location="training.extra.prime_rl")
        if "peft_config" in extra:
            extra["peft_config"] = normalize_lora_peft_config(
                extra["peft_config"], location="training.extra.peft_config"
            )
        return self

    def validate(self) -> None:
        """Check the current values again.

        Raises:
            pydantic.ValidationError: If a value isn't valid.
        """
        self.__class__.model_validate(self.model_dump(by_alias=True))

    def to_wire(self) -> dict:
        """Return the settings in the form that the service accepts.

        Returns:
            The settings as a dictionary.
        """
        out: dict = {
            "optimizer": self.optimizer,
            "max_seq_len": self.max_seq_len,
            "train_batch_size": self.train_batch_size,
            "n_gpus": self.n_gpus,
        }
        if self.gradient_clipping is not None:
            out["gradient_clipping"] = self.gradient_clipping
        if self.multiplex_job_id is not None:
            out["multiplex_job_id"] = self.multiplex_job_id
        if self.load_optimizer_states is not None:
            out["load_optimizer_states"] = self.load_optimizer_states
        for k, v in (self.model_extra or {}).items():
            out.setdefault(k, v)
        return out


class InferenceConfig(BaseModel):
    """The sampling settings of a sampling sub-job.

    Other fields that you pass are kept in `model_extra` and sent to the service. A
    `peft_config` is checked and rewritten into a standard form, and the rest are sent
    unchanged. An invalid value raises `pydantic.ValidationError`.

    Attributes:
        max_seq_len: The maximum sequence length for sampling. Must be greater than 0.
        n_gpus: The number of GPUs. Must be greater than 0.
        multiplex_job_id: The sub-job, as `{job_id}:{sub_job_type}:{index}`, in another job
            whose GPUs this sub-job shares.
    """

    max_seq_len: int = PydanticField(gt=0, description="Maximum sequence length for inference.")
    n_gpus: int = PydanticField(gt=0, description="Number of GPUs for inference.")
    multiplex_job_id: str | None = PydanticField(default=None, description="Optional multiplex job identifier.")

    model_config = ConfigDict(extra="allow", validate_assignment=True)

    @model_validator(mode="before")
    @classmethod
    def _flatten_legacy_extra(cls, data: Any) -> Any:
        if isinstance(data, dict) and "extra" in data:
            extra = data.pop("extra")
            if isinstance(extra, dict):
                for k, v in extra.items():
                    data.setdefault(k, v)
        return data

    @model_validator(mode="after")
    def _check_peft_config(self) -> "InferenceConfig":
        extra = self.model_extra or {}
        if "peft_config" in extra:
            extra["peft_config"] = normalize_lora_peft_config(
                extra["peft_config"], location="sampling.extra.peft_config"
            )
        return self

    def validate(self) -> None:
        """Check the current values again.

        Raises:
            pydantic.ValidationError: If a value isn't valid.
        """
        self.__class__.model_validate(self.model_dump(by_alias=True))

    def to_wire(self) -> dict:
        """Return the settings in the form that the service accepts.

        Returns:
            The settings as a dictionary.
        """
        out: dict = {"max_seq_len": self.max_seq_len, "n_gpus": self.n_gpus}
        if self.multiplex_job_id is not None:
            out["multiplex_job_id"] = self.multiplex_job_id
        for k, v in (self.model_extra or {}).items():
            out.setdefault(k, v)
        return out


class SubJobConfig(BaseModel):
    """One sub-job of a job.

    Build one with `SubJobConfig.training_job` or `SubJobConfig.sampling_job`, and pass a list of
    them to `CortexTrainingClient.create_job`. A training sub-job sets `training`, and a sampling
    sub-job sets `sampling`. They can't both be set.

    Attributes:
        job_type: The type of the sub-job.
        model_name: The model to use, such as `"Qwen/Qwen3-8B"`.
        training: The training settings. Required for a training sub-job.
        sampling: The sampling settings. Required for a sampling sub-job.
        global_batch_size: The batch size across all GPUs.
        dtype: The model data type, such as `"bfloat16"`.
        seed: The random seed.
        model_post_init_ops: The post-initialization operations to run on the model.
        source_checkpoint_info: The checkpoint to start from when the job is created.
    """

    job_type: JobType = PydanticField(description="Sub-job type (training, sampling, or log_probability).")
    model_name: str = PydanticField(min_length=1, description="Model identifier (e.g. Qwen/Qwen3-8B).")
    training: TrainingConfig | None = PydanticField(default=None, description="Training config; required for training sub-jobs.")
    sampling: InferenceConfig | None = PydanticField(default=None, description="Inference config; required for sampling/log-prob sub-jobs.")
    global_batch_size: int | None = PydanticField(default=None, description="Global batch size across all GPUs.")
    dtype: str | None = PydanticField(default=None, description="Model dtype (e.g. bfloat16).")
    seed: int | None = PydanticField(default=None, description="Random seed.")
    model_post_init_ops: list[str] | None = PydanticField(default=None, alias="model_post_init", description="List of post-initialization operations.")
    source_checkpoint_info: dict | None = PydanticField(default=None, description="Checkpoint to resume from at creation time.")

    model_config = ConfigDict(extra="forbid", populate_by_name=True, validate_assignment=True)

    @model_validator(mode="after")
    def _check_job_type(self) -> "SubJobConfig":
        if self.training is not None and self.sampling is not None:
            raise ValueError("sub_job.training and sub_job.sampling are mutually exclusive")
        if self.job_type == JobType.TRAINING:
            if self.training is None:
                raise ValueError("training sub-job requires a `training` block")
        elif self.job_type in (JobType.SAMPLING, JobType.LOG_PROBABILITY):
            if self.sampling is None:
                raise ValueError(f"{self.job_type.value} sub-job requires a `sampling` block")
        return self

    @classmethod
    def training_job(
        cls,
        model_name: str,
        *,
        optimizer: dict,
        max_seq_len: int,
        train_batch_size: int,
        n_gpus: int,
        gradient_clipping: float | None = None,
        multiplex_job_id: str | None = None,
        load_optimizer_states: bool | None = None,
        extra_training: dict | None = None,
        global_batch_size: int | None = None,
        dtype: str | None = None,
        seed: int | None = None,
        model_post_init: list[str] | None = None,
        source_checkpoint_info: dict | None = None,
    ) -> "SubJobConfig":
        """Build a training sub-job.

        Args:
            model_name: The model to train, such as `"Qwen/Qwen3-1.7B"`.
            optimizer: The optimizer settings, such as `{"name": "AdamW", "lr": 0.0001}`.
            max_seq_len: The maximum sequence length for training.
            train_batch_size: The training batch size.
            n_gpus: The number of GPUs, which is the data-parallel size.
            gradient_clipping: The gradient clipping threshold.
            multiplex_job_id: The sub-job, as `{job_id}:{sub_job_type}:{index}`, in another job
                whose GPUs this sub-job shares.
            load_optimizer_states: Whether to load optimizer states when you resume from a
                checkpoint. Set it to `False` when you load across different numbers of GPUs
                (`n_gpus`), because the optimizer states are split across GPUs and can't be resized.
                If you omit it, the service default is `True`. You can set it only when you create
                the job.
            extra_training: More training settings, such as `model_provider`, `ds_config`, and
                `peft_config`. Keys that have their own argument are ignored. The settings are
                checked as `TrainingConfig` describes: a `peft_config` is rewritten into a
                standard form, and a ZeRO stage 3 `ds_config` is rejected.
            global_batch_size: The batch size across all GPUs.
            dtype: The model data type, such as `"bfloat16"`.
            seed: The random seed.
            model_post_init: The post-initialization operations to run on the model.
            source_checkpoint_info: The checkpoint to start from when the job is created, such as
                `{"checkpoint_id": "...", "source_job_id": "..."}`.

        Returns:
            A `SubJobConfig` for a training sub-job.

        Raises:
            pydantic.ValidationError: If a value isn't valid, including a setting in
                `extra_training` that `TrainingConfig` rejects.
        """
        _typed_training = set(TrainingConfig.model_fields.keys())
        passthrough_training = {k: v for k, v in (extra_training or {}).items() if k not in _typed_training}
        return cls(
            job_type=JobType.TRAINING,
            model_name=model_name,
            training=TrainingConfig(
                optimizer=optimizer,
                max_seq_len=max_seq_len,
                train_batch_size=train_batch_size,
                n_gpus=n_gpus,
                gradient_clipping=gradient_clipping,
                multiplex_job_id=multiplex_job_id,
                load_optimizer_states=load_optimizer_states,
                **passthrough_training,
            ),
            global_batch_size=global_batch_size,
            dtype=dtype,
            seed=seed,
            model_post_init=model_post_init,
            source_checkpoint_info=source_checkpoint_info,
        )

    @classmethod
    def sampling_job(
        cls,
        model_name: str,
        *,
        max_seq_len: int,
        n_gpus: int,
        multiplex_job_id: str | None = None,
        extra_sampling: dict | None = None,
        job_type: JobType = JobType.SAMPLING,
        global_batch_size: int | None = None,
        dtype: str | None = None,
        seed: int | None = None,
        model_post_init: list[str] | None = None,
        source_checkpoint_info: dict | None = None,
    ) -> "SubJobConfig":
        """Build a sampling sub-job.

        Args:
            model_name: The model to sample from, such as `"Qwen/Qwen3-1.7B"`.
            max_seq_len: The maximum sequence length for sampling.
            n_gpus: The number of GPUs.
            multiplex_job_id: The sub-job, as `{job_id}:{sub_job_type}:{index}`, in another job
                whose GPUs this sub-job shares.
            extra_sampling: More sampling settings, such as `gpu_memory_utilization` and
                `vllm_config`, sent as given except that a `peft_config` is checked and rewritten
                into a standard form. Keys that have their own argument are ignored.
            job_type: Kept for compatibility. Only `JobType.SAMPLING` is accepted.
            global_batch_size: The batch size across all GPUs.
            dtype: The model data type, such as `"bfloat16"`.
            seed: The random seed.
            model_post_init: The post-initialization operations to run on the model.
            source_checkpoint_info: The checkpoint to start from when the job is created, such as
                `{"checkpoint_id": "...", "source_job_id": "..."}`.

        Returns:
            A `SubJobConfig` for a sampling sub-job.

        Raises:
            ValueError: If `job_type` isn't `JobType.SAMPLING`.
            pydantic.ValidationError: If a value isn't valid, including an invalid `peft_config`
                in `extra_sampling`.
        """
        _reject_log_probability_sub_job(job_type, location="sampling_job().job_type")
        if job_type != JobType.SAMPLING:
            raise ValueError(f"sampling_job() only accepts SAMPLING, got {job_type!r}")
        _typed_sampling = set(InferenceConfig.model_fields.keys())
        passthrough_sampling = {k: v for k, v in (extra_sampling or {}).items() if k not in _typed_sampling}
        return cls(
            job_type=job_type,
            model_name=model_name,
            sampling=InferenceConfig(
                max_seq_len=max_seq_len,
                n_gpus=n_gpus,
                multiplex_job_id=multiplex_job_id,
                **passthrough_sampling,
            ),
            global_batch_size=global_batch_size,
            dtype=dtype,
            seed=seed,
            model_post_init=model_post_init,
            source_checkpoint_info=source_checkpoint_info,
        )

    def validate(self) -> None:
        """Check the current values again.

        Raises:
            pydantic.ValidationError: If a value isn't valid.
        """
        self.__class__.model_validate(self.model_dump(by_alias=True))

    def to_wire(self) -> dict:
        """Return the sub-job in the form that the service accepts.

        Returns:
            The sub-job as a dictionary.
        """
        wire: dict = {
            "job_type": self.job_type.value,
            "model_name": self.model_name,
        }
        if self.global_batch_size is not None:
            wire["global_batch_size"] = self.global_batch_size
        if self.dtype is not None:
            wire["dtype"] = self.dtype
        if self.seed is not None:
            wire["seed"] = self.seed
        if self.model_post_init_ops is not None:
            wire["model_post_init"] = list(self.model_post_init_ops)
        if self.training is not None:
            wire["training_config"] = self.training.to_wire()
        if self.sampling is not None:
            wire["inference_config"] = self.sampling.to_wire()
        if self.source_checkpoint_info is not None:
            wire["source_checkpoint_info"] = self.source_checkpoint_info
        return wire


def _reject_zero_stage_3(ds_config: Any, *, location: str) -> None:
    """Reject DeepSpeed ZeRO stage 3, which the service does not support."""
    zero_config = ds_config.get("zero_optimization") if isinstance(ds_config, dict) else None
    stage = zero_config.get("stage") if isinstance(zero_config, dict) else None
    try:
        stage = int(stage) if stage is not None else None
    except (TypeError, ValueError):
        return
    if stage is not None and stage >= 3:
        raise ValueError(
            f"{location}.zero_optimization.stage={stage} (ZeRO-3) is not supported; use stage 1 or 2, "
            "with zero_optimization.offload_optimizer for CPU optimizer offload."
        )


# ``model_provider`` names the client accepts but the server does not yet, and
# the name each is sent as. Drop an entry once the server accepts the new name.
_MODEL_PROVIDER_WIRE_ALIASES = {"arctic": "prime_rl"}


def _validate_raw_sub_job_configs(sub_job_configs: list) -> None:
    """Validate a raw create-job body in place: canonicalize every ``peft_config`` and reject ZeRO-3.

    The typed path validates these through :class:`TrainingConfig` /
    :class:`InferenceConfig`; this gives raw bodies the same guarantee so an
    adapter that weight sync cannot carry, or an unsupported ZeRO stage, is
    rejected before the request is sent. A training ``model_provider`` of
    ``"arctic"`` is rewritten to ``"prime_rl"``, the name the server accepts.
    Everything else in the body, including ``optimizer``, is forwarded as given.
    """
    for index, sub_job in enumerate(sub_job_configs):
        if not isinstance(sub_job, dict):
            continue
        job_type = _normalized_job_type(sub_job.get("job_type"))
        config_key = "training_config" if job_type == JobType.TRAINING.value else "inference_config"
        job_config = sub_job.get(config_key)
        if job_type == JobType.TRAINING.value and isinstance(job_config, dict):
            _reject_zero_stage_3(
                job_config.get("ds_config"),
                location=f"sub_job_configs[{index}].training_config.ds_config",
            )
            provider = job_config.get("model_provider")
            if isinstance(provider, str) and provider in _MODEL_PROVIDER_WIRE_ALIASES:
                job_config["model_provider"] = _MODEL_PROVIDER_WIRE_ALIASES[provider]
        peft_config = job_config.get("peft_config") if isinstance(job_config, dict) else None
        if peft_config is None:
            continue
        job_config["peft_config"] = normalize_lora_peft_config(
            peft_config,
            location=f"sub_job_configs[{index}].{config_key}.peft_config",
        )


# ─── Relaunching a job ───────────────────────────────────────────────────

# The CreateJob fields a Get job record holds besides its sub-jobs (all but
# experiment_name, which the job's experiment run has). job_id is not one: the
# service gives each new job its own and rejects one in the body.
_RELAUNCH_JOB_FIELDS = ("hardware", "comment", "experiment_name", "idle_timeout_seconds", "pending_timeout_seconds")
# The timeouts a job that sets none runs with: the service's defaults, as section
# 5.1 of docs/reference/rest-api.md gives them. A record has a timeout only when
# it was set, so a body states these for one that was not.
_DEFAULT_IDLE_TIMEOUT_SECONDS = 1800
_DEFAULT_PENDING_TIMEOUT_SECONDS = 86_400


def _validate_idle_timeout_seconds(value: Any) -> int:
    """Validate an ``idle_timeout_seconds`` value (0 or 300 to 604800 seconds)."""
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError("idle_timeout_seconds must be an integer")
    if value != 0 and not (300 <= value <= 604_800):
        raise ValueError("idle_timeout_seconds must be 0 or between 300 and 604800")
    return value
# A sub-job's CreateJob fields that its record entry can leave out when unset; a
# body has each, null for the service's default.
_RELAUNCH_SUB_JOB_FIELDS = ("dtype", "seed", "source_checkpoint_info")
# A sub-job entry's fields the service adds.
_SUB_JOB_SERVICE_FIELDS = frozenset({"sub_job_id", "status"})


def _whole_numbers_as_ints(value: Any) -> Any:
    """``value`` with each whole float as an int.

    Until the service reports a sub-job's effective config it returns the submitted
    one with every number a float (``"n_gpus": 4.0``), and a LoRA ``r`` of ``8.0``
    fails ``peft_config`` validation.

    Returns:
        The value with whole floats as ints, in the same shape.
    """
    if isinstance(value, float) and value.is_integer():
        return int(value)
    if isinstance(value, Mapping):
        return {key: _whole_numbers_as_ints(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_whole_numbers_as_ints(item) for item in value]
    return value


def create_job_body_from_job(job: Mapping[str, Any], *, experiment_name: str | None = None) -> dict:
    """Build a request body that launches a job configured like an existing job.

    The body has every field that you can set on a job, each with the value the job runs with:
    its `hardware`, `comment`, timeouts, and `experiment_name`, and its sub-jobs as
    `sub_job_configs`. A timeout that the job didn't set is the service's default. A `comment`,
    `seed`, `dtype`, or `source_checkpoint_info` that the job record leaves out is `None`, and
    so is `experiment_name` when you don't pass one. The fields the service adds, such as
    `job_id`, `status`, and the times, are left out. A sub-job that started from external
    weights has `source_checkpoint_info.external_stage_path` set to `None`, for you to fill in,
    because the job record doesn't say which weights. For a model-deployment job, the
    `experiment_name` argument is ignored and a timeout that the job didn't set isn't filled in.

    Pass the body to `create_job_from_body`.

    Args:
        job: A job, as `get_job` returns it.
        experiment_name: The experiment for the new job. Use the job's experiment, from
            `get_experiment_run`, to add the new job as a run of it. If you omit it,
            `experiment_name` is `None` and the server creates an experiment.

    Returns:
        The request body, as a dictionary.

    Raises:
        ValueError: If the job has no sub-jobs or no `hardware`. The second happens when the
            service couldn't read the job, so try again.
    """
    sub_jobs = job.get("sub_jobs") if isinstance(job, Mapping) else None
    if not isinstance(sub_jobs, list) or not sub_jobs:
        raise ValueError("the job record has no sub_jobs to copy")
    if not job.get("hardware"):
        raise ValueError("the job record has no hardware: the service could not read the job's details; try again")
    body: dict[str, Any] = {key: job.get(key) for key in _RELAUNCH_JOB_FIELDS}
    if _model_deployment_sub_job(job) is None:
        if body["idle_timeout_seconds"] is None:
            body["idle_timeout_seconds"] = _DEFAULT_IDLE_TIMEOUT_SECONDS
        if body["pending_timeout_seconds"] is None:
            body["pending_timeout_seconds"] = _DEFAULT_PENDING_TIMEOUT_SECONDS
        body["experiment_name"] = experiment_name
    configs = []
    for index, sub_job in enumerate(sub_jobs):
        if not isinstance(sub_job, Mapping):
            raise ValueError(f"sub_jobs[{index}] is not an object")
        config = {key: value for key, value in sub_job.items() if key not in _SUB_JOB_SERVICE_FIELDS}
        for key in _RELAUNCH_SUB_JOB_FIELDS:
            config.setdefault(key, None)
        source = config["source_checkpoint_info"]
        if isinstance(source, Mapping):
            # The service reports is_external, and rejects it on create, in place of
            # the stage path it never returns.
            config["source_checkpoint_info"] = ({"external_stage_path": None} if source.get("is_external")
                                                else {k: v for k, v in source.items() if k != "is_external"})
        configs.append(config)
    body["sub_job_configs"] = configs
    return _whole_numbers_as_ints(body)


# ─── Model deployments ───────────────────────────────────────────────────


def _model_deployment_sub_job(job: Any) -> dict[str, Any] | None:
    """Return a job's sub-job if the job is an ``EVALUATION`` or ``PRODUCTION`` deployment, else ``None``."""
    if not isinstance(job, dict):
        return None
    sub_jobs = job.get("sub_jobs")
    if not isinstance(sub_jobs, list) or len(sub_jobs) != 1:
        return None
    sub_job = sub_jobs[0]
    if not isinstance(sub_job, dict):
        return None
    if _normalized_job_type(sub_job.get("job_type")) != JobType.SAMPLING.value:
        return None
    inference_config = sub_job.get(WIRE_INFERENCE_CONFIG)
    if not isinstance(inference_config, dict):
        return None
    if inference_config.get(WIRE_DEPLOYMENT_CLASS) not in MODEL_DEPLOYMENT_CLASSES:
        return None
    return sub_job


def _model_deployment_status(job: Mapping[str, Any]) -> str:
    """Derive the customer-facing deployment status from one job response."""
    status = CortexTrainingClient._normalize_job_status(job.get(JOB_FIELD_STATUS))
    if status in JOB_STATUS_TO_DEPLOYMENT_STATUS:
        return JOB_STATUS_TO_DEPLOYMENT_STATUS[status]
    # A state this client doesn't know yet is shown as-is rather than guessed.
    return status.upper() if status else DEPLOYMENT_STATUS_UNKNOWN


def _deployment_int(value: Any, *, location: str) -> int:
    """Read a positive whole number from a job response, which may arrive as a float."""
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(value)
        or int(value) != value
        or value <= 0
    ):
        raise ValueError(f"invalid marked deployment: {location} must be a positive integer")
    return int(value)


def _model_deployment_metadata(
    job: Mapping[str, Any],
    deployment_id: str,
    *,
    base_url: str | None = None,
    engine_options: bool = False,
) -> dict[str, Any]:
    """Render one marked job without exposing its backing job or sub-job IDs."""
    sub_job = _model_deployment_sub_job(job)
    if sub_job is None:
        raise ValueError("the requested resource is not a model deployment")
    inference_config = sub_job[WIRE_INFERENCE_CONFIG]
    vllm_config = inference_config.get(WIRE_VLLM_CONFIG)

    # Every count the server stored for the deployment must be a positive whole
    # number. The error location is built from the key so the two cannot drift
    # apart.
    replicas, total_gpus, max_seq_len = (
        _deployment_int(inference_config.get(key), location=f"{WIRE_INFERENCE_CONFIG}.{key}")
        for key in (WIRE_NUM_REPLICAS, WIRE_N_GPUS, WIRE_MAX_SEQ_LEN)
    )
    vllm_location = f"{WIRE_INFERENCE_CONFIG}.{WIRE_VLLM_CONFIG}"
    if vllm_config is None:
        # An older client stored no engine options for a PRODUCTION deployment or a
        # registered version, so GPUs per replica come from the totals.
        vllm_config = {}
        if total_gpus % replicas:
            raise ValueError(
                f"invalid marked deployment: {WIRE_N_GPUS} {total_gpus} isn't divisible by "
                f"{WIRE_NUM_REPLICAS} {replicas}"
            )
        gpus_per_replica = total_gpus // replicas
    elif not isinstance(vllm_config, dict):
        raise ValueError(
            f"invalid marked deployment: {vllm_location} must be an object"
        )
    else:
        # The server runs each replica on tensor x pipeline parallel GPUs; an unset size is 1.
        # _job_config._sampling_replica_width applies the same rule to request ints.
        gpus_per_replica = math.prod(
            _deployment_int(vllm_config[key], location=f"{vllm_location}.{key}")
            for key in (WIRE_TENSOR_PARALLEL_SIZE, WIRE_PIPELINE_PARALLEL_SIZE)
            if vllm_config.get(key) is not None
        )
    if vllm_config.get(WIRE_MAX_MODEL_LEN) is not None:
        max_model_len = _deployment_int(
            vllm_config[WIRE_MAX_MODEL_LEN], location=f"{vllm_location}.{WIRE_MAX_MODEL_LEN}"
        )
        if max_model_len != max_seq_len:
            raise ValueError(
                f"invalid marked deployment: inconsistent sequence lengths ({WIRE_MAX_MODEL_LEN} "
                f"{max_model_len} != {WIRE_MAX_SEQ_LEN} {max_seq_len})"
            )
    if total_gpus != replicas * gpus_per_replica:
        raise ValueError(
            f"invalid marked deployment: inconsistent replica GPU totals ({WIRE_NUM_REPLICAS} "
            f"{replicas} x GPUs per replica {gpus_per_replica} != {WIRE_N_GPUS} {total_gpus})"
        )

    # The server already admitted this deployment, so admission rules (supported
    # models, GPU minimums and shapes) are not re-checked here: a model or shape
    # this client does not know about must still be listed, not fail the read.
    model_name = sub_job.get("model_name")
    if not isinstance(model_name, str) or not model_name.strip():
        raise ValueError("marked deployment model_name must be a non-empty string")
    checkpoint = sub_job.get(WIRE_SOURCE_CHECKPOINT_INFO)
    if checkpoint is None:
        model_source = {SOURCE_TYPE: SOURCE_TYPE_BASE_MODEL, SOURCE_MODEL: model_name}
    elif isinstance(checkpoint, dict) and checkpoint.get(WIRE_MODEL_REGISTRY) is not None:
        # The server keeps the version's folders, not its name.
        model_source = {SOURCE_TYPE: SOURCE_TYPE_REGISTRY_MODEL, SOURCE_MODEL: model_name}
    elif isinstance(checkpoint, dict) and checkpoint.get("is_external") is True:
        # Weights imported from a stage: the stage path is not echoed back.
        model_source = {SOURCE_TYPE: SOURCE_TYPE_EXTERNAL, SOURCE_MODEL: model_name}
    elif isinstance(checkpoint, dict):
        # A checkpoint source needs both IDs as non-empty strings.
        for key in (WIRE_SOURCE_JOB_ID, WIRE_CHECKPOINT_ID):
            value = checkpoint.get(key)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{WIRE_SOURCE_CHECKPOINT_INFO}.{key} must be a non-empty string")
        model_source = {
            SOURCE_TYPE: SOURCE_TYPE_CHECKPOINT,
            SOURCE_JOB_ID: checkpoint[WIRE_SOURCE_JOB_ID],
            SOURCE_CHECKPOINT_ID: checkpoint[WIRE_CHECKPOINT_ID],
        }
    else:
        raise ValueError("invalid marked deployment: source_checkpoint_info must be an object")

    # None means unknown. A job read while the server cannot reach its
    # scheduler has no hardware, and defaulting to H200 would misreport a B300
    # deployment.
    hardware = job.get(JOB_FIELD_HARDWARE)
    result: dict[str, Any] = {
        OUT_DEPLOYMENT: deployment_id,
        OUT_DEPLOYMENT_CLASS: inference_config[WIRE_DEPLOYMENT_CLASS],
        OUT_STATUS: _model_deployment_status(job),
        OUT_MODEL_SOURCE: model_source,
        OUT_MAX_SEQ_LEN: max_seq_len,
        OUT_GPUS_PER_REPLICA: gpus_per_replica,
        OUT_REPLICAS: replicas,
        OUT_GPU_TYPE: _hardware_wire(hardware) if hardware else None,
    }
    # Copy optional job fields to the output.
    for source_key, output_key in (
        (JOB_FIELD_CREATED_AT, OUT_CREATED_AT),
        (JOB_FIELD_OWNER_ROLE, OUT_OWNER_ROLE),
        (JOB_FIELD_SUBMITTED_BY, OUT_CREATOR),
    ):
        value = job.get(source_key)
        if isinstance(value, str) and value:
            result[output_key] = value
    deployment_status = result[OUT_STATUS]
    reason = job.get(JOB_FIELD_REASON)
    reason = reason if isinstance(reason, str) and reason else None
    reason_details = job.get(JOB_FIELD_REASON_DETAILS)
    if isinstance(reason_details, str) and reason_details:
        # The sentence may quote the backing job or sub-job ID. The sub-job ID
        # and the deployment ID both contain the job ID, so match the longest
        # ID first and rewrite each match to the deployment ID in a single
        # pass; an existing deployment ID is left as it is.
        ids = sorted(
            {
                value
                for value in (
                    deployment_id,
                    sub_job.get("sub_job_id"),
                    job.get(JOB_FIELD_JOB_ID),
                )
                if isinstance(value, str) and value
            },
            key=len,
            reverse=True,
        )
        reason_details = re.sub(
            "|".join(map(re.escape, ids)),
            deployment_id,
            reason_details,
            flags=re.IGNORECASE,
        )
    else:
        reason_details = None
    if deployment_status in {DEPLOYMENT_STATUS_FAILED, DEPLOYMENT_STATUS_TERMINATED}:
        failure: dict[str, str] = {}
        if reason:
            failure[OUT_FAILURE_CODE] = reason
        if reason_details:
            failure[OUT_FAILURE_MESSAGE] = reason_details
        if failure:
            result[OUT_FAILURE] = failure
    elif not (
        deployment_status in {DEPLOYMENT_STATUS_DROPPING, DEPLOYMENT_STATUS_DROPPED}
        and reason == JOB_REASON_CANCELLED_BY_CLIENT
    ):
        if reason:
            result[OUT_STATUS_REASON] = reason
        if reason_details:
            result[OUT_STATUS_DETAILS] = reason_details
    # A deployment that has failed or is being dropped no longer serves. The
    # schema route doesn't serve a PRODUCTION deployment: AI Gateway does.
    if (
        base_url is not None
        and deployment_status not in DEPLOYMENT_STATUSES_WITHOUT_ENDPOINT
        and result[OUT_DEPLOYMENT_CLASS] != PRODUCTION_DEPLOYMENT_CLASS
    ):
        result[OUT_BASE_URL] = base_url
    if engine_options and inference_config.get(WIRE_VLLM_CONFIG) is not None:
        result[INFERENCE_VLLM_CONFIG] = copy.deepcopy(inference_config[WIRE_VLLM_CONFIG])
    return result


def _model_deployment_status_filter(
    status: str | Iterable[str] | None,
) -> frozenset[str] | None:
    """Normalize a ``list`` status filter, rejecting unknown statuses."""
    if status is None:
        return None
    values = [status] if isinstance(status, str) else list(status)
    wanted = frozenset(str(value).strip().upper() for value in values)
    unknown = sorted(wanted - set(DEPLOYMENT_STATUSES))
    if unknown:
        raise ValueError(
            f"unknown deployment status {', '.join(unknown)}; choose from "
            f"{', '.join(DEPLOYMENT_STATUSES)}"
        )
    return wanted


def _deployment_id_from_job_id(job_id: Any) -> str:
    """Turn a canonical job UUID into the public ``sf-ct-<UUID>`` deployment ID."""
    if not isinstance(job_id, str):
        raise ValueError("create response did not include a valid deployment identifier")
    try:
        parsed = uuid.UUID(job_id)
    except (ValueError, AttributeError) as exc:
        raise ValueError(
            "create response did not include a valid deployment identifier"
        ) from exc
    canonical = str(parsed)
    if job_id != canonical:
        raise ValueError("create response deployment identifier was not canonical")
    return MODEL_DEPLOYMENT_ID_PREFIX + canonical


# Downloads and ID-only fallbacks require a canonical public deployment ID.
_DEPLOYMENT_FORMAT_ERROR = "deployment must currently be an sf-ct-<UUID> ID"


def _job_id_from_deployment_id(deployment_id: Any) -> str:
    """Turn a public ``sf-ct-<UUID>`` deployment ID back into its backing job UUID."""
    if not isinstance(deployment_id, str) or not deployment_id.startswith(
        MODEL_DEPLOYMENT_ID_PREFIX
    ):
        raise ValueError(_DEPLOYMENT_FORMAT_ERROR)
    suffix = deployment_id[len(MODEL_DEPLOYMENT_ID_PREFIX) :]
    try:
        parsed = uuid.UUID(suffix)
    except (ValueError, AttributeError) as exc:
        raise ValueError(_DEPLOYMENT_FORMAT_ERROR) from exc
    canonical = str(parsed)
    if suffix != canonical:
        raise ValueError(f"{_DEPLOYMENT_FORMAT_ERROR} with a canonical lowercase UUID")
    return canonical


def _pending_model_deployment_metadata(
    spec: ModelDeploymentSpec,
    deployment_id: str,
    base_url: str,
) -> dict[str, Any]:
    """Build the metadata ``create`` returns before the deployment is placed."""
    return {
        OUT_DEPLOYMENT: deployment_id,
        OUT_DEPLOYMENT_CLASS: spec.deployment_class,
        OUT_STATUS: DEPLOYMENT_STATUS_PENDING,
        OUT_MODEL_SOURCE: spec._source_read_view(),
        OUT_MAX_SEQ_LEN: spec.max_seq_len,
        OUT_GPUS_PER_REPLICA: spec.gpus_per_replica,
        OUT_REPLICAS: spec.min_replicas,
        OUT_GPU_TYPE: spec.gpu_type,
        OUT_BASE_URL: base_url,
    }


# How to call a PRODUCTION deployment when the client doesn't know which AI
# Gateway the customer calls it through.
_AI_GATEWAY_NOTE = (
    "Call this deployment through an AI Gateway that allows it, with model set as shown. "
    "Run SHOW AI GATEWAYS; the base_url column is your gateway's address. Add /v1 to it."
)
_AI_GATEWAY_NAMED_NOTE = (
    "Call this deployment through AI Gateway {gateway}, with model set as shown. "
    "The gateway must allow this model."
)


def _model_deployment_description(
    metadata: Mapping[str, Any],
    *,
    database: str | None,
    schema: str | None,
) -> dict[str, Any]:
    """Reshape deployment metadata into what ``describe`` prints.

    The deployment's configuration is grouped under ``spec`` for readability.
    It is a read view: it may gain read-only fields, and it is not guaranteed
    to be accepted by ``create``. Status, endpoint, scope, and ownership stay
    at the top level.

    Returns:
        The reshaped metadata.
    """
    result: dict[str, Any] = {
        key: metadata[key]
        for key in (
            OUT_DEPLOYMENT,
            OUT_STATUS,
            OUT_STATUS_REASON,
            OUT_STATUS_DETAILS,
            OUT_FAILURE,
            OUT_BASE_URL,
            OUT_MODEL,
            OUT_NOTE,
        )
        if key in metadata
    }
    for key, value in ((OUT_DATABASE, database), (OUT_SCHEMA, schema)):
        if value:
            result[key] = value
    for key in (OUT_CREATED_AT, OUT_CREATOR, OUT_OWNER_ROLE):
        if key in metadata:
            result[key] = metadata[key]
    result[OUT_SPEC] = {
        SPEC_DEPLOYMENT: {
            DEPLOYMENT_CLASS: metadata[OUT_DEPLOYMENT_CLASS],
            DEPLOYMENT_MIN_REPLICAS: metadata[OUT_REPLICAS],
            DEPLOYMENT_GPUS_PER_REPLICA: metadata[OUT_GPUS_PER_REPLICA],
            # None means the server did not report the hardware.
            DEPLOYMENT_GPU_TYPE: metadata[OUT_GPU_TYPE],
        },
        SPEC_SOURCE: dict(metadata[OUT_MODEL_SOURCE]),
        SPEC_INFERENCE: {INFERENCE_MAX_SEQ_LEN: metadata[OUT_MAX_SEQ_LEN]},
    }
    if OUT_NAME in metadata:
        result[OUT_SPEC][SPEC_DEPLOYMENT][OUT_NAME] = metadata[OUT_NAME]
    if INFERENCE_VLLM_CONFIG in metadata:
        result[OUT_SPEC][SPEC_INFERENCE][INFERENCE_VLLM_CONFIG] = metadata[INFERENCE_VLLM_CONFIG]
    return result


# A feature that is off for the account.
_FEATURE_DISABLED_CODE = "517600"


def _sanitized_model_deployment_request_error(
    exc: requests.exceptions.RequestException,
    deployment_id: str | None,
    *,
    job_id: str | None = None,
    scope: str | None = None,
) -> RuntimeError:
    """Return a public error that cannot expose backing job identifiers.

    The request URL and raw body are dropped, but the server's error ``code``
    and ``message`` are kept so "feature disabled", "not authorized" and "wrong
    ID" stay distinguishable, and the explanation the client added follows on
    the lines under them (see ``errors.EXPLANATIONS``). ``job_id`` is replaced
    by ``deployment_id`` in the message, since the server's own messages can
    name the backing job. ``deployment_id`` is ``None`` for ``create``, which
    has no deployment yet. The error carries the same
    ``errors.SERVER_ERROR_ATTRIBUTES`` as an HTTP error, rewritten the same way.
    """

    def hide(text: str) -> str:
        return _hide_deployment_job_ids(text, job_id, deployment_id) if deployment_id else text

    response = exc.response
    status_code = getattr(response, "status_code", None)
    subject = f"model deployment {deployment_id}" if deployment_id else "model deployment"
    error = _errors.read_server_error(response)
    code = error.code if error else None
    detail = error.message if error else None
    shown = _bounded_server_message(_redact_secrets(hide(detail))) if detail else None
    if code == _JOB_NOT_FOUND_CODE and deployment_id:
        message = f"{subject} not found" + (f" in {scope}" if scope else "")
    else:
        message = f"{subject} request failed"
        if status_code is not None:
            message += f" with HTTP {status_code}"
        if code:
            message += f" ({code})"
        if shown:
            message += f": {shown}"
    request_id = _response_snowflake_request_id(response)
    if request_id:
        message += f" (snowflake request id: {request_id})"
    explanation = _errors.explanation_of(exc)
    if explanation:
        explanation = hide(explanation)
        message += "\n" + explanation
    public = RuntimeError(message)
    _errors.attach(public, error, explanation, message=shown)
    return public


class ModelDeploymentWaitError(RuntimeError):
    """Raised when a deployment ends in a status other than `READY`.

    `wait_for_model_deployment` raises it when the deployment reaches `FAILED`,
    `TERMINATED`, or `DROPPED`. `deployment` holds the metadata from the last poll,
    or `None`.
    """

    def __init__(self, message: str, deployment: dict[str, Any] | None):
        """Create the error.

        Args:
            message: What went wrong, and how to find out more.
            deployment: The deployment's metadata from the last poll, or `None`.
        """
        super().__init__(message)
        self.deployment = deployment


class ModelDeploymentWaitTimeout(TimeoutError):
    """Raised when a deployment isn't `READY` before the client's poll timeout.

    The deployment keeps running and holding GPUs until you drop it. `deployment`
    holds the metadata from the last poll, or `None`.
    """

    def __init__(self, message: str, deployment: dict[str, Any] | None):
        """Create the error.

        Args:
            message: What went wrong, and how to continue.
            deployment: The deployment's metadata from the last poll, or `None`.
        """
        super().__init__(message)
        self.deployment = deployment


def _hide_deployment_job_ids(text: str, job_id: str | None, deployment_id: str) -> str:
    """Hide a known job ID, or UUID-shaped job references during a named deployment request."""
    if job_id is not None:
        return text.replace(job_id, deployment_id)
    return re.sub(
        r"(?:sf-ct-)?[0-9a-f]{8}-(?:[0-9a-f]{4}-){3}[0-9a-f]{12}"
        r"(?::(?:sampling|inference):[0-9]+)?",
        lambda _: deployment_id,
        text,
        flags=re.IGNORECASE,
    )


def _model_deployment_operation(method):
    """Run a method whose first argument is a public ``sf-ct-`` deployment ID.

    The ID is validated before any request. While the method runs, the backing
    job ID is replaced by the deployment ID in request log lines, and any HTTP
    error is turned into :func:`_sanitized_model_deployment_request_error`.
    Errors that are not HTTP errors (e.g. local filesystem errors) pass through.

    Returns:
        The wrapped method.
    """

    @functools.wraps(method)
    def wrapper(self, deployment_id, *args, **kwargs):
        job_id = _job_id_from_deployment_id(deployment_id)
        with self._hiding_backing_job_id(job_id, deployment_id):
            try:
                return method(self, deployment_id, *args, **kwargs)
            except requests.exceptions.RequestException as exc:
                raise _sanitized_model_deployment_request_error(
                    exc,
                    deployment_id,
                    job_id=job_id,
                    scope=f"{self.database}.{self.schema}",
                ) from exc

    return wrapper


def _model_deployment_named_operation(method):
    """Allow a PRODUCTION name on a read, retaining the existing ID validation and masking."""
    by_id = _model_deployment_operation(method)

    @functools.wraps(method)
    def wrapper(self, deployment_id, *args, **kwargs):
        if not (isinstance(deployment_id, str) and DEPLOYMENT_NAME_RE.fullmatch(deployment_id)):
            return by_id(self, deployment_id, *args, **kwargs)
        with self._hiding_backing_job_id(None, deployment_id):
            try:
                return method(self, deployment_id, *args, **kwargs)
            except requests.exceptions.RequestException as exc:
                raise _sanitized_model_deployment_request_error(
                    exc, deployment_id, scope=f"{self.database}.{self.schema}"
                ) from exc

    return wrapper


# ─── Forward-backward payload helpers ────────────────────────────────────


def _load_torch():
    import torch

    return torch


def _tensor_dtype(torch, dtype_name: str | None):
    if dtype_name is None:
        return torch.long
    aliases = {
        "bool": torch.bool,
        "boolean": torch.bool,
        "float": torch.float32,
        "float32": torch.float32,
        "float64": torch.float64,
        "double": torch.float64,
        "bfloat16": torch.bfloat16,
        "bf16": torch.bfloat16,
        "float16": torch.float16,
        "fp16": torch.float16,
        "int": torch.int32,
        "int32": torch.int32,
        "int64": torch.int64,
        "long": torch.long,
    }
    try:
        return aliases[dtype_name]
    except KeyError as exc:
        raise ValueError(f"unsupported tensor dtype: {dtype_name}") from exc


def _json_tensor(value: Any, *, default_dtype: str | None = "long"):
    torch = _load_torch()
    if isinstance(value, dict):
        if "data" not in value:
            raise ValueError("tensor object must contain a data field")
        dtype_name = value.get("dtype", default_dtype)
        value = value["data"]
    else:
        dtype_name = default_dtype
    return torch.tensor(value, dtype=_tensor_dtype(torch, dtype_name))


def _read_fwd_bwd_args(payload: dict[str, Any]) -> tuple:
    args = payload.get("args", [])
    if args is None:
        return ()
    if not isinstance(args, list):
        raise ValueError("fwd-bwd payload args must be a JSON list")
    return tuple(args)


def _tensorize_kwargs(kwargs: dict[str, Any]) -> dict[str, Any]:
    out = {}
    for key, value in kwargs.items():
        if isinstance(value, dict) and "data" in value:
            out[key] = _json_tensor(value)
        elif isinstance(value, list):
            out[key] = _json_tensor(value)
        else:
            out[key] = value
    return out


def _require_bool(value: Any, name: str) -> bool:
    if not isinstance(value, bool):
        raise ValueError(f"{name} must be a boolean")
    return value


def _positive_int(value: Any, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"{name} must be a positive integer")
    return value


def _repeat_texts(texts: Any, batch_size: Any) -> list[str]:
    if isinstance(texts, str):
        text_list = [texts]
    elif isinstance(texts, list) and texts and all(isinstance(x, str) for x in texts):
        text_list = texts
    else:
        raise ValueError("fwd-bwd payload texts must be a non-empty string list")

    if batch_size is None:
        return text_list
    batch = _positive_int(batch_size, "fwd-bwd payload batch_size")
    return [text_list[i % len(text_list)] for i in range(batch)]


def _load_tokenizer(tokenizer_spec: Any):
    try:
        from transformers import AutoTokenizer
    except ModuleNotFoundError as exc:
        raise ModuleNotFoundError(
            "No module named 'transformers'",
            name="transformers",
        ) from exc

    if isinstance(tokenizer_spec, str):
        model_name = tokenizer_spec
        kwargs: dict[str, Any] = {}
    elif isinstance(tokenizer_spec, dict):
        model_name = tokenizer_spec.get("model_name") or tokenizer_spec.get("name") or tokenizer_spec.get("path")
        if not isinstance(model_name, str) or not model_name:
            raise ValueError("tokenizer.model_name is required")
        kwargs = {}
        for key in ("trust_remote_code", "use_fast", "revision"):
            if key in tokenizer_spec:
                kwargs[key] = tokenizer_spec[key]
    else:
        raise ValueError("fwd-bwd payload tokenizer must be a string or object")

    tokenizer = AutoTokenizer.from_pretrained(model_name, **kwargs)
    if getattr(tokenizer, "pad_token_id", None) is None:
        eos_token = getattr(tokenizer, "eos_token", None)
        if eos_token is not None:
            tokenizer.pad_token = eos_token
    return tokenizer


def _tokenize_payload(payload: dict[str, Any]) -> dict[str, Any]:
    tokenizer_spec = payload.get("tokenizer", payload.get("model_name"))
    if tokenizer_spec is None:
        raise ValueError("fwd-bwd payload requires tokenizer or input_ids")

    tokenizer = _load_tokenizer(tokenizer_spec)
    texts = _repeat_texts(payload.get("texts"), payload.get("batch_size"))
    padding = payload.get("padding", "max_length")
    truncation = payload.get("truncation", True)
    add_special_tokens = payload.get("add_special_tokens", True)
    max_length = payload.get("max_length")
    if padding == "max_length":
        max_length = _positive_int(max_length, "fwd-bwd payload max_length")
    elif max_length is not None:
        max_length = _positive_int(max_length, "fwd-bwd payload max_length")
    _require_bool(truncation, "fwd-bwd payload truncation")
    _require_bool(add_special_tokens, "fwd-bwd payload add_special_tokens")

    encode_kwargs = {
        "return_tensors": "pt",
        "padding": padding,
        "truncation": truncation,
        "add_special_tokens": add_special_tokens,
    }
    if max_length is not None:
        encode_kwargs["max_length"] = max_length
    encoded = tokenizer(texts, **encode_kwargs)
    if "input_ids" not in encoded:
        raise ValueError("tokenizer output did not include input_ids")
    return encoded


def _ensure_rank2(tensor, name: str) -> None:
    if len(tensor.shape) != 2:
        raise ValueError(f"{name} must have shape [batch, seq_len]")


def _build_position_ids(input_ids, position_spec: Any):
    torch = _load_torch()
    if position_spec is None or position_spec is False:
        return None
    if position_spec is True or position_spec == "arange":
        batch_size, seq_len = input_ids.shape
        return torch.arange(seq_len, dtype=torch.long).unsqueeze(0).expand(batch_size, -1).contiguous()
    if isinstance(position_spec, (dict, list)):
        return _json_tensor(position_spec)
    raise ValueError("fwd-bwd payload position_ids must be true, false, arange, or tensor data")


def _label_config(payload: dict[str, Any]) -> tuple[Any, int, bool]:
    labels = payload.get("labels", payload.get("label_strategy", "next_token"))
    if isinstance(labels, dict) and "data" in labels:
        return labels, int(payload.get("ignore_index", -100)), True
    if isinstance(labels, dict):
        strategy = labels.get("strategy", "next_token")
        ignore_index = int(labels.get("ignore_index", payload.get("ignore_index", -100)))
        mask_padding = labels.get("mask_padding", payload.get("mask_padding", True))
        return strategy, ignore_index, _require_bool(mask_padding, "labels.mask_padding")
    return (
        labels,
        int(payload.get("ignore_index", -100)),
        _require_bool(
            payload.get("mask_padding", True),
            "fwd-bwd payload mask_padding",
        ),
    )


def _build_labels(input_ids, attention_mask, payload: dict[str, Any]):
    torch = _load_torch()
    labels, ignore_index, mask_padding = _label_config(payload)
    if labels is None or labels == "none":
        return None
    if isinstance(labels, (dict, list)):
        return _json_tensor(labels)
    if labels in ("next_token", "shifted_input_ids"):
        out = torch.roll(input_ids, shifts=-1, dims=1)
        out[:, -1] = ignore_index
        if mask_padding and attention_mask is not None:
            target_mask = torch.roll(attention_mask, shifts=-1, dims=1)
            target_mask[:, -1] = 0
            out = out.masked_fill(target_mask == 0, ignore_index)
        return out
    if labels in ("input_ids", "self"):
        out = input_ids.clone()
        if mask_padding and attention_mask is not None:
            out = out.masked_fill(attention_mask == 0, ignore_index)
        return out
    raise ValueError("fwd-bwd labels strategy must be next_token, input_ids, none, or tensor data")


def build_forward_backward_kwargs(payload: dict[str, Any]) -> dict[str, Any]:
    """Build the tensor keyword arguments of a forward and backward training batch.

    The `payload` is shaped like JSON so that examples stay readable. It needs PyTorch, and
    `transformers` when you pass `texts`.

    Args:
        payload: A dictionary that gives the batch in one of three ways:

            - `kwargs`: a dictionary of tensor data, passed through with lists and
              `{"data": ..., "dtype": ...}` values turned into tensors.
            - `input_ids`: token IDs with shape `[batch, seq_len]`, as a nested list or a
              `{"data": ..., "dtype": ...}` dictionary.
            - `texts` and `tokenizer`: the text to tokenize, as a string or a list of strings,
              and the name of a Hugging Face tokenizer. Also set `max_length` unless `padding`
              isn't `"max_length"`. Optional: `batch_size`, `padding`, `truncation`, and
              `add_special_tokens`.

            With `input_ids` or `texts`, optional fields add more tensors. `labels` is
            `"next_token"` (the default), `"input_ids"`, `"none"`, or tensor data. `ignore_index`
            (default `-100`) marks tokens that don't count, and `mask_padding` (default `True`)
            marks padding. `include_attention_mask` and `include_position_ids` add the
            attention mask and position IDs, and `position_ids` can be `"arange"` or tensor data.

    Returns:
        A dictionary of tensors, such as `input_ids`, `labels`, `attention_mask`, and
            `position_ids`.

    Raises:
        ValueError: If the payload isn't valid.
    """
    if not isinstance(payload, dict):
        raise ValueError("fwd-bwd payload must be a JSON object")

    if "kwargs" in payload:
        kwargs = payload["kwargs"]
        if not isinstance(kwargs, dict):
            raise ValueError("fwd-bwd payload kwargs must be an object")
        return _tensorize_kwargs(kwargs)

    torch = _load_torch()
    encoded = None
    if "input_ids" in payload:
        input_ids = _json_tensor(payload["input_ids"])
        attention_mask = (
            _json_tensor(payload["attention_mask"])
            if isinstance(payload.get("attention_mask"), (dict, list))
            else None
        )
    else:
        encoded = _tokenize_payload(payload)
        input_ids = encoded["input_ids"]
        attention_mask = encoded.get("attention_mask")

    _ensure_rank2(input_ids, "input_ids")
    if attention_mask is not None:
        _ensure_rank2(attention_mask, "attention_mask")
        if attention_mask.shape != input_ids.shape:
            raise ValueError("attention_mask must have the same shape as input_ids")

    kwargs: dict[str, Any] = {"input_ids": input_ids.contiguous()}

    include_attention = payload.get("include_attention_mask", False)
    if "attention_mask" in payload and isinstance(payload["attention_mask"], bool):
        include_attention = payload["attention_mask"]
    include_attention = _require_bool(
        include_attention,
        "fwd-bwd payload include_attention_mask",
    )
    if include_attention:
        if attention_mask is None:
            attention_mask = torch.ones_like(input_ids, dtype=torch.long)
        kwargs["attention_mask"] = attention_mask.contiguous()

    position_spec = payload.get("position_ids")
    if position_spec is None and payload.get("include_position_ids", False):
        position_spec = "arange"
    position_ids = _build_position_ids(input_ids, position_spec)
    if position_ids is not None:
        _ensure_rank2(position_ids, "position_ids")
        if position_ids.shape != input_ids.shape:
            raise ValueError("position_ids must have the same shape as input_ids")
        kwargs["position_ids"] = position_ids.contiguous()

    labels = _build_labels(input_ids, attention_mask, payload)
    if labels is not None:
        _ensure_rank2(labels, "labels")
        if labels.shape != input_ids.shape:
            raise ValueError("labels must have the same shape as input_ids")
        kwargs["labels"] = labels.contiguous()

    return kwargs


def encoded_media_items(items) -> list:
    """Build a training batch's `image_bytes` or `video_bytes` leaf from encoded media items.

    The training job decodes and preprocesses the items as the sampling job does, with the
    batch's `media_processing` (see `media_processing_from_job`).

    Args:
        items: The encoded items in item order: `bytes`-like values, or `ImageChunk` /
            `VideoChunk` objects (their `data`).

    Returns:
        One 1-D `uint8` tensor per item.

    Raises:
        TypeError: If an item is neither bytes-like nor an image or video chunk.
    """
    leaf = []
    for index, item in enumerate(items):
        data = getattr(item, "data", item)
        if not isinstance(data, (bytes, bytearray, memoryview)):
            raise TypeError(f"media item {index} must be bytes or an image or video chunk, got {type(item).__name__}")
        leaf.append(_bytes_as_uint8_tensor(bytes(data)))
    return leaf


def media_processing_from_job(job: Mapping[str, Any], sub_job_id: str | None = None) -> dict[str, Any]:
    """Get a job's sampling sub-job media settings, for a training batch's `media_processing`.

    Reads the sampling sub-job's `inference_config.vllm_config`, with `extra_engine_kwargs`
    over top-level keys as the engine applies them, for `MEDIA_PROCESSING_KEYS`.

    Args:
        job: A job record (`CortexTrainingClient.get_job`, with `sub_jobs`) or the create-job
            body that made it (with `sub_job_configs`).
        sub_job_id: The sampling sub-job's ID, needed when the job has several.

    Returns:
        The media settings, or `{}` when the sub-job sets none, which leaves vLLM's defaults
        to the training job too.

    Raises:
        ValueError: If the job doesn't have exactly one matching sampling sub-job.
    """
    sub_jobs = job.get("sub_jobs") or job.get("sub_job_configs") or []
    sampling = [
        sub
        for sub in sub_jobs
        if isinstance(sub, Mapping)
        and _normalized_job_type(sub.get("job_type")) == JobType.SAMPLING.value
        and (sub_job_id is None or sub.get("sub_job_id") == sub_job_id)
    ]
    if len(sampling) != 1:
        raise ValueError(
            f"the job has {len(sampling)} sampling sub-jobs"
            + ("" if sub_job_id is None else f" with sub_job_id {sub_job_id!r}")
            + "; pass the sub_job_id of the one whose media settings the training batch should use"
        )
    inference_config = sampling[0].get(WIRE_INFERENCE_CONFIG)
    vllm_config = (inference_config.get("vllm_config") if isinstance(inference_config, Mapping) else None) or {}
    merged = {**vllm_config, **(vllm_config.get("extra_engine_kwargs") or {})}
    return {key: merged[key] for key in MEDIA_PROCESSING_KEYS if merged.get(key) is not None}


def _split_forward_backward_kwargs(
    kwargs: Any,
    *,
    max_items: int | None,
    max_bytes: int | None,
    media_processing: dict[str, Any] | None,
) -> list[bytes]:
    """Split a batch's kwargs, in row order, into forward-backward frames.

    Each frame holds at most ``max_items`` rows and, with the ``accumulate`` flag
    every frame but the last carries, is at most ``max_bytes`` bytes: as many rows
    as fit. Tensors without a batch dimension go to every frame unchanged.

    Returns:
        The frames, in row order, without the ``accumulate`` flag.

    Raises:
        ValueError: If a limit is invalid, the kwargs don't share one batch dimension, or
            one row doesn't fit in ``max_bytes``.
    """
    import torch

    for name, limit in (("max_items", max_items), ("max_bytes", max_bytes)):
        if limit is not None and (isinstance(limit, bool) or not isinstance(limit, int) or limit < 1):
            raise ValueError(f"{name} must be an int >= 1, got {limit!r}")
    if not isinstance(kwargs, dict) or not kwargs:
        raise ValueError("kwargs must be a non-empty dict of tensors")
    row_keys = [k for k, v in kwargs.items() if torch.is_tensor(v) and v.dim() > 0]
    sizes = {int(kwargs[k].shape[0]) for k in row_keys}
    if len(sizes) != 1:
        raise ValueError("kwargs tensors must share one first (batch) dimension")
    (rows,) = sizes
    if rows < 1:
        raise ValueError("kwargs has no rows")

    def frame(start: int, end: int) -> bytes:
        part = {k: (v[start:end].clone() if k in row_keys else v) for k, v in kwargs.items()}
        return serialize_forward_backward_args((), part, media_processing=media_processing)

    def sent_size(start: int, end: int) -> int:
        data = frame(start, end)
        return len(data if end == rows else wire.with_top_level_value(data, "accumulate", True))

    frames: list[bytes] = []
    start = 0
    while start < rows:
        hi = rows - start if max_items is None else min(max_items, rows - start)
        if max_bytes is None:
            n = hi
        else:
            # Largest n in [1, hi] whose frame fits; frame size grows with n.
            def fits(count: int) -> bool:
                return sent_size(start, start + count) <= max_bytes

            if not fits(1):
                raise ValueError(f"row {start} doesn't fit in max_bytes={max_bytes} bytes")
            lo, n = 1, 1
            top = hi
            while lo <= top:
                mid = (lo + top) // 2
                if fits(mid):
                    n, lo = mid, mid + 1
                else:
                    top = mid - 1
        end = start + n
        frames.append(frame(start, end))
        start = end
    return frames


def serialize_forward_backward_args(
    args: tuple = (),
    kwargs: dict[str, Any] | None = None,
    *,
    media_processing: dict[str, Any] | None = None,
) -> bytes:
    """Serialize the arguments of a training batch into the payload that `forward_backward` takes.

    Args:
        args: The positional arguments, as a tuple.
        kwargs: The keyword arguments, as a dictionary of tensors such as `input_ids` and
            `labels`.
        media_processing: The sampling job's media settings (`media_processing_from_job`), which
            the training job preprocesses the batch's encoded media (`image_bytes`,
            `video_bytes`) with.

    Returns:
        The payload, as bytes.

    Raises:
        ValueError: If `args` isn't a tuple, `kwargs` isn't a dictionary, or `media_processing`
            isn't a dictionary.
    """
    if not isinstance(args, tuple):
        raise ValueError("forward-backward args must be a tuple")
    if kwargs is None:
        kwargs = {}
    if not isinstance(kwargs, dict):
        raise ValueError("forward-backward kwargs must be a dict")
    frame: dict[str, Any] = {"args": args, "kwargs": kwargs}
    if media_processing is not None:
        if not isinstance(media_processing, dict):
            raise ValueError("media_processing must be a dict")
        frame["media_processing"] = media_processing

    return wire.dumps(
        frame,
        metadata={"response_options": {"format": "dssst1", "delivery": "chunked"}},
    )


def build_forward_backward_payload(spec: dict[str, Any]) -> bytes:
    """Build the payload that `forward_backward` takes from a readable description of the batch.

    Args:
        spec: A dictionary that `build_forward_backward_kwargs` accepts, with an optional `args`
            list. You can also nest it under a `payload` key.

    Returns:
        The payload, as bytes.

    Raises:
        ValueError: If the description isn't valid.
    """
    if not isinstance(spec, dict):
        raise ValueError("fwd-bwd JSON must be an object")
    payload = spec.get("payload", spec)
    if not isinstance(payload, dict):
        raise ValueError("fwd-bwd payload must be an object")
    args = _read_fwd_bwd_args(payload)
    kwargs = build_forward_backward_kwargs(payload)
    return serialize_forward_backward_args(args, kwargs)


# ─── Generate prompt helpers ─────────────────────────────────────────────

# Wire dtype for pre-tokenized prompts. int32, not int64: a token id needs 18
# bits for today's vocabularies, and the frame size is the thing being cut.
# Measured on 8 prompts x 32,768 tokens, int32 gives 4.00 B/token and a 1.05 MB
# frame; int64 gives 8.00 B/token and 2.10 MB, which is larger than the
# 7.00 B/token of the JSON encoding it replaces.
_PROMPT_TOKEN_DTYPE_NAME = "int32"


def _tensor_prompts_disabled() -> bool:
    """True when tensor packing of pre-tokenized prompts is disabled via env var."""
    return _env_flag_enabled(DISABLE_TENSOR_PROMPTS_ENV)


def _as_token_tensor(prompt: list[int]):
    """One pre-tokenized prompt as a wire-dtype tensor.

    Falls back to int64 rather than failing. A token id outside int32 means a
    vocabulary of over two billion, so this should never fire -- but torch
    raises on overflow instead of wrapping, and turning a working request into
    an exception is a worse trade than sending a larger frame.

    Returns:
        A tensor of the prompt.
    """
    torch = _load_torch()
    try:
        return torch.tensor(prompt, dtype=_tensor_dtype(torch, _PROMPT_TOKEN_DTYPE_NAME))
    except (RuntimeError, OverflowError):
        logger.warning(
            "token id outside %s; sending this prompt as int64, which doubles its wire size",
            _PROMPT_TOKEN_DTYPE_NAME,
        )
        return torch.tensor(prompt, dtype=torch.int64)


def _is_token_id(value: object) -> bool:
    """True for an integer token id. ``bool`` is an ``int`` subclass and is not one."""
    return isinstance(value, int) and not isinstance(value, bool)


def _require_token_ids(prompt: list, *, location: str) -> None:
    for index, value in enumerate(prompt):
        if not _is_token_id(value):
            raise ValueError(f"{location}[{index}] must be an integer token id, got {value!r}")


def _pack_token_prompts(prompts):
    """Move pre-tokenized prompts into the frame's tensor section.

    ``wire`` routes a tensor to the safetensors tensor section and everything
    else into the header as JSON, so a ``list[int]`` prompt travels as JSON
    text inside what is nominally a binary frame: roughly 7 bytes per token,
    plus a per-token encode cost paid inside the caller's submit latency.
    Handing ``wire`` tensors instead puts the token ids in the section built
    for them.

    Strings are left alone -- they are not token ids and the server tokenizes
    them. Empty lists are left alone so the server's own non-empty check is
    the one that rejects them, rather than this becoming a second, differently
    worded validation.

    A `ModelInput` prompt becomes a `{"chunks": [...]}` dict, even with tensor prompts
    disabled: its media bytes have no JSON form (see `_encode_model_input`).

    Returns:
        `prompts` with each non-empty token-id list replaced by a tensor.
    """
    pack_tokens = not _tensor_prompts_disabled()
    if isinstance(prompts, ModelInput):
        return _encode_model_input(prompts, pack_tokens=pack_tokens)
    if isinstance(prompts, list) and any(isinstance(p, ModelInput) for p in prompts):
        prompts = [
            _encode_model_input(p, pack_tokens=pack_tokens) if isinstance(p, ModelInput) else p
            for p in prompts
        ]
    if not pack_tokens:
        return prompts
    torch = _load_torch()
    if torch.is_tensor(prompts) or not isinstance(prompts, list) or not prompts:
        return prompts
    # A flat list of token ids is one prompt. Every element has to be an int;
    # a later float or bool would otherwise be truncated into the tensor.
    if _is_token_id(prompts[0]):
        _require_token_ids(prompts, location="prompts")
        return _as_token_tensor(prompts)
    packed = []
    for index, prompt in enumerate(prompts):
        if isinstance(prompt, list) and prompt and _is_token_id(prompt[0]):
            _require_token_ids(prompt, location=f"prompts[{index}]")
            packed.append(_as_token_tensor(prompt))
        else:
            packed.append(prompt)
    return packed


def _bytes_as_uint8_tensor(data: bytes):
    torch = _load_torch()
    if not data:
        # ``frombuffer`` refuses an empty buffer. Sent as an empty tensor so the
        # service's own check is the one that rejects it.
        return torch.empty(0, dtype=torch.uint8)
    # bytearray makes the buffer writable, which ``frombuffer`` wants.
    return torch.frombuffer(bytearray(data), dtype=torch.uint8)


def _encode_model_input(prompt: ModelInput, *, pack_tokens: bool) -> dict:
    """Encode one `ModelInput` in the frame's `{"chunks": [...]}` prompt shape.

    Each chunk becomes a dict with its `type` and fields, `None` fields left out. Media bytes
    always go to the tensor section as 1-D `uint8`: the header is JSON, which would need base64
    and a third more bytes. Token ids follow the same rule as a plain pre-tokenized prompt
    (`int32` tensors unless tensor prompts are disabled).

    `expected_tokens` stays on the client: it sizes the prompt for the length check, and the
    service, which expands each item itself, refuses a media chunk that carries it.

    Returns:
        The prompt as a `{"chunks": [...]}` dict.
    """
    chunks = []
    for chunk in prompt.chunks:
        encoded = chunk.to_dict()
        encoded.pop("expected_tokens", None)
        if isinstance(chunk, EncodedTextChunk) and pack_tokens and chunk.tokens:
            encoded["tokens"] = _as_token_tensor(list(chunk.tokens))
        for name in BYTE_FIELDS:
            if name in encoded:
                encoded[name] = _bytes_as_uint8_tensor(encoded[name])
        chunks.append(encoded)
    return {"chunks": chunks}


def _model_input_min_length(prompt: ModelInput) -> tuple[int, bool]:
    """Count the positions `prompt` occupies.

    A media chunk without `expected_tokens` has no client-side length, so it counts as zero
    and the result is only a lower bound. A lower bound can still reject: if it already fills
    the window, the full prompt does too.

    Returns:
        The count, and whether it's exact.
    """
    total = 0
    exact = True
    for chunk in prompt.chunks:
        if isinstance(chunk, EncodedTextChunk):
            total += len(chunk.tokens)
        elif chunk.expected_tokens is None:
            exact = False
        else:
            total += chunk.expected_tokens
    return total, exact


def _stream_prompts(prompts):
    """`prompts` with each text-only `ModelInput` turned into its token ids, for `generate_stream`.

    The streaming route takes no chunked prompt, so a `ModelInput` with media is refused here,
    before any request is sent.

    Returns:
        `prompts`, with token-id lists in place of the `ModelInput` prompts.

    Raises:
        ValueError: If a `ModelInput` prompt has a media chunk.
    """

    def tokens(prompt: ModelInput, location: str) -> list[int]:
        if prompt.has_media:
            raise ValueError(
                f"{location} has media chunks, which generate_stream does not take; send it to generate"
            )
        return prompt.to_ints()

    if isinstance(prompts, ModelInput):
        return tokens(prompts, "the prompt")
    if isinstance(prompts, list) and any(isinstance(p, ModelInput) for p in prompts):
        return [tokens(p, f"prompts[{i}]") if isinstance(p, ModelInput) else p for i, p in enumerate(prompts)]
    return prompts


def _sql_string_literal(value: str) -> str:
    """Return ``value`` as a single-quoted Snowflake SQL string.

    Backslashes are doubled as well as quotes, since a Snowflake string reads a
    backslash as the start of an escape.
    """
    return "'" + value.replace("\\", "\\\\").replace("'", "''") + "'"


def _artifact_login_options() -> dict[str, Any]:
    """Connector options for the client's own LIST/GET sessions.

    At login the Connector probes cloud metadata endpoints to report the platform
    it runs on, and waits for every probe to give up: on a laptop that adds from
    a fraction of a second to over two seconds to each login. A timeout of zero
    skips the probes (Connector 3.17.2 and later); the login itself is
    unchanged. A Connector without the option is left as it is.

    Returns:
        The options to pass when connecting.
    """
    try:
        from snowflake.connector.connection import DEFAULT_CONFIGURATION
    except ImportError:
        return {}
    if "platform_detection_timeout_seconds" not in DEFAULT_CONFIGURATION:
        return {}
    return {"platform_detection_timeout_seconds": 0.0}


# A registration's operation ID is a Snowflake query ID.
_QUERY_ID_RE = re.compile(r"[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}")


def _require_query_id(operation: Any) -> None:
    """Reject anything but a query ID before it reaches a URL or the Connector."""
    if not isinstance(operation, str) or not _QUERY_ID_RE.fullmatch(operation):
        raise ValueError(f"not a registration operation ID: {operation!r}")


_PLAIN_IDENTIFIER_RE = re.compile(r"[A-Z_][A-Z0-9_$]*")


def _sql_identifier(name: str) -> str:
    """Return ``name`` as a Snowflake identifier that resolves to exactly ``name``.

    A plain uppercase name stays bare; any other is double-quoted, with embedded
    quotes doubled, so its case and characters survive identifier resolution.
    """
    if _PLAIN_IDENTIFIER_RE.fullmatch(name):
        return name
    return '"' + name.replace('"', '""') + '"'


def _created_param(value: date | datetime | str | None) -> str | None:
    """Render a ``created_after`` / ``created_before`` query value.

    A ``datetime`` becomes UTC RFC 3339 (a naive one is taken as UTC), a
    ``date`` stays ``YYYY-MM-DD`` (UTC midnight on the server), and a string is
    sent as given.

    Returns:
        The query parameter value, or `None` when `value` is `None`.
    """
    if isinstance(value, datetime):
        if value.tzinfo is None:
            value = value.replace(tzinfo=timezone.utc)
        return value.astimezone(timezone.utc).isoformat().replace("+00:00", "Z")
    if isinstance(value, date):
        return value.isoformat()
    return value


def _validate_artifact_relative_path(path: str) -> str:
    """Reject paths that could escape or ambiguously address the run stage."""
    candidate = PurePosixPath(path)
    if (
        not path
        or path.startswith("/")
        or "\\" in path
        or any(part in {"", ".", ".."} for part in path.split("/"))
        or candidate.name in {"", ".", ".."}
    ):
        raise ValueError(f"unsafe experiment artifact path: {path!r}")
    return path


def _deprecated_constructor(name: str) -> str:
    return (
        f"CortexTrainingClient.{name}() is deprecated and will be removed in a future "
        "release. Use CortexTrainingClient.from_configs(), which reads your Snowflake "
        "connection profile; see docs/reference/python-sdk.md."
    )


# ─── HTTP client ─────────────────────────────────────────────────────────


def _sub_job_id_params(sub_job_id: str | None) -> dict[str, dict[str, str]]:
    """``params=`` kwargs for a sub-job-addressed request, or nothing when unset.

    The key is omitted rather than sent empty so a request without a sub_job_id is
    byte-identical to one from a client that predates the parameter.

    Returns:
        Keyword arguments for the request: `{"params": ...}`, or `{}` when unset.
    """
    return {"params": {"sub_job_id": sub_job_id}} if sub_job_id else {}


class CortexTrainingClient:
    """Client for the Cortex Training API.

    Create a client with `from_configs`, the recommended constructor. It reads your
    Snowflake connection profile. Build sub-jobs with `SubJobConfig` and submit them
    with `create_job`. Close the client when you're done with it, or use it as a
    context manager so that it closes itself on exit.

    A call that reaches the service raises `requests.HTTPError` when the service
    answers with an error, and `requests.RequestException` when the request can't be
    made, after retries. `DatabaseAccessError`, a subclass of `requests.HTTPError`,
    means that the configured database or schema can't be used. `create_model_deployment`
    and the model-deployment methods that take a deployment ID raise `RuntimeError`
    instead. Each method's Raises section lists only its other errors.

    A client from `from_configs`, or from the deprecated `from_pat` or
    `from_connection_name`, sends best-effort telemetry to Snowflake about its own
    operations. A client that `for_job` returns shares its parent's telemetry, and a
    client that you build directly from a `base_url` sends none. The client always
    sends aggregate counts, durations, retry counts, and request counts for each
    operation, outcome (`success`, `failure`, `expected_failure`, or `cancelled`), and
    client (SDK, CLI, or TUI). They go out in the background about every 30 seconds,
    and when the client closes or the interpreter exits. It also sends an event record
    for every failed call and failed sign-in, and for each successful or cancelled log
    or metrics download. A record carries the operation name, timing, attempt, request,
    and retry counts, the job, sub-job, request, and checkpoint IDs involved, Snowflake
    request IDs, and, for downloads, file, chunk, and byte counts. A failure adds the
    error type, HTTP status, error code, and error message, cut to 512 characters with
    common credential patterns removed. The message can include the service's text,
    database, schema, and role names, and local file paths. Every record and metric
    carries your Snowflake account host, the SDK version, and the client, and records
    also carry a random ID generated per process. The TUI sends more records. Set
    `CORTEX_TRAINING_ENABLE_SUCCESS_TELEMETRY` to `1`, `true`, `yes`, or `on` to also
    send a record for every successful call, or to any other value, such as `0`, to stop
    the records for successful and cancelled downloads. This variable never affects
    aggregate counts or failure records. Telemetry never changes the result of a call, and
    errors in sending it are ignored. To turn all of it off, set
    `CORTEX_TRAINING_DISABLE_TELEMETRY` to `1`, `true`, `yes`, or `on` (any case) before you
    create the client.
    """

    def __init__(
        self,
        base_url: str,
        database: str,
        schema: str,
        endpoint: str = "cortex-training",
        poll_interval: float = 0.5,
        poll_timeout: float = 1800.0,
        poll_backoff_multiplier: float = 1.25,
        poll_max_interval: float = 6.0,
        pool_maxsize: int = 1024,
        max_retries: int = 10,
        request_timeout: float | tuple[float, float] = (30.0, 600.0),
        *,
        fwd_bwd_chunk_bytes: int | None = None,
        fwd_bwd_min_upload_bytes_per_s: float | None = None,
        fwd_bwd_chunk_retries: int | None = None,
    ):
        """Create a client for a REST API address, without Snowflake authentication.

        Most callers use `from_configs` instead, which signs in with your Snowflake
        connection profile. A client built directly sends no credentials and no
        telemetry.

        Args:
            base_url: The REST API address, without a path.
            database: The database that the client's job calls apply to.
            schema: The schema that the client's job calls apply to.
            endpoint: The service name in request paths.
            poll_interval: Seconds to wait after the first poll of a wait, such as
                `wait_for_job`. The first poll happens at once. Must be greater than 0.
            poll_timeout: Seconds that a wait polls before it gives up. Must be greater
                than 0.
            poll_backoff_multiplier: How much each wait after the first one grows
                compared with the wait before it. Must be at least 1.0.
            poll_max_interval: Longest wait between polls, in seconds. Must be at
                least `poll_interval`.
            pool_maxsize: Size of the HTTP connection pool. Must be greater than 0.
            max_retries: How many times a request that failed with a temporary error is
                tried again after the first attempt. Must be at least 0.
            request_timeout: Seconds to wait for a response, or a `(connect, read)`
                pair of seconds. The default is `(30.0, 600.0)`.
            fwd_bwd_chunk_bytes: Largest HTTP request that `forward_backward` sends, in bytes, at
                least 16,384. Smaller requests lose less work to a dropped connection. If you omit it,
                `CORTEX_TRAINING_FWD_BWD_CHUNK_BYTES` applies, else 60 MiB.
            fwd_bwd_min_upload_bytes_per_s: Slowest upload rate, in bytes per second, that a
                `forward_backward` request is given time for: the read timeout of each request but
                the last becomes its size divided by this rate when that's longer than
                `request_timeout`. If you omit it, `CORTEX_TRAINING_FWD_BWD_MIN_UPLOAD_BYTES_PER_S`
                applies, else `request_timeout` alone.
            fwd_bwd_chunk_retries: How many times a `forward_backward` HTTP request that failed with
                a temporary error is sent again, replacing `max_retries` for those requests. If you
                omit it, `CORTEX_TRAINING_FWD_BWD_CHUNK_RETRIES` applies, else `max_retries`. Sending
                a request again never runs the pass twice.

        Raises:
            ValueError: If `poll_interval`, `poll_timeout`, `poll_backoff_multiplier`,
                `poll_max_interval`, `pool_maxsize`, `max_retries`, or a `fwd_bwd_` argument is
                outside the range described above.
        """
        if poll_interval <= 0:
            raise ValueError("poll_interval must be > 0")
        if poll_timeout <= 0:
            raise ValueError("poll_timeout must be > 0")
        if poll_backoff_multiplier < 1.0:
            raise ValueError("poll_backoff_multiplier must be >= 1.0")
        if poll_max_interval < poll_interval:
            raise ValueError("poll_max_interval must be >= poll_interval")
        if pool_maxsize <= 0:
            raise ValueError("pool_maxsize must be > 0")
        if max_retries < 0:
            raise ValueError("max_retries must be >= 0")
        self.request_timeout = _validated_request_timeout(request_timeout)
        self.base_url = base_url.rstrip("/")
        self.database = database
        self.schema = schema
        self.endpoint = endpoint
        self.poll_interval = poll_interval
        self.poll_timeout = poll_timeout
        self.poll_backoff_multiplier = poll_backoff_multiplier
        self.poll_max_interval = poll_max_interval
        self.max_retries = max_retries
        self._fwd_bwd_upload = _resolve_upload_policy(
            fwd_bwd_chunk_bytes, fwd_bwd_min_upload_bytes_per_s, fwd_bwd_chunk_retries
        )
        self._fwd_bwd_send_count = 0
        self._fwd_bwd_request_debug: dict[str, dict[str, Any]] = {}
        self._generate_request_ids: set[str] = set()
        # Forward request ids awaiting poll, so a result that is only
        # ``{"job_id", "payload_b64"}`` (no ``wire_format``) can still be decoded.
        self._forward_request_ids: set[str] = set()
        # Requests whose results are copied to the local training-metrics log (see _training_log):
        # request id -> (job id, op, the sub-job a load targets). Shared by threads polling one client.
        self._training_log_ops: dict[str, tuple[str, str, str | None]] = {}
        self._training_log_ops_lock = threading.Lock()
        self._training_log = None if _training_log.disabled() else _training_log.TrainingLog()
        # Per-job cache of the sampling sub-job's ``inference_config.max_seq_len``
        # (the value the backend launches vLLM with as ``max_model_len``). Used
        # to validate generate prompt lengths client-side. A cached ``None``
        # means the job was fetched but exposes no sampling max_seq_len (skip
        # validation); a missing key means it has not been resolved yet (e.g. a
        # transient get_job failure), so a later call will retry.
        # Keyed on (job_id, sub_job_id); sub_job_id is None for the unaddressed case.
        self._sampling_max_seq_len: dict[tuple[str, str | None], int | None] = {}
        self._artifact_connection_config: dict[str, str] | None = None
        self._artifact_connection_factory: Callable[[], Any] | None = None
        # Download sessions kept open for the next download (see keep_artifact_sessions), and
        # each job's experiment run, which never changes (the newest _EXPERIMENT_RUNS_KEPT
        # jobs'); for_job() children share both.
        self._kept_sessions: _artifact_download.KeptSessions | None = None
        self._experiment_runs: OrderedDict[str, tuple[str, str]] = OrderedDict()
        self._experiment_runs_lock = threading.Lock()
        # (run URI, job id, stream's chunk pattern, sub-job id) -> the one root a listing of both
        # found the sub-job's chunks of that stream under, and when (monotonic); see
        # _list_gzip_chunks. for_job() children share it too.
        self._artifact_roots_seen: OrderedDict[tuple[str, str, str, str], tuple[str, float]] = OrderedDict()
        self._artifact_roots_lock = threading.Lock()
        self._auth_provider: SnowflakeProfileAuth | None = None
        # job_id -> monotonic time this client created it (see _definitive_not_found).
        self._recently_created_jobs: dict[str, float] = {}
        self._recently_created_lock = threading.Lock()
        # Both are cleared on a for_job() child; see for_job().
        self._owns_session = True
        self._explain_database_errors = True
        self._metric_emitter: OtlpMetricEmitter | None = None
        # Sent with every metric as SURFACE_ATTRIBUTE; entry points set their own.
        self._telemetry_surface = SDK_SURFACE
        self._operation_metric_state = threading.local()
        # Backing job IDs to replace in log lines; see _hiding_backing_job_id.
        self._log_redaction_state = threading.local()
        self._session = _DefaultTimeoutSession(self.request_timeout)
        adapter = HTTPAdapter(pool_connections=pool_maxsize, pool_maxsize=pool_maxsize)
        self._session.mount("https://", adapter)
        self._session.mount("http://", adapter)

    @property
    def auto_create_database(self) -> bool:
        """Whether the client creates a missing database, which is always `False`.

        Deprecated: the client never creates a database. A request that fails because
        the database or schema isn't found raises `DatabaseAccessError`, which says how
        to create it. Setting the property to `True` only emits a `FutureWarning`.
        """
        return False

    @auto_create_database.setter
    def auto_create_database(self, value: bool) -> None:
        # False is already the only behavior, so only asking for creation warns.
        if value:
            warnings.warn(
                "CortexTrainingClient.auto_create_database is deprecated and does nothing: the "
                "client never creates a database. Create it once, for example with "
                "CREATE DATABASE IF NOT EXISTS in Snowsight.",
                FutureWarning,
                stacklevel=2,
            )

    @property
    def keep_artifact_sessions(self) -> bool:
        """Whether a log or metrics download keeps its Snowflake session open for the next one.

        The default is `False`: each download signs in and closes its session when it
        returns. When it's `True`, the client keeps the session of a download that
        succeeded and reuses it for the next download, which saves the sign-in. A
        session that has been idle for 30 minutes is closed instead of reused. `close`
        closes the kept sessions, and so does setting this back to `False` on the client
        that owns them. A client that `for_job` returns shares them.
        """
        return self._kept_sessions is not None

    @keep_artifact_sessions.setter
    def keep_artifact_sessions(self, value: bool) -> None:
        # No lock: a download running across the swap gives its session back to the pool it
        # started with, which closes any session given back after its close(). The race costs
        # that download its pooling, never a leaked or doubly used session.
        if value and self._kept_sessions is None:
            self._kept_sessions = _artifact_download.KeptSessions()
        elif not value and self._kept_sessions is not None:
            kept, self._kept_sessions = self._kept_sessions, None
            if self._owns_session:
                kept.close()

    @classmethod
    def from_configs(
        cls,
        connection: str | None = None,
        *,
        database: str | None = None,
        schema: str | None = None,
        **kwargs: Any,
    ) -> "CortexTrainingClient":
        """Create a client from your Snowflake connection profile.

        This is the recommended way to create a client. The client uses the first
        profile that applies, in this order:

        1. The profile named by `connection`.
        2. The profile named by `profile` in
           `<Snowflake folder>/cortex-training/config.json`, which is
           `~/.snowflake/cortex-training/config.json` by default.
        3. Your Snowflake default profile.
        4. If you have no Snowflake profile, the host and programmatic access token in
           `CORTEX_TRAINING_HOST` and `CORTEX_TRAINING_PAT`. Use these for automated jobs.

        The database is the first of `database`, the `CORTEX_TRAINING_DATABASE`
        environment variable, and the profile's database. If none is set, it's the
        database named `CORTEX_TRAINING_DB`, which is a default name, not an environment
        variable. The schema follows the same order with `schema`, `CORTEX_TRAINING_SCHEMA`,
        and the profile's schema, and then falls back to `PUBLIC`.

        Args:
            connection: The name of the Snowflake connection profile to use. If you omit
                it, the other places in the list above are tried.
            database: The database to use. If you omit it, the order above applies.
            schema: The schema to use. If you omit it, the order above applies.
            kwargs: Client options, such as `poll_interval`, `poll_timeout`,
                `max_retries`, `request_timeout`, and `verify_ssl`. `verify_ssl` is a
                boolean that defaults to `True`.

        Returns:
            A new `CortexTrainingClient`.

        Raises:
            ValueError: If no connection profile is set up, the profile to use doesn't
                exist, the saved settings file isn't valid, or only one of
                `CORTEX_TRAINING_HOST` and `CORTEX_TRAINING_PAT` is set.
            RuntimeError: If signing in with the profile fails. The message says why that
                profile was used.
        """
        from cortex_training import _picker

        resolution = _picker.resolve(connection=connection, database=database, schema=schema)
        logger.info("Cortex Training target: %s", resolution.describe())
        return cls._from_resolution(resolution, **kwargs)

    @classmethod
    def _from_resolution(cls, resolution: Any, **kwargs: Any) -> "CortexTrainingClient":
        """Create the client a :class:`~cortex_training._picker.Resolution` describes.

        For callers that resolve first and show the target, such as the CLI.

        Returns:
            The client.

        Raises:
            SnowflakeProfileError: If signing in with the profile fails. The message adds why that profile was used.
        """
        from cortex_training import _picker

        if resolution.profile is None:
            return cls._from_pat(
                host=resolution.host,
                pat=resolution.pat,
                database=resolution.database,
                schema=resolution.schema,
                **kwargs,
            )
        try:
            return cls._from_profile(
                resolution.profile,
                database=resolution.database,
                schema=resolution.schema,
                **kwargs,
            )
        except SnowflakeProfileError as exc:
            raise SnowflakeProfileError(
                f"{exc}\nProfile {resolution.profile!r} was used because it was {resolution.sources['profile']}. "
                f"{_picker._PICK_ANOTHER}"
            ) from exc

    @classmethod
    def from_pat(cls, *args: Any, **kwargs: Any) -> "CortexTrainingClient":
        """Deprecated: use from_configs.

        Args:
            args: Positional arguments, as before.
            kwargs: Keyword arguments, as before, such as `host` and `pat`.

        Returns:
            A new `CortexTrainingClient`.
        """
        warnings.warn(_deprecated_constructor("from_pat"), FutureWarning, stacklevel=2)
        return cls._from_pat(*args, **kwargs)

    @classmethod
    def from_connection_name(cls, *args: Any, **kwargs: Any) -> "CortexTrainingClient":
        """Deprecated: use from_configs.

        Args:
            args: Positional arguments, as before.
            kwargs: Keyword arguments, as before, such as `connection_name`.

        Returns:
            A new `CortexTrainingClient`.
        """
        warnings.warn(_deprecated_constructor("from_connection_name"), FutureWarning, stacklevel=2)
        return cls._from_profile(*args, **kwargs)

    @classmethod
    def _from_pat(
        cls,
        host: str,
        pat: str,
        database: str,
        schema: str,
        endpoint: str = "cortex-training",
        verify_ssl: bool = True,
        *,
        telemetry_timeout: float = 3.0,
        telemetry_surface: str | None = None,
        **kwargs: Any,
    ) -> "CortexTrainingClient":
        """Authenticate with a Programmatic Access Token (PAT).

        Sends ``Authorization: Bearer <pat>`` plus the
        ``X-Snowflake-Authorization-Token-Type: PROGRAMMATIC_ACCESS_TOKEN`` header
        on every request. No login round-trip. ``telemetry_surface`` is the
        program making the calls (``client.surface``), when it isn't the SDK.

        Returns:
            The client.
        """
        client = cls(
            base_url=f"https://{rest_host(host)}",
            database=database,
            schema=schema,
            endpoint=endpoint,
            **kwargs,
        )
        if telemetry_surface:
            client._telemetry_surface = telemetry_surface
        client._session.headers["Authorization"] = f"Bearer {pat}"
        client._session.headers["X-Snowflake-Authorization-Token-Type"] = "PROGRAMMATIC_ACCESS_TOKEN"
        client._session.verify = verify_ssl
        client._artifact_connection_config = {"host": host, "pat": pat}
        if not _telemetry_disabled():
            token_provider = CachedSessionTokenProvider(
                client.base_url,
                pat,
                verify_ssl=verify_ssl,
                timeout=telemetry_timeout,
            )
            client._metric_emitter = OtlpMetricEmitter(
                client.base_url,
                token_provider,
                service_version=_package_version(),
                verify_ssl=verify_ssl,
                timeout=telemetry_timeout,
            )
        return client

    @classmethod
    def _from_profile(
        cls,
        connection_name: str | None = None,
        *,
        database: str | None = None,
        schema: str | None = None,
        endpoint: str = "cortex-training",
        verify_ssl: bool = True,
        telemetry_timeout: float = 3.0,
        telemetry_surface: str | None = None,
        **kwargs: Any,
    ) -> "CortexTrainingClient":
        """Authenticate through a named or configured-default Snowflake profile.

        Profile discovery and authentication are delegated to
        ``snowflake-connector-python``. The live Connector session token is sent
        to the Cortex Training API, and the Connector session is recreated once
        if the API reports token expiry. ``telemetry_surface`` is the program
        making the calls (``client.surface``), when it isn't the SDK; it is set
        here so the login the client is built with is reported with it.

        Returns:
            The client.

        Raises:
            ValueError: If neither the profile nor `database` names a database.
        """
        auth = SnowflakeProfileAuth(connection_name)
        resolved_database = database or auth.database
        if not resolved_database:
            auth.close()
            raise ValueError(
                "Snowflake connection profile must set database, or pass --database"
            )
        resolved_schema = schema or auth.schema or "PUBLIC"
        try:
            client = cls(
                base_url=auth.base_url,
                database=resolved_database,
                schema=resolved_schema,
                endpoint=endpoint,
                **kwargs,
            )
        except Exception:
            auth.close()
            raise
        client._auth_provider = auth
        client._artifact_connection_factory = auth.open_artifact_connection
        client._session.verify = verify_ssl
        if telemetry_surface:
            client._telemetry_surface = telemetry_surface
        if not _telemetry_disabled():
            client._metric_emitter = OtlpMetricEmitter(
                client.base_url,
                SnowflakeTelemetryTokenProvider(auth),
                service_version=_package_version(),
                verify_ssl=verify_ssl,
                timeout=telemetry_timeout,
            )
            # Its logins, the one it was just built with included (see _record_connect):
            # that one is reported now, so the surface is set above, not by the caller later.
            auth.set_connect_listener(client._record_connect)
        return client

    @property
    def _prefix(self) -> str:
        # "$" is legal in a path segment and common in plain identifiers, so it
        # stays bare; anything else that could end or split the segment is encoded.
        return (
            f"{self.base_url}/api/v2/databases/{quote(self.database, safe='$')}"
            f"/schemas/{quote(self.schema, safe='$')}/{self.endpoint}"
        )

    @property
    def model_deployment_base_url(self) -> str:
        """OpenAI-compatible base URL for deployments in this database and schema."""
        return f"{self._prefix}/inference/v1"

    def emit_metric(
        self,
        operation: str,
        value: Any = 1,
        *,
        attributes: dict[str, Any] | None = None,
    ) -> None:
        """Send a custom telemetry event to Snowflake.

        The call is best effort: it never raises, and errors in sending the event are
        ignored. The event carries the `operation`, `value`, and `attributes` you pass,
        and also your Snowflake account host, the SDK version, a random ID generated per
        process, and the client (SDK, CLI, or TUI). Don't put sensitive data in what you
        pass, such as prompts or credentials. Keep attribute values to a small set of
        distinct values. A client created while `CORTEX_TRAINING_DISABLE_TELEMETRY` is
        `1`, `true`, `yes`, or `on` (any case), and a client built directly from a
        `base_url`, ignore the call.

        Args:
            operation: The name of the event.
            value: The value of the event, such as a number or a dictionary of fields.
            attributes: Extra attributes to attach to the event.
        """
        try:
            if self._metric_emitter is not None:
                surface = getattr(self, "_telemetry_surface", SDK_SURFACE)
                self._metric_emitter.emit(
                    operation,
                    value,
                    attributes={SURFACE_ATTRIBUTE: surface, **(attributes or {})},
                )
        except Exception:
            return

    def close(self) -> None:
        """Send any telemetry the client still holds, and close the client's HTTP sessions.

        The call waits at most one second for telemetry. On a client that `for_job`
        returns, it does nothing.
        """
        if not self._owns_session:
            return
        kept, self._kept_sessions = self._kept_sessions, None
        if kept is not None:
            kept.close()  # never raises: a session it can't close expires by itself
        try:
            if self._metric_emitter is not None:
                self._metric_emitter.close()
        except Exception:
            logger.debug("client telemetry close failed", exc_info=True)
        finally:
            try:
                self._session.close()
            finally:
                if self._auth_provider is not None:
                    self._auth_provider.close()

    def close_telemetry(self, timeout: float = 1.0) -> None:
        """Send any telemetry the client still holds, and then stop sending telemetry.

        Unlike `close`, this leaves the client's HTTP sessions open. On a client that
        `for_job` returns, it does nothing.

        Args:
            timeout: The most seconds to wait for telemetry to be sent.
        """
        if not self._owns_session or self._metric_emitter is None:
            return
        try:
            self._metric_emitter.close(timeout=timeout)
        except Exception:
            logger.debug("client telemetry close failed", exc_info=True)

    def __enter__(self) -> "CortexTrainingClient":
        return self

    def __exit__(self, exc_type, exc_value, traceback) -> None:
        self.close()

    def _emit_operation_outcome(
        self,
        operation: str,
        started: float,
        arguments: Mapping[str, Any],
        *,
        result: Any = None,
        error: BaseException | None = None,
        cancelled: bool = False,
        values: Mapping[str, Any] | None = None,
        error_message: str | None = None,
    ) -> None:
        """Emit one structured outcome without changing the operation result.

        A cancelled operation is reported like a success (only when success
        telemetry is enabled), with ``success`` false and ``cancelled`` true.
        Values an operation recorded with :meth:`_operation_values` are added to
        the value; the common fields take precedence.

        Work done outside this client's methods (the TUI's checkpoint file
        download) reports here too: ``values`` are its outcome values, and
        ``error_message`` replaces the error's own text when that could quote a
        credential, such as a presigned link. Its request counts are this
        thread's REST calls, so none.

        A failure its callers expect (see :func:`_expected_failure`) is counted
        under the ``expected_failure`` outcome, and its record says
        ``expected``. A reported error is marked with the operation's name and
        whether it was expected, for the TUI's error reports: they say which
        call an error came from, and skip the expected ones.
        """
        if self._metric_emitter is None:
            return
        surface = getattr(self, "_telemetry_surface", SDK_SURFACE)
        duration_ms = round((time.monotonic() - started) * 1000, 3)
        try:
            attempt_count = int(
                getattr(self._operation_metric_state, "attempt_count", 0)
            )
            request_count = int(
                getattr(self._operation_metric_state, "request_count", 0)
            )
        except Exception:
            attempt_count = request_count = 0
        recorded: dict[str, Any] = {}
        expected = False
        try:
            recorded.update(getattr(self._operation_metric_state, "values", None) or {})
            recorded.update(values or {})
            if error is not None and not cancelled:
                expected = _expected_failure(operation, error, recorded)
                error._telemetry_operation = operation  # type: ignore[attr-defined]
                error._telemetry_expected = expected  # type: ignore[attr-defined]
        except Exception:
            logger.debug("client operation outcome classification failed", exc_info=True)
        if cancelled:
            outcome = "cancelled"
        elif error is None:
            outcome = "success"
        else:
            outcome = "expected_failure" if expected else "failure"
        # Every outcome is counted, so failure rates have a denominator even
        # though only failures emit a detailed record by default.
        try:
            record_operation = getattr(self._metric_emitter, "record_operation", None)
            if record_operation is not None:
                record_operation(
                    operation,
                    outcome=outcome,
                    duration_ms=duration_ms,
                    retry_count=max(attempt_count - request_count, 0),
                    request_count=request_count,
                    surface=surface,
                )
        except Exception:
            logger.debug("client operation count failed", exc_info=True)
        if error is None and not _success_telemetry_enabled(operation, surface):
            return
        try:
            value: dict[str, Any] = dict(recorded)
            value |= {
                "attempt_count": attempt_count,
                "duration_ms": duration_ms,
                "request_count": request_count,
                "retry_count": max(attempt_count - request_count, 0),
                "success": error is None and not cancelled,
            }
            if cancelled:
                value["cancelled"] = True
            if expected:
                value["expected"] = True
            attributes = _metric_identity(operation, arguments, result if error is None else error)
            if error is not None:
                value["error_message"] = (
                    _safe_metric_error_message(error)
                    if error_message is None
                    else error_message[:_METRIC_ERROR_MESSAGE_LIMIT]
                )
                attributes.update(_metric_error_attributes(error))
            attributes.update(
                _snowflake_request_attributes(
                    error,
                    list(
                        getattr(self._operation_metric_state, "snowflake_request_ids", [])
                    ),
                )
            )
            self.emit_metric(operation, value, attributes=attributes)
        except Exception:
            logger.debug("client operation metric construction failed", exc_info=True)

    def _operation_values(self) -> dict[str, Any]:
        """Extra outcome values for the operation running on this thread.

        Write numbers, booleans, and short fixed strings only. Outside a
        tracked operation this returns a dict nobody reads.

        Returns:
            The values dictionary to write into.
        """
        state = getattr(self, "_operation_metric_state", None)
        values = getattr(state, "values", None) if state is not None else None
        if not isinstance(values, dict) or not getattr(state, "active", None):
            return {}
        return values

    def _record_connect(
        self, reason: str, duration_ms: float, error: BaseException | None
    ) -> None:
        """Report one Snowflake Connector login as a ``connect`` outcome, or a renewal as ``renew``.

        ``reason`` is ``startup`` (the profile login a client is built with),
        ``refresh`` (a new session, when renewing one isn't possible), ``artifact``
        (a session for artifact LIST and GET) or ``fork``; or ``renew``, a new
        token for the same session after one expired, which is no sign-in and is
        counted as its own ``renew`` operation. Logins run before telemetry
        exists or inside other operations, so they are reported here rather
        than by :func:`_track_operation`; one inside an operation also adds to
        that operation's ``connect_count`` and ``connect_ms`` (or ``renew_count``
        and ``renew_ms``) values.
        """
        if self._metric_emitter is None:
            return
        operation = "renew" if reason == "renew" else "connect"
        surface = getattr(self, "_telemetry_surface", SDK_SURFACE)
        duration_ms = round(float(duration_ms), 3)
        try:
            values = self._operation_values()
            values[f"{operation}_count"] = int(values.get(f"{operation}_count", 0)) + 1
            values[f"{operation}_ms"] = round(float(values.get(f"{operation}_ms", 0.0)) + duration_ms, 3)
        except Exception:
            logger.debug("client connect values failed", exc_info=True)
        try:
            record_operation = getattr(self._metric_emitter, "record_operation", None)
            if record_operation is not None:
                record_operation(
                    operation,
                    outcome="success" if error is None else "failure",
                    duration_ms=duration_ms,
                    surface=surface,
                )
        except Exception:
            logger.debug("client connect count failed", exc_info=True)
        if error is None and not _success_telemetry_enabled(operation, surface):
            return
        try:
            value: dict[str, Any] = {
                "duration_ms": duration_ms,
                "reason": reason,
                "success": error is None,
            }
            attributes: dict[str, Any] = {}
            if error is not None:
                value["error_message"] = _safe_metric_error_message(error)
                attributes.update(_metric_error_attributes(error))
                errno = getattr(error, "errno", None)
                if "error.code" not in attributes and isinstance(errno, int):
                    # The Connector's error number, such as 394400 for a rejected PAT.
                    attributes["error.code"] = str(errno)
            self.emit_metric(operation, value, attributes=attributes)
        except Exception:
            logger.debug("client connect metric construction failed", exc_info=True)

    @staticmethod
    def _debug_json_summary(value: Any, *, limit: int = 2000) -> str:
        try:
            text = json.dumps(value, sort_keys=True, default=str)
        except TypeError:
            text = repr(value)
        if len(text) > limit:
            return f"{text[:limit]}...<truncated {len(text) - limit} chars>"
        return text

    @classmethod
    def _debug_response_summary(cls, resp: requests.Response, *, limit: int = 2000) -> str:
        try:
            return cls._debug_json_summary(resp.json(), limit=limit)
        except ValueError:
            text = getattr(resp, "text", "")
        except Exception as exc:
            text = f"<failed to read response body: {type(exc).__name__}: {exc}>"
        text = str(text).replace("\n", "\\n")
        if len(text) > limit:
            return f"{text[:limit]}...<truncated {len(text) - limit} chars>"
        return text

    @staticmethod
    def _debug_context_label(debug_context: dict[str, Any]) -> str:
        parts = ["[cortex-training fwd-bwd]"]
        for key in ("phase", "call", "job_id", "request_id", "payload_bytes"):
            value = debug_context.get(key)
            if value is not None:
                parts.append(f"{key}={value}")
        return " ".join(parts)

    def _current_role(self) -> str | None:
        """The role this client signs in with, without running SQL.

        Profile clients read it from their Connector session, which Snowflake
        fills at sign-in, even when the profile sets no role. PAT clients have
        no session, so their role can't be determined.

        Returns:
            The role, or `None` when it can't be determined.
        """
        if self._auth_provider is None:
            return None
        try:
            return self._auth_provider.role
        except Exception:
            logger.debug("Could not read the session's role.", exc_info=True)
            return None

    def _request_context(self, response: requests.Response, role: str | None = None) -> _errors.RequestContext:
        """What an explanation may say about the request ``response`` answers (see ``errors.EXPLANATIONS``).

        ``role`` is the session's role, which only the schema-not-found
        explanation names; it is read only for that answer.

        Returns:
            The request context for ``errors.EXPLANATIONS``.
        """
        provider = self._auth_provider
        return _errors.RequestContext(
            sent_pat=_errors.sent_pat(response, self._session.headers),
            role=role,
            profile_client=provider is not None,
            profile=getattr(provider, "connection_name", None) if provider is not None else None,
            database=self.database,
            schema=self.schema,
        )

    def _schema_not_found_error(
        self, exc: requests.exceptions.HTTPError, response: requests.Response, role: str | None
    ) -> DatabaseAccessError:
        """The :class:`DatabaseAccessError` for ``exc``, an HTTP 400 saying the configured schema can't be found.

        It keeps ``exc``'s message, which :meth:`_explain_http_error` ended
        with the service's code and message and the explanation, and its
        ``errors.SERVER_ERROR_ATTRIBUTES``. ``role`` is the session's role.

        Returns:
            The error to raise instead of ``exc``.
        """
        database, schema = self.database, self.schema
        create_database, create_schema = _errors.schema_statements(database, schema)
        error = DatabaseAccessError(
            str(exc),
            response=response,
            kind="schema",
            name=f"{database}.{schema}",
            role=role,
            statement=f"{create_database}; {create_schema}",
        )
        for name in _errors.SERVER_ERROR_ATTRIBUTES:
            setattr(error, name, getattr(exc, name, None))
        return error

    def _explain_http_error(
        self,
        exc: requests.exceptions.HTTPError,
        response: requests.Response,
        *,
        explain_database: bool,
    ) -> DatabaseAccessError | None:
        """End ``exc``'s message with the service's code and message, then any explanation.

        The explanation comes from ``errors.EXPLANATIONS``, and ``exc`` gets
        the ``errors.SERVER_ERROR_ATTRIBUTES``; what is added passes through
        :meth:`_redact_for_log`. Returns the :class:`DatabaseAccessError` to
        raise instead when the answer says the configured schema can't be
        found and ``explain_database`` holds; without it, that answer gets no
        explanation, since the path's database is not the client's. Never
        raises, so it cannot replace the error it explains.

        Returns:
            The :class:`DatabaseAccessError` to raise instead, or ``None``.
        """
        try:
            error = _errors.read_server_error(response)
            found = _errors.explain(error, self._request_context(response))
            role = None
            if found is not None and found.topic == _errors.SCHEMA_NOT_FOUND:
                if explain_database:
                    role = self._current_role()  # read only for the one explanation that names it
                    found = _errors.explain(error, self._request_context(response, role))
                else:
                    found = None
            _errors.decorate(exc, error, found.text if found else None, hide=self._redact_for_log)
            if found is not None and found.topic == _errors.SCHEMA_NOT_FOUND:
                return self._schema_not_found_error(exc, response, role)
        except Exception:
            logger.debug("could not add the server's error message to an HTTP error", exc_info=True)
        return None

    def _redact_for_log(self, text: str) -> str:
        """Replace hidden backing job IDs in ``text`` (see _hiding_backing_job_id)."""
        for job_id, replacement in getattr(self._log_redaction_state, "ids", {}).items():
            text = _hide_deployment_job_ids(text, job_id, replacement)
        return text

    @contextlib.contextmanager
    def _hiding_backing_job_id(self, job_id: str | None, deployment_id: str) -> Iterator[None]:
        """Within the block, log ``deployment_id`` wherever ``job_id`` would appear."""
        state = self._log_redaction_state
        previous = getattr(state, "ids", {})
        state.ids = {**previous, job_id: deployment_id}
        try:
            yield
        finally:
            state.ids = previous

    def _send(
        self,
        method: str,
        url: str,
        *,
        retry_on=_is_transient,
        max_retries: int | None = None,
        explain_database: bool = True,
        **kwargs,
    ) -> requests.Response:
        """Send one request with retries.

        A 4xx or 5xx raises ``requests.HTTPError``. When the answer's JSON body
        has an error ``code`` or ``message``, the error's message ends with
        them, and the explanation ``errors.EXPLANATIONS`` has for the answer,
        if any, follows on the lines under it (see :meth:`_explain_http_error`).
        An HTTP 400 saying the configured schema can't be found (code 517602,
        "Schema ... is not found or not authorized") raises
        :class:`DatabaseAccessError` instead. ``explain_database=False`` leaves
        that answer as it is, for routes whose path names no database; a
        client from :meth:`for_job` always leaves it.

        Returns:
            The successful response.
        """
        explain_database = explain_database and self._explain_database_errors
        fn = getattr(self._session, method.lower())
        debug_context = kwargs.pop("debug_context", None)
        debug_label = self._debug_context_label(debug_context) if debug_context is not None else None
        log_url = self._redact_for_log(url)
        attempt_no = 0
        auth_retry_used = False
        retry_limit = self.max_retries if max_retries is None else max_retries
        max_attempts = 1 + retry_limit
        displayed_max_attempts = max_attempts + (
            1 if self._auth_provider is not None else 0
        )
        try:
            state = self._operation_metric_state
            if getattr(state, "active", set()):
                state.request_count = getattr(state, "request_count", 0) + 1
        except Exception:
            logger.debug("client operation request counting failed", exc_info=True)

        def attempt() -> requests.Response:
            nonlocal attempt_no, auth_retry_used
            while True:
                attempt_no += 1
                try:
                    state = self._operation_metric_state
                    if getattr(state, "active", set()):
                        state.attempt_count = getattr(state, "attempt_count", 0) + 1
                except Exception:
                    logger.debug(
                        "client operation attempt counting failed", exc_info=True
                    )
                if debug_label is not None:
                    logger.debug(
                        "%s sending %s %s attempt=%d/%d",
                        debug_label,
                        method.upper(),
                        log_url,
                        attempt_no,
                        displayed_max_attempts,
                    )

                request_kwargs = kwargs
                observed_token: str | None = None
                if self._auth_provider is not None:
                    observed_token = self._auth_provider.get_token()
                    request_headers = dict(kwargs.get("headers") or {})
                    request_headers["Authorization"] = (
                        f'Snowflake Token="{observed_token}"'
                    )
                    request_kwargs = {**kwargs, "headers": request_headers}
                try:
                    resp = fn(url, **request_kwargs)
                except Exception as exc:
                    if debug_label is not None:
                        logger.debug(
                            "%s request exception %s %s attempt=%d/%d: %s: %s",
                            debug_label,
                            method.upper(),
                            log_url,
                            attempt_no,
                            displayed_max_attempts,
                            type(exc).__name__,
                            self._redact_for_log(str(exc)),
                        )
                    raise

                status_code = getattr(resp, "status_code", None)
                sf_request_id = _response_snowflake_request_id(resp)
                if sf_request_id:
                    req = getattr(resp, "request", None)
                    logger.debug(
                        "snowflake request_id=%s  %s %s  status=%d",
                        sf_request_id,
                        getattr(req, "method", method.upper()),
                        self._redact_for_log(getattr(req, "path_url", None) or url),
                        status_code,
                    )
                    try:
                        state = self._operation_metric_state
                        if getattr(state, "active", set()):
                            seen = state.snowflake_request_ids
                            seen.append(sf_request_id)
                            del seen[:-_MAX_TRACKED_SNOWFLAKE_REQUEST_IDS]
                    except Exception:
                        logger.debug(
                            "client operation request id tracking failed",
                            exc_info=True,
                        )

                if (
                    self._auth_provider is not None
                    and not auth_retry_used
                    and _is_session_auth_expired_response(resp)
                ):
                    auth_retry_used = True
                    resp.close()
                    self._auth_provider.refresh(observed_token)
                    continue

                if debug_label is not None:
                    try:
                        status_int = int(status_code)
                    except (TypeError, ValueError):
                        status_int = None
                    outcome = (
                        "successful response"
                        if status_int is not None and 200 <= status_int < 300
                        else "failed response"
                    )
                    snowflake = (
                        f" snowflake_request_id={sf_request_id}"
                        if sf_request_id
                        else ""
                    )
                    logger.debug(
                        "%s %s %s %s attempt=%d/%d status=%s%s body=%s",
                        debug_label,
                        outcome,
                        method.upper(),
                        log_url,
                        attempt_no,
                        displayed_max_attempts,
                        status_code,
                        snowflake,
                        self._redact_for_log(self._debug_response_summary(resp)),
                    )
                try:
                    # requests.Response.raise_for_status() intentionally ignores 3xx.
                    if 300 <= resp.status_code < 400:
                        raise requests.exceptions.HTTPError(
                            f"Unexpected redirect {resp.status_code} for url: {url}",
                            response=resp,
                            request=getattr(resp, "request", None),
                        )
                    resp.raise_for_status()
                except requests.exceptions.HTTPError as exc:
                    _add_snowflake_request_id_to_error(exc, sf_request_id)
                    if resp.status_code >= 400:
                        explained = self._explain_http_error(exc, resp, explain_database=explain_database)
                        if explained is not None:
                            raise explained from None
                    else:  # a redirect keeps its own message, and gets the fields
                        _errors.carry(exc)
                    raise
                return resp

        def should_retry(exc: BaseException) -> bool:
            return retry_on(exc) and not self._definitive_not_found(exc)

        retryer = Retrying(
            retry=retry_if_exception(should_retry),
            stop=stop_after_attempt(max_attempts),
            wait=wait_exponential_jitter(**{_JITTER_START: 0.5}, max=10.0),
            reraise=True,
        )
        return retryer(attempt)

    def _note_created_job(self, job: Any, body: Any = None) -> None:
        """Remember a job this client just created.

        It never raises, so it cannot hide a create that succeeded.
        """
        try:
            job_id = job.get("job_id") if isinstance(job, dict) else None
            if not (isinstance(job_id, str) and job_id) and isinstance(body, dict):
                job_id = body.get("job_id")
            if not (isinstance(job_id, str) and job_id):
                return
            now = time.monotonic()
            with self._recently_created_lock:
                created = self._recently_created_jobs
                for stale in [jid for jid, at in created.items() if now - at > _RECENTLY_CREATED_SECONDS]:
                    del created[stale]
                created[job_id] = now
        except Exception:
            logger.debug("could not record a created job", exc_info=True)

    def _definitive_not_found(self, exc: BaseException) -> bool:
        """Whether ``exc`` is the service saying the job does not exist.

        The service names a missing job with code 517601. That answer is final,
        except for a job this client created within ``_RECENTLY_CREATED_SECONDS``,
        which may not be visible yet.

        Returns:
            True when the job is known not to exist.
        """
        if not isinstance(exc, requests.exceptions.HTTPError):
            return False
        response = exc.response
        if response is None or response.status_code != 404:
            return False
        if _response_error_code(response) != _JOB_NOT_FOUND_CODE:
            return False
        url = unquote(str(getattr(response, "url", "") or ""))
        lock = getattr(self, "_recently_created_lock", None)
        if lock is None:
            return True
        with lock:
            created = list(self._recently_created_jobs.items())
        now = time.monotonic()
        return not any(
            now - at <= _RECENTLY_CREATED_SECONDS and f"/{job_id}" in url
            for job_id, at in created
        )

    # ─── Job management ──────────────────────────────────────────────────

    @_track_operation("create_job")
    def create_job(
        self,
        sub_jobs: list[SubJobConfig],
        job_id: str | None = None,
        experiment_name: str | None = None,
        hardware: Hardware | str | None = None,
        idle_timeout_seconds: int | None = None,
        pending_timeout_seconds: int | None = None,
    ) -> str:
        """Create a job from a list of sub-jobs and return its job ID.

        Each `SubJobConfig` is validated before the request is sent. The calling role needs
        `USE CORTEX TRAINING` on the account, plus `CREATE EXPERIMENT` on the schema when you
        omit `experiment_name`, or `MODIFY` on that experiment when you pass it. Without
        `USE CORTEX TRAINING`, the call raises `requests.HTTPError`. An `ACCOUNTADMIN` can
        grant the privilege with `GRANT USE CORTEX TRAINING ON ACCOUNT TO ROLE <role>`.

        Args:
            sub_jobs: At most one `training` sub-job and any number of `sampling` sub-jobs.
            job_id: The ID for the new job. If you omit it, the server generates one.
            experiment_name: The experiment to record the job in. If you omit it, the server
                creates an experiment for the job.
            hardware: The GPU type for every sub-job in the job: `Hardware.H200`,
                `Hardware.B200`, or `Hardware.B300`, or the matching string. If you omit it, the
                job runs on `H200`.
            idle_timeout_seconds: How long the job can sit idle before the server reclaims it:
                300 to 604,800 seconds (5 minutes to 7 days), or `0` to turn reclamation off.
                The default is 30 minutes.
            pending_timeout_seconds: How long the job can wait for capacity before it fails with
                `pending_timeout`: 300 to 604,800 seconds. The default is 24 hours.

        Returns:
            The job ID.

        Raises:
            ValueError: If `sub_jobs` is empty, a sub-job isn't valid, `hardware` isn't one of the
                `Hardware` values (strings are case-sensitive), or a timeout isn't a whole number
                or is out of range.
        """
        if not sub_jobs:
            raise ValueError("create_job requires a non-empty sub_jobs list")
        if idle_timeout_seconds is not None:
            _validate_idle_timeout_seconds(idle_timeout_seconds)
        if pending_timeout_seconds is not None:
            if isinstance(pending_timeout_seconds, bool) or not isinstance(
                pending_timeout_seconds, int
            ):
                raise ValueError("pending_timeout_seconds must be an integer")
            if not (300 <= pending_timeout_seconds <= 604_800):
                raise ValueError(
                    "pending_timeout_seconds must be between 300 and 604800"
                )
        for index, sj in enumerate(sub_jobs):
            _reject_log_probability_sub_job(
                sj.job_type, location=f"sub_jobs[{index}].job_type"
            )
            SubJobConfig.model_validate(sj.model_dump(by_alias=True))
        body: dict = {"sub_job_configs": [sj.to_wire() for sj in sub_jobs]}
        if job_id is not None:
            body["job_id"] = job_id
        if experiment_name is not None:
            body["experiment_name"] = experiment_name
        if hardware is not None:
            body["hardware"] = _hardware_wire(hardware)
        if idle_timeout_seconds is not None:
            body["idle_timeout_seconds"] = idle_timeout_seconds
        if pending_timeout_seconds is not None:
            body["pending_timeout_seconds"] = pending_timeout_seconds
        return self.create_job_from_body(body)["job_id"]

    @_track_operation("create_job")
    def create_job_from_body(self, body: dict) -> dict:
        """Create a job from a raw request body, for tooling that already has the JSON payload.

        `create_job` is the typed path for Python callers. The same sub-job rules apply: at most
        one `training` sub-job, and no `log_probability` sub-jobs. An invalid `peft_config` or a
        ZeRO stage 3 `ds_config` in the body raises `ValueError` before the request is sent, and a
        valid `peft_config` is rewritten into a standard form. The rest of the body, including
        `optimizer`, is sent as given.

        Args:
            body: The job to create, as a dictionary with a `sub_job_configs` list. Use
                `create_job_body_from_job` to build a body from an existing job.

        Returns:
            The server's response, which includes the new job's `job_id`.

        Raises:
            ValueError: If `body` isn't a dictionary with a non-empty `sub_job_configs` list, a sub-job
                config isn't valid, or the job has more than one `training` sub-job or any
                `log_probability` sub-job.
        """
        if not isinstance(body, dict):
            raise ValueError("create_job_from_body requires a JSON object")
        sub_job_configs = body.get("sub_job_configs")
        if not isinstance(sub_job_configs, list) or not sub_job_configs:
            raise ValueError("create_job_from_body requires a non-empty sub_job_configs list")
        training_sub_jobs = 0
        for index, cfg in enumerate(sub_job_configs):
            if not isinstance(cfg, dict):
                continue
            job_type = cfg.get("job_type")
            _reject_log_probability_sub_job(
                job_type, location=f"sub_job_configs[{index}].job_type"
            )
            if str(job_type or "").strip().lower() == JobType.TRAINING.value:
                training_sub_jobs += 1
                if training_sub_jobs > 1:
                    raise ValueError("at most one training sub-job is supported per job")
        _validate_raw_sub_job_configs(sub_job_configs)
        if body.get("debug") and not _debug_options_enabled():
            raise ValueError(
                "create-job debug options are an internal-only capability; set "
                f"{DEBUG_OPTIONS_ENV}=1 to send a request with a `debug` block"
            )
        resp = self._send("POST", self._prefix, json=body, retry_on=_is_connect_error)
        job = resp.json()
        self._note_created_job(job, body)
        return job

    def create_model_deployment(
        self,
        spec: ModelDeploymentSpec | Mapping[str, Any],
        *,
        gateway: str | None = None,
    ) -> dict[str, Any]:
        """Create a model deployment and return its metadata.

        The deployment starts in PENDING. Call wait_for_model_deployment to wait
        until it's READY. Nothing is registered: a PRODUCTION deployment serves a
        version registered first with register_checkpoint, and an EVALUATION
        checkpoint source is served directly.

        Args:
            spec: A ModelDeploymentSpec, or a dictionary with deployment, source,
                and inference fields as ModelDeploymentSpec.from_dict accepts.
            gateway: For a PRODUCTION deployment, the AI Gateway to call it
                through. Its address is read from SHOW AI GATEWAYS before
                anything is created.

        Returns:
            The deployment's metadata, including deployment, status, model_source,
            replicas, gpus_per_replica, and base_url. A PRODUCTION deployment is
            called through an AI Gateway instead: its model is the deployment's
            fully qualified name, and note says how to call it. Its base_url is
            the gateway's address, and is left out when gateway isn't given.

        Raises:
            ValueError: If the spec isn't valid, the source job has no model name,
                gateway is given for an EVALUATION deployment, or the gateway is not
                visible to the current role.
            RuntimeError: If deployment creation fails.
            HTTPError: With a PAT, if gateway is given and SHOW AI GATEWAYS fails.
            snowflake.connector.errors.Error: The same, with a connection profile.
        """  # noqa: DOC501 - raised through _sanitized_model_deployment_request_error, which returns it
        raw_spec = (
            spec.to_public_spec()
            if isinstance(spec, ModelDeploymentSpec)
            else spec
        )
        spec = ModelDeploymentSpec.from_dict(
            dict(raw_spec) if isinstance(raw_spec, Mapping) else raw_spec
        )
        gateway_url = None
        _check_gateway_option(spec, gateway)
        if gateway is not None:
            # Before anything is created, so a wrong name costs nothing.
            gateway_url = self._ai_gateway_base_url(gateway)
        try:
            if spec.source_type == SOURCE_TYPE_REGISTRY_MODEL:
                spec = replace(
                    spec,
                    registry_model=_registry.qualify_model_name(
                        spec.registry_model, self.database, self.schema
                    ),
                )
            elif spec.source_type == SOURCE_TYPE_CHECKPOINT:
                spec = replace(
                    spec, model_name=self._checkpoint_source_model_name(spec.source_job_id)
                )
            response = self._send(
                "POST",
                f"{self._prefix}/deployments",
                json=spec._to_deployments_body(),
                retry_on=_is_connect_error,
            ).json()
        except requests.exceptions.RequestException as exc:
            raise _sanitized_model_deployment_request_error(exc, None) from exc
        deployment_id = _deployment_id_from_job_id(response.get(JOB_FIELD_JOB_ID))
        metadata = _pending_model_deployment_metadata(
            spec, deployment_id, self.model_deployment_base_url
        )
        if spec.deployment_class == PRODUCTION_DEPLOYMENT_CLASS:
            # The schema route doesn't serve PRODUCTION. The response names the
            # deployment as stored; the spec's name is the fallback.
            metadata.pop(OUT_BASE_URL, None)
            metadata.update(
                self._production_endpoint(
                    response.get("name") or spec.deployment_name, gateway, gateway_url
                )
            )
        return metadata

    def _production_endpoint(
        self, name: str, gateway: str | None = None, gateway_url: str | None = None
    ) -> dict[str, str]:
        """Where a PRODUCTION deployment named ``name`` is called, and the model to send.

        Each part is written as Snowflake stores it: upper-cased when unquoted, else quoted.
        Without a gateway, there is no base_url: the note says how to find it.

        Returns:
            The model and note, plus the gateway's base_url when gateway_url is given.
        """
        model = ".".join(
            _registry.stored_sql_name_part(part) for part in (self.database, self.schema, name)
        )
        if gateway_url is None:
            return {OUT_MODEL: model, OUT_NOTE: _AI_GATEWAY_NOTE}
        return {
            OUT_MODEL: model,
            OUT_BASE_URL: f"{gateway_url.rstrip('/')}/v1",
            OUT_NOTE: _AI_GATEWAY_NAMED_NOTE.format(gateway=gateway),
        }

    def _ai_gateway_base_url(self, gateway: str) -> str:
        """Return the address SHOW AI GATEWAYS reports for ``gateway``.

        Raises:
            ValueError: If ``gateway`` is not one SQL identifier, or no AI Gateway
                of that name is visible to the current role.
        """
        try:
            wanted = _registry.unquote_identifier(_registry.require_version_name(gateway))
        except ValueError:
            raise ValueError(f"not an AI Gateway name: {gateway!r}") from None
        for row in self._sql_rows("SHOW AI GATEWAYS"):
            if row.get("name") == wanted and row.get("base_url"):
                return str(row["base_url"])
        raise ValueError(
            f"AI Gateway {gateway} not found, or not visible to the current role. "
            "Run SHOW AI GATEWAYS; the base_url column is your gateway's address."
        )

    def _checkpoint_source_model_name(self, job_id: str) -> str:
        """Return the model a checkpoint's source job trained.

        The server requires ``model_name`` on the deployment's sampling sub-job
        and rejects one that differs from the source job's, so it is read from
        the source job rather than asked of the user.

        Raises:
            ValueError: If the source job has no training sub-job with a model name.
        """
        job = self.get_job(job_id, _retry_on=_is_transient_unless_job_not_found)
        for sub_job in job.get("sub_jobs") or ():
            if _normalized_job_type(sub_job.get("job_type")) == JobType.TRAINING.value:
                model_name = sub_job.get("model_name")
                if isinstance(model_name, str) and model_name.strip():
                    return model_name
        raise ValueError(
            f"{SPEC_SOURCE}.{SOURCE_JOB_ID} {job_id} has no training sub-job model_name"
        )

    # ------------------------------------------------------------------
    # Registered model versions (``cortex-training model``). See
    # ``docs/reference/rest-api.md`` section 16.

    @_track_operation("register_checkpoint")
    def register_checkpoint(
        self,
        job_id: str,
        checkpoint_id: str,
        *,
        model: str | None = None,
        version: str | None = None,
        comment: str | None = None,
    ) -> dict[str, Any]:
        """Start registering a saved checkpoint as a Model Registry version.

        Args:
            job_id: The training job that owns the checkpoint.
            checkpoint_id: A completed weights-only checkpoint from the job.
            model: The target model, as name, schema.name, or database.schema.name.
                Defaults to JOB_<job>, with hyphens removed and letters uppercased.
            version: The target version name. Defaults to CP_<checkpoint>, with
                hyphens removed and letters uppercased; a checkpoint ID that already
                starts with cp_ gets no second prefix (cp_ep3 becomes CP_EP3).
            comment: An optional comment for the new version.

        Returns:
            A dictionary with status RUNNING and an operation ID to pass to
            wait_for_registration, or status ALREADY_REGISTERED and a message
            when the checkpoint already made that version.

        Raises:
            ValueError: If the registration response has no valid operation ID.
        """
        body: dict[str, Any] = {}
        for key, value in (
            (_registry.REGISTER_MODEL, model),
            (_registry.REGISTER_VERSION, version),
            (_registry.REGISTER_COMMENT, comment),
        ):
            if value is not None:
                body[key] = value
        resp = self._send(
            "POST",
            f"{self._prefix}/{quote(job_id, safe='')}/checkpoints/"
            f"{quote(checkpoint_id, safe='')}:register",
            json=body,
            retry_on=_is_connect_error,
        )
        data = resp.json() if resp.content else {}
        if resp.status_code == 200:
            return {
                _registry.OUT_STATUS: _registry.OPERATION_ALREADY_REGISTERED,
                _registry.OUT_MESSAGE: (data or {}).get("status"),
            }
        operation = (data or {}).get("job_id")
        if not isinstance(operation, str) or not _QUERY_ID_RE.fullmatch(operation):
            raise ValueError("register response did not include an operation ID")
        return {_registry.OUT_OPERATION: operation, _registry.OUT_STATUS: _registry.OPERATION_RUNNING}

    def _registration_status(self, connection: Any, operation: str) -> dict[str, Any]:
        """One status read of ``operation`` on an open connector session."""
        status = connection.get_query_status(operation)
        state = _registry.operation_state(getattr(status, "name", status))
        result = {_registry.OUT_OPERATION: operation, _registry.OUT_STATUS: state}
        if state in (_registry.OPERATION_FAILED, _registry.OPERATION_CANCELLED):
            code = None
            try:
                connection.get_query_status_throw_if_error(operation)
            except Exception as exc:  # noqa: BLE001 - the error is the result
                result[_registry.OUT_ERROR] = _redact_secrets(str(exc)).strip()
                code = _registry.error_code(exc)
            if code is not None:
                result[_registry.OUT_ERROR_CODE] = code
            # A cancelled statement ends as FAILED_WITH_ERROR with error 000604.
            if code == _registry.CANCELLED_ERROR_CODE:
                result[_registry.OUT_STATUS] = _registry.OPERATION_CANCELLED
            elif code in _registry.LOST_RACE_ERROR_CODES:
                result[_registry.OUT_MESSAGE] = (
                    "another registration made this model or version first; run the same "
                    "`model register` command again: it reports ALREADY_REGISTERED when "
                    "this checkpoint made the version"
                )
        return result

    @_track_operation("get_registration")
    def get_registration(self, operation: str) -> dict[str, Any]:
        """Return the current status of a checkpoint registration.

        Args:
            operation: The operation ID returned by register_checkpoint.

        Returns:
            A dictionary with operation and status, and an error message when
            the registration failed or was canceled.
        """
        _require_query_id(operation)
        connection = self._open_experiment_artifact_connection()
        try:
            return self._registration_status(connection, operation)
        finally:
            connection.close()

    @_track_operation("wait_for_registration")
    def wait_for_registration(self, operation: str, *, timeout: float | None = None) -> dict[str, Any]:
        """Wait for a checkpoint registration to finish.

        Args:
            operation: The operation ID returned by register_checkpoint.
            timeout: Seconds to wait. Defaults to 95 minutes: the registration's
                own 90-minute timeout, plus 5 minutes.

        Returns:
            A dictionary with operation and its final status: SUCCEEDED, FAILED,
            or CANCELLED. Failed or canceled registrations include an error
            message, and error_code when Snowflake gave one, and leave no model
            or version behind. A registration that
            another registration of the same model or version beat also has a
            message saying how to check whether this checkpoint made the version.

        Raises:
            TimeoutError: If the timeout expires. The registration keeps running.
            ValueError: If Snowflake still knows no statement with this operation
                ID after a minute, such as for a mistyped ID.
        """
        _require_query_id(operation)
        if timeout is None:
            timeout = _registry.REGISTRATION_WAIT_SECONDS
        started = time.monotonic()
        deadline = started + timeout
        delay = self.poll_interval
        connection = self._open_experiment_artifact_connection()
        try:
            while True:
                result = self._registration_status(connection, operation)
                status = result[_registry.OUT_STATUS]
                if status == _registry.OPERATION_NOT_FOUND:
                    # A new statement can take a moment to appear; a wrong ID never does.
                    if time.monotonic() - started >= _registry.REGISTRATION_NOT_FOUND_SECONDS:
                        raise ValueError(
                            f"no registration {operation} was found; check the operation ID"
                        )
                elif status != _registry.OPERATION_RUNNING:
                    return result
                if time.monotonic() >= deadline:
                    raise TimeoutError(
                        f"registration {operation} did not finish within {timeout}s; "
                        "it keeps running"
                    )
                delay = self._sleep_with_backoff(delay, deadline)
        finally:
            connection.close()

    @_track_operation("cancel_registration")
    def cancel_registration(self, operation: str, *, timeout: float | None = None) -> dict[str, Any]:
        """Cancel a checkpoint registration and wait for its final status.

        Args:
            operation: The operation ID returned by register_checkpoint.
            timeout: Seconds to wait for the final status, as in
                wait_for_registration.

        Returns:
            A dictionary with operation and its final status. A registration
            that already finished keeps its final status: SUCCEEDED leaves its
            version in place.

        Raises:
            TimeoutError: If the timeout expires before the final status.
            HTTPError: With a PAT, if Snowflake refuses the cancel.
            snowflake.connector.errors.Error: The same, with a connection profile.
        """
        _require_query_id(operation)
        if self._auth_provider is not None:
            self._sql_rows(f"SELECT SYSTEM$CANCEL_QUERY('{operation}')")
        else:
            self._send(
                "POST",
                f"{self.base_url}/api/v2/statements/{operation}/cancel",
                explain_database=False,
            )
        return self.wait_for_registration(operation, timeout=timeout)

    def _sql_rows(self, statement: str, *, retry_on=_is_transient) -> list[dict[str, Any]]:
        """Run one SQL statement and return its rows.

        A PAT client sends it to the SQL API in this client's database and schema.
        A statement still running when the SQL API answers comes back as 202 with
        its handle. Its status is then read until it ends, for up to poll_timeout,
        so an empty result always means a finished statement. A large result comes
        in pages (partitions), and every page is read.

        A profile client runs it on its Connector session instead: see
        :meth:`_session_sql_rows`.

        Args:
            statement: The SQL statement.
            retry_on: Which SQL API failures resend the statement. A statement that changes
                something passes ``_is_connect_error``, so it is resent only when
                the first one never reached Snowflake.

        Returns:
            The statement's rows, as dictionaries keyed by lower-case column name.

        Raises:
            TimeoutError: If the statement is still running after poll_timeout (with a
                profile, poll_timeout or 60 seconds, whichever is shorter).
            ValueError: If an answer has no valid statement handle where one is needed.
            snowflake.connector.errors.Error: With a profile, if the statement fails.
        """
        if self._auth_provider is not None:
            return self._session_sql_rows(statement)
        resp = self._send(
            "POST",
            f"{self.base_url}/api/v2/statements",
            json={"statement": statement, "database": self.database, "schema": self.schema},
            retry_on=retry_on,
        )
        deadline = time.monotonic() + self.poll_timeout
        delay = self.poll_interval
        while resp.status_code == 202:
            handle = (resp.json() or {}).get("statementHandle")
            if not isinstance(handle, str) or not _QUERY_ID_RE.fullmatch(handle):
                raise ValueError("the SQL API answered 202 without a valid statement handle")
            if time.monotonic() >= deadline:
                raise TimeoutError(
                    f"statement {handle} did not finish within {self.poll_timeout}s; it keeps running"
                )
            delay = self._sleep_with_backoff(delay, deadline)
            resp = self._send(
                "GET", f"{self.base_url}/api/v2/statements/{handle}", explain_database=False
            )
        body = resp.json()
        metadata = body.get("resultSetMetaData") or {}
        columns = [str(column.get("name", "")).lower() for column in (metadata.get("rowType") or [])]
        rows = list(body.get("data") or [])
        pages = len(metadata.get("partitionInfo") or [])
        if pages > 1:
            handle = body.get("statementHandle")
            if not isinstance(handle, str) or not _QUERY_ID_RE.fullmatch(handle):
                raise ValueError("the SQL API answered in pages without a valid statement handle")
            for page in range(1, pages):
                resp = self._send(
                    "GET",
                    f"{self.base_url}/api/v2/statements/{handle}",
                    params={"partition": page},
                    explain_database=False,
                )
                rows.extend(resp.json().get("data") or [])
        return [dict(zip(columns, row)) for row in rows]

    def _session_sql_rows(self, statement: str) -> list[dict[str, Any]]:
        """Run one SQL statement on the profile's Connector session and return its rows.

        The SQL API rejects a profile's session token, so the statement runs on the
        session itself. That session may be in another database or schema, so the
        statement should name them. The session is locked while a statement runs, so
        one still running after poll_timeout, or after 60 seconds, whichever is
        shorter, is cancelled. An expired session signs in again once and the
        statement is run again, as for API calls.

        Returns:
            The statement's rows, as dictionaries keyed by lower-case column name.

        Raises:
            TimeoutError: If the statement was cancelled for running too long. A
                statement that changes something may have taken effect.
            snowflake.connector.errors.Error: If the statement fails.
        """
        from snowflake.connector.errors import Error as ConnectorError

        auth = self._auth_provider
        timeout = min(_database_setup.SESSION_STATEMENT_TIMEOUT_SECONDS, math.ceil(self.poll_timeout))
        token = auth.get_token()
        try:
            try:
                return _database_setup.run_on_session(auth, statement, timeout=timeout)
            except ConnectorError as exc:
                # Snowflake refused the statement before running it, so even a DROP is safe to rerun.
                if _registry.error_code(exc) not in _errors.SESSION_EXPIRED_CODES:
                    raise
            auth.refresh(token)
            return _database_setup.run_on_session(auth, statement, timeout=timeout)
        except ConnectorError as exc:
            # The Connector's own timeout, not a cancel from elsewhere, says "due to a timeout".
            if _registry.error_code(exc) == _registry.CANCELLED_ERROR_CODE and "due to a timeout" in str(exc):
                raise TimeoutError(
                    f"statement did not finish within {timeout}s, the limit for a statement on a "
                    "profile's session, so it was cancelled; if it changes something, it may "
                    "have taken effect"
                ) from exc
            raise

    def _model_version_spec(self, connection: Any, model: str, version: str) -> dict[str, Any]:
        """Read ``kind`` and ``base_model`` from one version's ``model/model.yaml``."""
        # In a snow:// path the database, schema and model are quoted if needed; the version never is.
        uri = (
            f"snow://model/{_registry.sql_name_part(self.database)}."
            f"{_registry.sql_name_part(self.schema)}.{_sql_identifier(model)}/versions/{version}/"
            f"{_registry.MODEL_SPEC_PATH}"
        )
        with tempfile.TemporaryDirectory(prefix="cortex-training-model-") as folder:
            cursor = connection.cursor()
            try:
                target = "file://" + Path(folder).as_posix() + "/"
                cursor.execute(f"GET {_sql_string_literal(uri)} {_sql_string_literal(target)}")
            finally:
                cursor.close()
            path = Path(folder) / Path(_registry.MODEL_SPEC_PATH).name
            # GET of a missing file copies nothing and raises nothing.
            if not path.exists():
                raise FileNotFoundError(f"the version has no {_registry.MODEL_SPEC_PATH}")
            text = path.read_text(encoding="utf-8")
        return _registry.parse_model_spec(text)

    @_track_operation("list_registered_versions")
    def list_registered_versions(
        self, *, job_id: str | None = None, kind: str | None = None
    ) -> list[dict[str, Any]]:
        """List the registered Cortex Training model versions in this schema.

        Args:
            job_id: Include only versions registered from this training job.
            kind: Include only FULL or LORA versions. Case doesn't matter.

        Returns:
            A list of dictionaries with model, version, kind, base_model,
            source_job, source_checkpoint, created_on, and comment. A version
            whose spec can't be read has empty kind and base_model and an error
            saying so, and stays in the list even when kind is given.

        Raises:
            ValueError: If kind is neither FULL nor LORA.
            HTTPError: With a PAT, if Snowflake refuses a SHOW statement.
            snowflake.connector.errors.Error: The same, with a connection profile.
        """
        wanted_kind = kind.upper() if kind else None
        if wanted_kind is not None and wanted_kind not in _registry.KINDS:
            raise ValueError(f"kind must be one of {', '.join(_registry.KINDS)}")
        models = [
            row
            for row in self._sql_rows(
                f"SHOW MODELS IN SCHEMA {_registry.sql_name_part(self.database)}."
                f"{_registry.sql_name_part(self.schema)}"
            )
            if str(row.get("model_type", "")).upper() == _registry.MODEL_TYPE_CORTEX_TRAINING
        ]
        found: list[dict[str, Any]] = []
        connection = None
        try:
            for model in models:
                name = model.get("name")
                for version in self._sql_rows(
                    f"SHOW VERSIONS IN MODEL {self._sql_model_name(_sql_identifier(name))}"
                ):
                    metadata = _registry.version_metadata(version.get("metadata"))
                    if job_id is not None and metadata.get(_registry.METADATA_SOURCE_JOB) != job_id:
                        continue
                    if connection is None:
                        connection = self._open_experiment_artifact_connection()
                    unreadable = None
                    try:
                        spec = self._model_version_spec(connection, name, version.get("name"))
                    except Exception as exc:  # noqa: BLE001 - one unreadable spec must not hide the rest
                        logger.warning("could not read the spec of %s/%s", name, version.get("name"))
                        spec = {_registry.OUT_KIND: None, _registry.OUT_BASE_MODEL: None}
                        unreadable = (
                            f"could not read {_registry.MODEL_SPEC_PATH}, so kind and base_model "
                            f"are unknown: {_redact_secrets(str(exc)).strip()}"
                        )
                    # An unknown kind may be the one asked for, so the version stays listed.
                    if (
                        wanted_kind is not None
                        and unreadable is None
                        and spec[_registry.OUT_KIND] != wanted_kind
                    ):
                        continue
                    row = {
                        _registry.OUT_MODEL: name,
                        _registry.OUT_VERSION: version.get("name"),
                        _registry.OUT_KIND: spec[_registry.OUT_KIND],
                        _registry.OUT_BASE_MODEL: spec[_registry.OUT_BASE_MODEL],
                        _registry.OUT_SOURCE_JOB: metadata.get(_registry.METADATA_SOURCE_JOB),
                        _registry.OUT_SOURCE_CHECKPOINT: metadata.get(
                            _registry.METADATA_SOURCE_CHECKPOINT
                        ),
                        _registry.OUT_CREATED_ON: _registry.readable_time(version.get("created_on")),
                        _registry.OUT_COMMENT: version.get("comment"),
                    }
                    if unreadable is not None:
                        row[_registry.OUT_ERROR] = unreadable
                    found.append(row)
        finally:
            if connection is not None:
                connection.close()
        return found

    def _sql_model_name(self, model: str) -> str:
        """``model`` as ``database.schema.name`` for SQL, with this client's parts quoted if needed."""
        return _registry.qualify_model_name(
            model, _registry.sql_name_part(self.database), _registry.sql_name_part(self.schema)
        )

    def _require_cortex_training_model(self, model: str) -> None:
        """Refuse to go on unless ``model`` is a ``CORTEX_TRAINING`` model.

        Raises:
            ValueError: If the model doesn't exist, or is another type of model.
        """
        model_schema, name = _registry.model_schema_and_name(model, self.database, self.schema)
        rows = self._sql_rows(
            f"SHOW MODELS LIKE {_sql_string_literal(name)} IN SCHEMA {model_schema}"
        )
        found = [row for row in rows if row.get("name") == name]
        if not found:
            raise ValueError(f"model {model} was not found")
        if str(found[0].get("model_type", "")).upper() != _registry.MODEL_TYPE_CORTEX_TRAINING:
            raise ValueError(
                f"model {model} is not a Cortex Training model, so this command doesn't drop it"
            )

    @_track_operation("drop_registered_model")
    def drop_registered_model(
        self, model: str, version: str | None = None, *, force: bool = False
    ) -> dict[str, Any]:
        """Drop a registered model or one of its versions.

        Args:
            model: The model, as name, schema.name, or database.schema.name.
            version: The version to drop. Omit it to drop the whole model.
            force: Has no effect, and is kept so existing calls still work.
                Snowflake itself refuses the drop while a named deployment uses
                the model or version.

        Returns:
            A dictionary with model, version, and dropped. When Snowflake refuses
            the drop because a named model deployment still uses the target
            (error 402156), dropped is false and warning explains how to proceed.
            EVALUATION deployments don't block the drop.

        Raises:
            ValueError: If the model doesn't exist or is not a Cortex Training
                model; only Cortex Training models are dropped.
            HTTPError: With a PAT, if Snowflake refuses the drop for another
                reason, such as dropping a model's only version.
            snowflake.connector.errors.Error: The same, with a connection
                profile: a ProgrammingError, such as for error 092958.
            TimeoutError: If the drop didn't finish in time. It may still have
                taken effect: list the model to check.
        """
        from snowflake.connector.errors import Error as ConnectorError

        model = self._sql_model_name(_registry.require_model_name(model))
        if version is not None:
            version = _registry.require_version_name(version)
        self._require_cortex_training_model(model)
        result: dict[str, Any] = {_registry.OUT_MODEL: model, _registry.OUT_VERSION: version}
        statement = (
            f"DROP MODEL {model}" if version is None else f"ALTER MODEL {model} DROP VERSION {version}"
        )
        try:
            # A drop that timed out may have worked, so it is resent only if it never arrived.
            self._sql_rows(statement, retry_on=_is_connect_error)
        except (requests.HTTPError, ConnectorError) as exc:
            if _sql_error_code(exc) != _registry.MODEL_DEPLOYMENT_IN_USE_ERROR_CODE:
                raise
            result[_registry.OUT_DROPPED] = False
            result[_registry.OUT_WARNING] = (
                "a named model deployment still uses this model or version, so Snowflake "
                "refused to drop it. The deployment can be in any schema. To list "
                "deployments, run `cortex-training model-deployment list --database <db> "
                "--schema <schema>`."
            )
            return result
        result[_registry.OUT_DROPPED] = True
        return result

    def find_registered_version(
        self, model: str, job_id: str, checkpoint_id: str, *, version: str | None = None
    ) -> str | None:
        """Find a model version registered from a training checkpoint.

        Args:
            model: The model, as name, schema.name, or database.schema.name.
            job_id: The training job that owns the checkpoint.
            checkpoint_id: The checkpoint used to register the version.
            version: Only this version counts, in its stored form. By default
                any version registered from the checkpoint does.

        Returns:
            The matching version name, or None if no version matches.

        Raises:
            HTTPError: With a PAT, if Snowflake refuses SHOW VERSIONS.
            snowflake.connector.errors.Error: The same, with a connection profile.
        """
        model = self._sql_model_name(_registry.require_model_name(model))
        for row in self._sql_rows(f"SHOW VERSIONS IN MODEL {model}"):
            if version is not None and row.get("name") != version:
                continue
            metadata = _registry.version_metadata(row.get("metadata"))
            if (
                metadata.get(_registry.METADATA_SOURCE_JOB) == job_id
                and metadata.get(_registry.METADATA_SOURCE_CHECKPOINT) == checkpoint_id
            ):
                return row.get("name")
        return None

    @staticmethod
    def _normalize_job_status(status) -> str:
        """Normalize full enum names (``JOB_STATE_RUNNING``) to short form (``running``).

        Coerces to ``str`` first: a backend running ahead of the API layer can
        return a JobState enum value the API layer doesn't yet know (e.g. a
        newly added state), which is then rendered as a raw integer rather than
        a name. Tolerating it keeps :meth:`wait_for_job` polling — an unknown
        status is neither ``running`` nor terminal, so it stays in-progress —
        instead of crashing on ``int.lower()``.

        Returns:
            The short, lower-case status.
        """
        return str(status or "").lower().removeprefix("job_state_")

    def _sleep_with_backoff(self, delay: float, deadline: float) -> float:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            return delay
        time.sleep(min(delay, remaining))
        return min(delay * self.poll_backoff_multiplier, self.poll_max_interval)

    @_track_operation("wait_for_job")
    def wait_for_job(self, job_id: str) -> dict:
        """Poll until the job is `running`.

        Polling follows the client's `poll_interval`, `poll_backoff_multiplier`,
        `poll_max_interval`, and `poll_timeout` settings. The call raises `RuntimeError` if
        the job reaches an ended state, such as `failed` or `cancelled`, before it runs, and
        `TimeoutError` if the job isn't running after `poll_timeout` seconds.

        Args:
            job_id: The job to wait for.

        Returns:
            The job, as `get_job` returns it.

        Raises:
            RuntimeError: If the job reaches an ended state, such as `failed` or `cancelled`,
                before it runs.
            TimeoutError: If the job isn't running after `poll_timeout` seconds.
        """  # noqa: DOC501 - raised through _server_failure, which returns its argument
        deadline = time.monotonic() + self.poll_timeout
        delay = self.poll_interval
        while time.monotonic() < deadline:
            job = self.get_job(job_id)
            status = self._normalize_job_status(job.get("status", ""))
            if status == "running":
                return job
            if status in _ENDED_JOB_STATES:
                reason = job.get("reason", "")
                # _server_failure returns the exception it's given, documented in Raises.
                raise _server_failure(
                    RuntimeError(f"Job {job_id} reached terminal state '{status}': {reason}"),
                    failed=status == "failed",
                )
            delay = self._sleep_with_backoff(delay, deadline)
        raise _server_failure(
            TimeoutError(f"Job {job_id} did not become running within {self.poll_timeout}s")
        )

    @_track_operation("get_job")
    def get_job(
        self,
        job_id: str,
        *,
        _retry_on: Callable[[BaseException], bool] | None = None,
    ) -> dict:
        """Return a job.

        Args:
            job_id: The job to read.

        Returns:
            The job, as a dictionary with fields such as `job_id`, `status`, `reason`, and
                `sub_jobs`.
        """
        resp = self._send("GET", f"{self._prefix}/{job_id}", retry_on=_retry_on or _is_transient)
        return resp.json()

    def sampling_media_processing(self, job_id: str, sub_job_id: str | None = None) -> dict[str, Any]:
        """Get a job's sampling sub-job media settings, for a training batch's `media_processing`.

        Reads the job record; use `media_processing_from_job` for a record or create-job body you
        already have.

        Args:
            job_id: The job's ID.
            sub_job_id: The sampling sub-job's ID, needed when the job has several.

        Returns:
            The media settings the sampling sub-job's engine uses, or `{}` when it sets none.

        Raises:
            ValueError: If the job doesn't have exactly one matching sampling sub-job.
        """
        return media_processing_from_job(self.get_job(job_id), sub_job_id)

    @_track_operation("list_jobs")
    def list_jobs(self, status: str | None = None) -> list:
        """Return the jobs in the client's database and schema.

        To list jobs across the account, use `iter_jobs` or `list_jobs_page`.

        Args:
            status: Return only jobs in this status, such as `running`. Only one status is
                accepted: a group such as `active` or a comma-separated list matches no jobs. To
                filter on several statuses, use `iter_jobs`. If you omit it, the call returns
                every job.

        Returns:
            A list of jobs, each a dictionary as `get_job` returns.
        """
        params = {}
        if status is not None:
            params["status"] = status
        resp = self._send("GET", self._prefix, params=params)
        return resp.json().get("jobs", [])

    @_track_operation("list_models")
    def list_models(self) -> list:
        """Return the models that are active for new jobs.

        The list applies to the whole account, not to the client's database and schema.

        Returns:
            A list of dictionaries, each with the model's `name`.
        """
        resp = self._send(
            "GET",
            f"{self.base_url}/api/v2/{self.endpoint}/models",
            # The path names no database, so a not-found error here is not
            # about the configured one.
            explain_database=False,
        )
        return resp.json().get("models", [])

    def _read_deployment_record(self, deployment_id: str) -> dict[str, Any] | None:
        """Read a deployment; return None for an ID only when the deployments API is disabled."""
        try:
            response = self._send(
                "GET",
                f"{self._prefix}/deployments/{quote(deployment_id, safe='$')}",
                retry_on=_is_transient_unless_job_not_found,
            )
        except requests.HTTPError as exc:
            if (
                getattr(exc.response, "status_code", None) == 403
                and _response_error_code(exc.response) == _FEATURE_DISABLED_CODE
                and deployment_id.startswith(MODEL_DEPLOYMENT_ID_PREFIX)
            ):
                return None
            raise
        record = response.json()
        if not isinstance(record, dict):
            raise ValueError("invalid deployment record: expected an object")
        return record

    def _list_deployment_records(self) -> list[dict[str, Any]] | None:
        """Read every deployment page; only an initial API-disabled answer permits fallback."""
        records = []
        params: dict[str, Any] = {}
        seen_tokens: set[str] = set()
        while True:
            try:
                response = self._send("GET", f"{self._prefix}/deployments", params=params)
            except requests.HTTPError as exc:
                if (
                    not params
                    and getattr(exc.response, "status_code", None) == 403
                    and _response_error_code(exc.response) == _FEATURE_DISABLED_CODE
                ):
                    return None
                raise
            page = response.json()
            if not isinstance(page, dict) or not isinstance(page.get("deployments"), list):
                raise ValueError("invalid deployment page: deployments must be a list")
            records.extend(page["deployments"])
            token = page.get("next_page_token")
            if token is None or token == "":
                return records
            if not isinstance(token, str) or token in seen_tokens:
                raise ValueError("invalid deployment page token")
            seen_tokens.add(token)
            params = {"page_token": token}

    def _deployment_record_metadata(
        self, record: dict[str, Any], *, include_endpoint: bool = False, engine_options: bool = False
    ) -> dict[str, Any]:
        """Render a deployments response, preserving the stored name and public model spelling."""
        if not isinstance(record, dict):
            raise ValueError("invalid deployment record: expected an object")
        deployment_id = record.get("model_id")
        _job_id_from_deployment_id(deployment_id)
        metadata = _model_deployment_metadata(
            record,
            deployment_id,
            base_url=self.model_deployment_base_url if include_endpoint else None,
            engine_options=engine_options,
        )
        if record.get("class") != metadata[OUT_DEPLOYMENT_CLASS]:
            raise ValueError("invalid deployment record: inconsistent deployment class")
        name = record.get(OUT_NAME)
        if metadata[OUT_DEPLOYMENT_CLASS] == PRODUCTION_DEPLOYMENT_CLASS and name is not None:
            if not isinstance(name, str) or not DEPLOYMENT_NAME_RE.fullmatch(name):
                raise ValueError("invalid deployment record: invalid deployment name")
            metadata[OUT_NAME] = name
            endpoint = self._production_endpoint(name)
            metadata[OUT_MODEL] = endpoint[OUT_MODEL]
            if metadata[OUT_STATUS] not in DEPLOYMENT_STATUSES_WITHOUT_ENDPOINT:
                metadata[OUT_NOTE] = endpoint[OUT_NOTE]
        return metadata

    def _list_model_deployment_jobs(self) -> list[dict[str, Any]]:
        """Return the jobs in this schema that are model deployments."""
        return [job for job in self.list_jobs() if _model_deployment_sub_job(job) is not None]

    def _get_model_deployment_job(self, job_id: str) -> dict[str, Any]:
        """Fetch one job and raise ``ValueError`` if it is not a model deployment.

        The server's job-not-found 404 is raised on the first attempt instead of
        being retried like a transient routing 404, so a mistyped or dropped ID
        fails fast.

        Returns:
            The job.

        Raises:
            ValueError: If the job is not a model deployment.
        """
        job = self.get_job(job_id, _retry_on=_is_transient_unless_job_not_found)
        if _model_deployment_sub_job(job) is None:
            raise ValueError("the requested resource is not a model deployment")
        return job

    def list_model_deployments(
        self, status: str | Iterable[str] | None = None
    ) -> list[dict[str, Any]]:
        """Return the metadata for every deployment in the client's database and schema.

        Entries don't include `base_url`. Use `get_model_deployment` to get an EVALUATION
        endpoint. A PRODUCTION entry includes its `name` and fully qualified `model` when
        the name is available. Deployments are visible according to the current role's access
        to the MODEL DEPLOYMENT, even when the role can't see the backing job. On accounts
        without deployment listing, only deployments whose jobs are visible are returned.
        `gpu_type` is `None` when the service doesn't report the hardware, and `failure` is
        present only when the service gives a reason. A deployment whose configuration this
        client version can't read is left out, with a warning, so the rest are still listed.

        Args:
            status: Return only deployments in this status, or in any of these statuses, such as
                `"READY"` or `["PENDING", "INITIALIZING"]`. Case doesn't matter. If you omit it,
                the call returns every deployment.

        Returns:
            A list of deployment metadata dictionaries.

        Raises:
            ValueError: If a status isn't a deployment status, or the service returns a
                deployment record that isn't valid.
        """
        wanted = _model_deployment_status_filter(status)
        records = self._list_deployment_records()
        if records is not None:
            deployments = []
            for record in records:
                if isinstance(record, dict) and _model_deployment_sub_job(record) is None:
                    logger.warning(
                        "skipping deployment %r: this cortex-training version can't read its "
                        "configuration; upgrade cortex-training to list it",
                        record.get("model_id"),
                    )
                    continue
                deployments.append(self._deployment_record_metadata(record))
            return [item for item in deployments if wanted is None or item[OUT_STATUS] in wanted]
        deployments = []
        for job in self._list_model_deployment_jobs():
            deployment_id = _deployment_id_from_job_id(job.get(JOB_FIELD_JOB_ID))
            metadata = _model_deployment_metadata(job, deployment_id)
            if wanted is None or metadata[OUT_STATUS] in wanted:
                deployments.append(metadata)
        return deployments

    def get_model_deployment(self, deployment_id: str) -> dict[str, Any]:
        """Return the metadata for one deployment.

        The metadata includes `deployment`, `status`, `model_source`, and the capacity fields.
        `base_url` is included unless the deployment is `FAILED`, `DROPPING`, `DROPPED`, or
        `TERMINATED`, or it's a `PRODUCTION` deployment, which is called through an AI Gateway.
        `failure` is included for a `FAILED` or `TERMINATED` deployment only when the service
        gives a reason. `gpu_type` is `None` when the service doesn't report the
        hardware. A PRODUCTION deployment includes its `name` and fully qualified `model`
        when the name is available. The current role can read a deployment's MODEL DEPLOYMENT
        without needing access to the backing job.

        Args:
            deployment_id: An `sf-ct-<UUID>` deployment ID or a PRODUCTION deployment name.

        Returns:
            The deployment's metadata.

        Raises:
            ValueError: If `deployment_id` isn't a PRODUCTION name or an `sf-ct-<UUID>` ID
                with a lowercase UUID, or the response isn't a valid model deployment.
            RuntimeError: If a request fails, including when the deployment isn't found. The
                message keeps the service's error code and message.
        """
        return self._read_model_deployment(deployment_id, engine_options=False)

    @_model_deployment_named_operation
    def _read_model_deployment(self, deployment_id: str, *, engine_options: bool) -> dict[str, Any]:
        record = self._read_deployment_record(deployment_id)
        if record is not None:
            return self._deployment_record_metadata(
                record, include_endpoint=True, engine_options=engine_options
            )
        job = self._get_model_deployment_job(_job_id_from_deployment_id(deployment_id))
        return _model_deployment_metadata(
            job,
            deployment_id,
            base_url=self.model_deployment_base_url,
            engine_options=engine_options,
        )

    def describe_model_deployment(self, deployment_id: str) -> dict[str, Any]:
        """Return one deployment's status, endpoint, and configuration.

        The configuration is grouped under `spec`, with the same `deployment`, `source`, and
        `inference` fields as the create spec. It's a read view, so it isn't guaranteed to be
        valid input for `create_model_deployment`. The stored deployment name, when available,
        is included under `spec.deployment.name`. `spec.inference.vllm_config` holds the engine
        options as the service stored them, and is left out when none were stored.
        `spec.deployment.gpu_type` is `None` when the service doesn't report the hardware, and
        `failure` is present only when the service gives a reason. A `PRODUCTION` deployment has
        no `base_url`, since it's called through an AI Gateway. When its name is available,
        `model` is its fully qualified name, and while the deployment can serve, `note` says
        how to call it. Both are left out when its name isn't available.

        Args:
            deployment_id: An `sf-ct-<UUID>` deployment ID or a PRODUCTION deployment name.

        Returns:
            The deployment's status, endpoint, database, schema, and `spec`.

        Raises:
            ValueError: If `deployment_id` isn't a PRODUCTION name or an `sf-ct-<UUID>` ID
                with a lowercase UUID, or the response isn't a valid model deployment.
            RuntimeError: If a request fails, including when the deployment isn't found. The
                message keeps the service's error code and message.
        """
        metadata = self._read_model_deployment(deployment_id, engine_options=True)
        return _model_deployment_description(
            metadata,
            database=self.database,
            schema=self.schema,
        )

    @_model_deployment_named_operation
    def wait_for_model_deployment(self, deployment_id: str) -> dict[str, Any]:
        """Poll until the deployment is `READY`, and return its metadata.

        Polling follows the client's `poll_interval`, `poll_backoff_multiplier`,
        `poll_max_interval`, and `poll_timeout` settings. A timeout doesn't drop the
        deployment, which keeps holding GPUs until you drop it. The result includes the same
        metadata as `get_model_deployment`. After a name is found, the call keeps waiting for
        that deployment even if the name is later reused.

        Args:
            deployment_id: An `sf-ct-<UUID>` deployment ID or a PRODUCTION deployment name.

        Returns:
            The deployment's metadata, including `base_url` unless it's a `PRODUCTION` deployment.

        Raises:
            ValueError: If `deployment_id` isn't a PRODUCTION name or an `sf-ct-<UUID>` ID
                with a lowercase UUID, or the response isn't a valid model deployment.
            RuntimeError: If a request fails. The message keeps the service's error code and
                message.
            ModelDeploymentWaitError: If the deployment reaches `FAILED`, `TERMINATED`, or
                `DROPPED`. It's a `RuntimeError`, and its `deployment` attribute holds the
                last metadata that was read.
            ModelDeploymentWaitTimeout: If the deployment isn't `READY` after `poll_timeout`
                seconds. It's a `TimeoutError`, and its `deployment` attribute holds the last
                metadata that was read.
        """
        deadline = time.monotonic() + self.poll_timeout
        delay = self.poll_interval
        metadata: dict[str, Any] | None = None
        while time.monotonic() < deadline:
            metadata = self.get_model_deployment(deployment_id)
            # Keep waiting for the first deployment, even if its name is later reused.
            deployment_id = metadata[OUT_DEPLOYMENT]
            deployment_status = metadata[OUT_STATUS]
            if deployment_status == DEPLOYMENT_STATUS_READY:
                return metadata
            if deployment_status == DEPLOYMENT_STATUS_DROPPED:
                raise ModelDeploymentWaitError(
                    f"model deployment {deployment_id} was dropped; create a new "
                    "deployment to serve this model again",
                    metadata,
                )
            if deployment_status in {DEPLOYMENT_STATUS_FAILED, DEPLOYMENT_STATUS_TERMINATED}:
                failure = metadata.get(OUT_FAILURE, {})
                message = f"model deployment {deployment_id} is {deployment_status}"
                if failure.get(OUT_FAILURE_CODE):
                    message += f" ({failure[OUT_FAILURE_CODE]})"
                if failure.get(OUT_FAILURE_MESSAGE):
                    message += f": {failure[OUT_FAILURE_MESSAGE]}"
                message += (
                    "; for details run `cortex-training model-deployment download-log "
                    f"{deployment_id}`"
                )
                raise ModelDeploymentWaitError(message, metadata)
            delay = self._sleep_with_backoff(delay, deadline)
        last_status = metadata[OUT_STATUS] if metadata else DEPLOYMENT_STATUS_UNKNOWN
        raise ModelDeploymentWaitTimeout(
            f"model deployment {deployment_id} did not become READY within "
            f"{self.poll_timeout:g}s (last status: {last_status}). It is still "
            "running and holding GPUs: run `cortex-training model-deployment wait "
            f"{deployment_id}` again, or `cortex-training model-deployment drop "
            f"{deployment_id}` to release them",
            metadata,
        )

    def drop_model_deployment(self, deployment_id: str) -> dict[str, Any]:
        """Drop a deployment and release its GPUs.

        Dropping by ID is safe to retry: a deployment that's already `DROPPING` or `DROPPED` is
        reported as dropped. Dropping by name isn't: once the deployment is dropped, its name
        is free, so a second drop by name reports that it wasn't found. A deployment is dropped
        in any status, including `FAILED` and `TERMINATED`. Some older EVALUATION deployments
        that have failed or terminated can't be ended; they hold no GPUs, and the call returns
        `{"dropped": False, "status": ...}` instead of raising an error. It's reported as
        dropped only when the service accepts the drop.

        A `PRODUCTION` deployment can also be named by its name, such as `SUPPORT_BOT`. The
        service then finds it through its MODEL DEPLOYMENT, so a role that owns the MODEL
        DEPLOYMENT can drop it without seeing its job.

        Args:
            deployment_id: The deployment ID, in the form `sf-ct-<UUID>`, or the name of a
                `PRODUCTION` deployment.

        Returns:
            A dictionary with the `deployment` ID or name as given and `dropped`, which is
                `True` when the deployment is dropped or being dropped.

        Raises:
            ValueError: If `deployment_id` is neither a deployment name nor an `sf-ct-<UUID>`
                ID with a lowercase UUID, or it isn't a model deployment.
            RuntimeError: If a request fails. The message keeps the service's error code and
                message. For a deployment that can't be found, or a `PRODUCTION` deployment that
                the current role doesn't own, it says so.
        """  # noqa: DOC501 - raised through _sanitized_model_deployment_request_error, which returns it
        if isinstance(deployment_id, str) and DEPLOYMENT_NAME_RE.fullmatch(deployment_id):
            try:
                return self._delete_deployment(
                    deployment_id,
                    not_found="or the current role doesn't own its MODEL DEPLOYMENT. It might "
                    "already be dropped",
                )
            except requests.exceptions.RequestException as exc:
                raise _sanitized_model_deployment_request_error(
                    exc, deployment_id, scope=f"{self.database}.{self.schema}"
                ) from exc
        return self._drop_model_deployment_by_id(deployment_id)

    @_model_deployment_operation
    def _drop_model_deployment_by_id(self, deployment_id: str) -> dict[str, Any]:
        """Drop the deployment with this `sf-ct-<UUID>` ID (see `drop_model_deployment`).

        Returns:
            The drop result.

        Raises:
            ValueError: If the ID names a job that isn't a model deployment.
            RuntimeError: If the deployment isn't found, or the current role can't drop it.
        """  # noqa: DOC501 - the decorator turns the HTTPError raised here into the RuntimeError
        job_id = _job_id_from_deployment_id(deployment_id)
        try:
            self._send(
                "DELETE",
                f"{self._prefix}/deployments/{deployment_id}",
                retry_on=_is_transient_unless_job_not_found,
            )
            return {OUT_DEPLOYMENT: deployment_id, OUT_DROPPED: True}
        except requests.HTTPError as exc:
            if getattr(exc.response, "status_code", None) != 404:
                raise
        # The route answers 404 alike for a deployment that's gone, one the role can't
        # see or doesn't own, and one created before the service recorded which jobs are
        # deployments. Only the last is still an EVALUATION job; job cancel ends it.
        try:
            job = self._get_model_deployment_job(job_id)
        except requests.HTTPError as exc:
            if not _is_job_not_found_response(exc.response):
                raise
            raise self._deployment_not_found(
                deployment_id,
                "or the current role can't see it. If the current role owns its MODEL "
                "DEPLOYMENT, drop the deployment by its name instead",
            ) from exc
        sub_job = _model_deployment_sub_job(job) or {}
        if (sub_job.get(WIRE_INFERENCE_CONFIG) or {}).get(
            WIRE_DEPLOYMENT_CLASS
        ) == PRODUCTION_DEPLOYMENT_CLASS:
            raise self._deployment_not_found(
                deployment_id,
                "or the current role does not own it: dropping a PRODUCTION deployment needs "
                "OWNERSHIP of its MODEL DEPLOYMENT",
            )
        status = _model_deployment_status(job)
        if status in {DEPLOYMENT_STATUS_FAILED, DEPLOYMENT_STATUS_TERMINATED}:
            return {OUT_DEPLOYMENT: deployment_id, OUT_DROPPED: False, OUT_STATUS: status}
        if status not in {DEPLOYMENT_STATUS_DROPPING, DEPLOYMENT_STATUS_DROPPED}:
            self.cancel_job(job_id)
        return {OUT_DEPLOYMENT: deployment_id, OUT_DROPPED: True}

    def _deployment_not_found(self, deployment_id: str, detail: str) -> RuntimeError:
        """The error for a deployment the service doesn't find; ``detail`` follows "was not found in DB.SCHEMA,"."""
        return RuntimeError(
            f"model deployment {deployment_id} was not found in "
            f"{self.database}.{self.schema}, {detail}"
        )

    def _delete_deployment(self, deployment_id: str, *, not_found: str) -> dict[str, Any]:
        """End a deployment, named by its ID or its name, through the deployments route.

        ``not_found`` is the ``detail`` of the error for a 404 (see ``_deployment_not_found``).

        Returns:
            The drop result, with dropped true.

        Raises:
            RuntimeError: If the service answers 404, which it does alike for a
                deployment that's gone and for one the current role may not drop.
            HTTPError: If the service refuses the drop for another reason.
        """
        try:
            self._send("DELETE", f"{self._prefix}/deployments/{deployment_id}")
        except requests.HTTPError as exc:
            if getattr(exc.response, "status_code", None) != 404:
                raise
            raise self._deployment_not_found(deployment_id, not_found) from exc
        return {OUT_DEPLOYMENT: deployment_id, OUT_DROPPED: True}

    def iter_jobs(
        self,
        *,
        database: str | None = None,
        schema: str | None = None,
        status: str | list[str] | None = None,
        submitted_by: str | None = None,
        created_after: date | datetime | str | None = None,
        created_before: date | datetime | str | None = None,
        page_size: int = 100,
    ) -> Iterator[dict]:
        """Yield the jobs you can see across the account, newest first.

        Pages are fetched as you iterate, so request errors surface as you iterate, not on the
        call. The server applies every filter. Each job also includes `database_name` and
        `schema_name`. To make per-job calls on one, use `for_job`. Arguments are checked when you
        call the method, before any request.

        If account-level job listing isn't enabled for your account, the call raises an HTTP 404
        error without retrying.

        Args:
            database: Return only jobs in this database.
            schema: Return only jobs in this schema. Requires `database`.
            status: One status or a list of statuses, case-insensitive. `active` names the
                statuses `pending`, `placing`, `initializing`, and `running`, and `terminal` names
                `failed`, `cancelled`, and `terminated`. `pending` alone doesn't include `placing`.
            submitted_by: Return only jobs submitted by this user name.
            created_after: Return only jobs created at or after this time: a `date`, a
                `datetime`, or a string. A `datetime` without a time zone is treated as UTC.
            created_before: Return only jobs created before this time. Takes the same types as
                `created_after`.
            page_size: Jobs per page, from 1 to 1,000. A page can hold fewer jobs than this, or
                none.

        Returns:
            An iterator of jobs, each a dictionary as `get_job` returns, plus `database_name` and
                `schema_name`.

        Raises:
            ValueError: If `page_size` is out of range, or you pass `schema` without `database`.
        """
        params = self._account_jobs_params(
            "iter_jobs",
            database=database,
            schema=schema,
            status=status,
            submitted_by=submitted_by,
            created_after=created_after,
            created_before=created_before,
            page_size=page_size,
        )
        return self._iter_account_jobs(params)

    def list_jobs_page(
        self,
        *,
        database: str | None = None,
        schema: str | None = None,
        status: str | list[str] | None = None,
        submitted_by: str | None = None,
        created_after: date | datetime | str | None = None,
        created_before: date | datetime | str | None = None,
        page_size: int = 100,
        page_token: str | None = None,
        max_retries: int | None = None,
        request_timeout: float | tuple[float, float] | None = None,
    ) -> dict:
        """Return one page of the jobs that `iter_jobs` yields.

        To get the next page, pass `next_page_token` back as `page_token` with the same filters.
        You can change `page_size`. If you filter on a moving time, such as a `created_after`
        relative to now, compute it once and reuse it for every page. When `next_page_token` is
        `None`, there are no more pages. A page can hold fewer jobs than `page_size`, or none,
        and still have a token.

        The call raises `AccountJobListUnavailable` if account-level listing is unavailable
        for your account, without retrying, and `InvalidPageToken` if `page_token` isn't
        valid. Both are `requests.HTTPError` subclasses, as is any other failed request. It
        raises `ValueError` for an argument that isn't valid.

        Args:
            database: Return only jobs in this database.
            schema: Return only jobs in this schema. Requires `database`.
            status: One status or a list of statuses, case-insensitive. `active` names the
                statuses `pending`, `placing`, `initializing`, and `running`, and `terminal` names
                `failed`, `cancelled`, and `terminated`. `pending` alone doesn't include `placing`.
            submitted_by: Return only jobs submitted by this user name.
            created_after: Return only jobs created at or after this time: a `date`, a
                `datetime`, or a string. A `datetime` without a time zone is treated as UTC.
            created_before: Return only jobs created before this time. Takes the same types as
                `created_after`.
            page_size: Jobs per page, from 1 to 1,000.
            page_token: The `next_page_token` from the previous page. Omit it for the first page.
            max_retries: Retries after the first attempt, for this call only. If you omit it, the
                client's setting applies.
            request_timeout: Timeout in seconds, or a `(connect, read)` pair, for this call only.
                If you omit it, the client's setting applies.

        Returns:
            A dictionary `{"jobs": [...], "next_page_token": ...}`.

        Raises:
            AccountJobListUnavailable: If account-level listing is unavailable for the account.
                The call doesn't retry.
            InvalidPageToken: If `page_token` isn't valid. Start again from the first page.
            requests.HTTPError: If another request fails.
            ValueError: If an argument isn't valid.
        """
        params = self._account_jobs_params(
            "list_jobs_page",
            database=database,
            schema=schema,
            status=status,
            submitted_by=submitted_by,
            created_after=created_after,
            created_before=created_before,
            page_size=page_size,
        )
        if page_token:
            params["page_token"] = page_token
        bounds: dict[str, Any] = {}
        if max_retries is not None:
            if isinstance(max_retries, bool) or not isinstance(max_retries, int) or max_retries < 0:
                raise ValueError(f"max_retries must be an int >= 0, got {max_retries!r}")
            bounds["max_retries"] = max_retries
        if request_timeout is not None:
            bounds["timeout"] = _validated_request_timeout(request_timeout)
        return self._list_jobs_page(params, bounds)

    @staticmethod
    def _account_jobs_params(
        caller: str,
        *,
        database: str | None,
        schema: str | None,
        status: str | list[str] | None,
        submitted_by: str | None,
        created_after: date | datetime | str | None,
        created_before: date | datetime | str | None,
        page_size: int,
    ) -> dict:
        """The account-level list's query parameters, checked before any request."""
        if not 1 <= page_size <= 1000:
            raise ValueError(f"page_size must be between 1 and 1000, got {page_size}")
        if schema is not None and database is None:
            raise ValueError(
                f"{caller}(schema=...) needs database=... with it: a schema name "
                "alone does not name one schema."
            )
        if status is not None and not isinstance(status, str):
            status = ",".join(status)
        query = {
            "database": database,
            "schema": schema,
            "status": status,
            "submitted_by": submitted_by,
            "created_after": _created_param(created_after),
            "created_before": _created_param(created_before),
            "limit": page_size,
        }
        return {key: value for key, value in query.items() if value is not None}

    @_track_operation("list_jobs_page")
    def _list_jobs_page(self, params: dict, bounds: dict[str, Any]) -> dict:
        try:
            resp = self._send(
                "GET",
                f"{self.base_url}/api/v2/{self.endpoint}",
                params=params,
                retry_on=_is_account_list_transient,
                # The path names no database, so a not-found error here is not
                # about the configured one.
                explain_database=False,
                **bounds,
            )
        except requests.exceptions.HTTPError as exc:
            error = _account_list_error(exc, page_token_sent="page_token" in params)
            if error is None:
                raise
            raise error from exc
        with _server_payload():
            return _account_jobs.parse_page(resp.json())

    def _iter_account_jobs(self, params: dict) -> Iterator[dict]:
        while True:
            page = self._list_account_jobs_page(params)
            yield from page.get("jobs", [])
            token = page.get("next_page_token")
            if not token:
                return
            params = {**params, "page_token": token}

    # Tracked per page: around the generator, _track_operation would record
    # iter_jobs as finished before its first request.
    @_track_operation("iter_jobs")
    def _list_account_jobs_page(self, params: dict) -> dict:
        try:
            resp = self._send(
                "GET",
                f"{self.base_url}/api/v2/{self.endpoint}",
                params=params,
                retry_on=_is_account_list_transient,
                # The path names no database, so a not-found error here is not
                # about the configured one.
                explain_database=False,
            )
        except requests.exceptions.HTTPError as exc:
            if exc.response is None or exc.response.status_code != 404:
                raise
            error = requests.exceptions.HTTPError(
                "account-level job listing is not enabled for this account",
                request=exc.request,
                response=exc.response,
            )
            _errors.carry(error)
            raise error from exc
        return resp.json()

    def for_job(self, job: dict) -> "CortexTrainingClient":
        """Return a client bound to a job's database and schema.

        Use it for per-job calls on a job from `iter_jobs` or `list_jobs_page`. The new client
        shares this client's session, so keep this client open, and close it rather than the new
        one. `for_job` never creates the job's database: if it doesn't exist, per-job calls raise
        an HTTP not-found error.

        Args:
            job: A job from `iter_jobs` or `list_jobs_page`, with `database_name` and
                `schema_name`.

        Returns:
            A `CortexTrainingClient` for the job's database and schema.
        """
        client = type(self)(
            base_url=self.base_url,
            database=_sql_identifier(job["database_name"]),
            schema=_sql_identifier(job["schema_name"]),
            endpoint=self.endpoint,
            poll_interval=self.poll_interval,
            poll_timeout=self.poll_timeout,
            poll_backoff_multiplier=self.poll_backoff_multiplier,
            poll_max_interval=self.poll_max_interval,
            max_retries=self.max_retries,
            request_timeout=self.request_timeout,
        )
        # Release the session and pool the constructor just opened.
        client._session.close()
        client._session = self._session
        client._owns_session = False
        client._explain_database_errors = False
        client._fwd_bwd_upload = self._fwd_bwd_upload
        client._auth_provider = self._auth_provider
        client._metric_emitter = self._metric_emitter
        client._telemetry_surface = self._telemetry_surface
        client._artifact_connection_config = self._artifact_connection_config
        client._artifact_connection_factory = self._artifact_connection_factory
        client._kept_sessions = self._kept_sessions
        client._experiment_runs = self._experiment_runs
        client._experiment_runs_lock = self._experiment_runs_lock
        client._artifact_roots_seen = self._artifact_roots_seen
        client._artifact_roots_lock = self._artifact_roots_lock
        return client

    @_track_operation("cancel_job")
    def cancel_job(self, job_id: str) -> None:
        """Cancel a job.

        Repeating the call while the job is canceling or already canceled succeeds. For a job
        that already failed or terminated, the call raises `requests.HTTPError`.

        Args:
            job_id: The job to cancel.
        """
        # The REST API uses colon-action syntax: /{jobId}:cancel
        self._send("POST", f"{self._prefix}/{job_id}:cancel")

    @_track_operation("get_capacity")
    def get_capacity(self, hardware: Hardware | str | None = None) -> dict:
        """Return your account's GPU ceiling and current usage.

        The result is a dictionary with these fields:

        - `has_reservation`: Whether `max_total_gpus` is a guaranteed commitment. When it's `False`,
          the ceiling is a best-effort cap, so `available_gpus` is an upper bound.
        - `max_total_gpus`: The account's GPU ceiling. `-1` means no ceiling, `0` means a quota of
          zero, and a positive number is the limit.
        - `reserved_gpus`: Deprecated. Use `max_total_gpus` instead.
        - `in_use_gpus`: The number of GPUs held by the account's jobs that are starting or running.
          Queued jobs aren't counted.
        - `pending_gpus`: The number of GPUs requested by jobs that are waiting for capacity. They
          count against your ceiling, so they reduce `available_gpus`.
        - `available_gpus`: The number of GPUs a new job could start with right now:
          `max_total_gpus - in_use_gpus - pending_gpus`, and never below `0`. When
          `has_reservation` is `True`, it's also capped at what the hardware can schedule now, so
          a shortfall in your reserved capacity shows here.

        To split `in_use_gpus` and `pending_gpus` by sub-job type or by submitter, use
        `get_capacity_breakdown`.

        Args:
            hardware: The GPU type to report on: `Hardware.H200`, `Hardware.B200`, or
                `Hardware.B300`, or the matching string. If you omit it, the numbers are for
                `H200`.

        Returns:
            A dictionary with all of the fields above.

        Raises:
            ValueError: If `hardware` isn't one of the `Hardware` values. Strings are
                case-sensitive.
        """
        params = {}
        if hardware is not None:
            params["hardware"] = _hardware_wire(hardware)
        return _capacity_totals(self._fetch_capacity(params))

    @_track_operation("get_capacity_breakdown")
    def get_capacity_breakdown(
        self,
        hardware: Hardware | str | None = None,
        *,
        dimensions: Iterable[str] = ("job_type", "submitted_by"),
    ) -> dict:
        """Return the same fields as `get_capacity`, plus a `breakdown` of GPU usage.

        `breakdown` contains `job_count`, `truncated`, `unsupported_dimensions`, and
        `by_job_type` or `by_submitted_by` for each requested dimension. Each of those has a
        `status`, such as `OK`, `DISABLED`, or `UNAVAILABLE`, and `groups`. When the status is
        `OK`, the groups add up to `in_use_gpus` and `pending_gpus`.

        Args:
            hardware: The GPU type to report on, as in `get_capacity`. If you omit it, the numbers
                are for `H200`.
            dimensions: How to split GPU usage: `"job_type"`, `"submitted_by"`, or both. The
                default is both.

        Returns:
            The `get_capacity` fields and a `breakdown` field.

        Raises:
            ValueError: If a dimension isn't `"job_type"` or `"submitted_by"`, or `hardware` isn't
                one of the `Hardware` values. Strings are case-sensitive.
        """
        dimensions = _capacity_breakdown_dimensions(dimensions)
        params = {}
        if hardware is not None:
            params["hardware"] = _hardware_wire(hardware)
        params["breakdown"] = ",".join(dimensions)
        body = self._fetch_capacity(params)
        return {
            **_capacity_totals(body),
            "breakdown": _capacity_breakdown(body, dimensions),
        }

    def _fetch_capacity(self, params: Mapping[str, str]) -> Any:
        """``GET /capacity`` once, under the capacity timeout bound; return its JSON."""
        resp = self._send(
            "GET",
            f"{self._prefix}/capacity",
            timeout=(
                min(self.request_timeout[0], _CAPACITY_REQUEST_TIMEOUT[0]),
                min(self.request_timeout[1], _CAPACITY_REQUEST_TIMEOUT[1]),
            ),
            max_retries=0,
            **({"params": params} if params else {}),
        )
        return resp.json()

    @_track_operation("get_experiment_run")
    def get_experiment_run(self, job_id: str) -> dict[str, str]:
        """Return the experiment and run names for a job.

        Args:
            job_id: The job to look up.

        Returns:
            A dictionary `{"experiment_name": ..., "experiment_run_name": ...}`.
        """
        resp = self._send("GET", f"{self._prefix}/{job_id}/experiment-run")
        return resp.json()

    def _query_sql_row(self, statement: str) -> list[Any]:
        """Execute a synchronous SQL statement and return its first row."""
        resp = self._send(
            "POST",
            f"{self.base_url}/api/v2/statements",
            json={"statement": statement, "database": self.database, "schema": self.schema},
        )
        rows = resp.json().get("data")
        if not isinstance(rows, list) or not rows or not isinstance(rows[0], list) or not rows[0]:
            raise ValueError(f"SQL query returned no rows: {statement}")
        return rows[0]

    def _experiment_run_uri(self, job_id: str) -> tuple[str, str]:
        """Return the experiment run's ``snow://`` URI and run name.

        A job's experiment run never changes, so it is read once for a client and every client
        :meth:`for_job` makes from it, which share what they read. The newest
        ``_EXPERIMENT_RUNS_KEPT`` jobs' are remembered; an older one is read again when asked for.

        Raises:
            ValueError: If the response lacks a valid experiment or run name.
        """
        with self._experiment_runs_lock:
            known = self._experiment_runs.get(job_id)
            if known is not None:
                self._experiment_runs.move_to_end(job_id)
        if known is not None:
            return known
        run = self.get_experiment_run(job_id)
        try:
            experiment_name = run["experiment_name"]
            run_name = run["experiment_run_name"]
        except KeyError as exc:
            raise ValueError(f"experiment-run response missing field: {exc.args[0]}") from exc
        if not isinstance(experiment_name, str) or not experiment_name:
            raise ValueError("experiment-run response has invalid experiment_name")
        if not isinstance(run_name, str) or not run_name:
            raise ValueError("experiment-run response has invalid experiment_run_name")
        found = (f"snow://experiment/{experiment_name}/versions/{run_name}/", run_name)
        with self._experiment_runs_lock:
            self._experiment_runs[job_id] = found
            self._experiment_runs.move_to_end(job_id)
            while len(self._experiment_runs) > _EXPERIMENT_RUNS_KEPT:
                self._experiment_runs.popitem(last=False)
        return found

    def _snowflake_connection_kwargs(self) -> dict[str, Any]:
        """Return connection kwargs derived from this client's PAT credentials."""
        config = self._artifact_connection_config
        if config is None:
            raise RuntimeError("requires a PAT-authenticated client")
        user, role = self._query_sql_row("SELECT CURRENT_USER(), CURRENT_ROLE()")
        if not isinstance(user, str) or not user:
            raise ValueError("SQL identity response missing current user")
        kwargs: dict[str, Any] = {
            "host": config["host"],
            # The login must name the account this host addresses; given the host,
            # the connector's parse_account derives it (first label, or a .global
            # host without its external id). CURRENT_ACCOUNT_NAME() is not that
            # on a locator host and that pairing returns 404.
            "account": config["host"],
            "user": user,
            "authenticator": "PROGRAMMATIC_ACCESS_TOKEN",
            "token": config["pat"],
            "database": self.database,
            "schema": self.schema,
        }
        if isinstance(role, str) and role:
            kwargs["role"] = role
        return kwargs

    def _open_experiment_artifact_connection(self) -> Any:
        """Open a connector session for Snowflake experiment artifact LIST/GET.

        A PAT client's login is reported here as a ``connect`` outcome; a
        profile client's factory is its :class:`SnowflakeProfileAuth`, which
        reports its own (see :meth:`_record_connect`).

        Returns:
            The connection.

        Raises:
            RuntimeError: If the client has no way to sign in to Snowflake.
        """
        if self._artifact_connection_factory is not None:
            return self._artifact_connection_factory()
        if self._artifact_connection_config is None:
            raise RuntimeError(
                "experiment artifact download requires a Snowflake-authenticated client"
            )
        import snowflake.connector

        kwargs = self._snowflake_connection_kwargs()
        started = time.monotonic()
        try:
            connection = snowflake.connector.connect(**kwargs, **_artifact_login_options())
        except Exception as exc:
            self._record_connect("artifact", (time.monotonic() - started) * 1000, exc)
            raise
        self._record_connect("artifact", (time.monotonic() - started) * 1000, None)
        return connection

    def _artifact_session_key(self) -> tuple[str, str]:
        """What a kept download session is kept under: it was opened for this schema."""
        return (self.database, self.schema)

    def warm_artifact_session(self, job_id: str) -> None:
        """Get ready to download a job's logs and metrics before you ask for them.

        The call reads the job's experiment run, which the client then keeps. When
        `keep_artifact_sessions` is on and no session is kept for this schema, it also signs in and
        keeps one session. The next download of the job then starts faster. If reading the run or
        signing in fails, the call raises that error and keeps nothing.

        Args:
            job_id: The job whose downloads to prepare.
        """
        self._experiment_run_uri(job_id)
        kept = self._kept_sessions
        key = self._artifact_session_key()
        if kept is None or kept.has(key):
            return
        kept.keep(key, self._open_experiment_artifact_connection())

    def create_snowpark_session(self) -> Any:
        """Create a Snowpark `Session` that signs in the way this client does.

        A profile client opens a new connection with its Snowflake connection profile;
        a PAT client logs in with its PAT. Either way the session uses this client's
        database and schema. Install the `snowflake-snowpark-python` package to use
        this call.

        Returns:
            A Snowpark `Session`.

        Raises:
            RuntimeError: If the client isn't signed in to Snowflake, for example because it uses
                a direct `base_url`.
        """
        from snowflake.snowpark import Session

        if self._artifact_connection_factory is not None:
            connection = self._artifact_connection_factory()
            session = None
            try:
                session = Session.builder.configs({"connection": connection}).create()
                # The profile may name another database or schema than this client uses.
                if self.database:
                    session.use_database(self.database)
                if self.schema:
                    session.use_schema(self.schema)
            except BaseException:
                if session is not None:
                    try:
                        session.close()
                    except Exception:
                        connection.close()
                else:
                    connection.close()
                raise
            return session
        if self._artifact_connection_config is None:
            raise RuntimeError(
                "Snowflake experiment tracking needs a client signed in to Snowflake: "
                "use a Snowflake connection profile (`cortex-training login`) or a PAT, "
                "not a direct base_url"
            )
        return Session.builder.configs(self._snowflake_connection_kwargs()).create()

    @staticmethod
    def _list_experiment_artifacts(
        connection: Any,
        run_uri: str,
        run_name: str,
        artifact_root: str,
        *,
        within: str | None = None,
    ) -> list[str]:
        """List safe run-relative file paths below ``artifact_root``."""
        return sorted(
            CortexTrainingClient._list_experiment_artifact_files(
                connection, run_uri, run_name, artifact_root, within=within
            )
        )

    @staticmethod
    def _list_experiment_artifact_files(
        connection: Any,
        run_uri: str,
        run_name: str,
        artifact_root: str,
        *,
        within: str | None = None,
    ) -> dict[str, dict[str, Any]]:
        """Map each safe run-relative path below ``artifact_root`` to what LIST reported.

        Each value holds ``size``, ``md5`` and ``last_modified`` (``None``
        when a column is missing).

        A file outside ``artifact_root`` is an error, unless ``within`` (an
        ancestor of ``artifact_root``) is given and holds it: such a file is left
        out, as from a LIST that matched ``artifact_root`` without its final ``/``.

        Returns:
            The listed files, by relative path.

        Raises:
            ValueError: If a listed file is outside ``artifact_root`` and ``within`` does not hold it.
        """
        root = artifact_root.strip("/") + "/"
        _validate_artifact_relative_path(root.removesuffix("/"))
        allowed = root if within is None else within.strip("/") + "/"
        cursor = connection.cursor()
        try:
            rows = cursor.execute(
                f"LIST {_sql_string_literal(run_uri + root)}"
            ).fetchall()
        finally:
            cursor.close()

        run_prefix = f"/versions/{run_name}/"
        files: dict[str, dict[str, Any]] = {}
        for row in rows:
            name = row[0] if row else None
            if not isinstance(name, str) or not name.startswith(run_prefix):
                raise ValueError(
                    f"experiment artifact LIST returned an unexpected path: {name!r}"
                )
            relative_path = _validate_artifact_relative_path(
                name.removeprefix(run_prefix)
            )
            if not relative_path.startswith(allowed):
                raise ValueError(
                    "experiment artifact LIST returned a file outside the "
                    f"requested root {allowed!r}: {relative_path!r}"
                )
            if not relative_path.startswith(root):
                continue
            # LIST columns: name, size, md5, last_modified.
            size = row[1] if len(row) > 1 and isinstance(row[1], int) and not isinstance(row[1], bool) else None
            files[relative_path] = {
                "size": size,
                "md5": str(row[2]) if len(row) > 2 and row[2] else None,
                "last_modified": str(row[3]) if len(row) > 3 and row[3] else None,
            }
        return files

    @staticmethod
    def _download_experiment_artifact(
        connection: Any,
        run_uri: str,
        relative_path: str,
        target_dir: Path,
    ) -> Path:
        """Download one exact experiment artifact and return its local path."""
        relative_path = _validate_artifact_relative_path(relative_path)
        target_dir.mkdir(parents=True, exist_ok=True)
        # A raw path, not Path.as_uri(): percent-encoding (for example of ':' in a
        # sub-job id) is not decoded by GET and names a directory that does not
        # exist. Callers download into private temp directories.
        target_uri = "file://" + target_dir.resolve().as_posix() + "/"
        cursor = connection.cursor()
        try:
            cursor.execute(
                "GET "
                f"{_sql_string_literal(run_uri + relative_path)} "
                f"{_sql_string_literal(target_uri)}"
            ).fetchall()
        finally:
            cursor.close()
        downloaded = target_dir / PurePosixPath(relative_path).name
        if not downloaded.is_file():
            raise RuntimeError(
                f"Snowflake GET did not create expected artifact {downloaded}"
            )
        return downloaded

    @_track_operation("fetch_execution_logs")
    def fetch_execution_logs(
        self,
        job_id: str,
        *,
        sub_job_id: str | None = None,
        filename: str | None = None,
    ) -> list[dict[str, str]]:
        """Return a job's execution log files in memory.

        Files such as `execution.jsonl` and `server.log` are included, decoded as UTF-8. To save
        large logs to disk instead, use `download_execution_logs`.

        Args:
            job_id: The job to read logs from.
            sub_job_id: Return only this sub-job's files.
            filename: Return only files with this name, such as `execution.jsonl`.

        Returns:
            A list with one dictionary per file, with `sub_job_id`, `filename`, `artifact_uri`,
                and `content`.
        """
        values = self._operation_values()
        values.update(artifact="execution_logs", file_count=0, bytes_read=0, cancelled=False)
        run_uri, run_name = self._experiment_run_uri(job_id)
        connection = self._open_experiment_artifact_connection()
        try:
            started = time.monotonic()
            paths: list[str] = []
            for artifact_root in ("_logs", "checkpoints/_logs"):
                paths.extend(
                    self._list_experiment_artifacts(
                        connection, run_uri, run_name, artifact_root
                    )
                )

            values["list_ms"] = round((time.monotonic() - started) * 1000, 3)
            started = time.monotonic()
            results: list[dict[str, str]] = []
            with tempfile.TemporaryDirectory(prefix="cortex-training-execution-logs-") as temp:
                temp_root = Path(temp)
                for relative_path in sorted(set(paths)):
                    if relative_path.startswith("_logs/"):
                        after_logs = relative_path.removeprefix("_logs/")
                    elif relative_path.startswith("checkpoints/_logs/"):
                        after_logs = relative_path.removeprefix("checkpoints/_logs/")
                    else:
                        continue
                    file_sub_job, separator, file_name = after_logs.partition("/")
                    if (
                        not separator
                        or not file_name
                        or not (
                            file_sub_job == job_id
                            or file_sub_job.startswith(f"{job_id}:")
                        )
                        or file_sub_job in {".", ".."}
                        or "\\" in file_sub_job
                        or (sub_job_id is not None and file_sub_job != sub_job_id)
                        or (filename is not None and file_name != filename)
                    ):
                        continue
                    downloaded = self._download_experiment_artifact(
                        connection,
                        run_uri,
                        relative_path,
                        temp_root,
                    )
                    artifact_uri = run_uri + relative_path
                    try:
                        size = downloaded.stat().st_size
                        content = downloaded.read_text(encoding="utf-8")
                        values["file_count"] += 1
                        values["bytes_read"] += size
                    finally:
                        downloaded.unlink(missing_ok=True)
                    results.append(
                        {
                            "sub_job_id": file_sub_job,
                            "filename": file_name,
                            "artifact_uri": artifact_uri,
                            "content": content,
                        }
                    )
            values["fetch_ms"] = round((time.monotonic() - started) * 1000, 3)
            return results
        finally:
            connection.close()

    # Default number of concurrent chunk GETs. Each GET is mostly round-trip
    # latency, so throughput scales with the number in flight.
    _DOWNLOAD_DEFAULT_WORKERS = 16
    # Fetched chunks waiting to be appended are capped at this many per worker,
    # which bounds temporary disk use when one early chunk is slow.
    _DOWNLOAD_WINDOW_PER_WORKER = 4
    # The resume manifest is checkpointed after this many chunks or seconds,
    # whichever comes first.
    _DOWNLOAD_CHECKPOINT_CHUNKS = 64
    _DOWNLOAD_CHECKPOINT_SECONDS = 5.0
    # A preview (``download_metrics``' ``preview_seconds``) reaches this much further back
    # than asked, since a chunk's name gives the time it starts.
    _PREVIEW_SLACK_SECONDS = 120.0
    # Leftover temp files are removed only once untouched for this long, so a
    # concurrent download of the same directory is not broken.
    _TEMP_ORPHAN_MIN_AGE_SECONDS = 3600.0
    # The stall check runs alongside the download; once the chunks are written
    # the download waits at most this long for it, then returns without it.
    _STALL_CHECK_WAIT_SECONDS = 10.0
    # An execution-log GET may take at least its size at this rate before the
    # transfer timeout gives up on it.
    _EXECUTION_LOG_MIN_BYTES_PER_SECOND = 512 * 1024
    _wall_clock = staticmethod(time.time)
    _artifact_retry_policy = _artifact_download.RetryPolicy()

    @staticmethod
    def _execution_log_target(job_id: str, relative_path: str) -> tuple[str, str] | None:
        """``(sub_job_id, filename)`` for an execution log path of ``job_id``, else None."""
        for root in ("_logs/", "checkpoints/_logs/"):
            if relative_path.startswith(root):
                after_logs = relative_path.removeprefix(root)
                break
        else:
            return None
        sub_job_id, separator, filename = after_logs.partition("/")
        if (
            not separator
            or not filename
            or not (sub_job_id == job_id or sub_job_id.startswith(f"{job_id}:"))
            or sub_job_id in {".", ".."}
            or "\\" in sub_job_id
        ):
            return None
        return sub_job_id, filename

    @staticmethod
    def _execution_log_identity(listed: Mapping[str, Any], artifact_uri: str) -> dict[str, Any] | None:
        """What identifies one version of a staged log file, if LIST reported enough."""
        if listed.get("size") is None or not (listed.get("md5") or listed.get("last_modified")):
            return None
        return {
            "artifact_uri": artifact_uri,
            "size": listed["size"],
            "md5": listed.get("md5"),
            "last_modified": listed.get("last_modified"),
        }

    @_track_operation("download_execution_logs")
    def download_execution_logs(
        self,
        job_id: str,
        output_dir: str | os.PathLike[str],
        *,
        resume: bool = False,
        sub_job_ids: Iterable[str] | None = None,
        progress: Callable[[str], None] | None = None,
        transfer_timeout_seconds: float | None = 300.0,
    ) -> list[dict[str, Any]]:
        """Save a job's execution log files to `<output_dir>/<sub_job_id>/<filename>`.

        Files are written directly to disk without being held in memory. Each file is readable
        only by its owner, and an interrupted download leaves any earlier copy untouched.

        Args:
            job_id: The job to download from.
            output_dir: Directory to save files in, one subdirectory per sub-job.
            resume: Skip files that haven't changed since the last download to `output_dir`.
            sub_job_ids: Download only these sub-jobs.
            progress: Called with one status line per file.
            transfer_timeout_seconds: Time limit in seconds for each download attempt. Large files
                get a longer limit. `None` turns the limit off.

        Returns:
            A list with one dictionary per file, with `sub_job_id`, `filename`, `artifact_uri`,
                `saved_path`, `bytes`, and `unchanged`. `unchanged` is `True` when `resume` kept the
                saved copy.

        Raises:
            TypeError: If `sub_job_ids` is a single string.
            ValueError: If `sub_job_ids` is empty, or `transfer_timeout_seconds` isn't a positive number
                or `None`.
            NoChunksError: If a sub-job named in `sub_job_ids` has no execution logs.
        """
        # Before the argument checks, so a call they refuse still sends these fields.
        values = self._operation_values()
        values.update(
            artifact="execution_logs",
            file_count=0,
            files_skipped=0,
            bytes_written=0,
            list_ms=0.0,
            fetch_ms=0.0,
            artifact_retry_count=0,
            transfer_timeout_count=0,
            cancelled=False,
        )
        if isinstance(sub_job_ids, (str, bytes)):
            raise TypeError("sub_job_ids must be an iterable of sub-job ids, not a single string")
        wanted = None if sub_job_ids is None else set(sub_job_ids)
        if wanted is not None and not wanted:
            raise ValueError("sub_job_ids must name at least one sub-job")
        if transfer_timeout_seconds is not None and (
            isinstance(transfer_timeout_seconds, bool)
            or not isinstance(transfer_timeout_seconds, (int, float))
            or not transfer_timeout_seconds > 0
        ):
            raise ValueError("transfer_timeout_seconds must be a positive number or None")
        run_uri, run_name = self._experiment_run_uri(job_id)
        root = Path(output_dir).expanduser()
        shared = _artifact_download.SharedConnection(
            self._open_experiment_artifact_connection,
            transfer_timeout_seconds,
            kept=self._kept_sessions,
            key=self._artifact_session_key(),
        )
        policy = self._artifact_retry_policy
        succeeded = False
        try:
            started = time.monotonic()
            targets: dict[tuple[str, str], tuple[str, dict[str, Any]]] = {}
            # "_logs/" last, so its copy wins over "checkpoints/_logs/".
            for artifact_root in ("checkpoints/_logs", "_logs"):
                listed = _artifact_download.call_with_retry(
                    shared,
                    policy,
                    f"LIST {artifact_root}",
                    lambda connection, artifact_root=artifact_root: (
                        self._list_experiment_artifact_files(
                            connection, run_uri, run_name, artifact_root
                        )
                    ),
                )
                for relative_path, info in listed.items():
                    target = self._execution_log_target(job_id, relative_path)
                    if target is not None:
                        targets[target] = (relative_path, info)
            values["list_ms"] = round((time.monotonic() - started) * 1000, 3)
            if wanted is not None:
                found = {sub_job_id for sub_job_id, _ in targets}
                targets = {key: value for key, value in targets.items() if key[0] in wanted}
                missing = sorted(wanted - found)
                if missing:
                    raise NoChunksError(
                        f"no execution logs for sub-job(s) {', '.join(missing)}; "
                        f"sub-jobs with execution logs: {', '.join(sorted(found)) or 'none'}",
                        sub_job_ids=missing,
                        available=sorted(found),
                    )
            if not targets:
                self._report_artifact_progress(progress, "execution logs: found 0 files\n")
            values["file_count"] = len(targets)
            results = []
            started = time.monotonic()
            try:
                for (sub_job_id, filename), (relative_path, info) in sorted(targets.items()):
                    saved = self._save_execution_log(
                        shared,
                        run_uri,
                        relative_path,
                        info,
                        root / sub_job_id / filename,
                        sub_job_id=sub_job_id,
                        filename=filename,
                        resume=resume,
                        progress=progress,
                    )
                    if saved["unchanged"]:
                        values["files_skipped"] += 1
                    else:
                        values["bytes_written"] += saved["bytes"]
                    results.append(saved)
            finally:
                values["fetch_ms"] = round((time.monotonic() - started) * 1000, 3)
            succeeded = True
            return results
        finally:
            values["artifact_retry_count"] = shared.retry_count
            values["transfer_timeout_count"] = shared.transfer_timeout_count
            shared.close(keep=succeeded)

    def _save_execution_log(
        self,
        shared: _artifact_download.SharedConnection,
        run_uri: str,
        relative_path: str,
        listed: Mapping[str, Any],
        destination: Path,
        *,
        sub_job_id: str,
        filename: str,
        resume: bool,
        progress: Callable[[str], None] | None,
    ) -> dict[str, Any]:
        """Save one execution log file, or keep the copy already saved.

        ``filename`` is the path below the sub-job's log directory, which may
        include subdirectories (``ray/worker.log``).

        Returns:
            The result entry for the file, with its size and whether it was ``unchanged``.
        """
        artifact_uri = run_uri + relative_path
        manifest_path = destination.with_name("." + destination.name + ".artifact.json")
        identity = self._execution_log_identity(listed, artifact_uri)
        label = f"execution logs: {sub_job_id}/{filename}"
        result = {
            "sub_job_id": sub_job_id,
            "filename": filename,
            "artifact_uri": artifact_uri,
            "saved_path": str(destination),
        }
        if resume and identity is not None:
            try:
                saved = json.loads(manifest_path.read_text(encoding="utf-8"))
                size = destination.stat().st_size
            except (OSError, ValueError):
                saved, size = None, None
            if saved == identity and size == identity["size"]:
                self._report_artifact_progress(progress, f"{label}: unchanged\n")
                return {**result, "bytes": size, "unchanged": True}
        expected = "" if listed.get("size") is None else f" ({_format_artifact_bytes(listed['size'])})"
        with self._artifact_progress_line(progress):
            self._report_artifact_progress(progress, f"{label}: downloading{expected}")
            destination.parent.mkdir(parents=True, exist_ok=True)
            self._remove_orphan_execution_log_spools(destination.parent)
            spool = Path(tempfile.mkdtemp(prefix=".execution-log-", suffix=".tmp", dir=destination.parent))
            # One file can be hundreds of MB: allow its GET time in proportion.
            base_timeout = shared.transfer_timeout
            if base_timeout is not None and listed.get("size"):
                shared.transfer_timeout = max(base_timeout, listed["size"] / self._EXECUTION_LOG_MIN_BYTES_PER_SECOND)
            try:
                downloaded = _artifact_download.call_with_retry(
                    shared,
                    self._artifact_retry_policy,
                    f"GET {relative_path}",
                    lambda connection: self._fetch_execution_log(connection, run_uri, relative_path, spool),
                )
                os.chmod(downloaded, 0o600)
                manifest_path.unlink(missing_ok=True)
                os.replace(downloaded, destination)
            finally:
                shared.transfer_timeout = base_timeout
                shutil.rmtree(spool, ignore_errors=True)
            size = destination.stat().st_size
            if identity is not None and size == identity["size"]:
                _write_private_json(manifest_path, identity)
            self._report_artifact_progress(progress, f"{label}: saved {_format_artifact_bytes(size)}")
        return {**result, "bytes": size, "unchanged": False}

    @classmethod
    def _remove_orphan_execution_log_spools(cls, directory: Path) -> None:
        """Delete download directories a killed execution-log download left behind."""
        cutoff = time.time() - cls._TEMP_ORPHAN_MIN_AGE_SECONDS
        for path in directory.glob(".execution-log-*.tmp"):
            try:
                if path.is_dir() and path.stat().st_mtime < cutoff:
                    shutil.rmtree(path)
                    logger.info("removed leftover temporary directory %s", path)
            except OSError:
                logger.debug("could not remove leftover temporary directory %s", path, exc_info=True)

    def _fetch_execution_log(self, connection: Any, run_uri: str, relative_path: str, spool: Path) -> Path:
        """One GET attempt into a fresh directory under ``spool``."""
        target = Path(tempfile.mkdtemp(prefix="get-", dir=spool))
        try:
            return self._download_experiment_artifact(connection, run_uri, relative_path, target)
        except BaseException:
            shutil.rmtree(target, ignore_errors=True)
            raise

    @staticmethod
    def _resume_manifest_path(destination: Path) -> Path:
        return destination.with_name("." + destination.name + ".manifest.json")

    @staticmethod
    def _partial_paths(destination: Path) -> tuple[Path, Path]:
        """Return the in-progress data file and its manifest for ``destination``."""
        return (
            destination.with_name("." + destination.name + ".partial"),
            destination.with_name("." + destination.name + ".partial.manifest.json"),
        )

    @staticmethod
    def _artifact_result(
        destination: Path,
        run_uri: str,
        names: list[str],
        *,
        skipped: list[str] | None = None,
        warnings: list[str] | None = None,
    ) -> dict[str, Any]:
        """Summarize one sub-job's file; ``skipped``/``warnings`` only when non-empty."""
        result: dict[str, Any] = {
            "sub_job_id": destination.parent.name,
            "filename": destination.name,
            "saved_path": str(destination),
            "chunk_count": len(names) - len(skipped or []),
            "first_artifact_uri": run_uri + names[0],
            "last_artifact_uri": run_uri + names[-1],
        }
        if skipped:
            result["skipped_chunks"] = [run_uri + name for name in skipped]
        if warnings:
            result["warnings"] = list(warnings)
        return result

    @classmethod
    def _remove_orphan_temp_files(cls, destination: Path, temporary_prefix: str) -> None:
        """Delete temp files a killed download left beside ``destination``."""
        directory = destination.parent
        if not directory.is_dir():
            return
        patterns = (
            f"{temporary_prefix}*.tmp",
            f".{destination.name}.manifest-*.tmp",
            f".{destination.name}.partial.manifest-*.tmp",
            ".manifest-*.tmp",
            # A compaction that was killed (see _artifact_download.compact_window).
            f".{destination.name}.compact-*.tmp",
        )
        # Only files nobody has written to for a while: a download still
        # running in the same directory keeps touching its temp files.
        cutoff = time.time() - cls._TEMP_ORPHAN_MIN_AGE_SECONDS
        for path in (path for pattern in patterns for path in directory.glob(pattern)):
            try:
                if not path.is_file() or path.stat().st_mtime >= cutoff:
                    continue
                path.unlink()
                logger.info("removed leftover temporary file %s", path)
            except OSError:
                logger.debug("could not remove leftover temporary file %s", path, exc_info=True)

    @staticmethod
    def _resume_state(
        data_path: Path,
        manifest_path: Path,
        chunk_paths: list[str],
    ) -> _artifact_download.Manifest | None:
        """Return the manifest if ``data_path`` can be extended in place."""
        state = _artifact_download.read_manifest(manifest_path)
        if state is None:
            return None
        if state.names != chunk_paths[: len(state.names)]:
            logger.info(
                "%s: the chunk list no longer extends the saved chunks; rebuilding",
                data_path,
            )
            return None
        try:
            if not data_path.is_file() or data_path.stat().st_size < state.nbytes:
                return None
        except OSError:
            return None
        return state

    def _plan_gzip_download(
        self,
        sub_job_id: str,
        destination: Path,
        chunk_paths: list[str],
        *,
        resume: bool,
    ) -> _artifact_download.GzipPlan:
        """Choose append, continue-partial, or rebuild for one sub-job.

        Only reads the output directory; :meth:`_prepare_gzip_plan` makes the
        changes once that sub-job's turn to be written comes.

        Returns:
            The plan for the sub-job.
        """
        partial, partial_manifest = self._partial_paths(destination)
        manifest = self._resume_manifest_path(destination)
        if resume:
            state = self._resume_state(destination, manifest, chunk_paths)
            if state is not None:
                return _artifact_download.GzipPlan(
                    sub_job_id,
                    destination,
                    destination,
                    manifest,
                    chunk_paths,
                    state.names,
                    state.nbytes,
                    False,
                    state.skipped,
                )
            state = self._resume_state(partial, partial_manifest, chunk_paths)
            if state is not None:
                return _artifact_download.GzipPlan(
                    sub_job_id,
                    destination,
                    partial,
                    partial_manifest,
                    chunk_paths,
                    state.names,
                    state.nbytes,
                    True,
                    state.skipped,
                )
        return _artifact_download.GzipPlan(
            sub_job_id, destination, partial, partial_manifest, chunk_paths, [], 0, True
        )

    def _prepare_gzip_plan(
        self, plan: _artifact_download.GzipPlan, temporary_prefix: str
    ) -> None:
        """Clear what the plan replaces, just before its file is written."""
        self._remove_orphan_temp_files(plan.destination, temporary_prefix)
        partial, partial_manifest = self._partial_paths(plan.destination)
        if not plan.promote:
            # Appending to a completed file: an older partial rebuild is stale.
            partial_manifest.unlink(missing_ok=True)
            partial.unlink(missing_ok=True)
        elif not plan.known:
            # Drop the manifest before the writer truncates the partial file.
            partial_manifest.unlink(missing_ok=True)

    def _fetch_artifact_chunk(
        self,
        shared: _artifact_download.SharedConnection,
        run_uri: str,
        relative_path: str,
        spool_root: Path,
        cancel: threading.Event | None = None,
    ) -> Path:
        """GET one chunk into its own temp directory, retrying transient errors."""

        def attempt(connection: Any) -> Path:
            target = Path(tempfile.mkdtemp(prefix="chunk-", dir=spool_root))
            try:
                return self._download_experiment_artifact(
                    connection, run_uri, relative_path, target
                )
            except BaseException:
                shutil.rmtree(target, ignore_errors=True)
                raise

        return _artifact_download.call_with_retry(
            shared, self._artifact_retry_policy, f"GET {relative_path}", attempt, cancel
        )

    def _commit_chunk(
        self,
        writer: _artifact_download.ChunkWriter,
        relative_path: str,
        fetched: Callable[[], Path],
        fetch_again: Callable[[], Path],
        *,
        run_uri: str,
        strict: bool,
        warnings: list[str],
    ) -> None:
        """Append one fetched chunk, or skip it when it is gone or damaged.

        A chunk removed after the listing is skipped. One that will not
        decompress is fetched once more, then skipped. ``strict`` raises instead.

        Raises:
            CORRUPT_CHUNK_ERRORS: In ``strict`` mode, for a chunk that will not decompress.
        """
        uri = run_uri + relative_path

        def skip(reason: str) -> None:
            message = f"skipped chunk {uri}: {reason}"
            logger.warning(message)
            warnings.append(message)
            writer.skip(relative_path)

        for attempt, fetch in enumerate((fetched, fetch_again)):
            try:
                downloaded = fetch()
            except Exception as exc:
                if strict or not _artifact_download.is_file_not_found(exc):
                    raise
                skip("it no longer exists in the run's stage (it was removed after it was listed)")
                return
            try:
                writer.append(relative_path, downloaded)
                return
            except _artifact_download.CORRUPT_CHUNK_ERRORS as exc:
                if strict:
                    raise
                if attempt:
                    skip(
                        f"it is damaged and could not be decompressed ({exc}); "
                        "the saved file is missing that chunk's output"
                    )
                    return
                logger.warning(
                    "chunk %s could not be decompressed (%s); downloading it again", uri, exc
                )
            finally:
                shutil.rmtree(downloaded.parent, ignore_errors=True)

    @staticmethod
    def _mark_progress_saved(exc: BaseException, saved: bool) -> None:
        """Record on ``exc`` that output was saved; never clears an earlier True."""
        if saved:
            with contextlib.suppress(Exception):
                exc.download_progress_saved = True  # type: ignore[attr-defined]

    @staticmethod
    def _already_committed(plan: _artifact_download.GzipPlan) -> bool:
        """True when a completed file already holds exactly the planned chunks."""
        if plan.new_paths or plan.promote:
            return False
        try:
            return plan.destination.stat().st_size == plan.committed
        except OSError:
            return False

    def _promote_partial(self, plan: _artifact_download.GzipPlan) -> None:
        """Replace the destination with a completed partial file."""
        manifest = self._resume_manifest_path(plan.destination)
        manifest.unlink(missing_ok=True)
        os.replace(plan.data_path, plan.destination)
        os.replace(plan.manifest_path, manifest)

    @staticmethod
    def _artifact_progress_status(
        artifact_name: str, done: int, total: int, sub_job_id: str
    ) -> str:
        width = 20
        filled = (width * done) // total
        bar = "#" * filled + "-" * (width - filled)
        return f"{artifact_name}: [{bar}] {done}/{total} {sub_job_id}"

    @staticmethod
    def _report_artifact_progress(progress: Callable[[str], None] | None, message: str) -> None:
        if progress is not None:
            progress(message)

    @contextlib.contextmanager
    def _artifact_progress_line(
        self, progress: Callable[[str], None] | None
    ) -> Iterator[None]:
        r"""Close the status line with ``"\n"`` whether the body succeeds or fails.

        On failure the download error wins over any error from the newline.
        """
        try:
            yield
        except BaseException:
            try:
                self._report_artifact_progress(progress, "\n")
            except BaseException:
                pass
            raise
        self._report_artifact_progress(progress, "\n")

    @classmethod
    def _preview_paths(
        cls, plan: _artifact_download.GzipPlan, chunk_pattern: re.Pattern[str], seconds: float
    ) -> list[str]:
        """Choose the chunks to preview: ``plan``'s newest, from ``seconds`` before the last.

        The result is ``[]`` when they are most of what is new: fetching them
        first would then save no time.

        Returns:
            The chunk paths to preview, or an empty list.
        """
        new = plan.new_paths
        newest = cls._chunk_time(chunk_pattern, new[-1]) if new else None
        if newest is None:
            return []
        start = newest - seconds - cls._PREVIEW_SLACK_SECONDS
        paths = [
            path
            for path in new
            if (when := cls._chunk_time(chunk_pattern, path)) is not None and when >= start
        ]
        return paths if 2 * len(paths) <= len(new) else []

    def _write_preview(
        self,
        shared: _artifact_download.SharedConnection,
        run_uri: str,
        pool: ThreadPoolExecutor,
        spool_root: Path,
        cancel: threading.Event,
        sub_job_id: str,
        chunk_paths: list[str],
        on_preview: Callable[[dict[str, Any]], None],
        *,
        futures: list[Future[Path]],
    ) -> dict[str, Future[Path]]:
        """Fetch a sub-job's newest chunks and pass their rows to ``on_preview`` as one file.

        ``chunk_paths`` are in time order, and the fetches are returned to reuse.
        ``on_preview`` gets ``sub_job_id``, ``path``, ``chunk_count``,
        ``first_artifact_uri`` and ``last_artifact_uri``; the file at ``path`` holds
        the chunks' rows in time order and is removed once it returns. A chunk that
        can't be fetched or decompressed is left out, and the download fetches it
        again in its turn; with none left there is no preview. ``futures`` gets
        every fetch, so a download that fails can wait for them before cleaning up.

        Returns:
            The fetches the download can reuse, by chunk path.
        """
        mine = [
            pool.submit(self._fetch_artifact_chunk, shared, run_uri, path, spool_root, cancel)
            for path in chunk_paths
        ]
        futures.extend(mine)
        target = spool_root / f"preview-{uuid.uuid4().hex}.jsonl"
        kept: dict[str, Future[Path]] = {}
        shown: list[str] = []
        try:
            try:
                with target.open("wb") as output:
                    for relative_path, future in zip(chunk_paths, mine):
                        try:
                            downloaded = future.result()
                        except Exception:  # noqa: BLE001 - its turn fetches it again, and says why
                            logger.debug("metrics preview: %s unavailable", relative_path, exc_info=True)
                            continue
                        kept[relative_path] = future
                        start = output.tell()
                        try:
                            _artifact_download.copy_gzip_member(
                                downloaded, output, _STREAM_COPY_BUFFER_BYTES
                            )
                        except _artifact_download.CORRUPT_CHUNK_ERRORS:
                            output.truncate(start)
                            output.seek(start)
                            del kept[relative_path]  # damaged in transit, maybe: fetched again
                            shutil.rmtree(downloaded.parent, ignore_errors=True)
                            continue
                        shown.append(relative_path)
            except OSError:
                # No room for the preview, say: the download goes on without one.
                logger.debug("metrics preview for %s not written", sub_job_id, exc_info=True)
                shown = []
            if shown:
                on_preview(
                    {
                        "sub_job_id": sub_job_id,
                        "path": str(target),
                        "chunk_count": len(shown),
                        "first_artifact_uri": run_uri + shown[0],
                        "last_artifact_uri": run_uri + shown[-1],
                    }
                )
        finally:
            target.unlink(missing_ok=True)
        return kept

    def _write_gzip_plans(
        self,
        shared: _artifact_download.SharedConnection,
        run_uri: str,
        artifact_name: str,
        plans: list[_artifact_download.GzipPlan],
        *,
        max_workers: int,
        temporary_prefix: str,
        stream: str,
        label: str | None = None,
        progress: Callable[[str], None] | None = None,
        on_chunk: Callable[[str, int, int, int], None] | None = None,
        strict: bool = False,
        warnings_by_sub_job: Mapping[str, list[str]] | None = None,
        on_commit: Callable[[dict[str, Any]], None] | None = None,
        preview: tuple[str, list[str], Callable[[dict[str, Any]], None]] | None = None,
    ) -> list[dict[str, Any]]:
        r"""Fetch every new chunk concurrently and append them in plan order.

        Fetches run ahead of the writer across sub-job boundaries, up to a
        bounded window, so a short sub-job never leaves workers idle.
        ``warnings_by_sub_job`` is copied into each sub-job's result.

        For each sub-job, ``progress`` gets a status line before anything in
        the output directory changes, an update after each appended chunk, and
        ``"\n"`` once the manifest is written or the sub-job fails; a sub-job
        with nothing new gets one line ending in a newline instead.
        ``on_chunk`` gets ``(sub_job_id, done, total, bytes)`` counts, with
        ``done == total`` only after the file is committed. ``on_commit`` then
        gets a copy of that sub-job's result entry.

        ``preview`` is ``(sub_job_id, chunk paths, callback)``: those chunks are
        fetched before anything else and handed to the callback as one file
        (see :meth:`_write_preview`), then written in their turn without being
        fetched again.

        Returns:
            The result entries, in plan order.
        """
        work = [path for plan in plans for path in plan.new_paths]
        window = max_workers * self._DOWNLOAD_WINDOW_PER_WORKER
        values = self._operation_values()
        for key in ("chunk_count", "chunks_skipped", "bytes_written"):
            values.setdefault(key, 0)
        results: list[dict[str, Any]] = []
        cancel = threading.Event()
        # A resumed plan starts from output an earlier download saved.
        saved_progress = any(plan.known for plan in plans)
        # What progress calls this stream. Both metric streams are staged under
        # ``_metrics/``, so artifact_name alone would label them the same.
        shown = label or artifact_name
        # Per stream, not per stage root: Spool.sweep() removes stale directories under
        # this prefix, so two streams sharing it could sweep a live sibling's spool.
        spool_prefix = f"cortex-training-{stream}-artifacts-"
        _artifact_download.Spool.sweep(spool_prefix, self._TEMP_ORPHAN_MIN_AGE_SECONDS)
        with _artifact_download.Spool(spool_prefix) as spool:
            spool_root = spool.path
            pool = ThreadPoolExecutor(
                max_workers=max_workers, thread_name_prefix="cortex-training-download"
            )
            pending: deque[Future[Path]] = deque()
            # The fetch the writer is waiting on; it has left ``pending``.
            head: Future[Path] | None = None
            submitted = 0
            # The preview's fetches, and those of them its chunks' turn reuses.
            previewed: list[Future[Path]] = []
            prefetched: dict[str, Future[Path]] = {}
            try:
                if preview is not None:
                    prefetched = self._write_preview(
                        shared, run_uri, pool, spool_root, cancel, *preview, futures=previewed
                    )
                for plan in plans:
                    total = len(plan.chunk_paths)
                    new_total = len(plan.new_paths)
                    warnings = list((warnings_by_sub_job or {}).get(plan.sub_job_id, []))
                    if plan.skipped:
                        warnings.append(
                            f"{len(plan.skipped)} damaged chunk(s) skipped by an earlier "
                            "download are still missing from the saved file; download "
                            "again without resume to retry them"
                        )
                    if not new_total:
                        self._report_artifact_progress(
                            progress, f"{shown}: no new chunks for {plan.sub_job_id}\n"
                        )

                    def report(done: int, plan=plan, new_total=new_total) -> None:
                        if new_total:
                            self._report_artifact_progress(
                                progress,
                                self._artifact_progress_status(
                                    shown, done, new_total, plan.sub_job_id
                                ),
                            )

                    with self._artifact_progress_line(progress if new_total else None):
                        # Reported before anything in the output directory changes.
                        report(0)
                        self._prepare_gzip_plan(plan, temporary_prefix)
                        if self._already_committed(plan):
                            # Nothing to write: leave the file alone (it may be
                            # read-only) and report it as it is.
                            saved_progress = True
                            if on_chunk is not None:
                                on_chunk(plan.sub_job_id, total, total, plan.committed)
                            results.append(
                                self._artifact_result(
                                    plan.destination,
                                    run_uri,
                                    plan.known,
                                    skipped=plan.skipped,
                                    warnings=warnings,
                                )
                            )
                            if on_commit is not None:
                                on_commit(dict(results[-1]))
                            continue
                        writer = _artifact_download.ChunkWriter(
                            plan.data_path,
                            plan.manifest_path,
                            plan.known,
                            plan.committed,
                            buffer_bytes=_STREAM_COPY_BUFFER_BYTES,
                            checkpoint_chunks=self._DOWNLOAD_CHECKPOINT_CHUNKS,
                            checkpoint_seconds=self._DOWNLOAD_CHECKPOINT_SECONDS,
                            skipped=plan.skipped,
                        )
                        saved_progress = saved_progress or bool(writer.names)
                        try:
                            if on_chunk is not None and len(writer.names) < total:
                                on_chunk(plan.sub_job_id, len(writer.names), total, writer.offset)
                            for done, relative_path in enumerate(plan.new_paths, start=1):
                                while submitted < len(work) and len(pending) < window:
                                    fetched = prefetched.pop(work[submitted], None)
                                    pending.append(
                                        fetched
                                        if fetched is not None
                                        else pool.submit(
                                            self._fetch_artifact_chunk,
                                            shared,
                                            run_uri,
                                            work[submitted],
                                            spool_root,
                                            cancel,
                                        )
                                    )
                                    submitted += 1
                                head = pending.popleft()
                                offset, skipped = writer.offset, len(writer.skipped)
                                self._commit_chunk(
                                    writer,
                                    relative_path,
                                    head.result,
                                    functools.partial(
                                        self._fetch_artifact_chunk,
                                        shared,
                                        run_uri,
                                        relative_path,
                                        spool_root,
                                        cancel,
                                    ),
                                    run_uri=run_uri,
                                    strict=strict,
                                    warnings=warnings,
                                )
                                saved_progress = True
                                values["chunk_count"] += 1
                                values["chunks_skipped"] += len(writer.skipped) - skipped
                                values["bytes_written"] += writer.offset - offset
                                report(done)
                                # done == total is reported once the file is committed.
                                if on_chunk is not None and len(writer.names) < total:
                                    on_chunk(
                                        plan.sub_job_id, len(writer.names), total, writer.offset
                                    )
                            writer.finish()
                            saved_progress = True
                        except BaseException:
                            try:
                                writer.abort()
                            except Exception as abort_exc:
                                logger.warning(
                                    "could not save download progress for %s: %s",
                                    plan.destination,
                                    abort_exc,
                                )
                                logger.debug("saving download progress failed", exc_info=True)
                            raise
                        if plan.promote:
                            self._promote_partial(plan)
                        if on_chunk is not None:
                            on_chunk(plan.sub_job_id, total, total, writer.offset)
                    results.append(
                        self._artifact_result(
                            plan.destination,
                            run_uri,
                            writer.names,
                            skipped=writer.skipped,
                            warnings=warnings,
                        )
                    )
                    if on_commit is not None:
                        on_commit(dict(results[-1]))
                # Inside the handler, so an interrupt here is still marked saved.
                pool.shutdown(wait=True)
                spool.remove_after([])
            except BaseException as exc:
                # Workers stop at their next attempt or backoff; only a GET
                # already on the wire runs to completion, and it is not awaited.
                cancel.set()
                pool.shutdown(wait=False, cancel_futures=True)
                spool.remove_after([*([head] if head is not None else []), *pending, *previewed])
                with contextlib.suppress(Exception):
                    if not getattr(exc, "download_progress_saved", False):
                        exc.download_progress_saved = saved_progress  # type: ignore[attr-defined]
                raise
        return results

    @staticmethod
    def _scoped_sub_jobs(job_id: str, sub_job_ids: Iterable[str] | None) -> list[str] | None:
        """The sub-job to list under its own prefix (a list of at most one), or None to list each root whole.

        A named id that is not one of the job's sub-jobs has no chunks, so it is not
        listed: an empty list means there is nothing to list. A LIST costs the service
        a listing of the whole run whatever its prefix, so several named sub-jobs are
        listed with the rest of their root, in one LIST, rather than one apiece;
        so is one with characters _SCOPED_LIST_SUB_JOB_RE leaves out. The id is
        returned as a plain ``str``: a subclass's (such as a ``str`` Enum member's)
        own formatting would name another directory.

        Returns:
            A list of at most one sub-job id, or `None`.
        """
        if sub_job_ids is None:
            return None
        scoped = sorted(
            {
                str.__str__(sub_job_id)
                for sub_job_id in sub_job_ids
                if isinstance(sub_job_id, str)
                and sub_job_id not in {"", ".", ".."}
                and (sub_job_id == job_id or sub_job_id.startswith(f"{job_id}:"))
                and "/" not in sub_job_id
                and "\\" not in sub_job_id
            }
        )
        if len(scoped) > 1 or (scoped and _SCOPED_LIST_SUB_JOB_RE.fullmatch(scoped[0]) is None):
            return None
        return scoped

    # A sub-job's root is looked up again, by listing both, once it is this old: this bounds
    # how long chunks it starts saving under the other root go unseen.
    _ARTIFACT_ROOT_RECHECK_SECONDS = 600.0
    # Sub-jobs whose root is kept; the one noted longest ago is forgotten first.
    _ARTIFACT_ROOTS_KEPT = 1024

    def _known_artifact_root(self, key: tuple[str, str, str, str]) -> str | None:
        """The one root a recent listing of both found the sub-job's chunks of the stream under."""
        with self._artifact_roots_lock:
            seen = self._artifact_roots_seen.get(key)
        if seen is None or time.monotonic() - seen[1] >= self._ARTIFACT_ROOT_RECHECK_SECONDS:
            return None
        return seen[0]

    def _note_artifact_roots(
        self, run_uri: str, job_id: str, stream: str, by_root: Mapping[str, Mapping[str, Any]]
    ) -> None:
        """Remember each sub-job's root from a listing of both.

        The root is the one holding its chunks of the stream, if just one does. A
        sub-job with chunks under both is listed under both from then on.
        """
        now = time.monotonic()
        with self._artifact_roots_lock:
            seen = self._artifact_roots_seen
            for sub_job_id, roots in by_root.items():
                key = (run_uri, job_id, stream, sub_job_id)
                seen.pop(key, None)
                if len(roots) == 1:
                    seen[key] = (next(iter(roots)), now)
            while len(seen) > self._ARTIFACT_ROOTS_KEPT:
                seen.popitem(last=False)

    def _list_gzip_chunks(
        self,
        shared: _artifact_download.SharedConnection,
        run_uri: str,
        run_name: str,
        job_id: str,
        artifact_name: str,
        chunk_pattern: re.Pattern[str],
        *,
        sub_job_ids: Iterable[str] | None = None,
        report_merges: bool = True,
        cancel: threading.Event | None = None,
    ) -> tuple[dict[str, list[str]], dict[str, list[str]]]:
        """Return each sub-job's chunk paths in time order, plus listing warnings.

        Chunks normally live under ``_<name>/``; a run whose stage is anchored
        under ``checkpoints/`` uses ``checkpoints/_<name>/``. If one sub-job has
        chunks under both, they are merged by chunk name (which starts with the
        chunk's time), and a chunk name present in both keeps the
        ``_<name>/`` copy, so no output is dropped or repeated.

        With ``sub_job_ids`` naming one of the job's sub-jobs, only it is listed,
        under ``<root>/<sub_job_id>/`` (see :meth:`_scoped_sub_jobs`), so a LIST
        returns its files rather than the whole run's, and only it is returned;
        naming none of them lists nothing. While a recent listing of both found all
        of that sub-job's chunks of this stream (those ``chunk_pattern`` matches)
        under one root, only that root is listed, and the other too when that one
        now holds none of them.
        """
        policy = self._artifact_retry_policy
        artifact_roots = (f"_{artifact_name}", f"checkpoints/_{artifact_name}")
        scoped = self._scoped_sub_jobs(job_id, sub_job_ids)
        if scoped == []:
            return {}, {}
        # The GPU and training streams share each root's directories, so each stream's root is
        # remembered apart.
        stream = chunk_pattern.pattern
        known = (
            None
            if scoped is None
            else self._known_artifact_root((run_uri, job_id, stream, scoped[0]))
        )

        def listed(artifact_root: str) -> list[str]:
            location = artifact_root if scoped is None else f"{artifact_root}/{scoped[0]}"
            return _artifact_download.call_with_retry(
                shared,
                policy,
                f"LIST {location}",
                lambda connection: self._list_experiment_artifacts(
                    connection, run_uri, run_name, location, within=artifact_root
                ),
                cancel,
            )

        if known is None:
            # Both at once, each on its own cursor: a LIST is mostly round-trip latency.
            later = _artifact_download.Beside(
                functools.partial(listed, artifact_roots[1]), name="cortex-training-list"
            )
            try:
                first = listed(artifact_roots[0])
            except BaseException:
                # The other listing runs on this download's session, which the caller closes or
                # keeps next: not under it. One still running after a while is left to finish on a
                # session that is then closed, never kept.
                if not later.wait(_SIDE_LISTING_WAIT_SECONDS):
                    shared.abandon()
                raise
            listings = {artifact_roots[0]: first, artifact_roots[1]: later.result()}
        else:
            listings = {known: listed(known)}
        by_root: dict[str, dict[str, dict[str, str]]] = {}

        def sort_in(artifact_root: str, paths: list[str]) -> None:
            prefix = artifact_root + "/"
            for relative_path in paths:
                after_root = relative_path.removeprefix(prefix)
                sub_job_id, separator, filename = after_root.partition("/")
                if (
                    not separator
                    or sub_job_id in {"", ".", ".."}
                    or not (
                        sub_job_id == job_id
                        or sub_job_id.startswith(f"{job_id}:")
                    )
                    or "/" in filename
                    or "\\" in sub_job_id
                    or chunk_pattern.fullmatch(filename) is None
                ):
                    continue
                by_root.setdefault(sub_job_id, {}).setdefault(artifact_root, {})[
                    filename
                ] = relative_path

        for artifact_root, paths in listings.items():
            sort_in(artifact_root, paths)
        if known is not None and scoped[0] not in by_root:
            # None of its chunks where they were: look under the other root before calling
            # it empty.
            other = next(root for root in artifact_roots if root != known)
            sort_in(other, listed(other))
            known = None
        if known is None:
            # A sub-job listed alone and found under neither root is forgotten: its next listing
            # lists both at once.
            noted = by_root if scoped is None else {scoped[0]: by_root.get(scoped[0], {})}
            self._note_artifact_roots(run_uri, job_id, stream, noted)

        chunks: dict[str, list[str]] = {}
        warnings: dict[str, list[str]] = {}
        for sub_job_id, roots in by_root.items():
            merged: dict[str, str] = {}
            for artifact_root in reversed(artifact_roots):
                merged.update(roots.get(artifact_root, {}))
            chunks[sub_job_id] = [merged[name] for name in sorted(merged)]
            if len(roots) > 1 and report_merges:
                message = (
                    f"{artifact_name} chunks for {sub_job_id} were saved under both "
                    f"{artifact_roots[0]}/ and {artifact_roots[1]}/; they were merged "
                    "in chunk time order"
                )
                logger.warning(message)
                warnings[sub_job_id] = [message]
        return chunks, warnings

    # A metrics chunk is uploaded about once a minute; until a sub-job has run
    # for twice that, having none yet is expected.
    _MISSING_METRICS_GRACE_SECONDS = 120.0
    # Allowance for a local clock behind the server's when deciding whether the
    # job status is worth fetching; the decision itself uses the server's clock.
    _STALE_PRECHECK_SKEW_SECONDS = 300.0
    # A job's last chunks can land this long after it ends; a download in that
    # window says so.
    _RECENTLY_ENDED_SECONDS = 120.0

    def _job_for_upload_warnings(self, job_id: str) -> tuple[dict, float | None]:
        """Return the job and the server's clock (from the ``Date`` header), if any.

        Tried once: the lookup only adds notices, and it runs in the background,
        where a retried failure would keep logging after the download returned.
        """
        resp = self._send("GET", f"{self._prefix}/{job_id}", max_retries=0)
        server_now = None
        try:
            server_now = email.utils.parsedate_to_datetime(resp.headers["Date"]).timestamp()
        except Exception:
            logger.debug("job response has no usable Date header", exc_info=True)
        job = resp.json()
        return (job if isinstance(job, dict) else {}), server_now

    @staticmethod
    def _parse_api_time(value: Any) -> float | None:
        if not isinstance(value, str) or not value:
            return None
        try:
            parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
        except ValueError:
            return None
        if parsed.tzinfo is None:
            parsed = parsed.replace(tzinfo=timezone.utc)
        return parsed.timestamp()

    @staticmethod
    def _chunk_time(chunk_pattern: re.Pattern[str], relative_path: str) -> float | None:
        """Return the UTC time in a chunk's name, or None if it has none."""
        match = chunk_pattern.fullmatch(PurePosixPath(relative_path).name)
        if match is None:
            return None
        try:
            stamp = datetime.strptime(match.group("timestamp"), "%Y%m%d-%H%M%S")
        except ValueError:
            return None
        return stamp.replace(tzinfo=timezone.utc).timestamp()

    def _stale_upload_warnings(
        self,
        shared: _artifact_download.SharedConnection,
        run_uri: str,
        run_name: str,
        job_id: str,
        artifact_name: str,
        chunk_pattern: re.Pattern[str],
        chunks_by_sub_job: Mapping[str, list[str]],
        wanted: set[str] | None,
        stale_after_seconds: float | None,
        cancel: threading.Event | None = None,
        label: str = "",
        check_missing: bool = False,
        warn_if_stalled: bool = True,
    ) -> dict[str, list[str]]:
        """Warn when a running job's uploads look stalled; never raises.

        ``cancel`` is set when the download returns; after that the check
        stops, makes no further calls, and logs nothing.

        Two signs: the newest chunk's name time is older than
        ``stale_after_seconds``, or (for metrics) a sub-job has saved stdout but
        no metrics at all. A sub-job is checked only while it (or, if the job
        does not report sub-job status, the job) is ``running``, and only once
        it has been running long enough for the sign to mean anything. Ages
        use the server's clock when the response carries one.

        For metrics of a job that has ended, a sub-job with saved stdout but no
        metrics gets a warning saying why there may be none, so an empty
        result is not silent.

        ``warn_if_stalled`` false skips the first sign: a stream written only
        when the job is asked to do something goes quiet whenever it isn't. The
        warning for a job that ended moments ago is still given.

        Returns:
            The warnings, by sub-job id.
        """
        if stale_after_seconds is None:
            return {}
        local_now = self._wall_clock()
        candidates: dict[str, float] = {}
        for sub_job_id, paths in chunks_by_sub_job.items():
            if not warn_if_stalled or (wanted is not None and sub_job_id not in wanted):
                continue
            newest = self._chunk_time(chunk_pattern, paths[-1])
            if newest is not None and local_now - newest > max(
                stale_after_seconds - self._STALE_PRECHECK_SKEW_SECONDS, 0
            ):
                candidates[sub_job_id] = newest
        # A chunk this recent means the job may have only just ended.
        recent_cutoff = local_now - self._RECENTLY_ENDED_SECONDS - self._STALE_PRECHECK_SKEW_SECONDS
        recently_active = any(
            (stamp := self._chunk_time(chunk_pattern, paths[-1])) is not None and stamp >= recent_cutoff
            for sub_job_id, paths in chunks_by_sub_job.items()
            if paths and (wanted is None or sub_job_id in wanted)
        )
        if not candidates and not check_missing and not recently_active:
            return {}
        try:
            job, server_now = self._job_for_upload_warnings(job_id)
        except Exception:
            logger.debug("job status lookup for upload warnings failed", exc_info=True)
            return {}
        status = self._normalize_job_status(job.get("status"))
        if status in _ENDED_JOB_STATES:
            warnings = self._recently_ended_warnings(
                job, local_now if server_now is None else server_now, label, chunks_by_sub_job, wanted
            )
            if check_missing:
                for sub_job_id, messages in self._ended_without_metrics_warnings(
                    shared, run_uri, run_name, job_id, chunks_by_sub_job, wanted
                ).items():
                    warnings.setdefault(sub_job_id, []).extend(messages)
            return warnings
        if status != "running":
            return {}
        now = local_now if server_now is None else server_now
        # When the job entered its current state; absent on older services.
        running_since = self._parse_api_time(job.get("state_changed_at"))
        sub_job_status = {
            sub_job.get("sub_job_id"): self._normalize_job_status(sub_job.get("status"))
            for sub_job in job.get("sub_jobs") or []
            if isinstance(sub_job, dict) and sub_job.get("status")
        }

        def running_for(sub_job_id: str, started: float | None = None) -> float | None:
            """Seconds the sub-job has been running, None if unknown, -1 if not running."""
            status = sub_job_status.get(sub_job_id)
            if status is not None and status != "running":
                return -1.0
            starts = [t for t in (running_since, started) if t is not None]
            return now - max(starts) if starts else None

        warnings: dict[str, list[str]] = {}
        for sub_job_id, newest in candidates.items():
            age = now - newest
            ran = running_for(sub_job_id)
            if age <= stale_after_seconds or (ran is not None and ran < stale_after_seconds):
                continue
            stamp = datetime.fromtimestamp(newest, tz=timezone.utc)
            message = (
                f"newest saved {label} for {sub_job_id} is from "
                f"{stamp:%Y-%m-%d %H:%M:%S} UTC ({int(age // 60)} min ago) while the job "
                "is still running; uploads may be stalled. Contact support if this persists."
            )
            if artifact_name == "stdout":
                message += " A job that prints nothing for a while also looks like this."
            warnings[sub_job_id] = [message]
        if check_missing:
            try:
                stdout_chunks, _ = self._list_gzip_chunks(
                    shared,
                    run_uri,
                    run_name,
                    job_id,
                    "stdout",
                    _STDOUT_CHUNK_RE,
                    sub_job_ids=wanted,
                    report_merges=False,
                    cancel=cancel,
                )
            except Exception:
                logger.debug("stdout listing for upload warnings failed", exc_info=True)
                stdout_chunks = {}
            for sub_job_id, paths in stdout_chunks.items():
                if sub_job_id in chunks_by_sub_job or (
                    wanted is not None and sub_job_id not in wanted
                ):
                    continue
                # The first stdout chunk is the latest evidence of when it started.
                ran = running_for(sub_job_id, self._chunk_time(_STDOUT_CHUNK_RE, paths[0]))
                if ran is not None and ran < self._MISSING_METRICS_GRACE_SECONDS:
                    continue
                warnings[sub_job_id] = [
                    f"no GPU metrics have been saved for {sub_job_id} while the job is "
                    "still running, although its stdout output has been; metric "
                    "uploads may be stalled. Contact support if this persists."
                ]
        if cancel is not None and cancel.is_set():
            return {}
        for messages in warnings.values():
            for message in messages:
                logger.warning(message)
        return warnings

    def _recently_ended_warnings(
        self,
        job: Mapping[str, Any],
        now: float,
        label: str,
        chunks_by_sub_job: Mapping[str, list[str]],
        wanted: set[str] | None,
    ) -> dict[str, list[str]]:
        """Say that a job that ended moments ago may still be uploading."""
        ended_at = self._parse_api_time(job.get("state_changed_at"))
        if ended_at is None or now - ended_at >= self._RECENTLY_ENDED_SECONDS:
            return {}
        warnings: dict[str, list[str]] = {}
        for sub_job_id in sorted(chunks_by_sub_job):
            if wanted is not None and sub_job_id not in wanted:
                continue
            message = (
                f"the job ended {max(0, int(now - ended_at))}s ago, so the last {label} for "
                f"{sub_job_id} may still be uploading; download again with resume in a "
                "minute or two to pick it up."
            )
            logger.warning(message)
            warnings[sub_job_id] = [message]
        return warnings

    def _ended_without_metrics_warnings(
        self,
        shared: _artifact_download.SharedConnection,
        run_uri: str,
        run_name: str,
        job_id: str,
        metrics_by_sub_job: Mapping[str, list[str]],
        wanted: set[str] | None,
    ) -> dict[str, list[str]]:
        """Explain each sub-job of an ended job that saved stdout but no metrics."""
        try:
            stdout_chunks, _ = self._list_gzip_chunks(
                shared, run_uri, run_name, job_id, "stdout", _STDOUT_CHUNK_RE,
                sub_job_ids=wanted, report_merges=False,
            )
        except Exception:
            logger.debug("stdout listing for missing-metrics warnings failed", exc_info=True)
            return {}
        warnings: dict[str, list[str]] = {}
        for sub_job_id in sorted(stdout_chunks):
            if sub_job_id in metrics_by_sub_job or (wanted is not None and sub_job_id not in wanted):
                continue
            message = (
                f"no GPU metrics were saved for {sub_job_id}, although its stdout output "
                "was. Jobs that ran on images from before GPU metrics were uploaded, or "
                "that ended before their first metrics upload, have none."
            )
            logger.warning(message)
            warnings[sub_job_id] = [message]
        return warnings

    def _download_gzip_artifacts(
        self,
        job_id: str,
        output_dir: str | os.PathLike[str],
        *,
        artifact_name: str,
        chunk_pattern: re.Pattern[str],
        destination_name: str,
        temporary_prefix: str,
        stream: str,
        progress_label: str,
        label: str | None = None,
        check_missing: bool | None = None,
        warn_if_stalled: bool = True,
        skip_missing: bool = False,
        resume: bool = False,
        max_workers: int | None = None,
        progress: Callable[[str], None] | None = None,
        on_chunk: Callable[[str, int, int, int], None] | None = None,
        sub_job_ids: Iterable[str] | None = None,
        strict: bool = False,
        stale_after_seconds: float | None = 600.0,
        transfer_timeout_seconds: float | None = 300.0,
        priority: Iterable[str] = (),
        on_commit: Callable[[dict[str, Any]], None] | None = None,
        preview_seconds: float | None = None,
        on_preview: Callable[[dict[str, Any]], None] | None = None,
    ) -> list[dict[str, Any]]:
        """Reconstruct staged gzip chunks into one file per sub-job.

        Chunks are fetched concurrently and appended in sorted name order. A
        sub-job's destination is replaced only when every chunk is written;
        until then progress is checkpointed to a hidden ``.partial`` file so
        ``resume=True`` can continue an interrupted first download. With
        ``resume=True`` a completed file is extended when its manifest names
        are a prefix of the sorted chunk list, and rebuilt otherwise. A chunk
        that will not decompress is downloaded once more and then skipped,
        unless ``strict``.

        Sub-jobs are written in id order, those named in ``priority`` first
        (in that order); the returned list stays in id order. ``on_commit``
        gets a copy of each sub-job's result entry once its file is committed.
        With ``preview_seconds`` and ``on_preview``, the first of them gets a
        preview first (see :meth:`download_metrics`).

        ``stream`` names the reconstructed file's stream: it keeps one stream's
        temporary spool apart from another's and is recorded with the operation.
        ``progress_label`` is what progress and a missing sub-job's error call it.
        The two metric streams share a stage root, so neither can be derived from
        ``artifact_name``. ``warn_if_stalled`` false skips the warning for a
        running job whose newest chunk is old, for a stream that is written only
        when the job is asked to do something. ``skip_missing`` true leaves out a
        sub-job named in ``sub_job_ids`` that has no chunks instead of raising
        :class:`NoChunksError`, for a stream only some sub-jobs write.

        Returns:
            The result entries, in sub-job ID order.

        Raises:
            TypeError: If ``sub_job_ids`` or ``priority`` is a single string.
            ValueError: If an option is out of range, or ``sub_job_ids`` is empty.
            NoChunksError: If a sub-job in ``sub_job_ids`` has nothing to download.
        """
        if (preview_seconds is None) != (on_preview is None):
            raise ValueError("preview_seconds and on_preview are given together")
        if preview_seconds is not None and (
            isinstance(preview_seconds, bool)
            or not isinstance(preview_seconds, (int, float))
            or not preview_seconds > 0
        ):
            raise ValueError("preview_seconds must be a positive number or None")
        # What the warnings call this stream, and whether a sub-job with saved stdout
        # but none of these chunks is worth a warning. Only the GPU stream is: every
        # sub-job with GPUs uploads it, while training metrics are written by training
        # sub-jobs alone, and only when the deployment saves them.
        if label is None:
            label = "stdout output" if artifact_name == "stdout" else "GPU metrics"
        if check_missing is None:
            check_missing = artifact_name == "metrics"
        if max_workers is None:
            max_workers = self._DOWNLOAD_DEFAULT_WORKERS
        if isinstance(max_workers, bool) or not isinstance(max_workers, int) or max_workers < 1:
            raise ValueError("max_workers must be a positive integer")
        if isinstance(sub_job_ids, (str, bytes)):
            raise TypeError("sub_job_ids must be an iterable of sub-job ids, not a single string")
        wanted = None if sub_job_ids is None else set(sub_job_ids)
        if wanted is not None and not wanted:
            raise ValueError("sub_job_ids must name at least one sub-job")
        if isinstance(priority, (str, bytes)):
            raise TypeError("priority must be an iterable of sub-job ids, not a single string")
        first = {sub_job_id: rank for rank, sub_job_id in enumerate(dict.fromkeys(priority or ()))}
        if stale_after_seconds is not None and (
            isinstance(stale_after_seconds, bool)
            or not isinstance(stale_after_seconds, (int, float))
            or stale_after_seconds <= 0
        ):
            raise ValueError("stale_after_seconds must be a positive number or None")
        if transfer_timeout_seconds is not None and (
            isinstance(transfer_timeout_seconds, bool)
            or not isinstance(transfer_timeout_seconds, (int, float))
            or not transfer_timeout_seconds > 0
        ):
            raise ValueError("transfer_timeout_seconds must be a positive number or None")
        values = self._operation_values()
        values.update(
            artifact=stream,
            max_workers=max_workers,
            resume=bool(resume),
            resume_mode="none",
            sub_job_count=0,
            chunk_count=0,
            chunks_skipped=0,
            bytes_written=0,
            list_ms=0.0,
            fetch_ms=0.0,
            artifact_retry_count=0,
            transfer_timeout_count=0,
            cancelled=False,
        )
        # When the caller had its first look, not only when the whole download ended:
        # preview_ms once on_preview returned, first_commit_ms once the first file was
        # whole and on_commit returned (the TUI has drawn the data by then).
        began = time.monotonic()

        def timed(key: str, callback: Callable[[dict[str, Any]], None] | None):
            def call(info: dict[str, Any]) -> None:
                if callback is not None:
                    callback(info)
                values.setdefault(key, round((time.monotonic() - began) * 1000, 3))

            return call

        run_uri, run_name = self._experiment_run_uri(job_id)
        shared = _artifact_download.SharedConnection(
            self._open_experiment_artifact_connection,
            transfer_timeout_seconds,
            kept=self._kept_sessions,
            key=self._artifact_session_key(),
        )
        root = Path(output_dir).expanduser()
        stall_cancel = threading.Event()
        # True once output is on disk that a resumed download would keep.
        saved = False
        succeeded = False
        try:
            started = time.monotonic()
            chunks_by_sub_job, warnings_by_sub_job = self._list_gzip_chunks(
                shared, run_uri, run_name, job_id, artifact_name, chunk_pattern, sub_job_ids=wanted
            )
            values["list_ms"] = round((time.monotonic() - started) * 1000, 3)
            # The stall check reads the job status (one REST call, plus a
            # stdout listing of the same sub-jobs for metrics); it runs while
            # chunks are fetched so it adds no time to the download.
            stall_check = None
            if stale_after_seconds is not None:
                stall_check = _artifact_download.Background(
                    functools.partial(
                        self._stale_upload_warnings,
                        shared,
                        run_uri,
                        run_name,
                        job_id,
                        artifact_name,
                        chunk_pattern,
                        dict(chunks_by_sub_job),
                        wanted,
                        stale_after_seconds,
                        stall_cancel,
                        label,
                        check_missing,
                        warn_if_stalled,
                    ),
                    name="cortex-training-stall-check",
                )

            def stale_warnings() -> dict[str, list[str]]:
                if stall_check is None:
                    return {}
                return stall_check.result(self._STALL_CHECK_WAIT_SECONDS, {})

            if wanted is not None and wanted - set(chunks_by_sub_job) and not skip_missing:
                # A named sub-job without chunks is fine only if it has a warning.
                unsaved = set(stale_warnings()) - set(chunks_by_sub_job)
                missing = sorted(wanted - set(chunks_by_sub_job) - unsaved)
                if missing:
                    available = sorted(chunks_by_sub_job)
                    if self._scoped_sub_jobs(job_id, wanted) is not None:
                        # The listing of one sub-job alone found only its chunks: the error names
                        # every sub-job with some, from a listing of the whole job.
                        relisted = time.monotonic()
                        everyone, _ = self._list_gzip_chunks(
                            shared, run_uri, run_name, job_id, artifact_name, chunk_pattern, report_merges=False
                        )
                        values["list_ms"] = round(values["list_ms"] + (time.monotonic() - relisted) * 1000, 3)
                        available = sorted(set(everyone) - set(missing))
                    raise NoChunksError(
                        f"no {progress_label} chunks for sub-job(s) "
                        f"{', '.join(missing)}; sub-jobs with {progress_label}: "
                        f"{', '.join(available) or 'none'}",
                        sub_job_ids=missing,
                        available=available,
                    )
            plans = [
                self._plan_gzip_download(
                    sub_job_id,
                    root / sub_job_id / destination_name,
                    chunks_by_sub_job[sub_job_id],
                    resume=resume,
                )
                for sub_job_id in sorted(chunks_by_sub_job)
                if wanted is None or sub_job_id in wanted
            ]
            # Those named in priority first, in that order; the sort is stable,
            # so the rest stay in id order.
            plans.sort(key=lambda plan: first.get(plan.sub_job_id, len(first)))
            preview = None
            if on_preview is not None and plans and plans[0].sub_job_id in first:
                paths = self._preview_paths(plans[0], chunk_pattern, preview_seconds)
                if paths:
                    preview = (plans[0].sub_job_id, paths, timed("preview_ms", on_preview))
            values["sub_job_count"] = len(plans)
            modes = {
                "append"
                if not plan.promote
                else "partial"
                if plan.known
                else "rebuild"
                if plan.destination.exists()
                else "fresh"
                for plan in plans
            }
            values["resume_mode"] = modes.pop() if len(modes) == 1 else "mixed" if modes else "none"
            results: list[dict[str, Any]] = []
            if not plans:
                self._report_artifact_progress(progress, f"{progress_label}: found 0 chunks\n")
            else:
                started = time.monotonic()
                try:
                    results = self._write_gzip_plans(
                        shared,
                        run_uri,
                        artifact_name,
                        plans,
                        max_workers=max_workers,
                        temporary_prefix=temporary_prefix,
                        stream=stream,
                        label=progress_label,
                        progress=progress,
                        on_chunk=on_chunk,
                        strict=strict,
                        warnings_by_sub_job=warnings_by_sub_job,
                        on_commit=timed("first_commit_ms", on_commit),
                        preview=preview,
                    )
                finally:
                    values["fetch_ms"] = round((time.monotonic() - started) * 1000, 3)
                saved = True
            stale = stale_warnings()
            for result in results:
                messages = stale.get(result["sub_job_id"])
                if messages:
                    result["warnings"] = [*result.get("warnings", []), *messages]
            for sub_job_id, messages in stale.items():
                warnings_by_sub_job.setdefault(sub_job_id, []).extend(messages)
            # Sub-jobs with a warning but no chunks yet still get a result entry.
            unsaved = sorted(set(stale) - set(chunks_by_sub_job))
            results.extend(
                {
                    "sub_job_id": sub_job_id,
                    "filename": destination_name,
                    "saved_path": None,
                    "chunk_count": 0,
                    "first_artifact_uri": None,
                    "last_artifact_uri": None,
                    "warnings": warnings_by_sub_job[sub_job_id],
                }
                for sub_job_id in unsaved
            )
            succeeded = True
            return sorted(results, key=lambda result: result["sub_job_id"])
        except BaseException as exc:
            if isinstance(exc, (DownloadCancelled, KeyboardInterrupt)):
                values["cancelled"] = True
            # An interrupt in the stall-check wait comes after every file is
            # committed; one from the writes carries its own flag.
            saved = saved or getattr(exc, "download_progress_saved", False)
            self._mark_progress_saved(exc, saved)
            raise
        finally:
            # Stop a stall check that is still running before its session goes.
            stall_cancel.set()
            values["artifact_retry_count"] = shared.retry_count
            values["transfer_timeout_count"] = shared.transfer_timeout_count
            try:
                shared.close(keep=succeeded)
            except BaseException as exc:
                # Closing the session can block; Ctrl-C there keeps the flag.
                self._mark_progress_saved(exc, saved)
                raise

    @_track_operation("download_stdout_logs")
    def download_stdout_logs(
        self,
        job_id: str,
        output_dir: str | os.PathLike[str],
        *,
        resume: bool = False,
        max_workers: int | None = None,
        progress: Callable[[str], None] | None = None,
        on_chunk: Callable[[str, int, int, int], None] | None = None,
        sub_job_ids: Iterable[str] | None = None,
        strict: bool = False,
        stale_after_seconds: float | None = 600.0,
        transfer_timeout_seconds: float | None = 300.0,
        preview_seconds: float | None = None,
        on_preview: Callable[[dict[str, Any]], None] | None = None,
    ) -> list[dict[str, Any]]:
        """Save each sub-job's console output to `<output_dir>/<sub_job_id>/stdout.log`.

        Callbacks run on the calling thread. If a callback raises an exception, the download
        stops, keeps the parts it has saved, and re-raises the exception. To cancel a download,
        raise `DownloadCancelled` from a callback. A sub-job named in `sub_job_ids` that has
        nothing to download raises `NoChunksError`, a `ValueError`. Don't run two downloads
        into the same `output_dir` at once.

        Args:
            job_id: The job to download from.
            output_dir: Directory to save files in, one subdirectory per sub-job.
            resume: Download only what isn't already saved in `output_dir`, and continue an
                interrupted download.
            max_workers: How many parts to fetch in parallel. The default is 16.
            progress: Called with status updates. A sub-job's last update ends with a newline.
            on_chunk: Called as `on_chunk(sub_job_id, done, total, bytes)` when a sub-job starts and
                after each part is saved.
            sub_job_ids: Download only these sub-jobs.
            strict: Raise an error for a part that can't be read, instead of skipping it and
                listing it in the result's `skipped_chunks` and `warnings`.
            stale_after_seconds: While the job is running, warn about a sub-job whose newest output
                is older than this many seconds. The call also warns when the job ended moments
                ago, so the last output might still be uploading. `None` turns both warnings
                off. Must be greater than 0 or `None`.
            transfer_timeout_seconds: Abandon and retry a request that's still running after this
                many seconds. `None` turns the limit off.

            preview_seconds: With `on_preview`, save the last `preview_seconds` of output for the
                first sub-job in `sub_job_ids` before the rest.
            on_preview: Called with the preview file's details: `sub_job_id`, `path`, `chunk_count`,
                `first_artifact_uri`, and `last_artifact_uri`. The file at `path` is deleted when
                the call returns.

        Returns:
            A list in sub-job ID order, with one dictionary per sub-job: `sub_job_id`, `filename`,
                `saved_path`, `chunk_count`, `first_artifact_uri`, and `last_artifact_uri`. A sub-job
                with skipped parts also has `skipped_chunks` and `warnings`.

        Raises:
            NoChunksError: If a sub-job named in `sub_job_ids` has nothing saved yet.
            DownloadCancelled: If a callback raises it to cancel the download. The call isn't
                counted as a failure.
            TypeError: If `sub_job_ids` is a single string.
            ValueError: If `max_workers`, `stale_after_seconds`, `transfer_timeout_seconds`, or
                `preview_seconds` is out of range, `preview_seconds` and `on_preview` aren't given
                together, or `sub_job_ids` is empty.
        """
        named = None if sub_job_ids is None or isinstance(sub_job_ids, (str, bytes)) else list(sub_job_ids)
        return self._download_gzip_artifacts(
            job_id,
            output_dir,
            artifact_name="stdout",
            chunk_pattern=_STDOUT_CHUNK_RE,
            destination_name="stdout.log",
            temporary_prefix=".stdout-",
            stream="stdout",
            progress_label="stdout",
            resume=resume,
            max_workers=max_workers,
            progress=progress,
            on_chunk=on_chunk,
            sub_job_ids=sub_job_ids if named is None else named,
            strict=strict,
            stale_after_seconds=stale_after_seconds,
            transfer_timeout_seconds=transfer_timeout_seconds,
            priority=named[:1] if named and on_preview is not None else (),
            preview_seconds=preview_seconds,
            on_preview=on_preview,
        )

    @_track_operation("download_metrics")
    def download_metrics(
        self,
        job_id: str,
        output_dir: str | os.PathLike[str],
        *,
        resume: bool = False,
        max_workers: int | None = None,
        progress: Callable[[str], None] | None = None,
        on_chunk: Callable[[str, int, int, int], None] | None = None,
        sub_job_ids: Iterable[str] | None = None,
        strict: bool = False,
        stale_after_seconds: float | None = 600.0,
        transfer_timeout_seconds: float | None = 300.0,
        priority: Iterable[str] = (),
        on_commit: Callable[[dict[str, Any]], None] | None = None,
        preview_seconds: float | None = None,
        on_preview: Callable[[dict[str, Any]], None] | None = None,
    ) -> list[dict[str, Any]]:
        """Save each sub-job's GPU metrics to `<output_dir>/<sub_job_id>/gpu.jsonl`.

        It takes the same options as `download_stdout_logs`, plus `priority` and `on_commit`.
        While the job is running, a sub-job that has console output but no metrics yet gets a
        result entry with no saved file and a warning. A sub-job named in `sub_job_ids` that
        has nothing to download raises `NoChunksError`, a `ValueError`.

        Args:
            job_id: The job to download from.
            output_dir: Directory to save files in, one subdirectory per sub-job.
            resume: Download only what isn't already saved in `output_dir`, and continue an
                interrupted download.
            max_workers: How many parts to fetch in parallel. The default is 16.
            progress: Called with status updates. A sub-job's last update ends with a newline.
            on_chunk: Called as `on_chunk(sub_job_id, done, total, bytes)` when a sub-job starts and
                after each part is saved.
            sub_job_ids: Download only these sub-jobs.
            strict: Raise an error for a part that can't be read, instead of skipping it and
                listing it in the result's `skipped_chunks` and `warnings`.
            stale_after_seconds: While the job is running, warn about a sub-job whose newest metrics
                are older than this many seconds. The call also warns when the job ended moments
                ago, so the last metrics might still be uploading, and about a sub-job that has
                console output but no metrics. `None` turns all of these warnings off. Must be
                greater than 0 or `None`.
            transfer_timeout_seconds: Abandon and retry a request that's still running after this
                many seconds. `None` turns the limit off.
            priority: Sub-jobs to download first, in this order. The rest follow in ID order, and
                the result is always in ID order.
            on_commit: Called with a copy of each sub-job's result entry once its file is saved.
            preview_seconds: With `on_preview`, save the last `preview_seconds` of output for the
                first sub-job in `priority` before the rest.
            on_preview: Called with the preview file's details: `sub_job_id`, `path`, `chunk_count`,
                `first_artifact_uri`, and `last_artifact_uri`. The file at `path` is deleted when
                the call returns.

        Returns:
            A list in sub-job ID order, with one dictionary per sub-job: `sub_job_id`, `filename`,
                `saved_path`, `chunk_count`, `first_artifact_uri`, and `last_artifact_uri`. A sub-job
                with skipped parts also has `skipped_chunks` and `warnings`.

        Raises:
            NoChunksError: If a sub-job named in `sub_job_ids` has nothing saved yet.
            DownloadCancelled: If a callback raises it to cancel the download. The call isn't
                counted as a failure.
            TypeError: If `sub_job_ids` or `priority` is a single string.
            ValueError: If `max_workers`, `stale_after_seconds`, `transfer_timeout_seconds`, or
                `preview_seconds` is out of range, `preview_seconds` and `on_preview` aren't given
                together, or `sub_job_ids` is empty.
        """
        return self._download_gzip_artifacts(
            job_id,
            output_dir,
            artifact_name="metrics",
            chunk_pattern=_GPU_METRICS_CHUNK_RE,
            destination_name="gpu.jsonl",
            temporary_prefix=".gpu-metrics-",
            stream="metrics",
            progress_label="metrics",
            resume=resume,
            max_workers=max_workers,
            progress=progress,
            on_chunk=on_chunk,
            sub_job_ids=sub_job_ids,
            strict=strict,
            stale_after_seconds=stale_after_seconds,
            transfer_timeout_seconds=transfer_timeout_seconds,
            priority=priority,
            on_commit=on_commit,
            preview_seconds=preview_seconds,
            on_preview=on_preview,
        )

    @_track_operation("download_training_metrics")
    def download_training_metrics(
        self,
        job_id: str,
        output_dir: str | os.PathLike[str],
        *,
        resume: bool = False,
        max_workers: int | None = None,
        progress: Callable[[str], None] | None = None,
        on_chunk: Callable[[str, int, int, int], None] | None = None,
        sub_job_ids: Iterable[str] | None = None,
        strict: bool = False,
        stale_after_seconds: float | None = 600.0,
        transfer_timeout_seconds: float | None = 300.0,
        priority: Iterable[str] = (),
        on_commit: Callable[[dict[str, Any]], None] | None = None,
    ) -> list[dict[str, Any]]:
        """Save each training sub-job's training metrics to `<output_dir>/<sub_job_id>/training.jsonl`.

        The training metrics are the values that `forward_backward` and `step` return. The call
        takes the same options as `download_metrics`, and both can write to the same
        `output_dir`. Sub-jobs without training metrics, such as sampling sub-jobs, are left out
        of the result without a warning, and a sub-job you name in `sub_job_ids` that has none is
        left out instead of raising an error.

        Args:
            job_id: The job to download from.
            output_dir: Directory to save files in, one subdirectory per sub-job.
            resume: Download only what isn't already saved in `output_dir`, and continue an
                interrupted download.
            max_workers: How many parts to fetch in parallel. The default is 16.
            progress: Called with status updates. A sub-job's last update ends with a newline.
            on_chunk: Called as `on_chunk(sub_job_id, done, total, bytes)` when a sub-job starts and
                after each part is saved.
            sub_job_ids: Download only these sub-jobs.
            strict: Raise an error for a part that can't be read, instead of skipping it and
                listing it in the result's `skipped_chunks` and `warnings`.
            stale_after_seconds: This download never warns about stalled uploads. It warns only when
                the job ended moments ago, so the last rows might still be uploading, and `None`
                turns that warning off. Must be greater than 0 or `None`.
            transfer_timeout_seconds: Abandon and retry a request that's still running after this
                many seconds. `None` turns the limit off.
            priority: Sub-jobs to download first, in this order. The rest follow in ID order, and
                the result is always in ID order.
            on_commit: Called with a copy of each sub-job's result entry once its file is saved.

        Returns:
            A list in sub-job ID order, with one dictionary per sub-job: `sub_job_id`, `filename`,
                `saved_path`, `chunk_count`, `first_artifact_uri`, and `last_artifact_uri`. A sub-job
                with skipped parts also has `skipped_chunks` and `warnings`.

        Raises:
            DownloadCancelled: If a callback raises it to cancel the download. The call isn't
                counted as a failure.
            TypeError: If `sub_job_ids` or `priority` is a single string.
            ValueError: If `max_workers`, `stale_after_seconds`, or `transfer_timeout_seconds` is
                out of range, or `sub_job_ids` is empty.
        """
        return self._download_gzip_artifacts(
            job_id,
            output_dir,
            artifact_name="metrics",
            chunk_pattern=_TRAINING_METRICS_CHUNK_RE,
            destination_name="training.jsonl",
            temporary_prefix=".training-metrics-",
            stream="training-metrics",
            progress_label="training metrics",
            label="training metrics",
            check_missing=False,
            # Rows are written only when the job is asked for /fwd-bwd or /step, so an
            # idle session or a long rollout between steps is not a stall.
            warn_if_stalled=False,
            # Only training sub-jobs write them: naming a sampling sub-job is not an error.
            skip_missing=True,
            resume=resume,
            max_workers=max_workers,
            progress=progress,
            on_chunk=on_chunk,
            sub_job_ids=sub_job_ids,
            strict=strict,
            stale_after_seconds=stale_after_seconds,
            transfer_timeout_seconds=transfer_timeout_seconds,
            priority=priority,
            on_commit=on_commit,
        )

    @staticmethod
    def _save_deployment_artifact(
        source: Path | None, destination: Path, content: str | None = None
    ) -> None:
        """Move (or write) one downloaded artifact into place, readable only by the owner."""
        if content is not None:
            destination.write_text(content, encoding="utf-8")
        else:
            os.replace(source, destination)
        # Downloads arrive with mixed modes (connector GET vs. local write);
        # logs and metrics can carry prompts, so keep every file private.
        os.chmod(destination, 0o600)

    @_model_deployment_operation
    def download_model_deployment_logs(
        self,
        deployment_id: str,
        output_dir: str | os.PathLike[str],
        *,
        log_type: str = "execution",
    ) -> dict[str, Any]:
        """Download a deployment's logs into `output_dir`.

        Use these logs to find out why a deployment `FAILED`.

        Args:
            deployment_id: The deployment ID, in the form `sf-ct-<UUID>`.
            output_dir: Directory to save the log files in. It's created if it doesn't exist.
            log_type: `"execution"` (the default) or `"stdout"`.

        Returns:
            A dictionary `{"deployment": ..., "logs": [...]}`. `logs` lists each saved file's
                `filename` and `saved_path`, plus `chunk_count` for `"stdout"`.

        Raises:
            ValueError: If `log_type` isn't `"execution"` or `"stdout"`, `deployment_id` isn't an
                `sf-ct-<UUID>` ID with a lowercase UUID, or it isn't a model deployment.
            RuntimeError: If a request fails. The message keeps the service's error code and
                message.
        """
        if log_type not in {"execution", "stdout"}:
            raise ValueError("log_type must be either 'execution' or 'stdout'")
        job_id = _job_id_from_deployment_id(deployment_id)
        # Refuse IDs whose backing job is not a model deployment.
        self._get_model_deployment_job(job_id)
        root = Path(output_dir).expanduser()
        root.mkdir(parents=True, exist_ok=True)
        # Files are flattened into root by name alone. That is safe only because
        # a deployment has exactly one sub-job (``_model_deployment_sub_job``);
        # add name checks if that ever changes.
        if log_type == "execution":
            logs = self.fetch_execution_logs(job_id)
            results: list[dict[str, Any]] = []
            for log in logs:
                filename = log["filename"]
                destination = root / filename
                self._save_deployment_artifact(
                    None, destination, content=str(log.get("content", ""))
                )
                results.append({"filename": filename, "saved_path": str(destination)})
            return {OUT_DEPLOYMENT: deployment_id, OUT_LOGS: results}

        with tempfile.TemporaryDirectory(
            prefix=".cortex-training-deployment-stdout-", dir=root
        ) as temp:
            logs = self.download_stdout_logs(job_id, temp)
            results = []
            for log in logs:
                filename = log["filename"]
                source = Path(str(log.get("saved_path", "")))
                if not source.is_file():
                    raise RuntimeError("model deployment stdout download is missing")
                destination = root / filename
                self._save_deployment_artifact(source, destination)
                results.append(
                    {
                        "filename": filename,
                        "saved_path": str(destination),
                        "chunk_count": int(log.get("chunk_count", 0)),
                    }
                )
            return {OUT_DEPLOYMENT: deployment_id, OUT_LOGS: results}

    @_model_deployment_operation
    def download_model_deployment_metrics(
        self, deployment_id: str, output_dir: str | os.PathLike[str]
    ) -> dict[str, Any]:
        """Download a deployment's metrics into `output_dir`.

        Args:
            deployment_id: The deployment ID, in the form `sf-ct-<UUID>`.
            output_dir: Directory to save the metrics files in. It's created if it doesn't exist.

        Returns:
            A dictionary `{"deployment": ..., "metrics": [...]}`. `metrics` lists each saved
                file's `filename`, `saved_path`, and `chunk_count`.

        Raises:
            ValueError: If `deployment_id` isn't an `sf-ct-<UUID>` ID with a lowercase UUID, or
                it isn't a model deployment.
            RuntimeError: If a request fails, or if the deployment has console output but no GPU
                metrics yet, so there's no metrics file to save. A request error message keeps the
                service's error code and message.
        """
        job_id = _job_id_from_deployment_id(deployment_id)
        # Refuse IDs whose backing job is not a model deployment.
        self._get_model_deployment_job(job_id)
        root = Path(output_dir).expanduser()
        root.mkdir(parents=True, exist_ok=True)
        # Flattened by name alone; see download_model_deployment_logs.
        with tempfile.TemporaryDirectory(
            prefix=".cortex-training-deployment-metrics-", dir=root
        ) as temp:
            metrics = self.download_metrics(job_id, temp)
            results: list[dict[str, Any]] = []
            for metric in metrics:
                filename = metric["filename"]
                source = Path(str(metric.get("saved_path", "")))
                if not source.is_file():
                    raise RuntimeError("model deployment metrics download is missing")
                destination = root / filename
                self._save_deployment_artifact(source, destination)
                results.append(
                    {
                        "filename": filename,
                        "saved_path": str(destination),
                        "chunk_count": int(metric.get("chunk_count", 0)),
                    }
                )
            return {OUT_DEPLOYMENT: deployment_id, OUT_METRICS: results}

    # ─── Data-plane async operations ─────────────────────────────────────

    # Maximum payload size for forward-backward requests.
    # Payloads beyond this limit will fail fast with a message.
    _MAX_FWD_BWD_BYTES = 60 * 1024 * 1024  # 60 MB

    # Maximum payload size for generate / generate_stream request bodies.
    # The encoded frame must stay under this cap; generate splits an oversized
    # frame into request chunks, while generate_stream fails fast client-side
    # with a clear message.
    _MAX_GENERATE_BYTES = 60 * 1024 * 1024  # 60 MB

    def _build_generate_frame(
        self,
        op: str,
        job_id: str,
        prompts,
        sampling_params,
        routing_key,
        strict,
        sub_job_id: str | None = None,
    ) -> bytes:
        """Encode a generate request body, for both the unary and stream calls.

        The two calls take the same logical fields and the server reads them
        from the same request model, so any difference in how they encode is a
        bug waiting to happen -- and was one: ``generate_stream`` built its
        body with ``json.dumps`` long after ``generate`` had moved token ids
        into the frame's tensor section, so streaming callers silently kept
        paying the JSON encoding for every token.

        ``op`` only names the caller in the length-check error message.

        Returns:
            The encoded frame.
        """
        self._check_prompt_lengths(op, job_id, prompts, sub_job_id)
        # Packed after validation so the check above still reads plain lists,
        # and so a rejected prompt is never converted for nothing.
        payload: dict = {"prompts": _pack_token_prompts(prompts)}
        if sampling_params is not None:
            payload["sampling_params"] = sampling_params
        if routing_key is not None:
            payload["routing_key"] = routing_key
        if strict is not None:
            payload["strict"] = strict
        return wire.dumps(
            payload,
            metadata={"response_options": {"format": "dssst1", "delivery": "chunked"}},
        )

    def _check_generate_payload(self, op: str, body: bytes) -> None:
        if len(body) > self._MAX_GENERATE_BYTES:
            size_mb = len(body) / (1024 * 1024)
            raise ValueError(
                f"{op} payload is {size_mb:.1f} MB, which exceeds the "
                "maximum allowed size of "
                f"{self._MAX_GENERATE_BYTES / (1024 * 1024):.0f} MB. "
                "Reduce the number of prompts or shorten each prompt to "
                "bring the serialized request under the limit."
            )

    def _resolve_sampling_max_seq_len(self, job_id: str, sub_job_id: str | None = None) -> int | None:
        """Return a sampling sub-job's ``max_seq_len``, or ``None`` if unknown.

        The value is read from the sub-job's ``inference_config`` (the same number
        the backend launches vLLM with as ``max_model_len``) and cached per
        ``(job_id, sub_job_id)``. A successful lookup — including a definitive
        "no sampling sub-job" miss — is cached; a transient ``get_job`` failure is
        not, so a later call retries rather than disabling validation permanently.

        ``sub_job_id`` selects one sub-job. Without it, the value is only resolved
        when the job has exactly one sampling sub-job: guessing between several
        risks rejecting a prompt the chosen zone would have accepted, so ``None``
        (validation skipped) is returned instead and the server decides.

        Only ``job_type == "sampling"`` sub-jobs are considered. ``log_prob``
        sub-jobs also carry an ``inference_config``, and its window has no bearing
        on where a generate request runs.
        """
        cache_key = (job_id, sub_job_id)
        if cache_key in self._sampling_max_seq_len:
            return self._sampling_max_seq_len[cache_key]
        try:
            job = self.get_job(job_id)
        except Exception:
            # Don't let a transient lookup failure break generate, and don't
            # cache the miss — the real request will surface any hard error.
            return None

        def _window(sub: dict) -> int | None:
            cfg = sub.get("inference_config")
            if not isinstance(cfg, dict):
                return None
            raw = cfg.get("max_seq_len")
            # Proto numbers can arrive as floats (e.g. 2048.0); coerce to int.
            if isinstance(raw, (int, float)) and raw > 0:
                return int(raw)
            return None

        # A sub-job record flattens its config into the record, so job_type sits at
        # the top level. The REST schema accepts it case-insensitively, so normalise.
        sampling = [
            sub
            for sub in (job.get("sub_jobs", []) or [])
            if isinstance(sub, dict) and str(sub.get("job_type", "")).lower() == JobType.SAMPLING.value
        ]
        max_seq_len: int | None = None
        if sub_job_id is not None:
            for sub in sampling:
                if sub.get("sub_job_id") == sub_job_id:
                    max_seq_len = _window(sub)
                    break
        elif len(sampling) == 1:
            max_seq_len = _window(sampling[0])
        self._sampling_max_seq_len[cache_key] = max_seq_len
        return max_seq_len

    def _check_prompt_lengths(
        self,
        op: str,
        job_id: str,
        prompts,
        sub_job_id: str | None = None,
    ) -> None:
        """Fail fast when a pre-tokenized prompt cannot fit the sampling window.

        Mirrors vLLM's decoder-prompt check (``vllm/v1/engine/input_processor``):
        a generation prompt must be strictly shorter than ``max_model_len`` so
        at least one output token fits, i.e. it is rejected when
        ``len(prompt_token_ids) >= max_seq_len``. Only pre-tokenized prompts
        are validated here, since their token count is exact; string prompts
        would require replicating the server tokenizer and are left to fail
        server-side.

        Tensors count as pre-tokenized. They are a supported wire shape for
        token ids, and matching on ``list`` alone let one through unchecked --
        silently trading a clear client-side error for vLLM's much later
        ``maximum model length`` failure.

        A `ModelInput` counts its text tokens plus each media chunk's `expected_tokens`. A media
        chunk without `expected_tokens` adds nothing, so the count is a lower bound and only
        rejects a prompt that is too long whatever its media expands to.

        Raises:
            ValueError: If a pre-tokenized prompt or a `ModelInput` is too long for the sampling
                window.
        """
        torch = _load_torch()

        def _pretokenized(p) -> bool:
            return isinstance(p, (list, ModelInput)) or torch.is_tensor(p)

        # ``prompts`` is either one prompt or a batch of them. Iterating one
        # prompt yields its tokens, which the loop below would then read as
        # prompts: a flat ``list[int]`` lands on ``int``, which is not
        # pre-tokenized, so the whole check is skipped; a bare tensor lands on
        # 0-d scalars, which are tensors, so the check proceeds and ``len()``
        # raises on them. Wrapping first means one prompt is checked as one
        # prompt in either shape, and reads the argument the same way
        # ``_pack_token_prompts`` does.
        if torch.is_tensor(prompts) or isinstance(prompts, ModelInput) or (
            isinstance(prompts, list) and prompts and _is_token_id(prompts[0])
        ):
            prompts = [prompts]

        if not any(_pretokenized(p) for p in prompts):
            return
        max_seq_len = self._resolve_sampling_max_seq_len(job_id, sub_job_id)
        if max_seq_len is None:
            return
        for i, prompt in enumerate(prompts):
            if not _pretokenized(prompt):
                continue
            if isinstance(prompt, ModelInput):
                n, exact = _model_input_min_length(prompt)
                if n >= max_seq_len:
                    qualifier = "" if exact else "at least "
                    raise ValueError(
                        f"{op} prompt at index {i} occupies {qualifier}{n} positions "
                        "(text tokens plus each media chunk's expected_tokens), which "
                        f"does not fit the sampling job's max_seq_len of {max_seq_len}: "
                        "a prompt must be shorter than max_seq_len to leave room for at "
                        "least one generated token. Shorten the text, send fewer or "
                        "smaller media, or recreate the job with a larger max_seq_len."
                    )
                continue
            n = len(prompt)
            if n >= max_seq_len:
                raise ValueError(
                    f"{op} prompt at index {i} has {n} tokens, which does not "
                    f"fit the sampling job's max_seq_len of {max_seq_len}: a "
                    "prompt must be shorter than max_seq_len to leave room for "
                    "at least one generated token (vLLM rejects "
                    "len(prompt) >= max_model_len). Shorten the prompt to at "
                    f"most {max_seq_len - 1} tokens, or recreate the job with a "
                    "larger max_seq_len."
                )

    def _post_octet_request_chunks(
        self,
        *,
        job_id: str,
        path_suffix: str,
        operation: str,
        frame: bytes,
        max_bytes: int,
        force_chunk: bool = False,
        allow_group_restart: bool = False,
        debug_context: dict[str, Any] | None = None,
        sub_job_id: str | None = None,
        final_params: dict[str, Any] | None = None,
        final_read_timeout: float | None = None,
        final_retry_on: Callable[[BaseException], bool] | None = None,
        upload: _UploadPolicy | None = None,
    ) -> dict:
        # Chunks are built one at a time as they are sent: the plan holds only the
        # original frame, and each chunk's bytes are deterministic, so a resend
        # (or the one replay from chunk 0) carries exactly the same bytes.
        plan = wire.ByteChunkPlan(
            frame,
            kind="request",
            operation=operation,
            max_bytes=max_bytes,
            force_chunk=force_chunk,
        )
        chunk_group_id = plan.chunk_group_id
        total = plan.total_chunks
        upload = upload or _UploadPolicy()
        group_restarts = 0
        idx = 0
        final_body: dict | None = None
        while idx < total:
            chunk = plan.chunk(idx)
            retry_on: Callable[[BaseException], bool] = (
                _is_chunk_post_transient if allow_group_restart else _is_transient
            )
            # Earlier chunks are only staged; the last POST creates the request
            # and is the one that waits.
            final_kwargs: dict[str, Any] = dict(_sub_job_id_params(sub_job_id))
            if upload.min_upload_bytes_per_s is not None and idx < total - 1:
                connect, read = self.request_timeout
                final_kwargs["timeout"] = (connect, max(read, len(chunk) / upload.min_upload_bytes_per_s))
            if upload.chunk_retries is not None:
                final_kwargs["max_retries"] = upload.chunk_retries
            if idx == total - 1:
                if final_params:
                    final_kwargs["params"] = {**final_kwargs.get("params", {}), **final_params}
                if final_read_timeout is not None:
                    final_kwargs["timeout"] = (self.request_timeout[0], final_read_timeout)
                if final_retry_on is not None:
                    retry_on = final_retry_on
            try:
                resp = self._send(
                    "POST",
                    f"{self._prefix}/{job_id}/{path_suffix}",
                    data=chunk,
                    headers={"Content-Type": "application/octet-stream"},
                    retry_on=retry_on,
                    debug_context=debug_context,
                    **final_kwargs,
                )
            except requests.exceptions.HTTPError as exc:
                detail = _chunk_group_error_detail(exc.response)
                if detail is None:
                    raise
                code = detail.get("code")
                if allow_group_restart and code == _CHUNK_GROUP_RESTART_REQUIRED and group_restarts < 1:
                    group_restarts += 1
                    idx = 0
                    final_body = None
                    logger.warning(
                        "%s chunk group %s lost server state; replaying once from chunk 0",
                        operation,
                        chunk_group_id,
                    )
                    continue
                error_type = (
                    ChunkGroupRestartError if code == _CHUNK_GROUP_RESTART_REQUIRED else ChunkGroupConflictError
                )
                raise error_type(
                    str(detail.get("message") or code),
                    response=exc.response,
                    detail=detail,
                ) from exc

            body = resp.json()
            if idx < total - 1:
                if isinstance(body, dict) and body.get("request_id"):
                    raise RuntimeError(f"{operation} chunk {idx} unexpectedly returned request_id")
            else:
                final_body = body
            idx += 1
        if final_body is None:
            raise RuntimeError(f"{operation} produced no request body")
        return final_body

    @_track_operation("forward_backward")
    def forward_backward(self, job_id: str, data: bytes, *, accumulate: bool | None = None) -> str:
        """Submit a forward and backward pass, and return its request ID.

        Poll for the result with `poll_request`.

        Args:
            job_id: The job whose training sub-job runs the pass.
            data: The batch to train on, as bytes. Build it with `build_forward_backward_payload`
                or `serialize_forward_backward_args`.
            accumulate: `True` keeps the job's gradient accumulation open, so the next pass adds
                to these gradients before one `step`. If you omit it, the request is sent as
                before. See `forward_backward_accumulated`.

        Returns:
            The request ID.

        Raises:
            ChunkGroupError: If the service rejects the batch, which the client sends in several
                parts when it's large. The error is a `ChunkGroupRestartError` or a
                `ChunkGroupConflictError`.
            ValueError: If `accumulate` isn't a bool.
            WireError: If `accumulate` is given and `data` isn't a payload whose top level is a
                dictionary.
        """
        if accumulate is not None:
            if not isinstance(accumulate, bool):
                raise ValueError(f"accumulate must be a bool, got {accumulate!r}")
            data = wire.with_top_level_value(data, "accumulate", accumulate)
        self._fwd_bwd_send_count += 1
        call = self._fwd_bwd_send_count
        debug_context = {
            "phase": "submit",
            "call": call,
            "job_id": job_id,
            "payload_bytes": len(data),
        }
        debug_label = self._debug_context_label(debug_context)
        logger.debug("%s payload total bytes: %d", debug_label, len(data))
        body = self._post_octet_request_chunks(
            job_id=job_id,
            path_suffix="forward-backward",
            operation="fwd-bwd",
            frame=data,
            max_bytes=self._fwd_bwd_upload.chunk_bytes or self._MAX_FWD_BWD_BYTES,
            force_chunk=True,
            allow_group_restart=True,
            debug_context=debug_context,
            upload=self._fwd_bwd_upload,
        )
        request_id = body["request_id"]
        self._remember_training_log_op(request_id, job_id, _training_log.OP_FWD_BWD)
        request_debug_context = {
            "phase": "poll",
            "call": call,
            "job_id": job_id,
            "request_id": request_id,
            "payload_bytes": len(data),
        }
        self._fwd_bwd_request_debug[request_id] = request_debug_context
        logger.debug(
            "%s submitted request_id=%s body=%s",
            debug_label,
            request_id,
            self._debug_json_summary(body),
        )
        return request_id

    def forward_backward_accumulated(
        self,
        job_id: str,
        kwargs: dict[str, Any],
        *,
        max_items: int | None = None,
        max_bytes: int | None = None,
        grad_accumulation_normalization: str | None = None,
        learning_rate: float | None = None,
        media_processing: dict[str, Any] | None = None,
    ) -> list[str]:
        """Train on one batch in several smaller passes, then submit one optimizer step.

        The rows are split in order into passes of at most `max_items` rows whose payload is at
        most `max_bytes` bytes, with as many rows in each as fit. Every pass but the last is
        submitted with `forward_backward(..., accumulate=True)` and the last one without it, so
        their gradients add up; then one `step` is submitted with `learning_rate` and
        `grad_accumulation_normalization`. The call doesn't wait for results: poll each request
        ID with `poll_request`.

        Args:
            job_id: The job whose training sub-job runs the passes.
            kwargs: The batch's keyword arguments, such as `input_ids` and `labels`: tensors that
                share the batch's first dimension. A tensor without dimensions goes to every pass.
            max_items: Most rows in one pass. If you omit it, only `max_bytes` limits a pass.
            max_bytes: Most bytes in one pass's payload. If you omit it, only `max_items` limits
                a pass.
            grad_accumulation_normalization: Passed to `step`: `"num_loss_tokens"`,
                `"num_sequences"`, or `"none"`. If you omit it, the service's default applies.
            learning_rate: Passed to `step`.
            media_processing: Passed to `serialize_forward_backward_args` for every pass.

        Returns:
            The passes' request IDs in order, followed by the step's request ID.

        Raises:
            ValueError: If a limit isn't a positive integer, the tensors don't share a first
                dimension, one row is larger than `max_bytes`, or
                `grad_accumulation_normalization` isn't one of the values above.
        """
        _check_grad_accumulation_normalization(grad_accumulation_normalization)
        frames = _split_forward_backward_kwargs(
            kwargs, max_items=max_items, max_bytes=max_bytes, media_processing=media_processing
        )
        request_ids = [
            self.forward_backward(job_id, frame, accumulate=True if idx < len(frames) - 1 else None)
            for idx, frame in enumerate(frames)
        ]
        request_ids.append(
            self.step(
                job_id,
                learning_rate=learning_rate,
                grad_accumulation_normalization=grad_accumulation_normalization,
            )
        )
        return request_ids

    @overload
    def generate(
        self,
        job_id: str,
        prompts: list[str | list[int] | ModelInput] | ModelInput,
        sampling_params: dict | list[dict | None] | None = None,
        routing_key: str | list[str | None] | None = None,
        strict: bool | None = None,
        sub_job_id: str | None = None,
        wait_seconds: None = None,
    ) -> str: ...

    @overload
    def generate(
        self,
        job_id: str,
        prompts: list[str | list[int] | ModelInput] | ModelInput,
        sampling_params: dict | list[dict | None] | None = None,
        routing_key: str | list[str | None] | None = None,
        strict: bool | None = None,
        sub_job_id: str | None = None,
        *,
        wait_seconds: int,
    ) -> GenerateHandle: ...

    @overload
    def generate(
        self,
        job_id: str,
        prompts: list[str | list[int] | ModelInput] | ModelInput,
        sampling_params: dict | list[dict | None] | None = None,
        routing_key: str | list[str | None] | None = None,
        strict: bool | None = None,
        sub_job_id: str | None = None,
        wait_seconds: int | None = None,
    ) -> str | GenerateHandle: ...

    @_track_operation("generate")
    def generate(
        self,
        job_id: str,
        prompts: list[str | list[int] | ModelInput] | ModelInput,
        sampling_params: dict | list[dict | None] | None = None,
        routing_key: str | list[str | None] | None = None,
        strict: bool | None = None,
        sub_job_id: str | None = None,
        wait_seconds: int | None = None,
    ) -> str | GenerateHandle:
        """Submit a generate request to a sampling sub-job.

        Without `wait_seconds`, the call returns the request ID. Poll for the result with
        `poll_request`. With `wait_seconds`, the call returns a `GenerateHandle`: the server holds
        the request for up to that many seconds and replies with the result if the generation
        finishes in time. If the generation fails or is canceled during the wait, the call raises
        the error that `poll_request` raises. Large requests are split across several HTTP
        requests automatically.

        A prompt given as a list of token IDs is checked against the sampling sub-job's
        `max_seq_len` before the request is sent, and raises `ValueError` if it has `max_seq_len`
        tokens or more. The client doesn't check string prompts: an over-long string prompt fails on
        the server with a `maximum model length` error.

        A `ModelInput` prompt (text and media chunks, see `cortex_training.model_input`) counts
        its text tokens plus each media chunk's `expected_tokens`, so only a prompt too long
        whatever its media expands to is refused here. `expected_tokens` is not sent: the service
        expands each item itself. It refuses video `fps` today with 400 `unsupported_prompt_shape`,
        and media altogether where media is turned off. Media bytes travel in the frame's tensor
        section as `uint8`.

        Args:
            job_id: The job that owns the sampling sub-job.
            prompts: Prompts, each a string, a list of token IDs or a `ModelInput`. A flat list of
                integers is read as one prompt. For several pre-tokenized prompts, use a nested list
                such as `[[1, 2, 3], [4, 5]]`.
            sampling_params: One dictionary for every prompt, or a list of dictionaries or `None`
                values aligned with `prompts`.
            routing_key: A key that keeps related prompts on the same replica: one string, or a list
                of strings or `None` values aligned with `prompts`.
            strict: Whether `routing_key` affinity is strict.
            sub_job_id: The sampling sub-job that runs the request, for example
                `"{job_id}:sampling:1"`. Get the IDs from the `sub_jobs` field that `get_job`
                returns. If you omit it and the job has more than one sampling sub-job, the request
                is rejected with a list of valid IDs.
            wait_seconds: How many whole seconds, 0 or more, the server can hold the request before
                it replies. The server limits the wait to 40 seconds. If the server doesn't wait,
                it replies right away and you poll for the result. If you omit it, the call returns
                without waiting.

        Returns:
            The request ID, or a `GenerateHandle` when you pass `wait_seconds`.

        Raises:
            ValueError: If a token-ID prompt is too long, or `wait_seconds` isn't a whole number
                of seconds that's 0 or more.
            RuntimeError: If you pass `wait_seconds` and the generation fails or is canceled
                during the wait.
            ChunkGroupError: If the service rejects the request, which the client sends in several
                parts when it's large. The error is a `ChunkGroupRestartError` or a
                `ChunkGroupConflictError`.
        """
        if wait_seconds is not None and (
            isinstance(wait_seconds, bool)
            or not isinstance(wait_seconds, int)
            or wait_seconds < 0
        ):
            raise ValueError(f"wait_seconds must be a non-negative integer; got {wait_seconds!r}")
        body = self._build_generate_frame(
            "generate", job_id, prompts, sampling_params, routing_key, strict, sub_job_id
        )
        wait_kwargs: dict[str, Any] = {}
        if wait_seconds:
            wait_kwargs = {
                "final_params": {"wait_seconds": wait_seconds},
                # The caller's read timeout counts from the end of the wait.
                "final_read_timeout": self.request_timeout[1] + wait_seconds,
                "final_retry_on": _is_waiting_generate_retryable,
            }
        response = self._post_octet_request_chunks(
            job_id=job_id,
            path_suffix="generate",
            operation="generate",
            frame=body,
            max_bytes=self._MAX_GENERATE_BYTES,
            sub_job_id=sub_job_id,
            **wait_kwargs,
        )
        request_id = response["request_id"]
        self._generate_request_ids.add(request_id)
        if wait_seconds is None:
            return request_id
        result = self._waited_generate_result(request_id, response) if wait_seconds else None
        return GenerateHandle(request_id=request_id, result=result)

    def _waited_generate_result(self, request_id: str, response: dict) -> dict | None:
        """Decode a waited generate reply; ``None`` if it holds no complete result yet."""
        state = self._normalize_request_status(str(response.get("status") or ""))
        if state in _FAILED_REQUEST_STATES:
            self._finished_request_result(request_id, response, state, [], None)  # raises
        next_cursor = response.get("next_cursor")
        if state not in _SUCCEEDED_REQUEST_STATES or (isinstance(next_cursor, str) and next_cursor):
            return None
        try:
            status = self._decode_stream_result_events(response)
            chunks = [self._decode_result_chunk_event(event) for event in status.get("events") or []]
            return self._finished_request_result(
                request_id, status, state, [chunk for chunk in chunks if chunk is not None], None
            )
        # Catch everything: the request is already submitted, so losing its id to an
        # unexpected decode error is worse than a poll that raises the real one.
        except Exception:
            logger.warning("waited generate %s reply not decodable; caller polls", request_id, exc_info=True)
            # Needed: a success that already decoded has discarded the id (in
            # _normalize_generate_result_if_needed) before a later step raised.
            self._generate_request_ids.add(request_id)
            return None

    @_track_operation("generate_stream")
    def generate_stream(
        self,
        job_id: str,
        prompts: list[str | list[int] | ModelInput] | ModelInput,
        sampling_params: dict | list[dict | None] | None = None,
        routing_key: str | list[str | None] | None = None,
        strict: bool | None = None,
        sub_job_id: str | None = None,
    ) -> dict:
        """Start a streaming generate request, and return the server's response.

        The request is sent in one HTTP request, so it must fit under 60 MiB. Prompts are checked
        as `generate` checks them. Read progress with `get_request_status` and the returned
        `request_id`. Cancel with `cancel_request`.

        The streaming route takes no chunked prompt, so a text-only
        :class:`~cortex_training.model_input.ModelInput` is sent as its token IDs, and one with
        media chunks raises `ValueError` before anything is sent; send those to :meth:`generate`.

        Args:
            job_id: The job that owns the sampling sub-job.
            prompts: Prompts, each a string, a list of token IDs or a text-only `ModelInput`.
            sampling_params: One dictionary for every prompt, or a list of dictionaries or `None`
                values aligned with `prompts`.
            routing_key: A key that keeps related prompts on the same replica: one string, or a list
                of strings or `None` values aligned with `prompts`.
            strict: Whether `routing_key` affinity is strict.
            sub_job_id: The sampling sub-job that runs the request, as for `generate`.

        Returns:
            The server's response, a dictionary that includes the `request_id`.

        Raises:
            ValueError: If a `ModelInput` prompt has media chunks.
        """
        body = self._build_generate_frame(
            "generate_stream",
            job_id,
            _stream_prompts(prompts),
            sampling_params,
            routing_key,
            strict,
            sub_job_id,
        )
        self._check_generate_payload("generate_stream", body)
        resp = self._send(
            "POST",
            f"{self._prefix}/{job_id}/generate-stream",
            data=body,
            headers={"Content-Type": "application/octet-stream"},
            **_sub_job_id_params(sub_job_id),
        )
        return resp.json()

    @_track_operation("step")
    def step(
        self,
        job_id: str,
        learning_rate: float | None = None,
        grad_accumulation_normalization: str | None = None,
    ) -> str:
        """Submit an optimizer step, and return its request ID.

        Poll for the result with `poll_request`.

        Args:
            job_id: The job whose training sub-job takes the step.
            learning_rate: The learning rate for this step. If you omit it, the job's optimizer
                setting applies.
            grad_accumulation_normalization: How gradients accumulated over several
                `forward_backward` calls are scaled before the step: `"num_loss_tokens"`,
                `"num_sequences"`, or `"none"`. If you omit it, the service's default applies.

        Returns:
            The request ID.

        Raises:
            ValueError: If `grad_accumulation_normalization` isn't one of the values above.
        """
        body: dict = {}
        if learning_rate is not None:
            body["learning_rate"] = learning_rate
        _check_grad_accumulation_normalization(grad_accumulation_normalization)
        if grad_accumulation_normalization is not None:
            body["grad_accumulation_normalization"] = grad_accumulation_normalization
        resp = self._send("POST", f"{self._prefix}/{job_id}/step", json=body)
        request_id = resp.json()["request_id"]
        self._remember_training_log_op(request_id, job_id, _training_log.OP_STEP)
        return request_id

    @_track_operation("save")
    def save(
        self,
        job_id: str,
        checkpoint_id: str | None = None,
        checkpoint_type: str | None = None,
    ) -> str:
        """Submit a checkpoint save, and return its request ID.

        Poll for the result with `poll_request`.

        Args:
            job_id: The job to save a checkpoint of.
            checkpoint_id: Ignored. The service assigns the checkpoint's ID itself and doesn't use
                a value that you pass. Find the assigned ID with `list_checkpoints`.
            checkpoint_type: `"resumable"`, which holds the training state and weights, or
                `"weights-only"`, which holds only the model weights. The default is `"resumable"`.

        Returns:
            The request ID.

        Raises:
            ValueError: If `checkpoint_type` isn't `"resumable"` or `"weights-only"`.
        """
        body: dict = {}
        if checkpoint_id is not None:
            body["checkpoint_id"] = checkpoint_id
        if checkpoint_type is not None:
            normalized_type = checkpoint_type.lower()
            if normalized_type not in ("resumable", "weights-only"):
                raise ValueError("checkpoint_type must be 'resumable' or 'weights-only'")
            body["checkpoint_type"] = normalized_type
        resp = self._send("POST", f"{self._prefix}/{job_id}/save", json=body)
        return resp.json()["request_id"]

    @_track_operation("load")
    def load(
        self,
        job_id: str,
        checkpoint_id: str,
        source_job_id: str | None = None,
        *,
        target_sub_job_id: str | None = None,
    ) -> str:
        """Submit a checkpoint load into an existing job, and return its request ID.

        Poll for the result with `poll_request`. If the target sub-job has a different number of
        GPUs (`n_gpus`) than the job the checkpoint was saved from, you must have created the job
        with `load_optimizer_states=False`, because the optimizer states can't be resized. That
        setting can't be changed after you create the job.

        Args:
            job_id: The job to load the checkpoint into.
            checkpoint_id: The checkpoint to load, from a previous `save`.
            source_job_id: Load the checkpoint from another job's checkpoints.
            target_sub_job_id: The training sub-job to load into, in the form
                `"{job_id}:training:{index}"`. A job has at most one training sub-job, so if you omit
                it, the load goes to that sub-job. The call fails if the ID isn't a training sub-job
                of this job.

        Returns:
            The request ID.
        """
        body: dict = {"checkpoint_id": checkpoint_id}
        if source_job_id is not None:
            body["source_job_id"] = source_job_id
        if target_sub_job_id is not None:
            body["target_sub_job_id"] = target_sub_job_id
        resp = self._send("POST", f"{self._prefix}/{job_id}/load", json=body)
        request_id = resp.json()["request_id"]
        # A load moves the job to another step: the local log learns its step again at the next /step.
        self._remember_training_log_op(request_id, job_id, _training_log.OP_LOAD, target_sub_job_id)
        return request_id

    def _operation(
        self,
        job_id: str,
        operation_type: str,
        *,
        payload: dict | bytes | bytearray | memoryview | None = None,
        sub_job_id: str | None = None,
        sub_job_type: str | None = None,
        max_json_bytes: int | None = None,
        retry_on: Callable[[BaseException], bool] | None = None,
    ) -> dict:
        """Submit a generic data-plane operation to the routed sub-job.

        ``max_json_bytes``, when set, fails fast if the encoded body exceeds it.
        ``retry_on`` overrides the retry predicate when passed; chunk posts use
        one that excludes structured chunk-group conflicts.

        Returns:
            The decoded JSON response.

        Raises:
            ValueError: If the encoded body exceeds ``max_json_bytes``.
        """
        body: dict = {"operation_type": operation_type}
        if sub_job_id is not None:
            body["sub_job_id"] = sub_job_id
        if sub_job_type is not None:
            body["sub_job_type"] = sub_job_type
        if isinstance(payload, (bytes, bytearray, memoryview)):
            payload = {
                "payload_b64": base64.b64encode(bytes(payload)).decode("ascii"),
                "content_type": "application/octet-stream",
            }
        if payload is not None:
            body["payload"] = payload
        if max_json_bytes is not None:
            encoded_bytes = _operation_body_json_bytes(body)
            if encoded_bytes > max_json_bytes:
                raise ValueError(
                    f"{operation_type} operation body is {encoded_bytes} bytes, which "
                    f"exceeds the {max_json_bytes}-byte limit for one /operation "
                    f"request. Lower {_OPERATION_MAX_JSON_BYTES_ENV} so the payload is "
                    f"split into more chunks, or raise it if the deployment allows "
                    f"larger JSON bodies."
                )
        if logger.isEnabledFor(logging.DEBUG):
            logger.debug(
                "POST operation %s/%s/operation body=%s",
                self._prefix,
                job_id,
                self._debug_json_summary(_log_safe_operation_body(body)),
            )
        kwargs: dict[str, Any] = {}
        if retry_on is not None:
            kwargs["retry_on"] = retry_on
        resp = self._send(
            "POST",
            f"{self._prefix}/{job_id}/operation",
            json=body,
            **kwargs,
        )
        return resp.json()

    def _post_operation_request_chunks(
        self,
        job_id: str,
        *,
        operation_type: str,
        frame: bytes,
        sub_job_id: str | None = None,
        sub_job_type: str | None = None,
    ) -> dict:
        """Send a DSSST1 frame through ``/operation``, byte-chunked if oversized."""
        max_json_bytes = _operation_max_json_bytes()
        # The server assembler rejects total_chunks <= 1, so a fitting frame
        # is posted raw.
        chunks = wire.encode_byte_chunks(
            frame,
            kind="request",
            operation=operation_type,
            max_bytes=_operation_chunk_max_bytes(max_json_bytes),
        )
        final_body: dict | None = None
        for idx, chunk in enumerate(chunks):
            try:
                body = self._operation(
                    job_id,
                    operation_type,
                    payload=chunk,
                    sub_job_id=sub_job_id,
                    sub_job_type=sub_job_type,
                    max_json_bytes=max_json_bytes,
                    retry_on=_is_chunk_post_transient,
                )
            except requests.exceptions.HTTPError as exc:
                detail = _chunk_group_error_detail(exc.response)
                if detail is None:
                    raise
                raise ChunkGroupConflictError(
                    str(detail.get("message") or detail.get("code")),
                    response=exc.response,
                    detail=detail,
                ) from exc
            if idx < len(chunks) - 1:
                if isinstance(body, dict) and body.get("request_id"):
                    raise RuntimeError(
                        f"{operation_type} chunk {idx} unexpectedly returned request_id"
                    )
            else:
                final_body = body
        if final_body is None:
            raise RuntimeError(f"{operation_type} produced no request body")
        return final_body

    @_track_operation("forward")
    def forward(
        self,
        job_id: str,
        payload: dict | bytes | bytearray | memoryview | None = None,
        *,
        sub_job_id: str | None = None,
        sub_job_type: str | None = None,
    ) -> dict:
        """Submit a forward pass, and return the response.

        Poll for the result with `poll_request` and the `request_id` in the response.

        Args:
            job_id: The job to run the pass on.
            payload: The batch, as bytes built like a `forward_backward` payload, or a dictionary.
            sub_job_id: The sub-job that runs the pass.
            sub_job_type: The type of the sub-job that runs the pass, such as `training`. Use it
                instead of `sub_job_id` when the job has only one sub-job of that type.

        Returns:
            The server's response, a dictionary that includes the `request_id`.

        Raises:
            ChunkGroupConflictError: If the service rejects a large payload that the client sends
                in several parts. It's a `ChunkGroupError`.
        """
        if isinstance(payload, (bytes, bytearray, memoryview)):
            body = self._post_operation_request_chunks(
                job_id,
                operation_type="forward",
                frame=bytes(payload),
                sub_job_id=sub_job_id,
                sub_job_type=sub_job_type,
            )
        else:
            body = self._operation(
                job_id,
                "forward",
                payload=payload,
                sub_job_id=sub_job_id,
                sub_job_type=sub_job_type,
            )
        request_id = body.get("request_id") if isinstance(body, dict) else None
        if isinstance(request_id, str) and request_id:
            self._forward_request_ids.add(request_id)
        return body

    def fwd(
        self,
        job_id: str,
        payload: dict | bytes | bytearray | memoryview | None = None,
        *,
        sub_job_id: str | None = None,
        sub_job_type: str | None = None,
    ) -> dict:
        """Alias for `forward`.

        Args:
            job_id: The job to run the pass on.
            payload: The batch, as bytes built like a `forward_backward` payload, or a dictionary.
            sub_job_id: The sub-job that runs the pass.
            sub_job_type: The type of the sub-job that runs the pass. See `forward`.

        Returns:
            The server's response, a dictionary that includes the `request_id`.

        Raises:
            ChunkGroupConflictError: As for `forward`.
        """
        return self.forward(
            job_id,
            payload=payload,
            sub_job_id=sub_job_id,
            sub_job_type=sub_job_type,
        )

    def fwd_no_grad(
        self,
        job_id: str,
        payload: dict | bytes | bytearray | memoryview | None = None,
        *,
        sub_job_id: str | None = None,
        sub_job_type: str | None = None,
    ) -> dict:
        """Alias for `forward`.

        Args:
            job_id: The job to run the pass on.
            payload: The batch, as bytes built like a `forward_backward` payload, or a dictionary.
            sub_job_id: The sub-job that runs the pass.
            sub_job_type: The type of the sub-job that runs the pass. See `forward`.

        Returns:
            The server's response, a dictionary that includes the `request_id`.

        Raises:
            ChunkGroupConflictError: As for `forward`.
        """
        return self.forward(
            job_id,
            payload=payload,
            sub_job_id=sub_job_id,
            sub_job_type=sub_job_type,
        )

    def _forward_logprobs(self, job_id: str, tokens: list[list[int]]) -> list:
        """Per-item log-probabilities from a no-gradient forward pass on the training sub-job."""
        payload = custom_loss.build_forward_logprobs_payload(tokens)
        body = self.forward(job_id, payload, sub_job_type=JobType.TRAINING.value)
        result = self.poll_request(job_id, body["request_id"])
        return custom_loss.logprobs_from_forward_result(result, tokens)

    @_track_operation("forward_backward_custom")
    def forward_backward_custom(
        self,
        job_id: str,
        data: Sequence[Any],
        loss_fn: Callable[[Any, list[Any]], tuple[Any, Mapping[str, float]]],
    ) -> dict:
        """Train on a loss that you compute in your own process, and wait for the result.

        The call gets the log-probabilities of your data from the model, runs `loss_fn` on them
        locally, and trains the model on the gradient of the loss it returns. Call `step`
        afterward to apply the gradient. Don't run `step` or `load` on the job while this call is
        running.

        The call checks `data`, the loss, and its gradient before it sends the backward pass. It
        raises `TypeError` for malformed `data`, a loss that isn't a scalar tensor, or a metric
        that isn't a number. It raises `ValueError` for empty `data`, an item with fewer than 2
        tokens or no `input_ids`, a loss that doesn't depend on the log-probabilities, or a loss
        or gradient that isn't finite. It raises `RuntimeError` if the service doesn't support
        custom losses yet, a request fails, or the forward pass returns log-probabilities that the
        call can't use.

        `loss_fn(data, logprobs)` receives `data` unchanged, and `logprobs`, a list with one float32
        tensor per item. For an item with `input_ids`, its tensor has length `len(input_ids) - 1`,
        and element `j` is the log-probability of token `j + 1` given the tokens before it. Each
        tensor is differentiable. `loss_fn` returns `(loss, metrics)`, where `loss` is a scalar
        tensor computed from `logprobs` and `metrics` maps names to numbers.

        Args:
            job_id: The job whose training sub-job trains on the loss.
            data: The training items. Each is a sequence of token IDs (a list, a 1-D tensor, or an
                array), or a mapping with `"input_ids"` and any other keys that the loss needs.
            loss_fn: The function that computes the loss, as described above.

        Returns:
            The forward and backward result, with these changes: `loss` is the value of your loss,
                `metrics` also holds the metrics from `loss_fn`, and `logprobs` holds what `loss_fn`
                received, detached from the graph. A metric from `loss_fn` replaces a server metric of
                the same name, with a warning. When the server returns the log-probabilities of the
                backward pass, `logprob_max_abs_diff` is the largest difference between the two passes
                over all predicted tokens.

        Raises:
            TypeError: If `data` or one of its items is malformed, such as a token ID that isn't a
                non-negative integer, `loss_fn` doesn't return a `(loss, metrics)` tuple, the loss
                isn't a scalar tensor, or `metrics` isn't a mapping of numbers.
            ValueError: If `data` is empty, an item has fewer than 2 tokens or is a mapping
                without `input_ids`, the loss doesn't depend on the log-probabilities, or the loss
                or its gradient isn't finite.
            RuntimeError: If a forward or backward request fails, including when the service
                doesn't support custom losses yet, or the forward pass returns log-probabilities
                that the call can't use.
        """
        tokens = custom_loss.item_tokens(data)
        logprobs = self._forward_logprobs(job_id, tokens)
        loss, metrics, grads = custom_loss.apply_custom_loss(data, logprobs, loss_fn)
        payload = custom_loss.build_custom_loss_backward_payload(tokens, grads)
        request_id = self.forward_backward(job_id, payload)
        try:
            result = dict(self.poll_request(job_id, request_id))
        except RuntimeError as exc:
            unsupported = custom_loss.unsupported_server_error(exc)
            if unsupported is None:
                raise
            raise unsupported from exc
        result["loss"] = loss
        server_metrics = result.get("metrics") or {}
        replaced = sorted(set(server_metrics) & set(metrics))
        if replaced:
            logger.warning("forward_backward_custom: loss_fn metrics replace the server's metrics %s", replaced)
        result["metrics"] = {**server_metrics, **metrics}
        result["logprobs"] = logprobs
        try:
            backward_logprobs = custom_loss.logprobs_from_backward_result(result, tokens)
        except (RuntimeError, TypeError, ValueError) as exc:
            # The gradient is already accumulated; raising would invite a retry that applies it twice.
            logger.warning("forward_backward_custom: omitting logprob_max_abs_diff: %s", exc)
            backward_logprobs = None
        if backward_logprobs is not None:
            result["logprob_max_abs_diff"] = max(
                float((before - after).abs().max()) for before, after in zip(logprobs, backward_logprobs)
            )
        return result

    @_track_operation("weight_sync")
    def weight_sync(
        self,
        job_id: str,
        source_sub_job_id: str,
        target_sub_job_ids: list[str],
        *,
        weight_format: str | None = None,
        bucket_size: int | None = None,
        sub_job_id: str | None = None,
        sub_job_type: str | None = None,
    ) -> str:
        """Copy model weights from a training sub-job to one or more sampling sub-jobs.

        Use it in reinforcement learning loops to keep sampling in step with training. Poll for the
        result with `poll_request`.

        Args:
            job_id: The job that owns both sub-jobs.
            source_sub_job_id: The training sub-job to read weights from, for example
                `"{job_id}:training:0"`.
            target_sub_job_ids: The sampling sub-jobs to update, for example
                `["{job_id}:sampling:0"]`.
            weight_format: `"vllm"` (the default) or `"hf"` to copy full weights, or `"lora"` to
                copy only the adapter tensors.
            bucket_size: The size in bytes of each transfer bucket. Increase it when one model
                tensor is larger than the default bucket. Must be greater than 0.
            sub_job_id: The sub-job that routes the request. If you omit it, the request is routed
                through `source_sub_job_id`.
            sub_job_type: The type of the sub-job that routes the request. See `sub_job_id`. The
                default is `training`.

        Returns:
            The request ID.

        Raises:
            ValueError: If `bucket_size` isn't greater than 0.
        """
        body = {
            "source_sub_job_id": source_sub_job_id,  # training
            "target_sub_job_ids": list(target_sub_job_ids),  # sampling
        }
        if weight_format is not None:
            # "lora" broadcasts only the trained adapter tensors.
            body["weight_format"] = weight_format
        if bucket_size is not None:
            if bucket_size <= 0:
                raise ValueError("bucket_size must be positive")
            body["bucket_size"] = int(bucket_size)
        return self._operation(
            job_id,
            "weight-sync",
            payload=body,
            sub_job_id=sub_job_id or source_sub_job_id,  # training
            sub_job_type=(sub_job_type if sub_job_type is not None else "training"),
        )["request_id"]

    @_track_operation("bootstrap_router_replay")
    def bootstrap_router_replay(
        self,
        job_id: str,
        source_sub_job_id: str,
        target_sub_job_id: str,
        *,
        max_cache_bytes: int | None = None,
        sub_job_id: str | None = None,
        sub_job_type: str | None = None,
    ) -> dict:
        """Set up router replay between a sampling sub-job and a training sub-job.

        Router replay lets a training sub-job reuse the expert routing that a sampling sub-job
        chose. Read `sampling_job_id` from the result, and use it when you encode replay
        coordination in later forward and backward passes. If the response has a `request_id`, poll
        it with `poll_request` first.

        Args:
            job_id: The job that owns both sub-jobs.
            source_sub_job_id: The sampling sub-job to take routing from.
            target_sub_job_id: The training sub-job to replay routing in.
            max_cache_bytes: The most bytes to use for the replay cache.
            sub_job_id: The sub-job that receives the call. For a job with both types of sub-job,
                pass `target_sub_job_id`.
            sub_job_type: The type of the sub-job that receives the call. See `sub_job_id`.

        Returns:
            The server's response, a dictionary.
        """
        payload: dict = {
            "source_sub_job_id": source_sub_job_id,
            "target_sub_job_id": target_sub_job_id,
        }
        if max_cache_bytes is not None:
            payload["max_cache_bytes"] = max_cache_bytes
        return self._operation(
            job_id,
            "bootstrap-router-replay",
            payload=payload,
            sub_job_id=sub_job_id,
            sub_job_type=sub_job_type,
        )

    @_track_operation("router_replay_discard")
    def router_replay_discard(
        self,
        job_id: str,
        sample_ids: list[str] | None = None,
        *,
        sub_job_id: str | None = None,
        sub_job_type: str | None = None,
        extra: dict | None = None,
    ) -> dict:
        """Discard router replay samples on a sub-job.

        Args:
            job_id: The job that owns the sub-job.
            sample_ids: The IDs of the samples to discard.
            sub_job_id: The sub-job that receives the call.
            sub_job_type: The type of the sub-job that receives the call.
            extra: More fields to send with the call. A `sample_ids` entry here takes precedence over
                the `sample_ids` argument.

        Returns:
            The server's response, a dictionary.
        """
        payload = dict(extra or {})
        payload.setdefault("sample_ids", list(sample_ids or []))
        return self._operation(
            job_id,
            "router-replay-discard",
            payload=payload,
            sub_job_id=sub_job_id,
            sub_job_type=sub_job_type,
        )

    @_track_operation("reset_prefix_cache")
    def reset_prefix_cache(
        self,
        job_id: str,
        *,
        sub_job_id: str | None = None,
        sub_job_type: str | None = "sampling",
        drain: bool = True,
        timeout_s: float = 60.0,
        retry_interval_s: float = 0.1,
        extra: dict | None = None,
    ) -> dict:
        """Reset the prefix cache of a job's sampling sub-job.

        Args:
            job_id: The job that owns the sampling sub-job.
            sub_job_id: The sampling sub-job to reset.
            sub_job_type: The type of the sub-job to reset. The default is `sampling`.
            drain: Whether the sub-job stops starting new requests and waits for the running ones
                to finish before it resets the cache.
            timeout_s: How long, in seconds, the service keeps retrying a reset that fails. It
                doesn't limit how long the `drain` wait takes.
            retry_interval_s: How long to wait between attempts to reset the cache, in seconds.
            extra: More fields to send with the call. They override the other options.

        Returns:
            The server's response, a dictionary. If the reset still fails after `timeout_s`, the
                call doesn't raise an error: `reset_ok` in the response is `False`.
        """
        payload = dict(extra or {})
        payload.setdefault("drain", drain)
        payload.setdefault("timeout_s", timeout_s)
        payload.setdefault("retry_interval_s", retry_interval_s)
        return self._operation(
            job_id,
            "reset-prefix-cache",
            payload=payload,
            sub_job_id=sub_job_id,
            sub_job_type=sub_job_type,
        )

    # ─── Async request polling ────────────────────────────────────────────

    @staticmethod
    def _normalize_request_status(status: str) -> str:
        """Normalize full enum names (``REQUEST_STATE_DONE``) to short form (``done``)."""
        return status.lower().removeprefix("request_state_")

    @staticmethod
    def _decode_result_payload(result: dict) -> dict | None:
        decoded = CortexTrainingClient._decode_result_body(result)
        return None if decoded is None else CortexTrainingClient._merge_transport_metrics(decoded, result)

    @staticmethod
    def _decode_result_body(result: dict) -> dict | None:
        """A DSSST1 envelope's payload, as the sub-job returned it (without the envelope's metrics)."""
        if not isinstance(result, dict):
            return None
        if result.get("wire_format") != wire.WIRE_FORMAT_VERSION:
            return None
        if result.get("encoding") != "base64":
            raise RuntimeError("DSSST1 result payload must use base64 encoding")
        raw = result.get("payload_b64")
        if not isinstance(raw, str) or not raw:
            raise RuntimeError("DSSST1 result payload missing payload_b64")
        payload = base64.b64decode(raw)
        decoded = wire.loads(payload)
        if not isinstance(decoded, dict):
            raise RuntimeError("DSSST1 result payload did not decode to a dict")
        return decoded

    @staticmethod
    def _merge_transport_metrics(decoded: dict, envelope: dict) -> dict:
        transport_metrics = envelope.get("metrics")
        if not isinstance(transport_metrics, dict):
            return decoded
        decoded = dict(decoded)
        payload_metrics = decoded.get("metrics")
        if isinstance(payload_metrics, dict):
            decoded["metrics"] = {**payload_metrics, **transport_metrics}
        else:
            decoded["metrics"] = dict(transport_metrics)
        return decoded

    @staticmethod
    def _decode_result_chunk_event(event: dict) -> bytes | None:
        if not isinstance(event, dict) or event.get("type") != "result_chunk":
            return None
        raw = event.get("payload_b64")
        if not isinstance(raw, str) or not raw:
            raise RuntimeError("result_chunk event missing payload_b64")
        payload = base64.b64decode(raw)
        expected = event.get("payload_sha256")
        if expected is not None and hashlib.sha256(payload).hexdigest() != expected:
            raise RuntimeError("result_chunk payload_sha256 mismatch")
        return payload

    @staticmethod
    def _restore_generate_result_lists(value: Any, torch_module: Any | None = None) -> Any:
        torch_module = _load_torch() if torch_module is None else torch_module
        if torch_module.is_tensor(value):
            return value.cpu().tolist()
        if isinstance(value, dict):
            return {
                key: CortexTrainingClient._restore_generate_result_lists(item, torch_module)
                for key, item in value.items()
            }
        if isinstance(value, list):
            return [CortexTrainingClient._restore_generate_result_lists(item, torch_module) for item in value]
        if isinstance(value, tuple):
            return tuple(CortexTrainingClient._restore_generate_result_lists(item, torch_module) for item in value)
        return value

    def _normalize_generate_result_if_needed(self, request_id: str, result: dict) -> dict:
        if request_id not in self._generate_request_ids:
            return result
        self._generate_request_ids.discard(request_id)
        if isinstance(result, dict) and "results" in result:
            result = dict(result)
            result["results"] = self._restore_generate_result_lists(result["results"])
        return result

    def _decode_legacy_forward_result(self, request_id: str, result: dict) -> dict | None:
        """The payload of a forward result that is only a base64 DSSST1 blob, else None.

        A current backend returns a self-describing envelope that
        :meth:`_decode_result_body` already handles. An older backend
        returns ``{"job_id", "payload_b64"}`` with no ``wire_format``.

        Returns:
            The decoded payload, or `None`.

        Raises:
            RuntimeError: If the blob does not decode to a dictionary.
        """
        if request_id not in self._forward_request_ids:
            return None
        self._forward_request_ids.discard(request_id)
        if not isinstance(result, dict) or result.get("wire_format"):
            return None
        raw = result.get("payload_b64")
        if not isinstance(raw, str) or not raw:
            return None
        decoded = wire.loads(base64.b64decode(raw))
        if not isinstance(decoded, dict):
            raise RuntimeError("legacy forward payload_b64 did not decode to a dict")
        return decoded

    @staticmethod
    def _decode_stream_result_event(event: Any) -> Any:
        if not isinstance(event, dict) or event.get("type") != "result":
            return event
        result = event.get("result")
        if not isinstance(result, dict):
            return event
        decoded = CortexTrainingClient._decode_result_payload(result)
        if decoded is None:
            return event
        event = dict(event)
        event["result"] = CortexTrainingClient._restore_generate_result_lists(decoded)
        return event

    @staticmethod
    def _decode_stream_result_events(status: dict) -> dict:
        events = status.get("events")
        if not isinstance(events, list):
            return status
        decoded = [CortexTrainingClient._decode_stream_result_event(event) for event in events]
        if decoded == events:
            return status
        status = dict(status)
        status["events"] = decoded
        return status

    # Requests submitted and never polled are dropped past this, oldest first.
    _MAX_TRAINING_LOG_OPS = 4096

    def _remember_training_log_op(self, request_id: str, job_id: str, op: str,
                                  target_sub_job_id: str | None = None) -> None:
        """Note a submitted request for :meth:`_log_training_result`.

        It never raises: the request is already accepted, and its caller must get its id back.
        """
        if self._training_log is None:
            return
        try:
            with self._training_log_ops_lock:
                ops = self._training_log_ops
                ops[request_id] = (job_id, op, target_sub_job_id)
                while len(ops) > self._MAX_TRAINING_LOG_OPS:
                    ops.pop(next(iter(ops)), None)
        except Exception:  # noqa: BLE001 - best-effort, like the log itself
            logger.debug("local training metrics bookkeeping failed", exc_info=True)

    def _log_training_result(self, request_id: str, payload: Any, envelope: Any) -> None:
        """Copy a finished /fwd-bwd's or /step's result to the local training-metrics log. Never raises.

        ``payload`` is the result as the training sub-job returned it, before the envelope's
        transport ``metrics`` are merged in: the zone saves the former, so the local row matches
        the stage's. A result that doesn't name its sub-job takes the envelope's.
        """
        try:
            with self._training_log_ops_lock:
                logged = self._training_log_ops.pop(request_id, None)
            if logged is None or self._training_log is None:
                return
            job_id, op, target = logged
            if op == _training_log.OP_LOAD:
                self._training_log.forget_step(job_id, target)
                return
            named = envelope.get("job_id") if isinstance(envelope, dict) else None
            self._training_log.record(job_id, op, request_id, payload,
                                      sub_job_id=named if isinstance(named, str) else None)
        except Exception:  # noqa: BLE001 - best-effort: never fail the call this came from
            logger.debug("local training metrics record failed", exc_info=True)

    def _finished_request_result(
        self,
        request_id: str,
        status: dict,
        state: str,
        result_chunks: list[bytes],
        debug_label: str | None,
    ) -> dict:
        """Turn a finished request into its result, or raise for a failure or cancellation.

        :meth:`poll_request` and a waited :meth:`generate` both go through
        here, so their results are decoded and recorded identically. The raised
        error exposes the request's ``request_id``.

        Returns:
            The decoded result.
        """  # noqa: DOC501 - raised through _server_failure, which returns its argument
        if state in _SUCCEEDED_REQUEST_STATES:
            # ``payload`` is the result as the sub-job returned it, for the local
            # training-metrics log; ``result`` also has the envelope's transport metrics.
            envelope = status.get("result") or {}
            if result_chunks:
                with _server_payload():
                    payload = wire.decode_result_chunks(result_chunks)
                result = self._merge_transport_metrics(payload, envelope)
            else:
                result = payload = envelope
                with _server_payload():
                    decoded = self._decode_result_body(result)
                if decoded is not None:
                    payload = decoded
                    result = self._merge_transport_metrics(decoded, envelope)
            result = self._normalize_generate_result_if_needed(request_id, result)
            legacy = self._decode_legacy_forward_result(request_id, result)
            if legacy is not None:
                payload = legacy
                result = self._merge_transport_metrics(legacy, result)
            self._log_training_result(request_id, payload, envelope)
            if debug_label is not None:
                logger.debug(
                    "%s completed state=%s result=%s",
                    debug_label,
                    state,
                    self._debug_json_summary(result),
                )
                self._fwd_bwd_request_debug.pop(request_id, None)
            return result
        error = status.get("error", "")
        if debug_label is not None:
            logger.debug(
                "%s failed state=%s error=%s body=%s",
                debug_label,
                state,
                error,
                self._debug_json_summary(status),
            )
            self._fwd_bwd_request_debug.pop(request_id, None)
        self._generate_request_ids.discard(request_id)
        self._forward_request_ids.discard(request_id)
        exc = RuntimeError(f"Request {request_id} ended with state '{state}': {error}")
        exc.request_id = request_id  # type: ignore[attr-defined]  # read by the outcome metric
        # _server_failure returns the exception it's given.
        raise _server_failure(exc, failed=state == "failed")

    @_track_operation("poll_request")
    def poll_request(self, job_id: str, request_id: str) -> dict:
        """Poll until an asynchronous request finishes, and return its result.

        Polling follows the client's `poll_interval`, `poll_backoff_multiplier`,
        `poll_max_interval`, and `poll_timeout` settings. Results that arrive in several parts are
        combined. The call raises `RuntimeError` if the request failed or was canceled, and
        `TimeoutError` if it isn't finished after `poll_timeout` seconds.

        Args:
            job_id: The job that the request belongs to.
            request_id: The request to wait for, as `forward_backward`, `step`, `generate`, or
                another call returned it.

        Returns:
            The result, a dictionary. It's empty if the request succeeded with no result.

        Raises:
            RuntimeError: If the request failed or was canceled.
            TimeoutError: If the request isn't finished after `poll_timeout` seconds.
        """  # noqa: DOC501 - raised through _server_failure, which returns its argument
        deadline = time.monotonic() + self.poll_timeout
        delay = self.poll_interval
        debug_context = self._fwd_bwd_request_debug.get(request_id)
        debug_label = self._debug_context_label(debug_context) if debug_context is not None else None
        result_chunks: list[bytes] = []
        cursor: str | None = None
        while time.monotonic() < deadline:
            status = self.get_request_status(job_id, request_id, cursor=cursor)
            state = self._normalize_request_status(status.get("status", ""))
            events = status.get("events") or []
            received_chunk = False
            for event in events:
                with _server_payload():
                    chunk = self._decode_result_chunk_event(event)
                if chunk is not None:
                    result_chunks.append(chunk)
                    received_chunk = True
            next_cursor = status.get("next_cursor")
            if isinstance(next_cursor, str) and next_cursor:
                cursor = next_cursor
                # Drain available result chunks without backing off.
                continue
            if state in _TERMINAL_REQUEST_STATES:
                return self._finished_request_result(request_id, status, state, result_chunks, debug_label)
            if received_chunk:
                # Defensive: if the server returns a chunk without next_cursor
                # before terminal status, poll again immediately rather than
                # sleeping.
                continue
            delay = self._sleep_with_backoff(delay, deadline)
        if debug_label is not None:
            logger.debug("%s timed out after %ss", debug_label, self.poll_timeout)
            self._fwd_bwd_request_debug.pop(request_id, None)
        self._generate_request_ids.discard(request_id)
        self._forward_request_ids.discard(request_id)
        # _server_failure returns the exception it's given, documented in Raises.
        raise _server_failure(
            TimeoutError(f"Request {request_id} did not complete within {self.poll_timeout}s")
        )

    @_track_operation("get_request_status")
    def get_request_status(
        self,
        job_id: str,
        request_id: str,
        *,
        max_events: int | None = None,
        cursor: str | None = None,
    ) -> dict:
        """Return the current status of an asynchronous request, without waiting.

        Args:
            job_id: The job that the request belongs to.
            request_id: The request to read.
            max_events: The most events to return.
            cursor: Where to continue reading events: the `next_cursor` of a previous status.

        Returns:
            The status, a dictionary with fields such as `status`, `events`, and `next_cursor`.
        """
        params = {}
        if max_events is not None:
            params["max_events"] = max_events
        if cursor:
            params["cursor"] = cursor
        debug_context = self._fwd_bwd_request_debug.get(request_id)
        resp = self._send(
            "GET",
            f"{self._prefix}/{job_id}/requests/{request_id}",
            params=params or None,
            debug_context=debug_context,
        )
        with _server_payload():
            return self._decode_stream_result_events(resp.json())

    @_track_operation("cancel_request")
    def cancel_request(
        self,
        job_id: str,
        request_id: str,
        *,
        sub_job_id: str | None = None,
        sub_job_type: str | None = None,
    ) -> dict:
        """Cancel an asynchronous request.

        Args:
            job_id: The job that the request belongs to.
            request_id: The request to cancel.
            sub_job_id: The sub-job that runs the request.
            sub_job_type: The type of the sub-job that runs the request.

        Returns:
            The server's response, a dictionary.
        """
        return self._operation(
            job_id,
            "cancel-request",
            payload={"request_id": request_id},
            sub_job_id=sub_job_id,
            sub_job_type=sub_job_type,
        )

    # ─── Logs (read-only) ────────────────────────────────────────────────

    @_track_operation("tail_logs")
    def tail_logs(
        self,
        job_id: str,
        *,
        cursor: str | None = None,
        max_lines: int | None = None,
        sub_job_id: str | None = None,
        sub_job_type: str | None = None,
    ) -> dict:
        """Return one page of a sub-job's log, starting at a cursor.

        To read a log continuously, use `stream_logs`. A finished job's live logs are gone, so for
        a job that has ended, the call raises an error at once that points to
        `download_stdout_logs`. It does the same for a `sub_job_id` that isn't part of the job.

        Each entry in a page is a dictionary that holds one log line with its time:

        ```python
        {"_raw": "<time> <line>"}
        ```

        Args:
            job_id: The job to read logs from.
            cursor: Where to start reading: the `next_cursor` of the previous page. If you omit it
                and set `max_lines`, the page holds the newest `max_lines` lines. If you omit both,
                reading starts at the beginning of the log.
            max_lines: The most lines to return in the page.
            sub_job_id: The sub-job whose log to read. Pass it, or pass `sub_job_type` when the
                job has only one sub-job of that type.
            sub_job_type: The type of the sub-job whose log to read, `training` or `sampling`.

        Returns:
            A dictionary `{"entries": [...], "next_cursor": ..., "eof": ...}`. Pass `next_cursor`
                back as `cursor` to continue. `eof` is `True` when the log can't grow any more.
                Older services don't set `eof`, so don't depend on it.

        Raises:
            requests.HTTPError: If the request fails, including when the job has ended.
        """
        payload: dict = {}
        if cursor is not None:
            payload["cursor"] = cursor
        if max_lines is not None:
            payload["max_lines"] = max_lines
        checked: dict[str, Any] = {}

        def retry_on(exc: BaseException) -> bool:
            return _is_transient(exc) and self._tail_hint(exc, job_id, sub_job_id, checked) is None

        try:
            return self._operation(
                job_id,
                "tail-logs",
                payload=payload,
                sub_job_id=sub_job_id,
                sub_job_type=sub_job_type,
                retry_on=retry_on,
            )
        except requests.HTTPError as exc:
            hint = self._tail_hint(exc, job_id, sub_job_id, checked)
            if checked.get("status"):
                # Tells a tail that failed as the job started or ended from one that failed
                # while it ran. Only a failed call says so: a lookup made for an attempt that
                # a retry got past says nothing about the page that came back.
                self._operation_values()["job_status"] = checked["status"][:32]
            if hint is None:
                raise
            error = requests.exceptions.HTTPError(
                f"{exc}. {hint}", response=exc.response, request=exc.request
            )
            _errors.carry(error, exc)  # its message quotes exc's
            # Lets stream_logs end a tail cleanly when the job ends under it.
            error.job_ended = bool(checked.get("ended"))  # type: ignore[attr-defined]
            # A sub-job the job doesn't have is the caller's mistake, whatever the job's
            # status: never an expected failure (see _expected_failure).
            error.sub_job_missing = bool(checked.get("sub_job_missing"))  # type: ignore[attr-defined]
            if error.job_ended:  # type: ignore[attr-defined]
                # Still a failed call, but an expected one: the metric says so.
                self._operation_values()["job_ended"] = True
            raise error from exc
        except Exception:
            # A later attempt failed another way (a reset, a timeout, no auth token) after
            # an earlier one's answer had the job looked up: a failed call all the same.
            if checked.get("status"):
                self._operation_values()["job_status"] = checked["status"][:32]
            raise

    def _tail_hint(
        self,
        exc: BaseException,
        job_id: str,
        sub_job_id: str | None,
        checked: dict[str, Any],
    ) -> str | None:
        """Explain a tail-logs failure that no retry can fix, else ``None``.

        A 404, 409 or 410 from tail-logs means the sub-job's session is not there.
        The job is looked up once per call, and its status kept in ``checked``: if
        it has ended, its live logs are gone; if ``sub_job_id`` is not one of its
        sub-jobs, it never had any. Otherwise (for example, a job still starting)
        the error stays retryable.

        Returns:
            The hint, or `None` when the failure may be retried.
        """
        if not isinstance(exc, requests.exceptions.HTTPError):
            return None
        response = exc.response
        if response is None or response.status_code not in _TAIL_SESSION_GONE_STATUSES:
            return None
        if _response_error_code(response) == _JOB_NOT_FOUND_CODE:
            return None
        if "job" not in checked:
            try:
                # Tried once: the lookup only improves the error.
                checked["job"] = self._send("GET", f"{self._prefix}/{job_id}", max_retries=0).json()
            except Exception:
                logger.debug("job lookup for a tail-logs error failed", exc_info=True)
                checked["job"] = None
        job = checked["job"]
        if not isinstance(job, dict):
            return None
        status = self._normalize_job_status(job.get("status"))
        checked["status"] = status  # for the metric of a call that fails (see tail_logs)
        if status in _ENDED_JOB_STATES:
            checked["ended"] = True
            return (
                f"Job {job_id} is {status}, so its live logs are gone. Download the "
                f"saved console with `cortex-training download-log {job_id} --log-type "
                "stdout` (SDK: download_stdout_logs)"
            )
        known = [
            str(sub.get("sub_job_id") or sub.get("id"))
            for sub in job.get("sub_jobs") or []
            if isinstance(sub, dict) and (sub.get("sub_job_id") or sub.get("id"))
        ]
        if sub_job_id and known and sub_job_id not in known:
            checked["sub_job_missing"] = True
            return f"Sub-job {sub_job_id} is not part of job {job_id}; its sub-jobs are: {', '.join(known)}"
        return None

    def _stream_pages(
        self,
        fetch,
        entries_key: str,
        *,
        follow: bool,
        cursor: str | None = None,
        poll_interval: float | None = None,
        stop_at_eof: bool = False,
    ) -> Iterator[dict]:
        """Drive a cursor-paged tail.

        Call ``fetch(cursor)`` for a page, yield its entries (under ``entries_key``),
        advance the cursor, and poll with backoff. With ``follow`` False, stop at the
        first empty page; with ``stop_at_eof``, also stop at an empty page that
        reports ``eof``.

        Yields:
            The entries of each page.
        """
        base_delay = poll_interval or self.poll_interval
        delay = base_delay
        while True:
            page = fetch(cursor)
            cursor = page.get("next_cursor", cursor)
            entries = page.get(entries_key) or []
            for entry in entries:
                yield entry
            if entries:
                delay = base_delay  # made progress; poll again promptly
                continue
            # An empty page means the reader has caught up. Without follow,
            # stop there: older deployments never report eof.
            if not follow or (stop_at_eof and page.get("eof", False)):
                return
            time.sleep(delay)
            delay = min(delay * self.poll_backoff_multiplier, self.poll_max_interval)

    def stream_logs(
        self,
        job_id: str,
        *,
        sub_job_id: str | None = None,
        sub_job_type: str | None = None,
        cursor: str | None = None,
        max_lines: int | None = None,
        poll_interval: float | None = None,
        follow: bool = True,
    ) -> Iterator[dict]:
        """Yield a sub-job's log entries.

        With `follow=True` (the default), the stream keeps polling for new entries until you stop
        iterating, like a live tail. With `follow=False`, it stops once it has caught up with the
        log. Entries have the same form as in `tail_logs`.

        The stream also ends without an error when the log can't grow any more: when the log
        reports its end, or when the job ends after the stream started reading. Older services
        don't report the end of the log. The call returns at once and sends no request until you
        iterate, so errors surface as you iterate, not on the call. If the job had already ended
        before the first read, iterating raises an error. Use `download_stdout_logs` for an ended
        job's output.

        Args:
            job_id: The job to read logs from.
            sub_job_id: The sub-job whose log to read. Pass it, or pass `sub_job_type` when the
                job has only one sub-job of that type.
            sub_job_type: The type of the sub-job whose log to read, `training` or `sampling`.
            cursor: Where to start reading. If you omit it and set `max_lines`, reading starts at
                the newest `max_lines` lines. If you omit both, it starts at the beginning of the
                log.
            max_lines: The most lines to read in each request.
            poll_interval: Seconds to wait before polling again when there are no new entries.
                The wait grows between polls. If you omit it, the client's `poll_interval`
                applies.
            follow: Whether to keep polling for new entries after catching up with the log.

        Returns:
            An iterator of log entries, each a dictionary.
        """
        read_once = False

        def fetch(cur: str | None) -> dict:
            nonlocal read_once
            try:
                page = self.tail_logs(
                    job_id,
                    cursor=cur,
                    max_lines=max_lines,
                    sub_job_id=sub_job_id,
                    sub_job_type=sub_job_type,
                )
            except requests.exceptions.HTTPError as exc:
                if read_once and getattr(exc, "job_ended", False):
                    raise _LogEnded() from exc
                raise
            read_once = True
            return page

        def entries() -> Iterator[dict]:
            try:
                yield from self._stream_pages(
                    fetch,
                    "entries",
                    follow=follow,
                    cursor=cursor,
                    poll_interval=poll_interval,
                    stop_at_eof=True,
                )
            except _LogEnded:
                return

        return entries()

    # ─── Zone scheduling events (read-only) ───────────────────────────────

    def tail_events(
        self,
        job_id: str,
        *,
        cursor: str | None = None,
        max_events: int | None = None,
        sub_job_id: str | None = None,
        sub_job_type: str | None = None,
    ) -> dict:
        """Return one page of scheduling events for a job.

        The service doesn't accept this call yet.

        Args:
            job_id: The job to read events for.
            cursor: Where to start reading: the `next_cursor` of the previous page.
            max_events: The most events to return in the page.
            sub_job_id: The sub-job to read events for.
            sub_job_type: The type of the sub-job to read events for.

        Returns:
            A dictionary `{"events": [...], "next_cursor": ..., "eof": ...}`.
        """
        payload: dict = {}
        if cursor is not None:
            payload["cursor"] = cursor
        if max_events is not None:
            payload["max_events"] = max_events
        return self._operation(
            job_id,
            "zmd-events",
            payload=payload or None,
            sub_job_id=sub_job_id,
            sub_job_type=sub_job_type,
        )

    def stream_events(
        self,
        job_id: str,
        *,
        cursor: str | None = None,
        max_events: int | None = None,
        sub_job_id: str | None = None,
        sub_job_type: str | None = None,
        poll_interval: float | None = None,
        follow: bool = True,
    ) -> Iterator[dict]:
        """Yield scheduling events for a job, polling with backoff.

        The service doesn't accept this call yet.

        Args:
            job_id: The job to read events for.
            cursor: Where to start reading.
            max_events: The most events to read in each request.
            sub_job_id: The sub-job to read events for.
            sub_job_type: The type of the sub-job to read events for.
            poll_interval: Seconds to wait before polling again when there are no new events.
                The wait grows between polls. If you omit it, the client's `poll_interval`
                applies.
            follow: Whether to keep polling for new events after catching up.

        Returns:
            An iterator of events, each a dictionary.
        """
        return self._stream_pages(
            lambda cur: self.tail_events(
                job_id,
                cursor=cur,
                max_events=max_events,
                sub_job_id=sub_job_id,
                sub_job_type=sub_job_type,
            ),
            "events",
            follow=follow,
            cursor=cursor,
            poll_interval=poll_interval,
        )

    # ─── Checkpoints ─────────────────────────────────────────────────────

    @_track_operation("list_checkpoints")
    def list_checkpoints(self, job_id: str) -> list:
        """Return a job's checkpoints.

        Args:
            job_id: The job to list checkpoints of.

        Returns:
            A list of dictionaries, each with `checkpoint_id`, `checkpoint_type`, `global_steps`,
                `avg_loss`, and `created_at`.
        """
        resp = self._send("GET", f"{self._prefix}/{job_id}/checkpoints")
        return resp.json().get("checkpoints", [])

    @_track_operation("export_checkpoint")
    def export_checkpoint(self, job_id: str, checkpoint_id: str) -> dict:
        """Return short-lived download links for a checkpoint's files.

        Args:
            job_id: The job that the checkpoint belongs to.
            checkpoint_id: The checkpoint to export.

        Returns:
            A dictionary with `checkpoint_id`, `files`, and `expires_at`. Each file has a
                `filename`, a `url`, and its `size_bytes`.
        """
        # The REST API uses colon-action syntax: /{jobId}/checkpoints/{cpId}:export
        resp = self._send(
            "POST",
            f"{self._prefix}/{job_id}/checkpoints/{checkpoint_id}:export",
        )
        return resp.json()

    @_track_operation("delete_checkpoint")
    def delete_checkpoint(self, job_id: str, checkpoint_id: str) -> None:
        """Delete a checkpoint.

        The call raises an error if the checkpoint doesn't exist.

        Args:
            job_id: The job that the checkpoint belongs to.
            checkpoint_id: The checkpoint to delete.
        """
        self._send("DELETE", f"{self._prefix}/{job_id}/checkpoints/{checkpoint_id}")
