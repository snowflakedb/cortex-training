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

"""Constants and parsing for ``cortex-training model`` (registered model versions).

Shared by the client and the CLI. See ``docs/reference/rest-api.md`` section 16.
"""

from __future__ import annotations

import json
import re
from datetime import datetime
from datetime import timezone
from typing import Any

# The Model Registry type every registered checkpoint version has.
MODEL_TYPE_CORTEX_TRAINING = "CORTEX_TRAINING"
# The two kinds of registered version.
KIND_FULL = "FULL"
KIND_LORA = "LORA"
KINDS = (KIND_FULL, KIND_LORA)

# Request body keys of ``:register``.
REGISTER_MODEL = "model"
REGISTER_VERSION = "version"
REGISTER_COMMENT = "comment"

# Operation states this client reports, mapped from the connector's QueryStatus.
OPERATION_RUNNING = "RUNNING"
OPERATION_SUCCEEDED = "SUCCEEDED"
OPERATION_FAILED = "FAILED"
OPERATION_CANCELLED = "CANCELLED"
# ``:register`` answered 200: this checkpoint already made that version.
OPERATION_ALREADY_REGISTERED = "ALREADY_REGISTERED"
# Snowflake knows no statement with this operation ID.
OPERATION_NOT_FOUND = "NOT_FOUND"

# Keys of the output this client returns.
OUT_OPERATION = "operation"
OUT_STATUS = "status"
OUT_MESSAGE = "message"
OUT_ERROR = "error"
OUT_ERROR_CODE = "error_code"
OUT_MODEL = "model"
OUT_VERSION = "version"
OUT_KIND = "kind"
OUT_BASE_MODEL = "base_model"
OUT_SOURCE_JOB = "source_job"
OUT_SOURCE_CHECKPOINT = "source_checkpoint"
OUT_CREATED_ON = "created_on"
OUT_COMMENT = "comment"
OUT_DROPPED = "dropped"
OUT_DEPLOYMENTS = "deployments"
OUT_WARNING = "warning"

# Keys of a version's ``SHOW VERSIONS`` metadata that registration writes.
METADATA_SOURCE_JOB = "source_job"
METADATA_SOURCE_CHECKPOINT = "source_checkpoint"
METADATA_REGISTRATION_QUERY_ID = "registration_query_id"

# The version's spec file, relative to the version's folder.
MODEL_SPEC_PATH = "model/model.yaml"

# The error a cancelled statement ends with.
CANCELLED_ERROR_CODE = "000604"

# The errors a registration ends with when another registration made the model
# (002002) or the version (092917) first. The version may come from this checkpoint.
LOST_RACE_ERROR_CODES = ("002002", "092917")

# The error Snowflake refuses a drop with while a named model deployment uses the
# model or version.
MODEL_DEPLOYMENT_IN_USE_ERROR_CODE = "402156"

# How long a registration wait lasts by default: the registration statement's own
# 90-minute timeout, plus 5 minutes.
REGISTRATION_WAIT_SECONDS = 95 * 60.0

# How long a wait keeps asking about an operation ID Snowflake doesn't know
# before it decides the ID is wrong.
REGISTRATION_NOT_FOUND_SECONDS = 60.0

# ``SHOW MODEL DEPLOYMENTS`` statuses that no longer block a drop. A FAILED or
# TERMINATED deployment still blocks it until the deployment is dropped.
ENDED_MODEL_DEPLOYMENT_STATUSES = frozenset({"DROPPED", "DELETED"})

# Connector QueryStatus names, grouped by the operation state they mean.
_SUCCEEDED_QUERY_STATUSES = frozenset({"SUCCESS"})
# ABORTING is a cancel still in progress, so it counts as running.
_CANCELLED_QUERY_STATUSES = frozenset({"ABORTED"})
_FAILED_QUERY_STATUSES = frozenset({"FAILED_WITH_ERROR", "FAILED_WITH_INCIDENT", "DISCONNECTED"})
_NOT_FOUND_QUERY_STATUSES = frozenset({"NO_DATA"})


def operation_state(query_status_name: str) -> str:
    """Map a connector ``QueryStatus`` name to an operation state."""
    name = str(query_status_name or "").upper()
    if name in _SUCCEEDED_QUERY_STATUSES:
        return OPERATION_SUCCEEDED
    if name in _CANCELLED_QUERY_STATUSES:
        return OPERATION_CANCELLED
    if name in _FAILED_QUERY_STATUSES:
        return OPERATION_FAILED
    if name in _NOT_FOUND_QUERY_STATUSES:
        return OPERATION_NOT_FOUND
    return OPERATION_RUNNING


def split_model_and_version(text: str) -> tuple[str, str | None]:
    """Split ``MODEL[/VERSION]`` at its last ``/`` outside double quotes."""
    if not isinstance(text, str) or not text.strip():
        raise ValueError("expected MODEL or MODEL/VERSION")
    quoted = False
    split_at = -1
    for index, char in enumerate(text):
        if char == '"':
            quoted = not quoted
        elif char == "/" and not quoted:
            split_at = index
    if quoted:
        raise ValueError(f"unbalanced double quote in {text!r}")
    if split_at < 0:
        return text.strip(), None
    model, version = text[:split_at].strip(), text[split_at + 1 :].strip()
    if not model or not version:
        raise ValueError(f"expected MODEL or MODEL/VERSION, got {text!r}")
    return model, version


def unquote_identifier(name: str) -> str:
    """Return the stored form of one SQL identifier: unquoted upper-case, or the quoted text."""
    name = name.strip()
    if len(name) >= 2 and name.startswith('"') and name.endswith('"'):
        return name[1:-1].replace('""', '"')
    return name.upper()


_SPEC_FIELD = re.compile(r'^\s*(kind|base_model)\s*:\s*"?([^"\n#]*?)"?\s*$', re.MULTILINE)


def parse_model_spec(text: str) -> dict[str, str | None]:
    """Read ``kind`` and ``base_model`` from a version's ``model/model.yaml``."""
    found: dict[str, str | None] = {OUT_KIND: None, OUT_BASE_MODEL: None}
    for key, value in _SPEC_FIELD.findall(text or ""):
        if found[key] is None and value.strip():
            found[key] = value.strip()
    return found


_LEADING_ERROR_CODE = re.compile(r"\s*(\d{6})\b")


def error_code(exc: BaseException) -> str | None:
    """The Snowflake error number of ``exc``, as six digits, or None.

    The connector's ``errno`` is used when it has one; otherwise only a code at the
    very start of the message counts, never digits inside it, such as a checkpoint
    named ``step_000604``.
    """
    errno = getattr(exc, "errno", None)
    if isinstance(errno, int) and errno > 0:
        return f"{errno:06d}"
    match = _LEADING_ERROR_CODE.match(str(exc))
    return match.group(1) if match else None


def readable_time(raw: Any) -> Any:
    """A SQL API timestamp (seconds since 1970, maybe followed by a zone offset) as ISO 8601 UTC.

    ``"1795121757.934"`` becomes ``"2026-11-19T20:55:57.934+00:00"``, as does the datetime
    the Connector reads. Anything else is returned as it is.
    """
    if isinstance(raw, datetime):
        return raw.astimezone(timezone.utc).isoformat(timespec="milliseconds")
    try:
        seconds = float(str(raw).split()[0])
    except (IndexError, ValueError):
        return raw
    return datetime.fromtimestamp(seconds, timezone.utc).isoformat(timespec="milliseconds")


def version_metadata(raw: Any) -> dict[str, Any]:
    """Parse a ``SHOW VERSIONS`` ``metadata`` cell; anything unreadable is ``{}``."""
    if isinstance(raw, dict):
        return raw
    if not isinstance(raw, str) or not raw.strip():
        return {}
    try:
        value = json.loads(raw)
    except ValueError:
        return {}
    return value if isinstance(value, dict) else {}


_IDENTIFIER = r'(?:[A-Za-z_][A-Za-z0-9_$]*|"(?:[^"]|"")+")'
_QUALIFIED_NAME_RE = re.compile(rf"{_IDENTIFIER}(?:\.{_IDENTIFIER}){{0,2}}")
_IDENTIFIER_RE = re.compile(_IDENTIFIER)


def require_model_name(name: str) -> str:
    """Return ``name`` if it is ``[[database.]schema.]name``, else raise (it goes into SQL)."""
    if not isinstance(name, str) or not _QUALIFIED_NAME_RE.fullmatch(name.strip()):
        raise ValueError(f"not a model name ([[database.]schema.]name): {name!r}")
    return name.strip()


def require_version_name(name: str) -> str:
    """Return ``name`` if it is one SQL identifier, else raise."""
    if not isinstance(name, str) or not _IDENTIFIER_RE.fullmatch(name.strip()):
        raise ValueError(f"not a version name: {name!r}")
    return name.strip()


def _name_parts(qualified: str) -> list[str]:
    parts, quoted, start = [], False, 0
    for index, char in enumerate(qualified):
        if char == '"':
            quoted = not quoted
        elif char == "." and not quoted:
            parts.append(qualified[start:index])
            start = index + 1
    parts.append(qualified[start:])
    return parts


def qualify_model_name(name: str, database: str, schema: str) -> str:
    """Return ``name`` as ``database.schema.name``, filling in missing parts.

    The deployments route resolves a short name against the session's defaults.
    """
    parts = _name_parts(require_model_name(name))
    if len(parts) == 1:
        parts = [database, schema, *parts]
    elif len(parts) == 2:
        parts = [database, *parts]
    return ".".join(parts)


def model_schema_and_name(name: str, database: str, schema: str) -> tuple[str, str]:
    """The ``database.schema`` that ``name`` is in, and its name in stored form.

    A part ``name`` leaves out is filled in from ``database`` and ``schema``.
    """
    parts = _name_parts(qualify_model_name(name, database, schema))
    return ".".join(parts[:-1]), unquote_identifier(parts[-1])


_UNQUOTED_NAME = re.compile(r"[A-Za-z_][A-Za-z0-9_$]*")


def sql_name_part(name: str) -> str:
    """``name`` as one part of a SQL name: as it is when SQL accepts it unquoted, else quoted.

    ``my-db`` becomes ``"my-db"``; ``MYDB``, ``mydb`` and ``"My DB"`` stay as they are.
    """
    name = name.strip()
    if _UNQUOTED_NAME.fullmatch(name) or (len(name) >= 2 and name[0] == name[-1] == '"'):
        return name
    return '"' + name.replace('"', '""') + '"'


def stored_sql_name_part(name: str) -> str:
    """``name`` as one part of a SQL name, spelled as Snowflake stores it.

    An unquoted part is upper-cased, as SQL stores it; anything else is quoted, as by
    :func:`sql_name_part`. ``my_db`` becomes ``MY_DB``, and ``my-db`` becomes ``"my-db"``.
    """
    name = name.strip()
    return name.upper() if _UNQUOTED_NAME.fullmatch(name) else sql_name_part(name)


def default_version_name(checkpoint_id: str) -> str:
    """The version a registration names when given none, as the server picks it.

    ``CP_<checkpoint>``, hyphens removed and upper-cased; an ID that already starts
    with ``cp_`` gets no second prefix (``cp_ep3`` becomes ``CP_EP3``).
    """
    name = checkpoint_id.replace("-", "").upper()
    return name if name.startswith("CP_") else "CP_" + name


def default_model_name(job_id: str) -> str:
    """The model a registration names when given none: ``JOB_<job>``, hyphens removed, upper-cased."""
    return "JOB_" + job_id.replace("-", "").upper()

