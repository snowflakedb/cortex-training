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

"""Unified training-metrics logging for the Cortex Training examples."""

from __future__ import annotations

import logging
import re
from typing import Any

logger = logging.getLogger(__name__)

_QUOTED_IDENTIFIER_RE = re.compile(r'^"(?:[^"]|"")+"$')
_NO_ACTIVE_SESSION_ERROR_CODE = "1403"


def _parse_experiment_name(experiment_name: str) -> tuple[str | None, str | None, str]:
    """Split ``[[database.]schema.]name`` into SQL identifier parts, respecting double quotes.

    Each returned part keeps its SQL identifier spelling (including quotes on quoted
    identifiers) so Snowflake's ``ExperimentTracking`` resolves it with the original
    case and characters intact.
    """
    if not isinstance(experiment_name, str):
        raise ValueError(f"experiment_name must be a string, got {type(experiment_name).__name__}")
    text = experiment_name.strip()
    if not text:
        raise ValueError("experiment_name must be non-empty")

    parts: list[str] = []
    start = 0
    in_quotes = False
    for index, char in enumerate(text):
        if char == '"':
            in_quotes = not in_quotes
        elif char == "." and not in_quotes:
            parts.append(text[start:index].strip())
            start = index + 1
    if in_quotes:
        raise ValueError(f"unterminated quote in experiment_name: {experiment_name!r}")
    parts.append(text[start:].strip())

    if len(parts) > 3 or any(not part for part in parts):
        raise ValueError(f"invalid experiment_name (expected [[database.]schema.]name): {experiment_name!r}")
    for part in parts:
        if '"' in part and not _QUOTED_IDENTIFIER_RE.fullmatch(part):
            raise ValueError(f"invalid quoted identifier in experiment_name: {experiment_name!r}")

    if len(parts) == 1:
        return None, None, parts[0]
    if len(parts) == 2:
        return None, parts[0], parts[1]
    return parts[0], parts[1], parts[2]


def _resolve_snowpark_session(client: Any, session: Any | None) -> tuple[Any, bool]:
    """Return ``(session, owns_session)``: injected, active, or newly created.

    Reuses an explicit ``session`` or the process's single active Snowpark session
    without taking ownership. Only calls ``client.create_snowpark_session()`` when
    no Snowpark session is active (error code 1403); ambiguous multi-session
    states (error code 1409) propagate rather than opening another session.
    """
    if session is not None:
        return session, False

    from snowflake.snowpark.context import get_active_session
    from snowflake.snowpark.exceptions import SnowparkSessionException

    try:
        active = get_active_session()
    except SnowparkSessionException as exc:
        if str(getattr(exc, "error_code", "")) != _NO_ACTIVE_SESSION_ERROR_CODE:
            raise
        active = None
    if active is not None:
        return active, False
    return client.create_snowpark_session(), True


def _close_quietly(resource: Any, label: str) -> None:
    try:
        resource.close()
    except Exception:
        logger.warning("Failed to close %s after setup error", label, exc_info=True)


class SnowflakeExperimentLogger:
    """Logs metrics to Snowflake experiment tracking.

    Same ``log_metrics`` / ``close`` interface as ``ml_log`` so it can be
    composed via :class:`_CompositeLogger`.
    """

    def __init__(
        self,
        session: Any,
        experiment_name: str,
        run_name: str,
        *,
        database_name: str | None = None,
        schema_name: str | None = None,
        owns_session: bool = False,
    ) -> None:
        self._exp: Any = None
        self._owned_session: Any | None = session if owns_session else None
        try:
            if database_name is None and schema_name is None:
                database_name, schema_name, bare_name = _parse_experiment_name(experiment_name)
            else:
                bare_name = experiment_name
            from snowflake.ml.experiment import ExperimentTracking

            location: dict[str, str] = {}
            if database_name is not None:
                location["database_name"] = database_name
            if schema_name is not None:
                location["schema_name"] = schema_name

            self._exp = ExperimentTracking(session=session, **location)
            # ExperimentTracking is a process-wide singleton, so passing the
            # qualified database and schema to set_experiment ensures metrics
            # land in the job's experiment even if an instance already existed
            # or the reused session points at another database/schema.
            self._exp.set_experiment(bare_name, **location)
            self._exp.start_run(run_name)
        except BaseException:
            _close_quietly(self, "Snowpark session")
            raise

    def __enter__(self) -> SnowflakeExperimentLogger:
        return self

    def __exit__(self, *_exc: Any) -> None:
        self.close()

    def log_params(self, params: dict[str, Any]) -> None:
        self._exp.log_params(params)

    def log_metrics(self, metrics: dict[str, float], step: int = 0, **kwargs: Any) -> None:
        self._exp.log_metrics(metrics, step=step)

    def close(self) -> None:
        session = self._owned_session
        if session is None:
            return
        self._owned_session = None
        try:
            session.close()
        finally:
            # ExperimentTracking keeps one process-wide instance bound to its
            # session; clear it when closing the session we created so a later
            # run in the same process does not inherit a closed session.
            exp = self._exp
            if exp is not None:
                exp_cls = type(exp)
                if getattr(exp_cls, "_instance", None) is exp and getattr(exp, "_session", None) is session:
                    exp_cls._instance = None


class _CompositeLogger:
    """Fans out ``log_metrics`` / ``close`` to multiple loggers."""

    def __init__(self, loggers: list[Any]) -> None:
        self._loggers = loggers

    def __enter__(self) -> _CompositeLogger:
        return self

    def __exit__(self, *_exc: Any) -> None:
        self.close()

    def __getattr__(self, name: str) -> Any:
        loggers = self.__dict__.get("_loggers")
        if loggers:
            return getattr(loggers[0], name)
        raise AttributeError(f"{type(self).__name__!r} object has no attribute {name!r}")

    def log_metrics(self, metrics: dict[str, float], step: int = 0, **kwargs: Any) -> None:
        for lg in self._loggers:
            lg.log_metrics(metrics=metrics, step=step, **kwargs)

    def close(self) -> None:
        first_error: BaseException | None = None
        for lg in self._loggers:
            try:
                lg.close()
            except BaseException as exc:
                if first_error is None:
                    first_error = exc
        if first_error is not None:
            raise first_error


def setup_logging(
    config: Any,
    *,
    client: Any | None = None,
    job_id: str | None = None,
    session: Any | None = None,
) -> _CompositeLogger:
    """Create a training-metrics logger, optionally with Snowflake experiment tracking.

    The returned logger supports ``with setup_logging(...) as ml_logger:`` as well
    as calling ``close()`` directly. When ``config.sf_tracking`` is true (with
    ``client`` and ``job_id``), the Snowflake experiment logger uses ``session``
    if provided, otherwise reuses the process's active Snowpark session, and only
    opens a new session via ``client.create_snowpark_session()`` when no session
    is active. Only a session created here is closed on exit / ``close()``.
    """
    from tinker_cookbook.utils import ml_log

    ml_logger = ml_log.setup_logging(
        log_dir=config.log_path,
        wandb_project=config.wandb_project,
        wandb_name=config.wandb_name,
        config=config,
        do_configure_logging_module=True,
    )
    if not getattr(config, "sf_tracking", False) or client is None or job_id is None:
        return _CompositeLogger([ml_logger])

    sf_logger: SnowflakeExperimentLogger | None = None
    try:
        run_info = client.get_experiment_run(job_id)
        database_name, schema_name, bare_name = _parse_experiment_name(run_info["experiment_name"])
        run_name = run_info["experiment_run_name"]
        resolved_session, owns_session = _resolve_snowpark_session(client, session)
        sf_logger = SnowflakeExperimentLogger(
            resolved_session,
            bare_name,
            run_name,
            database_name=database_name,
            schema_name=schema_name,
            owns_session=owns_session,
        )
        sf_logger.log_params(vars(config))
    except BaseException:
        if sf_logger is not None:
            _close_quietly(sf_logger, "Snowflake experiment logger")
        _close_quietly(ml_logger, "training logger")
        raise
    return _CompositeLogger([ml_logger, sf_logger])
