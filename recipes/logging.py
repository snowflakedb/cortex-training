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

import json
import logging
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

# The modules setup_logging imports; only their absence falls back to JsonlLogger.
_TINKER_COOKBOOK_MODULES = ("tinker_cookbook", "tinker_cookbook.utils", "tinker_cookbook.utils.ml_log")


class SnowflakeExperimentLogger:
    """Logs metrics to Snowflake experiment tracking.

    Same ``log_metrics`` / ``close`` interface as ``ml_log`` so it can be
    composed via :class:`_CompositeLogger`.
    """

    def __init__(self, session: Any, experiment_name: str, run_name: str) -> None:
        from snowflake.ml.experiment import ExperimentTracking

        self._exp = ExperimentTracking(session=session)
        # The server returns a fully qualified experiment name
        # (``DB.SCHEMA.EXPERIMENT``); ExperimentTracking resolves against the
        # session's database and schema and only accepts a bare identifier.
        self._exp.set_experiment(experiment_name.rpartition(".")[2])
        self._exp.start_run(run_name)

    def log_params(self, params: dict[str, Any]) -> None:
        self._exp.log_params(params)

    def log_metrics(self, metrics: dict[str, float], step: int = 0, **kwargs: Any) -> None:
        self._exp.log_metrics(metrics, step=step)

    def close(self) -> None:
        pass


class JsonlLogger:
    """Appends each ``log_metrics`` call as one JSON line to ``<log_dir>/metrics.jsonl``."""

    def __init__(self, log_dir: str) -> None:
        path = Path(log_dir)
        path.mkdir(parents=True, exist_ok=True)
        self._file = (path / "metrics.jsonl").open("a", encoding="utf-8")

    def log_metrics(self, metrics: dict[str, float], step: int = 0, **kwargs: Any) -> None:
        self._file.write(json.dumps({"step": step, **metrics}, default=float) + "\n")
        self._file.flush()

    def close(self) -> None:
        self._file.close()


class _CompositeLogger:
    """Fans out ``log_metrics`` / ``close`` to multiple loggers."""

    def __init__(self, loggers: list[Any]) -> None:
        self._loggers = loggers

    def log_metrics(self, metrics: dict[str, float], step: int = 0, **kwargs: Any) -> None:
        for lg in self._loggers:
            lg.log_metrics(metrics=metrics, step=step, **kwargs)

    def close(self) -> None:
        for lg in self._loggers:
            lg.close()


def setup_logging(
    config: Any,
    *,
    client: Any | None = None,
    job_id: str | None = None,
) -> Any:
    """Create a training-metrics logger, optionally with Snowflake experiment tracking.

    Metrics are logged through ``tinker_cookbook``. When it is not installed and
    no ``wandb_project`` is set, they go to ``<log_path>/metrics.jsonl`` only.
    A ``wandb_project`` without ``tinker_cookbook`` raises, as does a
    ``tinker_cookbook`` that is installed but fails to import.
    """
    try:
        from tinker_cookbook.utils import ml_log
    except ModuleNotFoundError as exc:
        if exc.name not in _TINKER_COOKBOOK_MODULES:
            raise
        wandb_project = getattr(config, "wandb_project", None)
        if wandb_project:
            raise ModuleNotFoundError(
                f"wandb_project={wandb_project!r} logs to W&B through tinker_cookbook, which is not installed; "
                "install it (see recipes/README.md) or unset wandb_project to log to metrics.jsonl only",
                name=exc.name,
            ) from exc
        logger.info("tinker_cookbook is not installed, so metrics go to %s/metrics.jsonl only", config.log_path)
        ml_logger: Any = JsonlLogger(config.log_path)
    else:
        ml_logger = ml_log.setup_logging(
            log_dir=config.log_path,
            wandb_project=config.wandb_project,
            wandb_name=config.wandb_name,
            config=config,
            do_configure_logging_module=True,
        )
    if not getattr(config, "sf_tracking", False) or client is None or job_id is None:
        return ml_logger
    run_info = client.get_experiment_run(job_id)
    sf_logger = SnowflakeExperimentLogger(
        client.create_snowpark_session(),
        run_info["experiment_name"],
        run_info["experiment_run_name"],
    )
    sf_logger.log_params(vars(config))
    return _CompositeLogger([ml_logger, sf_logger])
