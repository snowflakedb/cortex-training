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

"""Command-line implementation for Cortex Training job management."""

from __future__ import annotations

import argparse
import base64
import contextlib
import itertools
import json
import logging
import os
import re
import sys
import threading
from datetime import date
from datetime import datetime
from datetime import timedelta
from datetime import timezone
from pathlib import Path
from typing import Any
from typing import Callable
from typing import Iterator
from typing import Mapping
from typing import TextIO

from cortex_training._job_config import CATALOG_CONTEXTS
from cortex_training._job_config import CATALOG_HARDWARE
from cortex_training._job_config import make_catalog_config
from cortex_training.model_deployment import DEPLOYMENT_STATUSES_WITHOUT_ENDPOINT
from cortex_training.model_deployment import OUT_BASE_URL
from cortex_training.model_deployment import OUT_DEPLOYMENT
from cortex_training.model_deployment import OUT_FAILURE
from cortex_training.model_deployment import OUT_MODEL
from cortex_training.model_deployment import OUT_NOTE
from cortex_training.model_deployment import OUT_NAME
from cortex_training.model_deployment import OUT_DEPLOYMENT_CLASS
from cortex_training.model_deployment import PRODUCTION_DEPLOYMENT_CLASS
from cortex_training.model_deployment import OUT_STATUS
from cortex_training.model_deployment import ModelDeploymentSpec
from cortex_training.model_deployment import _check_gateway_option
from cortex_training.model_deployment import _check_registration_options

logger = logging.getLogger(__name__)

_CONFIG_KEYS = {
    "base_url",
    "host",
    "pat",
    "database",
    "schema",
    "endpoint",
    "poll_interval",
    "poll_timeout",
    "no_verify_ssl",
    "verify_ssl",
}

_CONFIG_ALIASES = {
    "url": "base_url",
    "db": "database",
}

_LOGIN_STATE_ENV = "CORTEX_TRAINING_LOGIN_FILE"

# The statuses each `list --status` word matches, as on the account-level
# route: pending excludes placing, done takes the DONE older jobs show, and
# UNKNOWN rows match nothing.
_LIST_STATUS_FILTERS = {
    "pending": {"pending"},
    "placing": {"placing"},
    "initializing": {"initializing"},
    "running": {"running"},
    "failed": {"failed"},
    "cancelled": {"cancelled"},
    "terminated": {"terminated"},
    "active": {"pending", "placing", "initializing", "running"},
    "done": {"cancelled", "terminated", "done"},
}
# The --status words for each name what the account-level route calls them
# otherwise: it has no done (and so no word for the DONE older jobs show).
_ACCOUNT_LIST_STATUSES = {"done": "cancelled,terminated"}

# Status words the server can answer with that are not the ones it filters on:
# older rows, and states a backend ahead of the API layer reports.
_STATUS_ALIASES = {
    "queued": "pending",
    "creating": "initializing",
    "canceled": "cancelled",
    "completed": "done",
    "succeeded": "done",
    "error": "failed",
}

# `capacity --breakdown` choice -> get_capacity_breakdown() dimension.
_CAPACITY_BREAKDOWN_CHOICES = {
    "job-type": "job_type",
    "submitted-by": "submitted_by",
}


def _env(*names: str) -> str | None:
    for name in names:
        value = os.environ.get(name)
        if value:
            return value
    return None


def _normalize_host(host: str) -> str:
    for prefix in ("https://", "http://"):
        if host.startswith(prefix):
            host = host[len(prefix) :]
    return host.rstrip("/")


def _has_url_scheme(url: str) -> bool:
    return url.startswith("http://") or url.startswith("https://")


# The service rejects a GPU type the account does not support with this code.
_UNSUPPORTED_HARDWARE_CODE = "517604"


def _load_cortex_training_client_class():
    from cortex_training.client import CortexTrainingClient

    return CortexTrainingClient


def _load_forward_backward_payload_builder():
    from cortex_training.client import build_forward_backward_payload

    return build_forward_backward_payload


def _hardware_choices() -> list[str]:
    from cortex_training.client import Hardware

    return [member.value for member in Hardware]


_FRACTION_RE = re.compile(r"\.([0-9]+)")


def _created_epoch(raw: Any) -> float | None:
    if raw is None:
        return None
    created_at = str(raw).strip()
    if not created_at:
        return None
    if created_at.endswith("Z"):
        created_at = created_at[:-1] + "+00:00"
    # Before Python 3.11, fromisoformat takes only 3 or 6 fractional digits.
    created_at = _FRACTION_RE.sub(
        lambda match: "." + match.group(1)[:6].ljust(6, "0"), created_at, count=1
    )
    try:
        created = datetime.fromisoformat(created_at)
    except ValueError:
        return None
    if created.tzinfo is None:
        created = created.replace(tzinfo=timezone.utc)
    return created.timestamp()


def _jobs_latest_last(jobs: list[Any]) -> list[Any]:
    """Render jobs oldest-first so the newest entries land at the terminal."""
    dated_jobs = [
        (
            _created_epoch(job.get("created_at")) if isinstance(job, dict) else None,
            index,
            job,
        )
        for index, job in enumerate(jobs)
    ]
    if any(created is not None for created, _, _ in dated_jobs):
        return [
            job
            for _, _, job in sorted(
                dated_jobs,
                key=lambda item: (
                    item[0] is None,
                    item[0] if item[0] is not None else float("inf"),
                    item[1],
                ),
            )
        ]
    return list(reversed(jobs))


def _newest_jobs(jobs: list[Any], limit: int) -> list[Any]:
    """The ``limit`` newest jobs by ``created_at``, in the order given.

    A missing timestamp ranks oldest, so ``--limit`` drops those rows first;
    ties break toward the earlier row, the server answering newest first.
    """
    if limit >= len(jobs):
        return list(jobs)
    last = len(jobs) - 1

    def rank(item: tuple[int, Any]) -> tuple[float, int]:
        index, job = item
        created = _created_epoch(job.get("created_at")) if isinstance(job, dict) else None
        return (created if created is not None else float("-inf"), last - index)

    newest = sorted(enumerate(jobs), key=rank)[-limit:]
    return [job for _, job in sorted(newest)]


def _status_list(raw: str) -> str:
    """argparse type for --status: the comma list, lowercased, every word known."""
    words = [word.strip().lower() for word in raw.split(",")]
    for word in words:
        if word not in _LIST_STATUS_FILTERS:
            raise argparse.ArgumentTypeError(
                f"unknown status {word!r}; use a comma-separated list of "
                + ", ".join(_LIST_STATUS_FILTERS)
            )
    return ",".join(words)


def _list_statuses(words: str) -> set[str]:
    """The job statuses a --status list from _status_list keeps."""
    statuses: set[str] = set()
    for word in words.split(","):
        statuses |= _LIST_STATUS_FILTERS[word]
    return statuses


_DATE_RE = re.compile(r"[0-9]{4}-[0-9]{2}-[0-9]{2}")


def _utc_date(value: str) -> date:
    """argparse type for --since/--until: a YYYY-MM-DD date, read as a UTC day."""
    # Matched first because date.fromisoformat also takes forms such as 20261001.
    if _DATE_RE.fullmatch(value):
        try:
            return date.fromisoformat(value)
        except ValueError:
            pass
    raise argparse.ArgumentTypeError(f"expected a YYYY-MM-DD date, got {value!r}")


def _utc_midnight(day: date) -> float:
    return datetime(day.year, day.month, day.day, tzinfo=timezone.utc).timestamp()


def _same_name(wanted: str, actual: Any) -> bool:
    # Rows carry names as stored. SQL identifier rules, as the server applies to
    # submitted_by: an unquoted name means its uppercase form, a "quoted" one
    # exactly what is between the quotes.
    if len(wanted) > 1 and wanted[0] == wanted[-1] == '"':
        wanted = wanted[1:-1].replace('""', '"')
    else:
        wanted = wanted.upper()
    return isinstance(actual, str) and actual == wanted


def _status_filter(args: argparse.Namespace) -> Callable[[dict], bool]:
    """Whether a job's status is one --status keeps; every job's without it."""
    # Rows can carry an enum name (JOB_STATE_RUNNING) or an alias, so compare
    # on the normalized word rather than the raw field.
    from cortex_training.client import CortexTrainingClient

    statuses = None if args.status is None else _list_statuses(args.status)

    def keep(job: dict) -> bool:
        if statuses is None:
            return True
        word = CortexTrainingClient._normalize_job_status(job.get("status"))
        return _STATUS_ALIASES.get(word, word) in statuses

    return keep


def _list_filter(args: argparse.Namespace) -> Callable[[dict], bool]:
    """Build the list filters for the schema's jobs; --all has the server apply
    them, and checks the status again (see _cmd_list)."""
    status_kept = _status_filter(args)
    since = None if args.since is None else _utc_midnight(args.since)
    # --until names the last day kept, so the bound is the next midnight.
    until = None if args.until is None else _utc_midnight(args.until + timedelta(days=1))

    def keep(job: dict) -> bool:
        if not status_kept(job):
            return False
        if args.user is not None and not _same_name(args.user, job.get("submitted_by")):
            return False
        if since is None and until is None:
            return True
        created = _created_epoch(job.get("created_at"))
        return (
            created is not None
            and (since is None or created >= since)
            and (until is None or created < until)
        )

    return keep


def _positive_int(value: str) -> int:
    try:
        number = int(value)
    except ValueError:
        raise argparse.ArgumentTypeError(f"expected a whole number, got {value!r}") from None
    if number < 1:
        raise argparse.ArgumentTypeError(f"must be at least 1, got {number}")
    return number


def _add_model_deployment_common_args(parser: argparse.ArgumentParser) -> None:
    """Add ``--database``, ``--schema``, and ``--compact`` to a subcommand.

    They are also accepted before ``model-deployment``; SUPPRESS keeps a value
    given there unless the subcommand repeats the flag.
    """
    parser.add_argument(
        "--database",
        default=argparse.SUPPRESS,
        help="Database containing the model deployment.",
    )
    parser.add_argument(
        "--schema",
        default=argparse.SUPPRESS,
        help="Schema containing the model deployment.",
    )
    parser.add_argument(
        "--compact",
        action="store_true",
        default=argparse.SUPPRESS,
        help="Print compact JSON instead of pretty JSON.",
    )


def _add_model_deployment_positional_arg(
    parser: argparse.ArgumentParser,
    help_text: str = "The deployment (currently an sf-ct-<UUID> ID).",
) -> None:
    """Add the ``DEPLOYMENT`` positional argument naming one model deployment."""
    parser.add_argument("deployment", metavar="DEPLOYMENT", help=help_text)


def _add_model_deployment_timeout_arg(parser: argparse.ArgumentParser) -> None:
    """Add ``--timeout``, a per-command alias for the global ``--poll-timeout``."""
    parser.add_argument(
        "--timeout",
        dest="poll_timeout",
        type=float,
        default=argparse.SUPPRESS,
        metavar="SECONDS",
        help="Seconds to wait for READY before giving up (default: --poll-timeout).",
    )


# Printed by ``model-deployment create --help``.
_MODEL_DEPLOYMENT_SPEC_EXAMPLE = """\
example spec (base model):
  {
    "deployment": {"class": "EVALUATION", "min_replicas": 1,
                   "gpus_per_replica": 1, "gpu_type": "H200"},
    "source": {"type": "base_model", "model": "Qwen/Qwen3-1.7B"},
    "inference": {"max_seq_len": 8192}
  }

For a checkpoint, use:
  "source": {"type": "checkpoint", "job_id": "TRAINING_JOB_UUID",
             "checkpoint_id": "CHECKPOINT_ID"}

For a registered Model Registry version, use:
  "source": {"type": "registry_model", "model": "DB.SCHEMA.MODEL", "version": "V1"}

class is EVALUATION or PRODUCTION. A PRODUCTION deployment needs a checkpoint or
registry_model source and a "name" in "deployment" (letters, digits, _ and $,
not starting with a digit), and uses gpus_per_replica 1; a checkpoint source is
registered first (JOB_<job>/CP_<checkpoint>, or --model / --version). gpu_type
is H200, B200, or B300; gpus_per_replica is 1, 2, 4, or 8; and
min_replicas * gpus_per_replica must be at most 8 or a multiple of 8. Use
--dry-run to check a spec without creating anything.
"""


_LOGIN_DESCRIPTION = """\
Connect Cortex Training to your Snowflake account. Run this once when you start.

Cortex Training signs in with a Snowflake connection profile: a saved
connection that the Snowflake CLI (snow) and other Snowflake tools use too.
login helps you use a profile you already have, or create a new one, and
checks that:

  - it can sign in to your Snowflake account,
  - Cortex Training answers for that account, and
  - there is a database for Cortex Training to keep your training jobs and
    checkpoints in (we recommend CORTEX_TRAINING_DB).

These checks show the profile connects to Cortex Training. Your role may
still lack privileges that some operations need; if one is refused, its
error says which.

login never changes your existing profiles, and asks before it creates
anything. Your choice is saved in cortex-training/config.json in your
Snowflake folder (usually ~/.snowflake); login prints the files it uses.

examples:
  cortex-training login            # set up, or check your current setup
  cortex-training login training   # use the profile "training", or create it
  cortex-training login --convert-legacy-config ~/ct-config.json
                                   # turn an old JSON config into a profile
"""


def _add_model_common_args(parser: argparse.ArgumentParser) -> None:
    """Add ``--database``, ``--schema``, and ``--compact`` to a ``model`` subcommand."""
    parser.add_argument(
        "--database",
        default=argparse.SUPPRESS,
        help="Database of the training job and of the model (unless --model names one).",
    )
    parser.add_argument(
        "--schema",
        default=argparse.SUPPRESS,
        help="Schema of the training job and of the model (unless --model names one).",
    )
    parser.add_argument(
        "--compact",
        action="store_true",
        default=argparse.SUPPRESS,
        help="Print compact JSON instead of pretty JSON.",
    )


def _add_registration_timeout_arg(parser: argparse.ArgumentParser) -> None:
    """Add ``--timeout`` for the commands that wait for a registration."""
    parser.add_argument(
        "--timeout",
        dest="registration_timeout",
        type=float,
        default=None,
        metavar="SECONDS",
        help=(
            "Seconds to wait for the registration to finish before giving up "
            "(default: 5700, the registration's own 90-minute timeout plus 5 minutes)."
        ),
    )


def _add_model_parsers(subparsers) -> None:
    """Add the ``model`` command group: register, wait, cancel, list, drop."""
    model = subparsers.add_parser(
        "model",
        help="Register training checkpoints as Model Registry versions, and manage them.",
    )
    commands = model.add_subparsers(dest="model_command", required=True)

    register = commands.add_parser(
        "register",
        help="Register a saved weights-only checkpoint as a model version.",
        description=(
            "Register a completed weights-only checkpoint as a Snowflake Model "
            "Registry version. Without --model and --version the version is "
            "JOB_<job>/CP_<checkpoint>, in the job's database and schema; a "
            "checkpoint ID that already starts with cp_ gets no second prefix. "
            "Prints the registration's operation ID; --wait waits for it to finish."
        ),
    )
    _add_model_common_args(register)
    register.add_argument("--job", dest="job_id", required=True, help="The training job ID.")
    register.add_argument(
        "--checkpoint", dest="checkpoint_id", required=True, help="The saved checkpoint ID."
    )
    register.add_argument(
        "--model", help="Target model, [[database.]schema.]name. Created if it does not exist."
    )
    register.add_argument("--version", dest="model_version", help="Target version name.")
    register.add_argument("--comment", help="Comment stored on the new version.")
    register.add_argument(
        "--wait", action="store_true", help="Wait until the registration finishes."
    )
    _add_registration_timeout_arg(register)

    wait = commands.add_parser(
        "wait", help="Wait for a registration to finish and print its result."
    )
    _add_model_common_args(wait)
    _add_registration_timeout_arg(wait)
    wait.add_argument("operation", metavar="OPERATION", help="The registration's operation ID.")

    cancel = commands.add_parser(
        "cancel",
        help=(
            "Cancel a running registration and wait for its final status. A cancelled "
            "registration leaves nothing behind; one that already finished keeps its version."
        ),
    )
    _add_model_common_args(cancel)
    _add_registration_timeout_arg(cancel)
    cancel.add_argument("operation", metavar="OPERATION", help="The registration's operation ID.")

    list_versions = commands.add_parser(
        "list",
        help="List registered versions: kind, base model, and source job and checkpoint.",
    )
    _add_model_common_args(list_versions)
    list_versions.add_argument(
        "--job", dest="job_id", help="Only versions registered from this training job."
    )
    list_versions.add_argument(
        "--kind",
        type=str.upper,
        choices=("FULL", "LORA"),
        help="Only versions of this kind.",
    )

    drop = commands.add_parser(
        "drop",
        help="Drop a registered model, or one version with MODEL/VERSION.",
        description=(
            "Drop a registered Cortex Training model, or one of its versions "
            "(MODEL/VERSION). Other types of models are not dropped. If named "
            "model deployments still serve it, in any schema, nothing is dropped "
            "and they are listed. Snowflake also refuses the drop while a named "
            "deployment uses it; the command then reports that nothing was "
            "dropped. EVALUATION deployments are not checked; they keep no record "
            "of the version they serve."
        ),
    )
    _add_model_common_args(drop)
    drop.add_argument("target", metavar="MODEL[/VERSION]", help="[[database.]schema.]name[/version]")
    drop.add_argument(
        "--force",
        action="store_true",
        help="Skip the deployment check and send the drop (Snowflake still refuses it while a named deployment uses the model).",
    )


def build_parser(
    *,
    prog: str = "cortex-training",
    include_tui: bool = False,
) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog=prog,
        description="Manage Cortex Training jobs through the Cortex Training REST endpoint.",
    )
    from cortex_training import __version__

    parser.add_argument("--version", action="version", version=f"cortex-training {__version__}")
    parser.add_argument(
        "--config",
        default=_env("CORTEX_TRAINING_CONFIG"),
        help="Path to a reusable Cortex Training CLI config JSON file.",
    )
    parser.add_argument(
        "--connection",
        "-c",
        default=_env("CORTEX_TRAINING_CONNECTION"),
        help=(
            "Snowflake connection profile to use. Without it, the profile saved by "
            "`cortex-training login` is used, then your Snowflake default profile."
        ),
    )
    parser.add_argument(
        "--base-url",
        help="Base URL for a local or otherwise compatible server. Skips PAT auth.",
    )
    parser.add_argument(
        "--host",
        help="Snowflake account host for PAT auth.",
    )
    parser.add_argument(
        "--pat",
        help="Programmatic access token.",
    )
    parser.add_argument(
        "--database",
        help="Database containing the cortex-training endpoint.",
    )
    parser.add_argument(
        "--schema",
        help="Schema containing the cortex-training endpoint. Defaults to PUBLIC.",
    )
    parser.add_argument(
        "--endpoint",
        help="REST endpoint name. Defaults to cortex-training.",
    )
    parser.add_argument(
        "--no-verify-ssl",
        action="store_true",
        help="Disable SSL certificate verification for authenticated requests.",
    )
    parser.add_argument(
        "--poll-interval",
        type=float,
        help="Initial seconds between status polls while waiting.",
    )
    parser.add_argument(
        "--poll-timeout",
        type=float,
        help="Seconds to wait for a job or model deployment before giving up.",
    )
    parser.add_argument(
        "--compact",
        action="store_true",
        help="Print compact JSON instead of pretty JSON.",
    )
    parser.add_argument(
        "--job",
        "--job-id",
        dest="job",
        help="Job id for data-plane commands such as fwd-bwd.",
    )

    subparsers = parser.add_subparsers(dest="command", required=True)

    subparsers.add_parser(
        "account-info",
        help="Show the current Snowflake account locator, organization, and region.",
        description="Query the current Snowflake account using a connection profile and print JSON.",
    )
    subparsers.add_parser(
        "signup",
        help="Open the Snowflake trial signup page in your browser.",
    )
    subparsers.add_parser(
        "setup-pat",
        help="Create a PAT from a browser profile and use it for future Cortex Training calls.",
        description="Create and verify a PAT for your signed-in user, then select a new local PAT profile. "
        "Use --connection NAME before setup-pat to choose the browser profile.",
    )

    submit = subparsers.add_parser(
        "submit",
        help="Submit a Cortex Training job from JSON or the model catalog.",
    )
    submit.add_argument(
        "json_file",
        nargs="?",
        help="Path to CreateJob JSON, or '-' for stdin.",
    )
    submit.add_argument("--type", dest="catalog_type", choices=("sampling", "training", "rl"), help="Catalog job type.")
    submit.add_argument("--model", help="Exact catalog model ID, for example Qwen/Qwen3-0.6B.")
    submit.add_argument("--context", choices=CATALOG_CONTEXTS, help="Catalog context tier (default: standard).")
    submit.add_argument("--hardware", type=str.lower, choices=CATALOG_HARDWARE, help="Catalog GPU type (default: h200).")
    submit.add_argument("--replicas", type=_positive_int, help="Override the replica count for a catalog sampling job.")
    submit.add_argument("--job-id", help="Set or override the top-level job_id.")
    submit.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate and print the CreateJob body without sending it.",
    )
    submit.add_argument(
        "--wait",
        action="store_true",
        help="Wait until the submitted job reaches running.",
    )

    get = subparsers.add_parser(
        "get",
        help="Print one Cortex Training job's config, a CreateJob body that submit takes as it is.",
    )
    get.add_argument("job_id")
    get.add_argument(
        "--raw",
        action="store_true",
        help="Print the job's record as the service returns it: status, sub-job ids, times.",
    )

    checkpoints = subparsers.add_parser(
        "checkpoints",
        help="List checkpoints for one Cortex Training job.",
    )
    checkpoints.add_argument("job_id")

    list_jobs = subparsers.add_parser("list", help="List Cortex Training jobs.")
    list_jobs.add_argument(
        "--status",
        type=_status_list,
        help=(
            "Comma-separated statuses to keep: "
            + ", ".join(_LIST_STATUS_FILTERS)
            + ". active is pending through running; done is cancelled, terminated, "
            "and the DONE that older jobs show."
        ),
    )
    list_jobs.add_argument(
        "--all",
        action="store_true",
        help=(
            "List jobs across every available schema in the current account."
        ),
    )
    list_jobs.add_argument("--user", help="Keep jobs submitted by this user.")
    list_jobs.add_argument(
        "--since",
        type=_utc_date,
        metavar="YYYY-MM-DD",
        help="Keep jobs created on or after this date (a UTC day).",
    )
    list_jobs.add_argument(
        "--until",
        type=_utc_date,
        metavar="YYYY-MM-DD",
        help="Keep jobs created on or before this date (a UTC day).",
    )
    list_jobs.add_argument(
        "--limit",
        type=_positive_int,
        help="Print at most this many of the newest matching jobs.",
    )

    subparsers.add_parser(
        "models",
        help="List active models configured for new jobs.",
        description="List active models configured for new jobs.",
    )

    skills = subparsers.add_parser(
        "skills",
        help="Install the agent skill that helps coding agents check your Cortex Training setup.",
        description="Manage the cortex-training-setup agent skill that ships with this package.",
    )
    skills_commands = skills.add_subparsers(dest="skills_command", required=True)
    skills_install = skills_commands.add_parser(
        "install",
        help="Copy the skill into an agent's skills folder (default ~/.claude/skills).",
        description=(
            "Copy the cortex-training-setup skill into an agent's skills folder, replacing an earlier copy "
            "of it. Anything else in that folder is left alone."
        ),
    )
    skills_install.add_argument(
        "--dir",
        dest="skills_dir",
        default=None,
        help="Skills folder to install into (default ~/.claude/skills, where Claude Code loads skills).",
    )

    subparsers.add_parser(
        "status",
        help="Show where commands connect (profile, account, database) and why, without signing in.",
        description=(
            "Show where commands connect and why: the profile (or other connection) a command would use, "
            "its account, user, role and how it signs in, and the database and schema, each with where it "
            "came from. Reads only local files and the environment; it doesn't sign in. To check that a "
            "profile works, run `cortex-training login NAME`."
        ),
    )

    capacity = subparsers.add_parser(
        "capacity",
        help="Show reserved GPU capacity and current usage for the caller account.",
    )
    capacity.add_argument(
        "--hardware",
        choices=_hardware_choices(),
        help=(
            "Show only this GPU hardware. Omit to show capacity for every type "
            "your account supports; unsupported types are listed separately."
        ),
    )
    capacity.add_argument(
        "--breakdown",
        action="append",
        choices=tuple(_CAPACITY_BREAKDOWN_CHOICES),
        help=(
            "Also split in_use_gpus and pending_gpus by sub-job type "
            "(job-type) or by submitting user (submitted-by). Repeat to get "
            "both."
        ),
    )

    cancel = subparsers.add_parser("cancel", help="Cancel one Cortex Training job.")
    cancel.add_argument("job_id")

    wait = subparsers.add_parser("wait", help="Wait until one job reaches running.")
    wait.add_argument("job_id")

    fwd_bwd = subparsers.add_parser(
        "fwd-bwd",
        help="Run one forward-backward request from a readable payload JSON file.",
    )
    fwd_bwd.add_argument(
        "json_file",
        help="Path to fwd-bwd JSON, or '-' for stdin.",
    )

    step = subparsers.add_parser(
        "step",
        help="Run one optimizer step for a training job.",
    )
    step.add_argument(
        "--lr",
        type=float,
        default=1e-4,
        help="Learning rate for the optimizer step. Defaults to 1e-4.",
    )

    load = subparsers.add_parser(
        "load",
        help="Load a checkpoint into an already-created Cortex Training job.",
    )
    load.add_argument("checkpoint_id", help="Checkpoint id/tag to load.")
    load.add_argument(
        "--source-job-id",
        help="Load the checkpoint from another job's checkpoint store.",
    )
    load.add_argument(
        "--target-sub-job-id",
        dest="target_sub_job_id",
        help=(
            "Training sub-job to load the checkpoint into, e.g. JOB_ID:training:0. "
            "Use this when you need explicit routing control; a job has at most one "
            "training sub-job, so omitting it uses that sub-job. "
            "Use 'cortex-training get JOB_ID --raw' to discover available sub-job IDs."
        ),
    )
    load.add_argument(
        "--no-poll",
        action="store_true",
        help="Print the request id without polling for completion.",
    )

    generate = subparsers.add_parser(
        "generate",
        help="Generate text, images, or video from prompts on a running sampling job.",
    )
    generate_input = generate.add_mutually_exclusive_group(required=True)
    generate_input.add_argument(
        "json_file",
        nargs="?",
        help="Path to generate JSON, or '-' for stdin.",
    )
    generate_input.add_argument(
        "--prompt",
        action="append",
        help="Text prompt. Repeat for a batch or use '-' once to read a prompt from stdin.",
    )
    generate.add_argument("--max-tokens", type=_positive_int, help="Maximum generated tokens per prompt.")
    generate.add_argument("--temperature", type=_non_negative_float, help="Sampling temperature for all prompts.")
    generate.add_argument("--top-p", type=float, help="Nucleus sampling threshold for all prompts.")
    generate.add_argument(
        "--raw",
        action="store_true",
        help=(
            "Print the full JSON response, including token IDs when available. "
            "Generated images and videos are printed as base64."
        ),
    )
    generate.add_argument(
        "--media-dir",
        help=(
            "Folder to write generated images and videos to, as REQUEST_ID_I.EXT; "
            "their paths are printed. Defaults to the current directory."
        ),
    )

    weight_sync = subparsers.add_parser(
        "weight-sync",
        help="Sync weights from a training sub-job to one or more sampling sub-jobs.",
    )
    weight_sync.add_argument(
        "--source-sub-job-id",
        help="Training sub-job id. Defaults to JOB_ID:training:0.",
    )
    weight_sync.add_argument(
        "--target-sub-job-id",
        action="append",
        dest="target_sub_job_ids",
        help="Sampling sub-job id. Can be repeated. Defaults to JOB_ID:sampling:0.",
    )
    weight_sync.add_argument(
        "--operation-sub-job-id",
        help="Sub-job id used to route the operation envelope. Defaults to the source training sub-job id.",
    )
    weight_sync.add_argument(
        "--operation-sub-job-type",
        help="Sub-job type used to route the operation envelope.",
    )
    weight_sync.add_argument(
        "--weight-format",
        choices=("vllm", "hf", "lora"),
        help="Weight sync payload format. Use 'lora' for adapter-only sync.",
    )
    weight_sync.add_argument(
        "--no-poll",
        action="store_true",
        help="Print the request id without polling for completion.",
    )

    for command, job_parser in (
        ("fwd-bwd", fwd_bwd),
        ("step", step),
        ("load", load),
        ("generate", generate),
        ("weight-sync", weight_sync),
    ):
        job_parser.prog = f"{prog} --job JOB_ID {command}"
        job_parser.epilog = (
            "Required global option: --job JOB_ID (alias: --job-id JOB_ID). "
            "Place it before the subcommand."
        )

    download_log = subparsers.add_parser(
        "download-log",
        help="Download all log files for a Cortex Training job's experiment run.",
    )
    download_log.add_argument("job_id")
    download_log.add_argument(
        "--log-type",
        choices=("execution", "stdout"),
        default="execution",
        help=(
            "Log source to download: execution artifacts (default), or the "
            "reconstructed head-pod stdout/stderr console."
        ),
    )
    download_log.add_argument(
        "--output-dir",
        dest="output_dir",
        help=(
            "Directory to write log files into, grouped as "
            "<output_dir>/<sub_job_id>/<filename>. Created if missing. "
            "Defaults to the current working directory."
        ),
    )
    download_log.add_argument(
        "--resume",
        action="store_true",
        help=(
            "Continue an earlier download in the output directory and fetch "
            "only what is not already saved. For stdout that includes output an "
            "interrupted download already saved; for execution logs, files "
            "unchanged since the last download are skipped. Two downloads of "
            "the same directory at once are unsupported."
        ),
    )
    _add_chunk_download_arguments(download_log, "--log-type stdout")

    download_checkpoint = subparsers.add_parser(
        "download-checkpoint",
        help="Export and download one listed Cortex Training checkpoint.",
    )
    download_checkpoint.add_argument("job_id")
    download_checkpoint.add_argument("checkpoint_id")
    download_checkpoint.add_argument(
        "--output-dir",
        required=True,
        help="Directory to receive the export's relative file tree.",
    )
    download_checkpoint.add_argument(
        "--include",
        action="append",
        default=[],
        help=(
            "Download only filenames matching this shell-style glob. "
            "Repeatable; omitted means every file."
        ),
    )

    download_metrics = subparsers.add_parser(
        "download-metrics",
        help="Download and reconstruct GPU and training metrics for a Cortex Training job.",
    )
    download_metrics.add_argument("job_id")
    download_metrics.add_argument(
        "--output-dir",
        dest="output_dir",
        help=(
            "Directory to write <sub_job_id>/gpu.jsonl and "
            "<sub_job_id>/training.jsonl files. Created if missing. Defaults "
            "to the current working directory."
        ),
    )
    download_metrics.add_argument(
        "--resume",
        action="store_true",
        help=(
            "Continue an earlier metrics download in the output directory and "
            "fetch only metrics that are not already saved, including metrics "
            "an interrupted download already saved. Two downloads of the same "
            "directory at once are unsupported."
        ),
    )
    _add_chunk_download_arguments(download_metrics, None)

    model_deployment = subparsers.add_parser(
        "model-deployment",
        help="Create and manage EVALUATION and PRODUCTION model deployments.",
    )
    deployment_commands = model_deployment.add_subparsers(
        dest="model_deployment_command", required=True
    )

    deployment_create = deployment_commands.add_parser(
        "create",
        help="Create a deployment from a base model, checkpoint, or registered version.",
        description=(
            "Create an EVALUATION or PRODUCTION deployment. Checkpoint sources must "
            "name a completed Cortex Training weights-only checkpoint."
        ),
        epilog=_MODEL_DEPLOYMENT_SPEC_EXAMPLE,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    _add_model_deployment_common_args(deployment_create)
    deployment_create.add_argument(
        "--spec",
        "--spec-file",
        dest="spec_file",
        required=True,
        help=(
            "Deployment JSON file. --spec-file is a deprecated alias. "
            "Checkpoint sources require a completed weights-only save."
        ),
    )
    create_mode = deployment_create.add_mutually_exclusive_group()
    create_mode.add_argument(
        "--wait",
        action="store_true",
        help=(
            "Wait until the deployment reaches READY or a terminal failure "
            "state, then print its metadata."
        ),
    )
    create_mode.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate the spec and print it as it would be sent; create nothing.",
    )
    deployment_create.add_argument(
        "--register",
        action="store_true",
        help=(
            "For an EVALUATION deployment with a checkpoint source: first register "
            "the checkpoint as a model version, wait for it, then deploy that "
            "version. A PRODUCTION deployment with a checkpoint source always does."
        ),
    )
    deployment_create.add_argument(
        "--model",
        help=(
            "Model the checkpoint is registered into, [[database.]schema.]name "
            "(default JOB_<job>). Only when the checkpoint is registered."
        ),
    )
    deployment_create.add_argument(
        "--version",
        dest="model_version",
        help="Version name for the registered checkpoint (default CP_<checkpoint>).",
    )
    deployment_create.add_argument(
        "--gateway",
        help=(
            "For a PRODUCTION deployment: the AI Gateway to call it through. The "
            "output then shows that gateway's address (from SHOW AI GATEWAYS)."
        ),
    )
    _add_model_deployment_timeout_arg(deployment_create)

    deployment_list = deployment_commands.add_parser(
        "list",
        help=(
            "List model deployments in the database and schema. PRODUCTION entries "
            "also show their name and model. Use describe for details."
        ),
    )
    _add_model_deployment_common_args(deployment_list)
    deployment_list.add_argument(
        "--status",
        action="append",
        metavar="STATUS",
        help=(
            "Only list deployments in this status (e.g. READY, PENDING, DROPPED). "
            "Repeat to allow several."
        ),
    )

    deployment_describe = deployment_commands.add_parser(
        "describe",
        help="Show one model deployment's status, endpoint, and configuration.",
        description=(
            "Show one model deployment: status, base URL, database and schema, "
            "creator, owner role, and its configuration grouped under spec."
        ),
    )
    _add_model_deployment_common_args(deployment_describe)
    _add_model_deployment_positional_arg(
        deployment_describe,
        help_text="The deployment: an sf-ct-<UUID> ID, or the name of a PRODUCTION deployment.",
    )

    deployment_wait = deployment_commands.add_parser(
        "wait", help="Wait until one model deployment is READY or terminal."
    )
    _add_model_deployment_common_args(deployment_wait)
    _add_model_deployment_timeout_arg(deployment_wait)
    _add_model_deployment_positional_arg(
        deployment_wait,
        help_text="The deployment: an sf-ct-<UUID> ID, or the name of a PRODUCTION deployment.",
    )

    deployment_download_log = deployment_commands.add_parser(
        "download-log", help="Download logs for one model deployment."
    )
    _add_model_deployment_common_args(deployment_download_log)
    _add_model_deployment_positional_arg(deployment_download_log)
    deployment_download_log.add_argument(
        "--log-type",
        choices=("execution", "stdout"),
        default="execution",
    )
    deployment_download_log.add_argument(
        "--output-dir",
        help="Directory to write deployment logs. Defaults to the current directory.",
    )

    deployment_download_metrics = deployment_commands.add_parser(
        "download-metrics", help="Download metrics for one model deployment."
    )
    _add_model_deployment_common_args(deployment_download_metrics)
    _add_model_deployment_positional_arg(deployment_download_metrics)
    deployment_download_metrics.add_argument(
        "--output-dir",
        help="Directory to write deployment metrics. Defaults to the current directory.",
    )

    deployment_drop = deployment_commands.add_parser(
        "drop", help="Drop one model deployment. Safe to retry by ID."
    )
    _add_model_deployment_common_args(deployment_drop)
    _add_model_deployment_positional_arg(
        deployment_drop,
        help_text="The deployment: an sf-ct-<UUID> ID, or the name of a PRODUCTION deployment.",
    )

    _add_model_parsers(subparsers)

    login = subparsers.add_parser(
        "login",
        help="Connect Cortex Training to your Snowflake account (run this first).",
        description=_LOGIN_DESCRIPTION,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    login.add_argument(
        "login_name",
        nargs="?",
        metavar="NAME",
        help="A profile name to use, or to create if it doesn't exist. Leave it out to pick one.",
    )
    # The old forms, `login config.json` and `login --config config.json`, are
    # still parsed so they can explain what replaced them.
    login.add_argument(
        "--convert-legacy-config",
        dest="convert_legacy_config",
        metavar="PATH",
        help=(
            "Turn an old JSON config (host, PAT, database) into a Snowflake connection profile, "
            "and move its settings to config.json. The old file is kept. Asks before each step."
        ),
    )
    login.add_argument("--config", dest="login_config_option", help=argparse.SUPPRESS)

    if include_tui:
        subparsers.add_parser(
            "tui",
            help="Open the read-only Cortex Training logs and resources TUI.",
        )

    return parser


def _login_state_path() -> Path:
    override = _env(_LOGIN_STATE_ENV)
    if override:
        return Path(override).expanduser()
    config_home = _env("XDG_CONFIG_HOME")
    base = Path(config_home).expanduser() if config_home else Path.home() / ".config"
    return base / "cortex-training" / "login.json"


def _read_login_config_path() -> str | None:
    path = _login_state_path()
    if not path.exists():
        return None
    try:
        parsed = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"invalid cortex-training login state {path}: {exc}") from exc
    if not isinstance(parsed, dict):
        raise ValueError(f"invalid cortex-training login state {path}: expected object")
    config_path = parsed.get("config_path")
    if not isinstance(config_path, str) or not config_path:
        raise ValueError(f"invalid cortex-training login state {path}: missing config_path")
    return config_path


def _write_login_config_path(config_path: str) -> str:
    path = Path(config_path).expanduser()
    _load_config(str(path))
    saved_path = str(path.resolve())
    state_path = _login_state_path()
    state_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {"config_path": saved_path}
    state_path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    return saved_path


def _load_config(path: str | None, *, strict: bool = True) -> dict[str, Any]:
    """Read a legacy JSON config. ``strict=False`` ignores unknown keys."""
    if not path:
        return {}
    path_obj = Path(path).expanduser()
    try:
        parsed = json.loads(path_obj.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"invalid JSON in config {path}: {exc}") from exc
    if not isinstance(parsed, dict):
        raise ValueError("config JSON must be an object")

    if "connection" in parsed:
        connection = parsed["connection"]
        if not isinstance(connection, dict):
            raise ValueError("config connection must be an object")
        parsed = connection

    config: dict[str, Any] = {}
    unknown = []
    for key, value in parsed.items():
        normalized = _CONFIG_ALIASES.get(key, key)
        if normalized not in _CONFIG_KEYS:
            unknown.append(key)
            continue
        config[normalized] = value
    if unknown and strict:
        names = ", ".join(sorted(unknown))
        raise ValueError(f"unknown config key(s): {names}")
    return config


def _coalesce(*values: Any) -> Any:
    for value in values:
        if value is not None:
            return value
    return None


def _config_str(config: dict[str, Any], key: str) -> str | None:
    if key not in config or config[key] is None:
        return None
    if not isinstance(config[key], str):
        raise ValueError(f"config {key} must be a string")
    return config[key]


def _config_float(config: dict[str, Any], key: str) -> float | None:
    if key not in config or config[key] is None:
        return None
    if isinstance(config[key], bool) or not isinstance(config[key], (int, float)):
        raise ValueError(f"config {key} must be a number")
    return float(config[key])


def _config_bool(config: dict[str, Any], key: str) -> bool | None:
    if key not in config or config[key] is None:
        return None
    if not isinstance(config[key], bool):
        raise ValueError(f"config {key} must be a boolean")
    return config[key]


def _has_connection(
    base_url: str | None,
    host: str | None,
    pat: str | None,
    database: str | None,
) -> bool:
    return bool(database and (base_url or (host and pat)))


def _saved_profile() -> str | None:
    """The profile `cortex-training login` saved in config.json, if it still exists."""
    from cortex_training import _picker
    from cortex_training import _profiles

    try:
        name = _picker.load_config()[0].get("profile")
        # A saved name whose profile is gone doesn't replace a login.json that still works.
        return name if name and name in _profiles.read_profiles() else None
    except Exception:
        return None  # The picker reports a config.json or profile file it can't read.


def _select_config(args: argparse.Namespace, *, load_login: bool) -> dict[str, Any]:
    args._legacy_config_selected = False
    args._config_origin = None
    args._login_json_ignored = None
    args._login_json_profile = None
    strict = getattr(args, "_strict_config", True)
    if getattr(args, "connection", None):
        return {}

    if args.config:
        args._legacy_config_selected = True
        args._config_origin = "config file"
        return _load_config(args.config, strict=strict)

    if not load_login:
        return {}

    base_url = _coalesce(args.base_url, _env("CORTEX_TRAINING_BASE_URL"))
    host = _coalesce(args.host, _env("CORTEX_TRAINING_HOST", "SNOWFLAKE_HOST"))
    pat = _coalesce(args.pat, _env("CORTEX_TRAINING_PAT", "SNOWFLAKE_PAT"))
    database = _coalesce(
        args.database,
        _env("CORTEX_TRAINING_DATABASE", "SNOWFLAKE_DATABASE"),
    )
    if _has_connection(base_url, host, pat, database):
        return {}

    login_config = _read_login_config_path()
    if login_config is None:
        return {}
    if not Path(login_config).expanduser().is_file():
        return {}
    saved = _saved_profile()
    if saved:
        # A profile saved by the new `login` wins over the file the old `login` remembered.
        args._login_json_ignored = login_config
        args._login_json_profile = saved
        return {}
    args.config = login_config
    args._legacy_config_selected = True
    args._config_origin = "saved login"
    return _load_config(login_config, strict=strict)


# The old ways keep working, as a fallback while the profile path settles in.
_FUTURE = "will be deprecated in a future release."


def _resolve_args(
    args: argparse.Namespace,
    *,
    load_login: bool = True,
) -> argparse.Namespace:
    # The flags as typed, before the old lookup fills them in, for the picker and
    # for the deprecation notes below.
    typed = {name: getattr(args, name, None) for name in ("host", "pat", "database", "schema")}
    args._deprecations = []
    # The CLI and TUI read CORTEX_TRAINING_CONNECTION as --connection's default; note it.
    if getattr(args, "connection", None) and args.connection == _env("CORTEX_TRAINING_CONNECTION"):
        args._deprecations.append(
            f"CORTEX_TRAINING_CONNECTION {_FUTURE} Pass --connection NAME, or run "
            "`cortex-training login` to save the profile to use."
        )
    config = _select_config(args, load_login=load_login)
    profile_requested = bool(getattr(args, "connection", None))
    args.base_url = _coalesce(
        args.base_url,
        _config_str(config, "base_url"),
        None if profile_requested else _env("CORTEX_TRAINING_BASE_URL"),
    )
    args.host = _coalesce(
        args.host,
        _config_str(config, "host"),
        None
        if profile_requested
        else _env("CORTEX_TRAINING_HOST", "SNOWFLAKE_HOST"),
    )
    args.pat = _coalesce(
        args.pat,
        _config_str(config, "pat"),
        None
        if profile_requested
        else _env("CORTEX_TRAINING_PAT", "SNOWFLAKE_PAT"),
    )
    args.database = _coalesce(
        args.database,
        _config_str(config, "database"),
        _env("CORTEX_TRAINING_DATABASE", "SNOWFLAKE_DATABASE"),
    )
    args.schema = _coalesce(
        args.schema,
        _config_str(config, "schema"),
        _env("CORTEX_TRAINING_SCHEMA", "SNOWFLAKE_SCHEMA"),
    )
    args.endpoint = _coalesce(
        args.endpoint,
        _config_str(config, "endpoint"),
        _env("CORTEX_TRAINING_ENDPOINT"),
        "cortex-training",
    )
    args.poll_interval = _coalesce(
        args.poll_interval,
        _config_float(config, "poll_interval"),
        0.5,
    )
    args.poll_timeout = _coalesce(
        args.poll_timeout,
        _config_float(config, "poll_timeout"),
        1800.0,
    )
    if not args.no_verify_ssl:
        no_verify_ssl = _config_bool(config, "no_verify_ssl")
        verify_ssl = _config_bool(config, "verify_ssl")
        if no_verify_ssl is not None:
            args.no_verify_ssl = no_verify_ssl
        elif verify_ssl is not None:
            args.no_verify_ssl = not verify_ssl
    direct_credentials_present = any((args.base_url, args.host, args.pat))
    if profile_requested and direct_credentials_present:
        raise ValueError(
            "--connection cannot be combined with --base-url, --host, or --pat"
        )
    direct_connection_complete = bool(args.base_url or (args.host and args.pat))
    args.use_connection_profile = profile_requested or (
        not args._legacy_config_selected and not direct_connection_complete
    )
    if not args.use_connection_profile and args.schema is None:
        args.schema = "PUBLIC"
    args._typed = typed
    args._deprecations.extend(_old_connection_notes(args, typed))
    args._terminal_notes = _terminal_notes(args)
    return args


def _terminal_notes(args: argparse.Namespace) -> list[str]:
    """Notes worth showing someone at a terminal, but not scripts or CI logs.

    A ``login.json`` the saved profile overrides is kept on purpose, as the way
    back to the old config, so it gets a note rather than a warning to convert.
    """
    if not args.use_connection_profile or not getattr(args, "_login_json_ignored", None):
        return []
    from cortex_training import _picker

    return [
        f"{_login_state_path()} is ignored because profile {args._login_json_profile} is saved. "
        f'To use it again, remove "profile" from {_picker.config_path()}.'
    ]


def write_terminal_notes(args: argparse.Namespace, stream: TextIO) -> None:
    """Write ``args``' terminal notes to ``stream``, only if it is a terminal."""
    if not getattr(stream, "isatty", lambda: False)():
        return
    for note in getattr(args, "_terminal_notes", ()):
        stream.write(f"note: {note}\n")


def _old_connection_notes(args: argparse.Namespace, typed: Mapping[str, Any]) -> list[str]:
    """Warnings for the old ways this command connects with, each saying what replaces it.

    The old ways still work, as a fallback; they will be deprecated in a future release.
    """
    if args.base_url:
        return []  # A local or mock server, during development.
    if args.use_connection_profile:
        notes = []
        for name, flag in (("database", "--database"), ("schema", "--schema")):
            variable = f"SNOWFLAKE_{name.upper()}"
            if not typed[name] and not _env(f"CORTEX_TRAINING_{name.upper()}") and _env(variable):
                notes.append(f"{variable} {_FUTURE} Use {flag} or CORTEX_TRAINING_{name.upper()}.")
        return notes
    origin = getattr(args, "_config_origin", None)
    if origin is not None:
        if origin == "saved login":
            source = str(_login_state_path())
        elif _env("CORTEX_TRAINING_CONFIG") and args.config == _env("CORTEX_TRAINING_CONFIG"):
            source = "CORTEX_TRAINING_CONFIG"
        else:
            source = "--config"
        return [
            f"Signing in with an old JSON config ({args.config}, from {source}) {_FUTURE} "
            "Convert it into a Snowflake connection profile with "
            f"`cortex-training login --convert-legacy-config {args.config}`."
        ]
    if typed["host"] or typed["pat"]:
        return [
            f"Signing in with --host and --pat {_FUTURE} Run `cortex-training login` to set up a "
            "Snowflake connection profile (in CI, set CORTEX_TRAINING_HOST and CORTEX_TRAINING_PAT)."
        ]
    snowflake = [name for name in ("SNOWFLAKE_HOST", "SNOWFLAKE_PAT") if _env(name) and not _env(f"CORTEX_TRAINING_{name[10:]}")]
    if snowflake:
        return [
            f"{' and '.join(snowflake)} {_FUTURE} Run `cortex-training login` to set up a Snowflake "
            "connection profile (in CI, use CORTEX_TRAINING_HOST and CORTEX_TRAINING_PAT)."
        ]
    if _snowflake_profiles_exist():
        return [
            "CORTEX_TRAINING_HOST and CORTEX_TRAINING_PAT are used while you have a Snowflake "
            "connection profile. In a future release, the profile is used instead (they will apply "
            "only when no profile exists, in CI). Unset them to use your profile now."
        ]
    return []


def _snowflake_profiles_exist() -> bool:
    from cortex_training import _picker

    try:
        return bool(_picker.snowflake_profiles()[2])
    except Exception:
        return False


def _picker_choice(args: argparse.Namespace) -> Any:
    """The picker's choice for a command that uses a profile, as ``from_configs()`` makes it."""
    from cortex_training import _picker

    typed = getattr(args, "_typed", {})

    def given(name: str) -> str | None:
        # A flag wins; an old SNOWFLAKE_ variable is still honored (with a warning).
        if typed.get(name):
            return typed[name]
        if not _env(f"CORTEX_TRAINING_{name.upper()}"):
            return _env(f"SNOWFLAKE_{name.upper()}")
        return None

    return _picker.resolve(connection=args.connection, database=given("database"), schema=given("schema"))


def write_target_line(resolution: Any, stream: TextIO) -> None:
    """Say where a command connects, when that could surprise someone typing it.

    Only in a terminal, so scripts that read stderr never see it. Not for the
    profile ``cortex-training login`` saved, unless the database or schema is
    the fallback default.
    """
    if not getattr(stream, "isatty", lambda: False)():
        return
    sources = resolution.sources
    saved = resolution.profile is not None and sources["profile"].startswith("saved in ")
    if saved and "default" not in (sources["database"], sources["schema"]):
        return
    stream.write(target_line(resolution))


def _source_text(resolution: Any, key: str, flag: str) -> str:
    """Where the picker's ``key`` came from, in the words the target line and ``status`` use."""
    text = resolution.sources[key]
    if text == "passed in":
        return f"from {flag}"
    if text.startswith("saved in "):
        return "saved by cortex-training login"
    return text


def target_line(resolution: Any) -> str:
    """One line naming the profile (or CI host), database, and schema, and where each came from."""
    who = (
        f"profile {resolution.profile} ({_source_text(resolution, 'profile', '--connection')})"
        if resolution.profile is not None
        else f"host {resolution.host} ({resolution.sources['host']})"
    )
    return (
        f"→ {who} · database {resolution.database} ({_source_text(resolution, 'database', '--database')}) · "
        f"schema {resolution.schema} ({_source_text(resolution, 'schema', '--schema')})\n"
    )


def _normalize_connection_args(args: argparse.Namespace) -> argparse.Namespace:
    if args.base_url is None or _has_url_scheme(args.base_url):
        return args
    if args.pat and args.host is None:
        args.host = args.base_url
        args.base_url = None
        return args
    raise ValueError(
        "base_url must start with http:// or https://. For Snowflake PAT auth, use host instead of base_url."
    )


def parse_args(
    argv: list[str] | None = None,
    *,
    prog: str = "cortex-training",
    include_tui: bool = False,
) -> argparse.Namespace:
    parser = build_parser(prog=prog, include_tui=include_tui)
    args = parser.parse_args(argv)
    if args.command == "submit":
        if args.replicas is not None and (args.catalog_type != "sampling" or args.json_file is not None):
            parser.error("--replicas requires a catalog job with --type sampling")
        if args.json_file is None:
            if args.catalog_type is None or args.model is None:
                parser.error("submit requires a JSON file or both --type and --model")
        elif any(value is not None for value in (args.catalog_type, args.model, args.context, args.hardware)):
            parser.error("submit takes either a JSON file or catalog options (--type, --model, --context, --hardware)")
    if args.command == "generate":
        if args.json_file is not None and any(
            value is not None for value in (args.max_tokens, args.temperature, args.top_p)
        ):
            parser.error("--max-tokens, --temperature, and --top-p require --prompt; set sampling_params in JSON")
        if args.prompt and args.prompt.count("-") > 1:
            parser.error("generate accepts --prompt - only once")
        if args.top_p is not None and not 0 < args.top_p <= 1:
            parser.error("--top-p must be greater than 0 and at most 1")
        if args.raw and args.media_dir is not None:
            parser.error("--media-dir writes files without --raw; --raw prints media as base64")
    if args.command == "list":
        if args.since is not None and args.until is not None and args.since > args.until:
            parser.error("--since must not be later than --until")
        # --until is sent as the day after, which does not exist for the last date.
        if args.until == date.max:
            parser.error(f"--until must be earlier than {date.max}")
        if args.user is not None and not args.user.strip():
            parser.error("--user must not be empty")
    if args.command in ("login", "signup", "setup-pat", "skills"):
        return args

    dry_run = args.command == "submit" and args.dry_run
    args = _resolve_args(args, load_login=not dry_run)
    if dry_run:
        return args
    args = _normalize_connection_args(args)
    if args.use_connection_profile or args.command == "account-info":
        return args
    if not args.database:
        parser.error("provide --database or set CORTEX_TRAINING_DATABASE")
    if args.base_url is None and (args.host is None or args.pat is None):
        parser.error("provide --base-url for local/mock use, or both --host and --pat")
    return args


def build_client(args: argparse.Namespace, cortex_training_client_cls):
    kwargs = {
        "database": args.database,
        "schema": args.schema,
        "endpoint": args.endpoint,
        "poll_interval": args.poll_interval,
        "poll_timeout": args.poll_timeout,
    }
    # The TUI bounds every read (`cortex-training tui` sets these); the CLI
    # commands keep the client's defaults.
    for option in ("max_retries", "request_timeout"):
        value = getattr(args, option, None)
        if value is not None:
            kwargs[option] = value
    if args.base_url:
        return cortex_training_client_cls(base_url=args.base_url, **kwargs)
    # The program making the calls (client.surface), which the CLI and the TUI set on
    # their args: a profile client reports the login it is built with, so it must know
    # the surface before then. A --base-url client has no telemetry.
    surface = getattr(args, "telemetry_surface", None)
    if surface:
        kwargs["telemetry_surface"] = surface
    if args.use_connection_profile:
        args.resolution = _picker_choice(args)
        options = {key: kwargs[key] for key in kwargs if key not in ("database", "schema")}
        return cortex_training_client_cls._from_resolution(
            args.resolution, verify_ssl=not args.no_verify_ssl, **options
        )
    return cortex_training_client_cls._from_pat(
        host=_normalize_host(args.host),
        pat=args.pat,
        verify_ssl=not args.no_verify_ssl,
        **kwargs,
    )


def _read_json_object(path: str, stdin: TextIO) -> dict[str, Any]:
    if path == "-":
        raw = stdin.read()
    else:
        raw = Path(path).read_text(encoding="utf-8")
    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise ValueError(f"invalid JSON in {path}: {exc}") from exc
    if not isinstance(parsed, dict):
        raise ValueError("job JSON must be an object")
    return parsed


# Duplicated from client/core.py rather than imported: submit --dry-run must stay
# importable without pulling in the client (and therefore torch).
_LOG_PROBABILITY_JOB_TYPE_ALIASES = frozenset({"log_probability", "log_prob"})
_UNSUPPORTED_LOG_PROBABILITY_MESSAGE = (
    "log_probability sub-jobs are not currently supported"
)


def _normalized_job_type(job_type: Any) -> str:
    if not isinstance(job_type, str):
        return ""
    return job_type.strip().lower().removeprefix("job_type_")


def _is_log_probability_job_type(job_type: Any) -> bool:
    return _normalized_job_type(job_type) in _LOG_PROBABILITY_JOB_TYPE_ALIASES


def _reject_log_probability_sub_job(job_type: Any, *, location: str) -> None:
    if _is_log_probability_job_type(job_type):
        raise ValueError(f"{location}: {_UNSUPPORTED_LOG_PROBABILITY_MESSAGE}")


def _validate_create_job_body(body: dict[str, Any]) -> None:
    from cortex_training.client.core import _validate_raw_sub_job_configs

    sub_job_configs = body.get("sub_job_configs")
    if not isinstance(sub_job_configs, list) or not sub_job_configs:
        raise ValueError("job JSON must contain a non-empty sub_job_configs list")
    # Mirrors client.create_job_from_body; submit --dry-run never builds a client.
    training_sub_jobs = 0
    for index, cfg in enumerate(sub_job_configs):
        if not isinstance(cfg, dict):
            continue
        job_type = cfg.get("job_type")
        _reject_log_probability_sub_job(
            job_type, location=f"sub_job_configs[{index}].job_type"
        )
        if str(job_type or "").strip().lower() == "training":
            training_sub_jobs += 1
            if training_sub_jobs > 1:
                raise ValueError("at most one training sub-job is supported per job")
    _validate_raw_sub_job_configs(sub_job_configs)


def _print_json(value: Any, stdout: TextIO, *, compact: bool, sort_keys: bool = True) -> None:
    if compact:
        json.dump(value, stdout, separators=(",", ":"), sort_keys=sort_keys)
    else:
        json.dump(value, stdout, indent=2, sort_keys=sort_keys)
    stdout.write("\n")


def _format_error(exc: BaseException) -> str:
    """The ``error:`` text for ``exc``: its message, as the Python client raises it.

    The client ends an HTTP error's message with the service's code and
    message, then the explanation for the answer (see
    ``cortex_training.client.errors``). This adds only what the message lacks:
    the Snowflake request id; the raw response body when the message doesn't
    show the code and message read from it (a body that is not JSON or has
    neither, such as a validation ``detail`` list, or an error with its own
    text, such as a redirect or a chunk-group error, whose body has fields its
    text leaves out); and the explanation, for an error the client didn't
    explain, such as a refused SQL statement.
    """
    from cortex_training.client import errors

    response = getattr(exc, "response", None)
    if response is None:
        return _with_explanation(str(exc), exc)

    message = str(exc)
    parts = [message]
    request_id = errors.response_snowflake_request_id(response)
    if request_id and request_id not in message:
        parts.append(f"snowflake request id: {request_id}")

    body = (getattr(response, "text", "") or "").strip()
    error = errors.read_server_error(response)
    suffix = error.suffix if error else ""
    if body and not (suffix and suffix in message):
        if len(body) > 4000:
            body = body[:4000] + "...<truncated>"
        parts.append(f"response body: {body}")
    return _with_explanation("\n".join(parts), exc)


def _with_explanation(message: str, exc: BaseException) -> str:
    """``message``, then the explanation for ``exc`` on the lines under it, unless it is there already."""
    from cortex_training.client import errors

    explanation = errors.explanation_of(exc)
    if explanation and explanation not in message:
        return f"{message}\n{explanation}"
    return message


# The job record's status history: plain `get` prints it beside the config, and
# `submit` drops it.
_STATUS_HISTORY = "status_history"


def _cmd_submit(
    args: argparse.Namespace,
    client,
    stdout: TextIO,
    stdin: TextIO,
) -> int:
    if args.json_file is None:
        body = make_catalog_config(
            args.model, args.context or "standard", args.hardware, args.catalog_type, replicas=args.replicas
        )
    else:
        body = _read_json_object(args.json_file, stdin)
    body.pop(_STATUS_HISTORY, None)  # not config, so neither --dry-run nor the request has it
    _validate_create_job_body(body)
    if args.job_id is not None:
        body = dict(body)
        body["job_id"] = args.job_id

    if args.dry_run:
        _print_json(body, stdout, compact=args.compact)
        return 0

    response = client.create_job_from_body(body)
    if args.wait:
        job_id = response.get("job_id") or body.get("job_id")
        if not job_id:
            raise ValueError("submit --wait requires the create response to include job_id")
        response = client.wait_for_job(str(job_id))
    _print_json(response, stdout, compact=args.compact)
    return 0


def _cmd_get(args: argparse.Namespace, client, stdout: TextIO, stderr: TextIO) -> int:
    job = client.get_job(args.job_id)
    if args.raw:
        _print_json(job, stdout, compact=args.compact)
        return 0
    from cortex_training.client.core import _model_deployment_sub_job
    from cortex_training.client.core import create_job_body_from_job

    try:
        body = create_job_body_from_job(job)  # first: a record it cannot copy fails before another read
    except ValueError as exc:
        raise ValueError(f"{exc} (get --raw prints the job's record as the service returned it)") from None
    if _model_deployment_sub_job(job) is None:  # a deployment sets no experiment
        body = create_job_body_from_job(job, experiment_name=_job_experiment_name(client, args.job_id, stderr))
    history = job.get(_STATUS_HISTORY)
    if isinstance(history, list) and history:
        body[_STATUS_HISTORY] = history
    _print_json(body, stdout, compact=args.compact)
    return 0


def _job_experiment_name(client, job_id: str, stderr: TextIO) -> str | None:
    """The job's experiment, or None with a warning when the service does not say."""
    try:
        run = client.get_experiment_run(job_id)
        name = run.get("experiment_name") if isinstance(run, dict) else None
        if not isinstance(name, str) or not name:
            raise ValueError("the service sent no experiment_name")
        return name
    except (OSError, ValueError, RuntimeError) as exc:
        from cortex_training.client import errors

        # The error, on one line, in the parentheses; its explanation on the lines under the warning.
        explanation = errors.explanation_of(exc)
        message = str(exc)
        if explanation:
            message = message.removesuffix(explanation)
        message = " ".join(message.split()) or type(exc).__name__
        print(f"warning: could not read the job's experiment ({message}); experiment_name is null, "
              "so a job submitted from this gets an experiment of its own", file=stderr)
        if explanation:
            print(explanation.strip("\n"), file=stderr)
        return None


# The statuses the per-schema route can filter on by itself, reading only the jobs
# in that status where unfiltered it reads every job in the schema, in the order a
# job moves through them. Each maps to the status to ask for: the route's PENDING
# includes PLACING. Other statuses gain nothing from the route's filter, and it
# mishandles groups, comma lists and done.
_SERVER_LIST_STATUSES = {
    "pending": "pending",
    "placing": "pending",
    "initializing": "initializing",
    "running": "running",
}


def _schema_jobs(client, args: argparse.Namespace) -> list:
    """The configured schema's jobs that --status can keep, for _list_filter to
    filter: when every status it keeps is active, the jobs the route returns for
    each (one request per status), else every job."""
    statuses = None if args.status is None else _list_statuses(args.status)
    if not statuses or not statuses <= _SERVER_LIST_STATUSES.keys():
        return client.list_jobs()
    wanted = {_SERVER_LIST_STATUSES[word] for word in statuses}
    by_id: dict = {}
    unnamed = []
    # Asked in a job's own order, so one that moves on between requests is in a
    # later answer; a job in two answers keeps the later, so its newer status is
    # the one filtered.
    for status in dict.fromkeys(_SERVER_LIST_STATUSES.values()):
        if status not in wanted:
            continue
        for job in client.list_jobs(status=status):
            job_id = job.get("job_id")
            if job_id is None:
                unnamed.append(job)
            else:
                by_id[job_id] = job
    return [*by_id.values(), *unnamed]


def _cmd_list(args: argparse.Namespace, client, stdout: TextIO) -> int:
    if args.all:
        # The server filters on --status. Its status is checked here too, before
        # --limit counts the rows, in case an answer is wider than the CLI's
        # meaning: a pending that takes in placing, as the schema route's does.
        rows = client.iter_jobs(
            status=None if args.status is None else ",".join(
                _ACCOUNT_LIST_STATUSES.get(word, word) for word in args.status.split(",")
            ),
            submitted_by=args.user,
            created_after=args.since,
            # The server's bound is exclusive; --until names the last day kept.
            created_before=(
                None if args.until is None else args.until + timedelta(days=1)
            ),
            # No bigger than what gets printed; the server takes 1 to 1000.
            page_size=min(args.limit or 100, 1000),
        )
        jobs = list(itertools.islice(filter(_status_filter(args), rows), args.limit))
    else:
        keep = _list_filter(args)
        jobs = [job for job in _schema_jobs(client, args) if keep(job)]
    if args.limit is not None:
        jobs = _newest_jobs(jobs, args.limit)
    _print_json({"jobs": _jobs_latest_last(jobs)}, stdout, compact=args.compact)
    return 0


# Every key `status` prints, in order, so scripts (and the TUI) always get the same shape.
_STATUS_KEYS = (
    "version", "connection", "profile", "profile_source", "config_file", "base_url",
    "account", "host", "user", "role", "signs_in_with", "usable",
    "database", "database_source", "schema", "schema_source",
    "profile_file", "config_json", "warnings",
)


class _CapturedNotes(logging.Handler):
    """Collects the picker's notes (such as "Using database X from …") while they still reach stderr."""

    def __init__(self) -> None:
        super().__init__(level=logging.WARNING)
        self.notes: list[str] = []

    def emit(self, record: logging.LogRecord) -> None:
        self.notes.append(record.getMessage())


def _cmd_skills_install(args: argparse.Namespace, stdout: TextIO, stderr: TextIO) -> int:
    """Copy the packaged agent skill into an agent's skills folder, and say where."""
    from cortex_training import __version__
    from cortex_training import _skills

    root = Path(args.skills_dir).expanduser() if args.skills_dir else None
    try:
        target, replaced = _skills.install(root)
    except _skills.SkillsError as exc:
        stderr.write(f"error: {exc}\n")
        return 1
    done = "Updated" if replaced else "Installed"
    stderr.write(f"{done} the {_skills.SKILL_NAME} agent skill (cortex-training {__version__}) in {target}.\n")
    stderr.write('Ask your agent something like "check my Cortex Training setup".\n')
    _print_json({"skill": _skills.SKILL_NAME, "path": str(target), "version": __version__, "replaced": replaced}, stdout, compact=args.compact)
    return 0


def _write_skill_update_note(stderr: TextIO) -> None:
    """Say, in a terminal, when the installed agent skill no longer matches this version."""
    if not getattr(stderr, "isatty", lambda: False)():
        return
    from cortex_training import _skills

    note = _skills.update_note()
    if note:
        stderr.write(note + "\n")


def _cmd_status(args: argparse.Namespace, stdout: TextIO, stderr: TextIO) -> int:
    """Report where a command would connect and why, the way commands resolve it, without signing in."""
    from cortex_training import __version__
    from cortex_training import _login
    from cortex_training import _picker
    from cortex_training import _profiles

    report: dict[str, Any] = dict.fromkeys(_STATUS_KEYS)
    report["version"] = __version__
    warnings = list(getattr(args, "_deprecations", ()))
    if args.use_connection_profile and not args.base_url:
        captured = _CapturedNotes()
        picker_logger = logging.getLogger(_picker.__name__)
        picker_logger.addHandler(captured)
        try:
            resolution = _picker_choice(args)
        except _picker.PickerError as exc:
            stderr.write(f"error: {exc}\n")
            return 2
        finally:
            picker_logger.removeHandler(captured)
        warnings.extend(captured.notes)
        # The profile's own settings; the Connector may derive what's missing (a host from the account).
        values = _profiles.read_profiles().get(resolution.profile, {})
        hint = _login.describe_profile(values)
        report.update(
            connection="profile",
            profile=resolution.profile,
            profile_source=_source_text(resolution, "profile", "--connection"),
            account=values.get("account"),
            host=values.get("host"),
            user=values.get("user"),
            role=values.get("role"),
            signs_in_with=hint.sign_in or None,
            usable=hint.usable and hint.verdict != _login.WONT_SIGN_IN,
            database=resolution.database,
            database_source=_source_text(resolution, "database", "--database"),
            schema=resolution.schema,
            schema_source=_source_text(resolution, "schema", "--schema"),
        )
        # What commands would fail on, in the words login uses.
        if not hint.usable:
            warnings.append(f"Profile {resolution.profile} can't be used: {hint.summary}.")
        elif hint.verdict == _login.WONT_SIGN_IN:
            warnings.append(f"Profile {resolution.profile} likely won't sign in: it has {hint.sign_in}.")
        line = target_line(resolution)
    else:
        # A base URL, or an older connection method, which still decides as it did (with its warning).
        legacy = bool(getattr(args, "_legacy_config_selected", False))
        config = _load_config(args.config, strict=False) if legacy else {}
        typed = getattr(args, "_typed", {})

        def source(name: str, flag: str, env_names: tuple[str, ...], default: str = "default") -> str:
            if typed.get(name):
                return f"from {flag}"
            if _config_str(config, name):
                return "from the config file"
            env = next((env for env in env_names if _env(env)), None)
            return f"from {env}" if env else default

        report.update(
            connection="base_url" if args.base_url else ("config file" if legacy else "flags or environment"),
            config_file=args.config if legacy else None,
            base_url=args.base_url,
            host=_normalize_host(args.host) if args.host and not args.base_url else None,
            signs_in_with=None if args.base_url else "a programmatic access token",
            usable=True,
            database=args.database,
            database_source=source("database", "--database", ("CORTEX_TRAINING_DATABASE", "SNOWFLAKE_DATABASE")),
            schema=args.schema,
            schema_source=source("schema", "--schema", ("CORTEX_TRAINING_SCHEMA", "SNOWFLAKE_SCHEMA")),
        )
        if args.base_url:
            what = f"base URL {args.base_url}"
        else:
            what = f"old JSON config {args.config}" if legacy else f"host {report['host']} (flags or environment)"
        line = f"→ {what} · database {args.database} · schema {args.schema}\n"
    try:
        report["profile_file"] = str(_profiles.profile_file())
    except _profiles.ProfileFileError:
        report["profile_file"] = None
    report["config_json"] = str(_picker.config_path())
    report["warnings"] = warnings
    if getattr(stderr, "isatty", lambda: False)():
        stderr.write(line)
    _print_json(report, stdout, compact=args.compact, sort_keys=False)
    return 0


def _cmd_account_info(args: argparse.Namespace, stdout: TextIO, stderr: TextIO) -> int:
    import snowflake.connector

    from cortex_training.client.auth import _read_account_info

    profile_error = "account-info requires a Snowflake connection profile. Use --connection NAME."
    if not args.use_connection_profile or args._typed["host"] or args._typed["pat"]:
        raise ValueError(profile_error)
    profile = _picker_choice(args).profile
    if profile is None:
        raise ValueError(profile_error)

    # Browser authentication writes prompts to stdout. Keep stdout available for JSON.
    with (
        contextlib.redirect_stdout(stderr),
        contextlib.closing(snowflake.connector.connect(connection_name=profile)) as connection,
    ):
        row = _read_account_info(connection)
    _print_json(row, stdout, compact=args.compact, sort_keys=False)
    return 0


def _cmd_login(args: argparse.Namespace, stdin: TextIO, stdout: TextIO, stderr: TextIO) -> int:
    name = args.login_name
    if args.convert_legacy_config is not None:
        if name is not None:
            stderr.write("error: `login --convert-legacy-config PATH` takes no profile name; it asks for one.\n")
            return 2
        from cortex_training._convert import run_convert

        return run_convert(args.convert_legacy_config, stdin=stdin, stdout=stdout, stderr=stderr)
    old_form = args.login_config_option or (name is not None and ("." in name or "/" in name))
    if old_form:
        path = args.login_config_option or name
        stderr.write(
            f"warning: `cortex-training login {path}` (remembering a JSON config) {_FUTURE} "
            "Run `cortex-training login` to set up a Snowflake connection profile, or "
            f"`cortex-training login --convert-legacy-config {path}` to convert this file.\n"
        )
        config_path = _write_login_config_path(path)
        saved = _saved_profile()
        if saved:
            stderr.write(
                f"warning: profile {saved} is saved by `cortex-training login`, so commands use it and "
                f"ignore {path}. Run `cortex-training login --convert-legacy-config {path}` to use this file instead.\n"
            )
        _print_json({"config_path": config_path, "logged_in": True}, stdout, compact=args.compact)
        return 0
    from cortex_training._login import run_login

    return run_login(name, stdin=stdin, stdout=stdout, stderr=stderr)


def _cmd_capacity(args: argparse.Namespace, client, stdout: TextIO) -> int:
    dimensions = tuple(
        _CAPACITY_BREAKDOWN_CHOICES[choice] for choice in args.breakdown or ()
    )

    def lookup(hardware: str) -> dict:
        if dimensions:
            return client.get_capacity_breakdown(
                hardware=hardware, dimensions=dimensions
            )
        return client.get_capacity(hardware=hardware)

    if args.hardware is not None:
        capacity = lookup(args.hardware)
    else:
        capacity = _capacity_by_hardware(lookup)
    _print_json(_breakdown_last(capacity), stdout, compact=args.compact, sort_keys=False)
    return 0


def _breakdown_last(value: Any) -> Any:
    """``value`` with keys sorted, except that ``breakdown`` follows the totals."""
    if isinstance(value, dict):
        keys = sorted(value, key=lambda key: (key == "breakdown", key))
        return {key: _breakdown_last(value[key]) for key in keys}
    if isinstance(value, list):
        return [_breakdown_last(item) for item in value]
    return value


def _json_bool(value: Any, name: str) -> bool:
    if not isinstance(value, bool):
        raise ValueError(f"{name} must be a boolean")
    return value


def _cmd_fwd_bwd(
    args: argparse.Namespace,
    client,
    stdout: TextIO,
    stdin: TextIO,
) -> int:
    if not args.job:
        raise ValueError("provide --job JOB_ID for fwd-bwd")

    spec = _read_json_object(args.json_file, stdin)
    poll = _json_bool(spec.get("poll", True), "fwd-bwd poll")
    build_payload = _load_forward_backward_payload_builder()
    payload = build_payload(spec)

    request_id = client.forward_backward(args.job, payload)
    response = {
        "job_id": args.job,
        "payload_size_bytes": len(payload),
        "request_id": request_id,
    }
    if poll:
        response["result"] = client.poll_request(args.job, request_id)

    _print_json(response, stdout, compact=args.compact)
    return 0


def _cmd_step(args: argparse.Namespace, client, stdout: TextIO) -> int:
    if not args.job:
        raise ValueError("provide --job-id JOB_ID for step")

    request_id = client.step(args.job, learning_rate=args.lr)
    response = {
        "job_id": args.job,
        "learning_rate": args.lr,
        "request_id": request_id,
        "result": client.poll_request(args.job, request_id),
    }
    _print_json(response, stdout, compact=args.compact)
    return 0


def _cmd_load(args: argparse.Namespace, client, stdout: TextIO) -> int:
    if not args.job:
        raise ValueError("provide --job-id JOB_ID for load")

    request_id = client.load(
        args.job,
        checkpoint_id=args.checkpoint_id,
        source_job_id=args.source_job_id,
        target_sub_job_id=args.target_sub_job_id,
    )
    response = {
        "checkpoint_id": args.checkpoint_id,
        "job_id": args.job,
        "request_id": request_id,
    }
    if args.source_job_id is not None:
        response["source_job_id"] = args.source_job_id
    if args.target_sub_job_id is not None:
        response["target_sub_job_id"] = args.target_sub_job_id
    if not args.no_poll:
        response["result"] = client.poll_request(args.job, request_id)

    _print_json(response, stdout, compact=args.compact)
    return 0


def _cmd_generate(
    args: argparse.Namespace,
    client,
    stdout: TextIO,
    stdin: TextIO,
) -> int:
    if not args.job:
        raise ValueError("provide --job-id JOB_ID for generate")

    if args.prompt is None:
        spec = _read_json_object(args.json_file, stdin)
    else:
        sampling_options = {
            "max_tokens": args.max_tokens,
            "temperature": args.temperature,
            "top_p": args.top_p,
        }
        spec = {
            "prompts": [stdin.read() if prompt == "-" else prompt for prompt in args.prompt],
            "sampling_params": {key: value for key, value in sampling_options.items() if value is not None} or None,
        }
    payload = spec.get("payload", spec)
    if not isinstance(payload, dict):
        raise ValueError("generate payload must be an object")

    poll = _json_bool(spec.get("poll", True), "generate poll")
    wait_seconds = spec.get("wait_seconds")
    no_wait = wait_seconds is None or (type(wait_seconds) is int and wait_seconds == 0)
    # Nothing reads a waited result unless the CLI polls, and a waiting submit
    # still loses its 5xx and read-timeout retries, so reject the combination.
    if not poll and not no_wait:
        raise ValueError(
            'generate "wait_seconds" only helps when the CLI polls for the result; '
            f'remove it, or remove "poll": false; got {wait_seconds!r}'
        )
    prompts = payload.get("prompts")
    if not isinstance(prompts, list) or not prompts:
        raise ValueError("generate JSON must contain a non-empty prompts list")

    # A flat list of integers is one pre-tokenized prompt, not a batch of
    # single-token prompts, and the client encodes it that way. ``bool`` is an
    # ``int`` subclass, so exclude it rather than read [true, false] as tokens.
    single_tokenized = isinstance(prompts[0], int) and not isinstance(prompts[0], bool)
    prompt_count = 1 if single_tokenized else len(prompts)

    sampling_params = payload.get("sampling_params")
    if sampling_params is not None:
        if isinstance(sampling_params, list):
            if len(sampling_params) != prompt_count:
                raise ValueError("generate sampling_params list length must match prompts length")
            if any(item is not None and not isinstance(item, dict) for item in sampling_params):
                raise ValueError("generate sampling_params list items must be objects or null")
        elif not isinstance(sampling_params, dict):
            raise ValueError("generate sampling_params must be an object or list")

    strict = payload.get("strict")
    if strict is not None:
        strict = _json_bool(strict, "generate strict")

    submitted = client.generate(
        args.job,
        prompts=prompts,
        sampling_params=sampling_params,
        routing_key=payload.get("routing_key"),
        strict=strict,
        wait_seconds=wait_seconds,
    )
    if isinstance(submitted, str):
        request_id, result = submitted, None
    else:
        request_id, result = submitted.request_id, submitted.result
    response = {
        "job_id": args.job,
        "prompt_count": prompt_count,
        "request_id": request_id,
    }
    if poll:
        if result is None:
            result = client.poll_request(args.job, request_id)
        if not args.raw:
            lines = []
            files: list[tuple[Path, bytes]] = []
            media_dir = Path(args.media_dir if args.media_dir is not None else ".")
            results = result.get("results") if isinstance(result, dict) else None
            if not isinstance(results, list) or not results:
                raise RuntimeError("generate returned no results to print as text. Use --raw for the full response.")
            # Check every result before writing a file or a line, so a bad one leaves nothing behind.
            for index, item in enumerate(results, start=1):
                media = item.get("media") if isinstance(item, dict) else None
                if isinstance(media, list) and media:
                    for data, extension in _generated_media(media, index):
                        path = media_dir / f"{_media_file_stem(request_id)}_{len(files)}.{extension}"
                        files.append((path, data))
                        lines.append(str(path))
                    continue
                if not isinstance(item, dict) or not isinstance(item.get("text"), str):
                    raise RuntimeError(
                        f"generate result {index} did not contain text. Use --raw for the full response."
                    )
                lines.append(item["text"])
            taken = [str(path) for path, _ in files if path.exists()]
            if taken:
                raise RuntimeError(f"generate would overwrite {', '.join(taken)}. Pass another --media-dir.")
            if files:
                media_dir.mkdir(parents=True, exist_ok=True)
            written: list[Path] = []
            for path, data in files:
                # Never overwrite: a file of that name is another request's output. One that appeared since the
                # check above, or any other write error, stops the write and removes the files already written
                # (this one included), so nothing is left.
                try:
                    with path.open("xb") as handle:
                        written.append(path)
                        handle.write(data)
                except OSError as error:
                    # A taken name fails at open, before it is appended; a later error removes the partial file.
                    for done in written:
                        done.unlink(missing_ok=True)
                    if isinstance(error, FileExistsError):
                        raise RuntimeError(f"generate would overwrite {path}. Pass another --media-dir.") from None
                    raise RuntimeError(f"generate could not write {path}: {error}. Nothing was written.") from error
            stdout.write("\n".join(lines) + "\n")
            return 0
        response["result"] = _with_base64_media(result)

    _print_json(response, stdout, compact=args.compact)
    return 0


# A generated item's ``format`` (``png``, ``jpeg``, ``mp4``) is its file extension.
_MEDIA_FORMAT = re.compile(r"[a-z0-9]{1,8}")


def _media_file_stem(request_id: str) -> str:
    """``request_id`` for a file name; one that could leave the media folder is refused."""
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*", str(request_id)):
        raise RuntimeError(
            f"generate request id {request_id!r} cannot name a media file. Use --raw for the full response."
        )
    return str(request_id)


def _media_data_bytes(data: Any) -> bytes | None:
    """A media item's ``data`` (a 1-D ``uint8`` tensor, or bytes) as bytes; ``None`` for anything else."""
    if isinstance(data, (bytes, bytearray, memoryview)):
        return bytes(data)
    if hasattr(data, "numpy") and str(getattr(data, "dtype", "")) == "torch.uint8" and data.dim() == 1:
        return data.detach().cpu().contiguous().numpy().tobytes()
    return None


def _generated_media(media: list, index: int) -> list[tuple[bytes, str]]:
    """``(bytes, extension)`` for each item of result ``index``'s ``media`` list."""
    items = []
    for number, item in enumerate(media, start=1):
        fmt = item.get("format") if isinstance(item, dict) else None
        data = _media_data_bytes(item.get("data")) if isinstance(item, dict) else None
        if not isinstance(fmt, str) or not _MEDIA_FORMAT.fullmatch(fmt) or data is None:
            raise RuntimeError(
                f"generate result {index} media item {number} has no file to write. "
                "Use --raw for the full response."
            )
        items.append((data, fmt))
    return items


def _with_base64_media(result: Any) -> Any:
    """``result`` with each media item's ``data`` as base64 text and ``"encoding": "base64"``."""
    results = result.get("results") if isinstance(result, dict) else None
    if not isinstance(results, list):
        return result
    converted = []
    for item in results:
        media = item.get("media") if isinstance(item, dict) else None
        if isinstance(media, list):
            encoded = []
            for entry in media:
                data = _media_data_bytes(entry.get("data")) if isinstance(entry, dict) else None
                if data is not None:
                    entry = {**entry, "data": base64.b64encode(data).decode("ascii"), "encoding": "base64"}
                encoded.append(entry)
            item = {**item, "media": encoded}
        converted.append(item)
    return {**result, "results": converted}


def _cmd_weight_sync(args: argparse.Namespace, client, stdout: TextIO) -> int:
    if not args.job:
        raise ValueError("provide --job-id JOB_ID for weight-sync")

    source_sub_job_id = args.source_sub_job_id or f"{args.job}:training:0"
    target_sub_job_ids = args.target_sub_job_ids or [f"{args.job}:sampling:0"]
    request_id = client.weight_sync(
        args.job,
        source_sub_job_id=source_sub_job_id,
        target_sub_job_ids=target_sub_job_ids,
        weight_format=args.weight_format,
        sub_job_id=args.operation_sub_job_id,
        sub_job_type=args.operation_sub_job_type,
    )
    response = {
        "job_id": args.job,
        "request_id": request_id,
        "source_sub_job_id": source_sub_job_id,
        "target_sub_job_ids": target_sub_job_ids,
    }
    if args.weight_format is not None:
        response["weight_format"] = args.weight_format
    if not args.no_poll:
        response["result"] = client.poll_request(args.job, request_id)

    _print_json(response, stdout, compact=args.compact)
    return 0


_CHUNK_DOWNLOAD_COMMANDS = ("download-log", "download-metrics")


def _positive_int(value: str) -> int:
    try:
        parsed = int(value)
    except ValueError:
        raise argparse.ArgumentTypeError(f"expected a positive integer, got {value!r}")
    if parsed < 1:
        raise argparse.ArgumentTypeError(f"expected a positive integer, got {value!r}")
    return parsed


# More concurrent fetches than this only add load; the default is 16.
_MAX_PARALLEL = 128


def _parallel_count(value: str) -> int:
    parsed = _positive_int(value)
    if parsed > _MAX_PARALLEL:
        raise argparse.ArgumentTypeError(f"must be at most {_MAX_PARALLEL}, got {parsed}")
    return parsed


def _non_negative_float(value: str) -> float:
    try:
        parsed = float(value)
    except ValueError:
        raise argparse.ArgumentTypeError(f"expected a non-negative number, got {value!r}")
    if not parsed >= 0 or parsed == float("inf"):
        raise argparse.ArgumentTypeError(f"expected a non-negative number, got {value!r}")
    return parsed


def _add_chunk_download_arguments(parser: argparse.ArgumentParser, applies_to: str | None) -> None:
    suffix = f" Applies to {applies_to}." if applies_to else ""
    parser.add_argument(
        "--parallel",
        type=_parallel_count,
        default=None,
        metavar="N",
        help=f"Number of chunks to fetch at once, 1 to {_MAX_PARALLEL} (default: 16).{suffix}",
    )
    parser.add_argument(
        "--sub-job",
        dest="sub_job_ids",
        action="append",
        default=None,
        metavar="SUB_JOB_ID",
        help="Download only this sub-job. Repeat for more than one.",
    )
    parser.add_argument(
        "--strict",
        action="store_true",
        help=(
            "Stop on a chunk that cannot be decompressed instead of skipping it "
            f"and reporting it in skipped_chunks.{suffix}"
        ),
    )
    parser.add_argument(
        "--stale-after-minutes",
        type=_non_negative_float,
        default=10.0,
        metavar="MINUTES",
        help=(
            "Warn when a running job's newest saved chunk is older than this "
            "(default: 10). 0 turns off this and the other job-status notices "
            f"(a just-ended job, missing GPU metrics).{suffix}"
        ),
    )
    parser.add_argument(
        "--transfer-timeout",
        type=_non_negative_float,
        default=300.0,
        metavar="SECONDS",
        help=(
            "Give up on and retry a single file or chunk fetch, or listing, that "
            "takes longer than this (default: 300; 0 means no limit)."
        ),
    )


class _ArtifactProgressWriter:
    """Draw one updating terminal line. A redirected stderr gets the final line.

    Messages follow the download ``progress`` contract: a status without a
    newline replaces the current line, ``"\\n"`` ends it, and a message that
    already ends in a newline is printed as is. :meth:`warn` prints a full
    line without breaking the status line. Warnings come from download worker
    threads, so each update is written in one call under a lock.
    """

    def __init__(self, stderr: TextIO):
        self._lock = threading.Lock()
        self._stderr = stderr
        try:
            self._tty = stderr.isatty()
        except (OSError, ValueError):
            self._tty = False
        self._latest: str | None = None

    def __call__(self, message: str) -> None:
        with self._lock:
            if message == "\n":
                status, self._latest = self._latest, None
                if status is None:
                    return
                self._write("\n" if self._tty else status + "\n")
            elif message.endswith("\n"):
                self._write(message)
            else:
                self._latest = message
                if self._tty:
                    self._write("\r" + message)

    def warn(self, line: str) -> None:
        with self._lock:
            if self._tty and self._latest is not None:
                # Move off the status line, then redraw it below the warning.
                self._write("\n" + line + "\n\r" + self._latest)
            else:
                self._write(line + "\n")

    def _write(self, text: str) -> None:
        try:
            self._stderr.write(text)
            self._stderr.flush()
        except OSError:
            return


def _artifact_progress_writer(stderr: TextIO) -> _ArtifactProgressWriter:
    return _ArtifactProgressWriter(stderr)


def _chunk_download_options(
    args: argparse.Namespace, progress: Callable[[str], None]
) -> dict[str, Any]:
    return {
        "resume": args.resume,
        "max_workers": args.parallel,
        "progress": progress,
        "sub_job_ids": args.sub_job_ids,
        "strict": args.strict,
        "stale_after_seconds": (
            args.stale_after_minutes * 60 if args.stale_after_minutes else None
        ),
        "transfer_timeout_seconds": args.transfer_timeout or None,
    }


class _WarningLines(logging.Handler):
    def __init__(self, writer: _ArtifactProgressWriter):
        super().__init__(logging.WARNING)
        self._writer = writer
        self.setFormatter(logging.Formatter("warning: %(message)s"))

    def emit(self, record: logging.LogRecord) -> None:
        try:
            self._writer.warn(self.format(record))
        except Exception:
            self.handleError(record)


@contextlib.contextmanager
def _library_warnings_to(writer: _ArtifactProgressWriter) -> Iterator[None]:
    """Show the client's warnings (retries, skipped chunks) as ``warning:`` lines.

    Records still propagate, so a caller's own logging handlers see them too.
    """
    library = logging.getLogger("cortex_training")
    handler = _WarningLines(writer)
    library.addHandler(handler)
    try:
        yield
    finally:
        library.removeHandler(handler)


@contextlib.contextmanager
def _output_dir_lock(out_dir: Path) -> Iterator[None]:
    """Refuse to share a directory with a running TUI download of it.

    The TUI marks each cache directory it downloads into with a sibling lock
    file. Only an existing lock file is honored, so a plain CLI download never
    creates files outside its output directory.
    """
    from cortex_training._download_lock import DownloadLock

    lock = DownloadLock(out_dir)
    if lock.lock_path is None or not lock.lock_path.exists():
        yield
        return
    if not lock.try_acquire():
        raise RuntimeError(
            f"another download is using {out_dir}; close that job's view in the "
            "TUI or wait for its download to finish, then retry"
        )
    try:
        yield
    finally:
        lock.release()


def _cmd_download_log(
    args: argparse.Namespace, client, stdout: TextIO, stderr: TextIO
) -> int:
    out_dir = Path(args.output_dir).expanduser() if args.output_dir else Path.cwd()
    if args.log_type == "stdout":
        progress = _artifact_progress_writer(stderr)
        with _output_dir_lock(out_dir), _library_warnings_to(progress):
            logs = client.download_stdout_logs(
                args.job_id,
                out_dir,
                **_chunk_download_options(args, progress),
            )
        _print_json(
            {"job_id": args.job_id, "logs": logs},
            stdout,
            compact=args.compact,
        )
        return 0

    progress = _artifact_progress_writer(stderr)
    with _library_warnings_to(progress):
        saved = client.download_execution_logs(
            args.job_id,
            out_dir,
            resume=args.resume,
            sub_job_ids=args.sub_job_ids,
            progress=progress,
            transfer_timeout_seconds=args.transfer_timeout or None,
        )
    _print_json({"job_id": args.job_id, "logs": saved}, stdout, compact=args.compact)
    return 0


def _cmd_download_checkpoint(
    args: argparse.Namespace, client, stdout: TextIO, stderr: TextIO
) -> int:
    from cortex_training._checkpoint_download import download_checkpoint

    progress = _artifact_progress_writer(stderr)

    def on_progress(done: int, total: int, files_done: int, file_count: int) -> None:
        fraction = done / total if total else files_done / file_count
        filled = int(fraction * 20)
        bar = "#" * filled + "-" * (20 - filled)
        progress(
            f"Checkpoint [{bar}] {fraction:4.0%} "
            f"{done:,}/{total:,} bytes ({files_done}/{file_count} files)"
        )

    try:
        result = download_checkpoint(
            client,
            args.job_id,
            args.checkpoint_id,
            args.output_dir,
            args.include,
            on_progress=on_progress,
        )
    finally:
        progress("\n")
    _print_json(result, stdout, compact=args.compact)
    return 0


def _cmd_download_metrics(
    args: argparse.Namespace, client, stdout: TextIO, stderr: TextIO
) -> int:
    out_dir = Path(args.output_dir).expanduser() if args.output_dir else Path.cwd()
    progress = _artifact_progress_writer(stderr)
    with _output_dir_lock(out_dir), _library_warnings_to(progress):
        options = _chunk_download_options(args, progress)
        metrics = client.download_metrics(args.job_id, out_dir, **options)
        # The zone's own training-metric file: its own stream, under the same
        # stage root, written beside the GPU file (see download_training_metrics).
        try:
            training = client.download_training_metrics(args.job_id, out_dir, **options)
        except BaseException as exc:
            # The GPU stream has already committed its files: an interrupt or error
            # here must not report that nothing was saved (main() then offers
            # --resume), and the GPU result is still printed for whatever reads stdout.
            if metrics and not getattr(exc, "download_progress_saved", False):
                try:
                    exc.download_progress_saved = True  # type: ignore[attr-defined]
                except AttributeError:
                    pass
            if not isinstance(exc, KeyboardInterrupt):
                _print_json(
                    {"job_id": args.job_id, "metrics": metrics, "training_metrics": None},
                    stdout,
                    compact=args.compact,
                )
            raise
    _print_json(
        {"job_id": args.job_id, "metrics": metrics, "training_metrics": training},
        stdout,
        compact=args.compact,
    )
    return 0


class _InterruptedCommand(Exception):
    """Ctrl+C stopped a command; the message says what is still running."""


def _still_running_message(deployment_id: str) -> str:
    return (
        f"{deployment_id} is still running; run `cortex-training model-deployment "
        f"wait {deployment_id}` to keep waiting, or `cortex-training "
        f"model-deployment drop {deployment_id}` to release its GPUs"
    )


def _model_deployment_summary(metadata: dict) -> dict:
    """What ``create`` and ``wait`` print: ID, status, base URL, and failure.

    A PRODUCTION deployment's ``create`` also prints the model to send and a
    note on finding its AI Gateway.
    """
    summary = {
        key: metadata[key]
        for key in (OUT_DEPLOYMENT, OUT_STATUS, OUT_BASE_URL, OUT_MODEL, OUT_NOTE)
        if key in metadata
    }
    if OUT_FAILURE in metadata:
        summary[OUT_FAILURE] = metadata[OUT_FAILURE]
    return summary


def _with_gateway_endpoint(metadata: dict, created: dict) -> dict:
    """``metadata`` read back, with the AI Gateway endpoint ``create`` gave a PRODUCTION deployment.

    A read-back has no base URL for PRODUCTION. The gateway address from
    ``--gateway``, if any, is shown only while the deployment can serve.
    """
    if OUT_MODEL not in created:
        return metadata
    merged = {**metadata, OUT_MODEL: created[OUT_MODEL], OUT_NOTE: created[OUT_NOTE]}
    merged.pop(OUT_BASE_URL, None)
    if OUT_BASE_URL in created and metadata.get(OUT_STATUS) not in DEPLOYMENT_STATUSES_WITHOUT_ENDPOINT:
        merged[OUT_BASE_URL] = created[OUT_BASE_URL]
    return merged


def _cmd_model_deployment_create(
    args: argparse.Namespace,
    client,
    stdout: TextIO,
    stdin: TextIO,
    stderr: TextIO,
) -> int:
    """Run ``model-deployment create``, optionally waiting for ``READY``.

    A checkpoint registered first is named on stderr as soon as its operation
    starts, so stdout keeps only the deployment summary.
    """
    raw_spec = _read_json_object(args.spec_file, stdin)
    if args.dry_run:
        spec = ModelDeploymentSpec.from_dict(raw_spec)
        # The same refusals the real run gives, so a dry run accepts only what create does.
        # The gateway's name is only checked for its class: a dry run sends no request.
        _check_registration_options(
            spec,
            register=args.register,
            model=args.model or None,
            version=args.model_version or None,
        )
        _check_gateway_option(spec, args.gateway or None)
        _print_json(spec.to_public_spec(), stdout, compact=args.compact)
        return 0
    registration = {
        key: value
        for key, value in (
            ("register", args.register),
            ("model", args.model),
            ("version", args.model_version),
            ("gateway", args.gateway),
        )
        if value
    }
    try:
        output = client.create_model_deployment(
            raw_spec, _progress=_artifact_progress_writer(stderr), **registration
        )
    except KeyboardInterrupt as exc:
        # Ctrl+C during the registration wait: the registration keeps running,
        # and no deployment was created yet.
        running = getattr(exc, "registration", None)
        if not running:
            raise
        _print_json(running, stdout, compact=args.compact)
        stdout.flush()
        raise _InterruptedCommand(
            _registration_running_message(running["operation"])
            + ". Once it succeeds, run this command again to deploy the registered version"
        ) from None
    if args.wait:
        deployment_id = output[OUT_DEPLOYMENT]
        created = output
        try:
            output = _with_gateway_endpoint(client.wait_for_model_deployment(deployment_id), created)
        except KeyboardInterrupt:
            # Keep the deployment ID visible; the deployment keeps running and
            # is not dropped automatically.
            _print_json(_model_deployment_summary(output), stdout, compact=args.compact)
            stdout.flush()
            raise _InterruptedCommand(_still_running_message(deployment_id)) from None
        except Exception as exc:
            # Keep the deployment ID visible so a failed wait can be retried or
            # dropped, with the last status the wait saw rather than PENDING.
            output = _with_gateway_endpoint(getattr(exc, "deployment", None) or output, created)
            _print_json(_model_deployment_summary(output), stdout, compact=args.compact)
            stdout.flush()
            raise
    _print_json(_model_deployment_summary(output), stdout, compact=args.compact)
    return 0


def _cmd_model_deployment_list(args: argparse.Namespace, client, stdout: TextIO) -> int:
    """List IDs and statuses, with PRODUCTION names and models, oldest first."""
    deployments = _jobs_latest_last(client.list_model_deployments(status=args.status))
    rows = []
    for item in deployments:
        row = {OUT_DEPLOYMENT: item[OUT_DEPLOYMENT], OUT_STATUS: item[OUT_STATUS]}
        if item.get(OUT_DEPLOYMENT_CLASS) == PRODUCTION_DEPLOYMENT_CLASS:
            row["class"] = item[OUT_DEPLOYMENT_CLASS]
            row.update({key: item[key] for key in (OUT_NAME, OUT_MODEL) if key in item})
        rows.append(row)
    _print_json({"deployments": rows}, stdout, compact=args.compact)
    return 0


def _cmd_model_deployment_wait(args: argparse.Namespace, client, stdout: TextIO) -> int:
    """Run ``model-deployment wait``; prints the same summary as ``create``."""
    try:
        metadata = client.wait_for_model_deployment(args.deployment)
    except KeyboardInterrupt:
        raise _InterruptedCommand(_still_running_message(args.deployment)) from None
    _print_json(_model_deployment_summary(metadata), stdout, compact=args.compact)
    return 0


def _cmd_model_deployment_describe(
    args: argparse.Namespace, client, stdout: TextIO
) -> int:
    """Run ``model-deployment describe``."""
    _print_json(
        client.describe_model_deployment(args.deployment),
        stdout,
        compact=args.compact,
    )
    return 0


def _cmd_model_deployment_download_log(
    args: argparse.Namespace, client, stdout: TextIO
) -> int:
    """Run ``model-deployment download-log``."""
    output_dir = Path(args.output_dir).expanduser() if args.output_dir else Path.cwd()
    result = client.download_model_deployment_logs(
        args.deployment, output_dir, log_type=args.log_type
    )
    _print_json(result, stdout, compact=args.compact)
    return 0


def _cmd_model_deployment_download_metrics(
    args: argparse.Namespace, client, stdout: TextIO
) -> int:
    """Run ``model-deployment download-metrics``."""
    output_dir = Path(args.output_dir).expanduser() if args.output_dir else Path.cwd()
    result = client.download_model_deployment_metrics(
        args.deployment, output_dir
    )
    _print_json(result, stdout, compact=args.compact)
    return 0


def _cmd_model_deployment_drop(args: argparse.Namespace, client, stdout: TextIO) -> int:
    """Run ``model-deployment drop``."""
    result = client.drop_model_deployment(args.deployment)
    _print_json(result, stdout, compact=args.compact)
    return 0


def _cmd_model_deployment(
    args: argparse.Namespace,
    client,
    stdout: TextIO,
    stdin: TextIO,
    stderr: TextIO,
) -> int:
    """Dispatch a ``model-deployment`` subcommand to its handler."""
    command = args.model_deployment_command
    if command == "create":
        return _cmd_model_deployment_create(args, client, stdout, stdin, stderr)
    if command == "list":
        return _cmd_model_deployment_list(args, client, stdout)
    if command == "describe":
        return _cmd_model_deployment_describe(args, client, stdout)
    if command == "wait":
        return _cmd_model_deployment_wait(args, client, stdout)
    if command == "download-log":
        return _cmd_model_deployment_download_log(args, client, stdout)
    if command == "download-metrics":
        return _cmd_model_deployment_download_metrics(args, client, stdout)
    if command == "drop":
        return _cmd_model_deployment_drop(args, client, stdout)
    raise ValueError(f"unknown model-deployment command: {command}")


def _registration_running_message(operation: str) -> str:
    return (
        f"registration {operation} keeps running; run `cortex-training model wait "
        f"{operation}` to keep waiting, or `cortex-training model cancel {operation}` to stop it"
    )


def _registration_exit_code(result: Mapping[str, Any]) -> int:
    """0 for a finished or already-made version, 1 for a failed or cancelled one."""
    return 1 if result.get("status") in ("FAILED", "CANCELLED") else 0


def _cmd_model_register(args: argparse.Namespace, client, stdout: TextIO) -> int:
    """Run ``model register``, optionally waiting for it to finish."""
    result = client.register_checkpoint(
        args.job_id,
        args.checkpoint_id,
        model=args.model,
        version=args.model_version,
        comment=args.comment,
    )
    if args.wait and result.get("operation"):
        operation = result["operation"]
        try:
            result = client.wait_for_registration(operation, timeout=args.registration_timeout)
        except KeyboardInterrupt:
            _print_json(result, stdout, compact=args.compact)
            stdout.flush()
            raise _InterruptedCommand(_registration_running_message(operation)) from None
        except Exception as exc:
            # Keep the operation ID visible so a failed wait can be resumed or cancelled.
            _print_json(result, stdout, compact=args.compact)
            stdout.flush()
            exc.registration_hint = _registration_running_message(operation)
            raise
        result = _registered_after_lost_race(client, args, result)
    _print_json(result, stdout, compact=args.compact)
    return _registration_exit_code(result)


def _registered_after_lost_race(client, args: argparse.Namespace, result: dict) -> dict:
    """``result``, or ALREADY_REGISTERED when it lost a race to a registration of this checkpoint.

    A registration that another one beat fails with 002002 or 092917, while the
    version may still be this checkpoint's.
    """
    from cortex_training import model_registry as registry

    if (
        result.get(registry.OUT_STATUS) != registry.OPERATION_FAILED
        or result.get(registry.OUT_ERROR_CODE) not in registry.LOST_RACE_ERROR_CODES
    ):
        return result
    model = args.model or registry.default_model_name(args.job_id)
    # The version this registration tried to make: the one asked for, or the server's default.
    if args.model_version is not None:
        version = registry.unquote_identifier(args.model_version)
    else:
        version = registry.default_version_name(args.checkpoint_id)
    try:
        found = client.find_registered_version(
            model, args.job_id, args.checkpoint_id, version=version
        )
    except Exception:  # noqa: BLE001 - the registration's own failure is the answer
        logger.warning("could not check whether %s has a version from this checkpoint", model)
        return result
    if found is None:
        return result
    return {
        registry.OUT_OPERATION: result.get(registry.OUT_OPERATION),
        registry.OUT_STATUS: registry.OPERATION_ALREADY_REGISTERED,
        registry.OUT_MESSAGE: f"Version {found} of model {model} is already registered from this checkpoint",
    }


def _cmd_model(args: argparse.Namespace, client, stdout: TextIO) -> int:
    """Dispatch a ``model`` subcommand to its handler."""
    from cortex_training.model_registry import split_model_and_version

    command = args.model_command
    if command == "register":
        return _cmd_model_register(args, client, stdout)
    if command == "wait":
        result = client.wait_for_registration(args.operation, timeout=args.registration_timeout)
        _print_json(result, stdout, compact=args.compact)
        return _registration_exit_code(result)
    if command == "cancel":
        result = client.cancel_registration(args.operation, timeout=args.registration_timeout)
        _print_json(result, stdout, compact=args.compact)
        # Only a cancelled registration did what was asked; a finished one keeps its version.
        return 0 if result.get("status") == "CANCELLED" else 1
    if command == "list":
        rows = client.list_registered_versions(job_id=args.job_id, kind=args.kind)
        _print_json({"versions": rows}, stdout, compact=args.compact)
        return 0
    if command == "drop":
        model, version = split_model_and_version(args.target)
        result = client.drop_registered_model(model, version, force=args.force)
        _print_json(result, stdout, compact=args.compact)
        return 0 if result.get("dropped") else 1
    raise ValueError(f"unknown model command: {command}")


def _is_unsupported_hardware(exc: BaseException) -> bool:
    """Whether a capacity lookup failed only because the account lacks that GPU type."""
    response = getattr(exc, "response", None)
    if response is None:
        return False
    try:
        body = response.json()
    except Exception:
        return False
    if not isinstance(body, dict):
        return False
    code = str(body.get("code") or body.get("error_code") or "")
    message = str(body.get("message") or "")
    return code == _UNSUPPORTED_HARDWARE_CODE and "unsupported hardware" in message


def _capacity_by_hardware(lookup: Callable[[str], dict]) -> dict[str, Any]:
    """Capacity for every GPU type the account supports, plus the ones it does not."""
    supported: dict[str, Any] = {}
    unsupported: list[str] = []
    first_unsupported: BaseException | None = None
    for hardware in _hardware_choices():
        try:
            supported[hardware] = lookup(hardware)
        except Exception as exc:
            if not _is_unsupported_hardware(exc):
                raise
            unsupported.append(hardware)
            first_unsupported = first_unsupported or exc
    if not supported and first_unsupported is not None:
        raise first_unsupported
    return {"capacity_by_hardware": supported, "unsupported_hardware": unsupported}


def _run(
    args: argparse.Namespace,
    client_factory: Callable[[argparse.Namespace], Any],
    stdout: TextIO,
    stdin: TextIO,
    stderr: TextIO | None = None,
) -> int:
    stderr = stderr or sys.stderr
    if args.command == "account-info":
        return _cmd_account_info(args, stdout, stderr)
    if args.command == "signup":
        from cortex_training._login import run_signup

        return run_signup(stderr=stderr)
    if args.command == "setup-pat":
        from cortex_training._setup_pat import run_setup_pat

        return run_setup_pat(args.connection, stdin=stdin, stderr=stderr)
    if args.command == "login":
        code = _cmd_login(args, stdin, stdout, stderr)
        _write_skill_update_note(stderr)
        return code
    if args.command == "status":
        code = _cmd_status(args, stdout, stderr)
        _write_skill_update_note(stderr)
        return code
    if args.command == "skills":
        return _cmd_skills_install(args, stdout, stderr)

    if args.command == "submit" and args.dry_run:
        return _cmd_submit(args, None, stdout, stdin)

    if args.command == "download-log" and args.log_type != "stdout":
        # Execution logs are whole files, not chunks.
        for flag, value in (
            ("--parallel", args.parallel),
            ("--strict", args.strict),
            ("--stale-after-minutes", args.stale_after_minutes != 10.0),
        ):
            if value:
                raise ValueError(f"{flag} applies to --log-type stdout, not execution logs")

    client = client_factory(args)
    try:
        return _run_command(args, client, stdout, stdin, stderr)
    finally:
        _close_telemetry(client)


# A command sends its telemetry as it finishes, waiting at most this long: more
# than the second interpreter exit allows, which a first export (it looks the
# collector up, then posts) can need on a slow network.
CLI_TELEMETRY_CLOSE_SECONDS = 2.0


def _close_telemetry(client: Any) -> None:
    close = getattr(client, "close_telemetry", None)
    if close is None:
        return
    try:
        close(timeout=CLI_TELEMETRY_CLOSE_SECONDS)
    except Exception:  # noqa: BLE001 - telemetry must never change a command's outcome
        pass


def _run_command(
    args: argparse.Namespace,
    client: Any,
    stdout: TextIO,
    stdin: TextIO,
    stderr: TextIO,
) -> int:
    if args.command == "submit":
        return _cmd_submit(args, client, stdout, stdin)
    if args.command == "get":
        return _cmd_get(args, client, stdout, stderr)
    if args.command == "checkpoints":
        _print_json(
            {"checkpoints": client.list_checkpoints(args.job_id)},
            stdout,
            compact=args.compact,
        )
        return 0
    if args.command == "list":
        return _cmd_list(args, client, stdout)
    if args.command == "models":
        _print_json(
            {"models": client.list_models()},
            stdout,
            compact=args.compact,
        )
        return 0
    if args.command == "capacity":
        return _cmd_capacity(args, client, stdout)
    if args.command == "cancel":
        client.cancel_job(args.job_id)
        _print_json(
            {"cancelled": True, "job_id": args.job_id},
            stdout,
            compact=args.compact,
        )
        return 0
    if args.command == "wait":
        _print_json(client.wait_for_job(args.job_id), stdout, compact=args.compact)
        return 0
    if args.command == "fwd-bwd":
        return _cmd_fwd_bwd(args, client, stdout, stdin)
    if args.command == "step":
        return _cmd_step(args, client, stdout)
    if args.command == "load":
        return _cmd_load(args, client, stdout)
    if args.command == "generate":
        return _cmd_generate(args, client, stdout, stdin)
    if args.command == "weight-sync":
        return _cmd_weight_sync(args, client, stdout)
    if args.command == "download-log":
        return _cmd_download_log(args, client, stdout, stderr)
    if args.command == "download-checkpoint":
        return _cmd_download_checkpoint(args, client, stdout, stderr)
    if args.command == "download-metrics":
        return _cmd_download_metrics(args, client, stdout, stderr)
    if args.command == "model-deployment":
        return _cmd_model_deployment(args, client, stdout, stdin, stderr)
    if args.command == "model":
        return _cmd_model(args, client, stdout)
    raise ValueError(f"unknown command: {args.command}")


def main(
    argv: list[str] | None = None,
    *,
    prog: str = "cortex-training",
    include_tui: bool = False,
    client_factory: Callable[[argparse.Namespace], Any] | None = None,
    stdout: TextIO | None = None,
    stderr: TextIO | None = None,
    stdin: TextIO | None = None,
) -> int:
    stdout = stdout or sys.stdout
    stderr = stderr or sys.stderr
    stdin = stdin or sys.stdin

    args = None
    try:
        args = parse_args(argv, prog=prog, include_tui=include_tui)
        for note in getattr(args, "_deprecations", ()):
            stderr.write(f"warning: {note}\n")
        write_terminal_notes(args, stderr)
        dry_run = (args.command == "submit" and args.dry_run) or (
            args.command == "model-deployment"
            and args.model_deployment_command == "create"
            and args.dry_run
        )
        no_client = dry_run or args.command in ("account-info", "login", "signup", "setup-pat", "status", "skills")
        if client_factory is None and not no_client:
            cortex_training_client_cls = _load_cortex_training_client_class()

            def default_client_factory(parsed_args: argparse.Namespace) -> Any:
                from cortex_training.client import CLI_SURFACE

                # Its metrics say a command made the call (client.surface), its
                # sign-in's included (see build_client).
                parsed_args.telemetry_surface = CLI_SURFACE
                client = build_client(parsed_args, cortex_training_client_cls)
                client._telemetry_surface = CLI_SURFACE
                if getattr(parsed_args, "resolution", None) is not None:
                    write_target_line(parsed_args.resolution, stderr)
                return client

            client_factory = default_client_factory
        elif client_factory is None:

            def empty_client_factory(_parsed_args: argparse.Namespace) -> None:
                return None

            client_factory = empty_client_factory
        return _run(args, client_factory, stdout, stdin, stderr)
    except _InterruptedCommand as exc:
        print(f"interrupted; {exc}", file=stderr)
        return 130
    except KeyboardInterrupt as exc:
        command = getattr(args, "command", None)
        if command == "setup-pat":
            print("setup-pat interrupted", file=stderr)
            return 130
        if command == "download-checkpoint":
            print(
                "interrupted; rerun the same command to resume checkpoint downloads",
                file=stderr,
            )
            return 130
        if command not in _CHUNK_DOWNLOAD_COMMANDS:
            raise
        if not _resumable_download(args):
            print("interrupted", file=stderr)
        elif getattr(exc, "download_progress_saved", False):
            print(f"interrupted; {_RESUME_HINT}", file=stderr)
        else:
            print("interrupted before any output was saved", file=stderr)
        return 130
    except (OSError, ValueError, RuntimeError) as exc:
        print(f"error: {_format_error(exc)}", file=stderr)
        _print_resume_hint(args, exc, stderr)
        return 1
    except ModuleNotFoundError as exc:
        missing = exc.name or "a required package"
        print(
            f"error: missing Python dependency '{missing}'. "
            "Install the missing package, or install this repo first, "
            "for example: python3 -m pip install -e .",
            file=stderr,
        )
        return 1
    except Exception as exc:
        if not _is_connector_error(exc):
            raise
        print(f"error: {_format_connector_error(exc)}", file=stderr)
        _print_resume_hint(args, exc, stderr)
        return 1


_RESUME_HINT = (
    "downloaded chunks were saved. Run the same command with --resume to continue."
)
_FAILED_RESUME_HINT = (
    "Downloaded chunks were saved. Run the same command with --resume to continue."
)


def _resumable_download(args: argparse.Namespace | None) -> bool:
    command = getattr(args, "command", None)
    if command == "download-metrics":
        return True
    return command == "download-log" and getattr(args, "log_type", None) == "stdout"


def _print_resume_hint(args: argparse.Namespace | None, exc: BaseException, stderr: TextIO) -> None:
    if _resumable_download(args) and getattr(exc, "download_progress_saved", False):
        print(_FAILED_RESUME_HINT, file=stderr)
    registration_hint = getattr(exc, "registration_hint", None)
    if registration_hint:
        print(registration_hint, file=stderr)


def _is_connector_error(exc: BaseException) -> bool:
    try:
        from snowflake.connector import errors as sf
    except ImportError:  # pragma: no cover - the connector is a dependency
        return False
    return isinstance(exc, sf.Error)


def _format_connector_error(exc: BaseException) -> str:
    """A Snowflake connector error, its query id, then the explanation the client gives for it.

    Such as for a refused SQL statement on the job's Experiment, which the TUI
    explains the same way (see ``cortex_training.client.errors``).
    """
    message = str(exc).strip() or type(exc).__name__
    query_id = getattr(exc, "sfqid", None)
    if query_id and str(query_id) not in message:
        message += f"\nsnowflake query id: {query_id}"
    return _with_explanation(message, exc)


if __name__ == "__main__":
    raise SystemExit(main())
