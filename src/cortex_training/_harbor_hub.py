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

"""``train`` and ``train-report``: RL on a Harbor Hub dataset, from one JSON file of settings.

The training loop is Arctic Platform's
``arctic_platform.integrations.harbor.training``, installed with
``pip install "cortex-training[harbor-hub]"``. These commands give it the
connection of the profile Cortex Training uses, start it in the background on
request, and read the directory a run writes.
"""

from __future__ import annotations

import argparse
import json
import logging
import subprocess
import sys
from pathlib import Path
from typing import Any
from typing import TextIO

from cortex_training.connection import pat_credentials

_INSTALL = 'pip install "cortex-training[harbor-hub]"'


def _training() -> Any:
    try:
        from arctic_platform.integrations.harbor import training
    except ImportError as exc:
        raise ValueError(f"`train` needs Arctic Platform's Harbor Hub training ({exc}); run: {_INSTALL}") from None
    return training


def _report() -> Any:
    try:
        from arctic_platform.integrations.harbor import report
    except ImportError as exc:
        raise ValueError(f"`train-report` needs Arctic Platform's Harbor Hub training ({exc}); run: {_INSTALL}") from None
    return report


def _backend(args: argparse.Namespace, stderr: TextIO) -> Any:
    """The Cortex connection of the profile, which must sign in with a PAT: a run outlives a browser sign-in."""
    from arctic_platform.client import CortexConfig

    credentials = pat_credentials(args.connection, config=args.config)
    for note in credentials.notes:
        stderr.write(f"warning: {note}\n")
    return CortexConfig(
        host=credentials.host,
        pat=credentials.pat,
        database=credentials.database,
        schema=credentials.schema,
        job_comment=args.comment,
    )


def _detach(args: argparse.Namespace, run_dir: Path) -> int:
    """Start this same command, without ``--detach``, in its own session; return its pid."""
    command = [sys.executable, "-m", "cortex_training"]
    if args.connection:
        command += ["--connection", args.connection]
    if args.config:
        command += ["--config", str(Path(args.config).resolve())]
    command += ["train", "--harbor-hub-dataset", args.harbor_hub_dataset, "--config", str(Path(args.train_config).resolve())]
    command += ["--run-dir", str(run_dir)]
    if args.comment:
        command += ["--comment", args.comment]
    run_dir.mkdir(parents=True, exist_ok=True)
    with (run_dir / "output.log").open("ab") as output:
        child = subprocess.Popen(command, stdin=subprocess.DEVNULL, stdout=output, stderr=subprocess.STDOUT, start_new_session=True)
    return child.pid


def train(args: argparse.Namespace, stdout: TextIO, stderr: TextIO) -> int:
    """Check, then run or start a run; print its summary as JSON."""
    training = _training()
    config = training.load_config(args.train_config)
    backend = _backend(args, stderr)
    progress = logging.StreamHandler(stderr)
    progress.setFormatter(logging.Formatter("%(asctime)s %(message)s", "%H:%M:%S"))
    platform_logger = logging.getLogger("arctic_platform")
    platform_logger.addHandler(progress)
    platform_logger.setLevel(logging.INFO)
    try:
        if args.check or args.detach:
            summary = training.run(args.harbor_hub_dataset, config, backend, check=True)
            if args.detach:
                run_dir = (args.run_dir or training.default_run_dir(args.harbor_hub_dataset)).expanduser().resolve()
                pid = _detach(args, run_dir)
                stderr.write(f"Started in the background. Follow it with: cortex-training train-report {run_dir}\n")
                summary = dict(summary, run_dir=str(run_dir), pid=pid, log=str(run_dir / "run.log"))
        else:
            summary = training.run(args.harbor_hub_dataset, config, backend, args.run_dir)
    except KeyboardInterrupt:
        stderr.write("interrupted; the run cancelled its Hub and Cortex jobs\n")
        return 130
    finally:
        platform_logger.removeHandler(progress)
    json.dump(summary, stdout, indent=None if getattr(args, "compact", False) else 2)
    stdout.write("\n")
    return 0


def train_report(args: argparse.Namespace, stdout: TextIO, stderr: TextIO) -> int:
    """Print a run's summary as JSON, and as a table on stderr."""
    report = _report()
    summary = report.summarize(Path(args.run_dir).expanduser())
    stderr.write(report.format_report(summary) + "\n")
    json.dump(summary, stdout, indent=None if getattr(args, "compact", False) else 2)
    stdout.write("\n")
    return 0


def add_parsers(subparsers: Any) -> None:
    """Add ``train`` and ``train-report``."""
    train_parser = subparsers.add_parser(
        "train",
        help="RL-train a model on a Harbor Hub dataset, with every setting in one JSON file.",
        description=(
            "RL-train a model on a Harbor Hub dataset. Harbor Hub runs each task's sandbox, agent and verifier; "
            "Cortex Training samples the agent's model calls and trains on them. Every setting is in the --config "
            "file ({} keeps the defaults); an unknown or invalid setting is refused before any GPUs are requested. "
            f"Needs HARBOR_API_KEY, a profile that signs in with a PAT, and {_INSTALL}."
        ),
    )
    train_parser.add_argument("--harbor-hub-dataset", required=True, metavar="ORG/NAME[@VERSION]")
    train_parser.add_argument(
        "--config", dest="train_config", required=True, metavar="FILE", help="JSON file of training settings."
    )
    train_parser.add_argument(
        "--check",
        action="store_true",
        help="Check the settings, the dataset, the Hub agent and secrets, and the Cortex connection; request no GPUs.",
    )
    train_parser.add_argument(
        "--detach",
        action="store_true",
        help="Check, then train in the background; print the run directory and the process id.",
    )
    train_parser.add_argument(
        "--run-dir", type=Path, help="Where the run writes (default ~/harbor-hub-runs/<dataset>-<time>)."
    )
    train_parser.add_argument(
        "--comment", help="Comment on the Cortex job (default: harbor hub <dataset> <model>)."
    )
    train_parser.add_argument("--compact", action="store_true", default=argparse.SUPPRESS, help="Print compact JSON.")

    report_parser = subparsers.add_parser(
        "train-report",
        help="Summarize a `train` run from its directory, while it runs or after.",
        description=(
            "Summarize a `train` run: whether it is running, its step, Cortex job and checkpoints, each step's "
            "metrics, held-out pass@1 with its standard error and change from the first evaluation, and why "
            "rollouts failed. JSON on stdout, a table on stderr. Reads only the run directory."
        ),
    )
    report_parser.add_argument("run_dir", metavar="RUN_DIR")
    report_parser.add_argument("--compact", action="store_true", default=argparse.SUPPRESS, help="Print compact JSON.")
