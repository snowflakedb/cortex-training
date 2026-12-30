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
import math
import subprocess
import sys
from pathlib import Path
from typing import Any
from typing import TextIO

from cortex_training._job_config import CATALOG_CONTEXTS
from cortex_training._job_config import _CatalogJobUnavailable
from cortex_training._job_config import make_config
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


# The CLI's global flags that would change where a run connects.
_CONNECTION_FLAGS = ("base_url", "host", "pat", "database", "schema", "endpoint", "no_verify_ssl")


def _backend(args: argparse.Namespace, stderr: TextIO) -> Any:
    """The Cortex connection of the profile, which must sign in with a PAT: a run outlives a browser sign-in."""
    from arctic_platform.client import CortexConfig

    ignored = [name for name in _CONNECTION_FLAGS if getattr(args, name, None)]
    if ignored:
        flags = ", ".join("--" + name.replace("_", "-") for name in ignored)
        raise ValueError(f"train takes its connection from a profile, not {flags}; pass --connection instead")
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


def _base_job(config: Any) -> dict[str, Any]:
    """The catalog's job for the model, hardware and context of ``config``."""
    given = config.model_fields_set
    if _only_evaluates(config):
        # Some models' sampling jobs are only filed as the ones that serve an adapter, which this run won't have.
        kinds = [dict(inference=True), dict(inference=True, lora=True)]
    else:
        kinds = [dict(rl=True, lora=config.lora_rank > 0)]
        if config.lora_rank > 0 and not given & {"lora_rank", "lora_target_modules"}:
            kinds.append(dict(rl=True, lora=False))  # The catalog trains some models only on their full weights.
    for kind in kinds:
        jobs = []
        for context in CATALOG_CONTEXTS:  # From the shortest.
            try:
                jobs.append(make_config(config.model_name, context, hardware=config.hardware, **kind))
            except _CatalogJobUnavailable:
                continue
            except FileNotFoundError as exc:
                raise ValueError(f"model_name: {exc}") from None
        if not jobs:
            continue
        needed = config.max_seq_len if "max_seq_len" in given else 0
        for job in jobs:
            if _settings(job, "sampling")["max_seq_len"] >= needed:
                return job
        longest = _settings(jobs[-1], "sampling")["max_seq_len"]
        raise ValueError(f"max_seq_len: the model catalog runs {config.model_name} on up to {longest} tokens")
    verb = "samples" if _only_evaluates(config) else "trains"
    how = "" if len(kinds) > 1 or verb == "samples" else " with a LoRA adapter" if kinds[0]["lora"] else " on its full weights"
    where = f" on {config.hardware}" if config.hardware else ""
    raise ValueError(f"model_name: the model catalog has no job that {verb} {config.model_name}{how}{where}")


# The config's own default suits an adapter. The catalog's rates suit supervised training: at its 1e-4, two RL
# steps on all of Qwen3.6-35B-A3B's weights took held-out solves from 88% to 0%, and at this rate from 75% to 81%.
_FULL_WEIGHTS_LEARNING_RATE = 5e-6


def _only_evaluates(config: Any) -> bool:
    """Whether the run needs no training job. Loading the checkpoint in ``start_from`` takes one."""
    return config.max_steps == 0 and config.start_from is None


def _settings(job: dict[str, Any], job_type: str) -> dict[str, Any]:
    """The settings of the job's ``job_type`` sub-job, or none if it has no such sub-job."""
    for sub_job in job["sub_job_configs"]:
        if sub_job["job_type"] == job_type:
            return sub_job["training_config" if job_type == "training" else "inference_config"]
    return {}


def catalog_job(config: Any) -> tuple[Any, dict[str, Any]]:
    """The Cortex job for a run's settings, from the model catalog, and the settings with the job's values filled in.

    The catalog decides everything the config file leaves out: GPUs, context
    length, adapter, and how the model is split across GPUs. Settings in the
    file change only their own part of the job. A run that only evaluates gets
    no training GPUs.
    """
    given = config.model_fields_set
    job = _base_job(config)
    training, sampling = _settings(job, "training"), _settings(job, "sampling")
    for sub_job in job["sub_job_configs"]:
        sub_job["seed"] = config.seed
        if "max_seq_len" in given:
            sub_job.get("training_config", sub_job.get("inference_config"))["max_seq_len"] = config.max_seq_len
    if "sampling_gpus" in given:
        width = (sampling.get("vllm_config") or {}).get("tensor_parallel_size") or 1
        if config.sampling_gpus % width:
            raise ValueError(f"sampling_gpus: this model samples on {width} GPUs at a time; use a multiple of {width}")
        sampling["n_gpus"] = config.sampling_gpus
    filled = dict(
        hardware=job["hardware"].lower(),
        max_seq_len=sampling["max_seq_len"],
        training_gpus=0,
        lora_rank=0,
        sampling_gpus=sampling["n_gpus"],
    )
    if not training:
        sampling.pop("peft_config", None)
    else:
        filled |= _fit_training(config, training, sampling)
    return type(config).model_validate(config.model_dump() | filled), job


def _fit_training(config: Any, training: dict[str, Any], sampling: dict[str, Any]) -> dict[str, Any]:
    """Apply the config's settings for training to the job, and return the job's values for all of them."""
    given = config.model_fields_set
    if "training_gpus" in given:
        _set_training_gpus(training, config.training_gpus)
    adapter = training.get("peft_config")
    if not adapter:
        rate = config.learning_rate if "learning_rate" in given else _FULL_WEIGHTS_LEARNING_RATE
        return dict(training_gpus=training["n_gpus"], max_seq_len=training["max_seq_len"], lora_rank=0, learning_rate=rate)
    if "lora_rank" in given:
        # At the catalog's scale, which is alpha over rank.
        alpha = adapter.get("lora_alpha", adapter["r"]) * config.lora_rank / adapter["r"]
        adapter.update(r=config.lora_rank, lora_alpha=int(alpha) if alpha.is_integer() else alpha)
    if "lora_target_modules" in given:
        adapter["target_modules"] = config.lora[1]
    sampling["peft_config"] = adapter
    targets = adapter["target_modules"]
    return dict(
        training_gpus=training["n_gpus"],
        max_seq_len=training["max_seq_len"],
        lora_rank=adapter["r"],
        lora_target_modules=targets if isinstance(targets, str) else ",".join(targets),
    )


def _set_training_gpus(training: dict[str, Any], gpus: int) -> None:
    """Train on ``gpus`` GPUs, splitting the model and loading each data-parallel rank as the catalog does."""
    split = math.lcm(training.get("sp_size") or 1, training.get("ep_size") or 1)
    if gpus % split:
        raise ValueError(f"training_gpus: this model is split over {split} GPUs; use a multiple of {split}")
    training["train_batch_size"] = training["train_batch_size"] * gpus // training["n_gpus"]
    training["n_gpus"] = gpus
    if "train_batch_size" in (training.get("ds_config") or {}):
        training["ds_config"]["train_batch_size"] = training["train_batch_size"]


def _detach(args: argparse.Namespace, run_dir: Path) -> int:
    """Start this same command, without ``--detach``, in its own session; return its pid."""
    command = [sys.executable, "-m", "cortex_training"]
    if args.connection:
        command += ["--connection", args.connection]
    if args.config:
        command += ["--config", str(Path(args.config).resolve())]
    command += ["train", "--harbor-hub-dataset", args.harbor_hub_dataset, "--config", str(Path(args.train_config).resolve())]
    command += ["--run-dir", str(run_dir)]
    if args.resume:
        command += ["--resume"]
    if args.comment:
        command += ["--comment", args.comment]
    run_dir.mkdir(parents=True, exist_ok=True)
    with (run_dir / "output.log").open("ab") as output:
        child = subprocess.Popen(command, stdin=subprocess.DEVNULL, stdout=output, stderr=subprocess.STDOUT, start_new_session=True)
    return child.pid


def train(args: argparse.Namespace, stdout: TextIO, stderr: TextIO) -> int:
    """Check, then run or start a run; print its summary as JSON."""
    training = _training()
    config, job = catalog_job(training.load_config(args.train_config))
    backend = _backend(args, stderr)
    progress = logging.StreamHandler(stderr)
    progress.setFormatter(logging.Formatter("%(asctime)s %(message)s", "%H:%M:%S"))
    platform_logger = logging.getLogger("arctic_platform")
    platform_logger.addHandler(progress)
    platform_logger.setLevel(logging.INFO)
    try:
        if args.check or args.detach:
            summary = training.run(
                args.harbor_hub_dataset, config, backend, args.run_dir, check=True, resume=args.resume, job=job
            )
            if args.detach:
                run_dir = (args.run_dir or training.default_run_dir(args.harbor_hub_dataset)).expanduser().resolve()
                pid = _detach(args, run_dir)
                stderr.write(f"Started in the background. Follow it with: cortex-training train-report {run_dir}\n")
                summary = dict(summary, run_dir=str(run_dir), pid=pid, log=str(run_dir / "run.log"))
        else:
            summary = training.run(
                args.harbor_hub_dataset, config, backend, args.run_dir, resume=args.resume, job=job
            )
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
    run_dir = Path(args.run_dir).expanduser()
    summary = report.summarize(run_dir)
    if args.compare:
        summary["comparison"] = report.compare(run_dir, args.compare.expanduser())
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
    train_parser.add_argument("--harbor-hub-dataset", required=True, metavar="ORG/NAME[@VERSION][,...]")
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
        "--resume",
        action="store_true",
        help="Continue the run in --run-dir from its last checkpoint, or start it if it has none.",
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
    report_parser.add_argument(
        "--compare",
        type=Path,
        metavar="OTHER_RUN_DIR",
        help="Also compare the latest evaluation with another run's, on the tasks both were graded on.",
    )
    report_parser.add_argument("--compact", action="store_true", default=argparse.SUPPRESS, help="Print compact JSON.")
