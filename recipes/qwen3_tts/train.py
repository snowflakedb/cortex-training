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
"""Fine-tune Qwen3-TTS-12Hz into a custom voice on the data ``prepare_data.py`` wrote, then save it.

    python -m recipes.qwen3_tts.train data_path=/path/to/lj_speech.pt

The saved weights-only checkpoint is a Qwen3-TTS custom-voice model that speaks as the job's speaker
(``training_config.qwen3_tts.speaker_name``); ``speak.py`` synthesizes held-out transcripts with it.
"""

from __future__ import annotations

import logging
import math
import time
from pathlib import Path
from typing import Any

import chz
from recipes.logging import setup_logging
from recipes.qwen3_tts.task import LOSS_FN
from recipes.qwen3_tts.task import SpeechData
from recipes.qwen3_tts.task import epoch_batches
from recipes.qwen3_tts.task import speech_batch
from recipes.utils import build_job
from recipes.utils import forward_backward
from recipes.utils import make_client
from recipes.utils import optimizer_step
from recipes.utils import running_job
from recipes.utils import save_checkpoint

logger = logging.getLogger(__name__)
logging.getLogger("httpx").setLevel(logging.WARN)
logging.getLogger("urllib3").setLevel(logging.WARN)

EXAMPLE_DIR = Path(__file__).resolve().parent


@chz.chz
class Config:
    # The file prepare_data.py wrote.
    data_path: str
    # Legacy JSON connection file. Omit it to use `connection` or the default profile.
    config: str | None = None
    # Snowflake connection profile name (connections.toml). Use config or connection, not both.
    connection: str | None = None
    job_id: str | None = None

    # The job is the model's catalog training file, then overrides.json; job_config= replaces both with a file.
    model: str = "Qwen/Qwen3-TTS-12Hz-0.6B-Base"
    context: str = "standard"
    hardware: str = "h200"
    job_config: str | None = None
    # None keeps the job's value. train_batch_size is the number of utterances a step trains on.
    lr: float | None = None
    train_batch_size: int | None = None

    epochs: float = 2.0
    max_steps: int | None = None
    seed: int = 42
    save_every: int = 0

    debug_image_tag: str | None = None
    log_path: str = "/tmp/cortex-training-examples/qwen3_tts"
    wandb_project: str | None = None
    wandb_name: str | None = None
    sf_tracking: bool = False


def job_body(config: Config) -> dict:
    """The training job: the catalog file, overrides.json, then ``config``."""
    return build_job(
        "training",
        model=config.model,
        context=config.context,
        hardware=config.hardware,
        job_config=config.job_config,
        example_dir=EXAMPLE_DIR,
        search_dirs=(EXAMPLE_DIR,),
        lr=config.lr,
        train_batch_size=config.train_batch_size,
        debug_image_tag=config.debug_image_tag,
    )


def training_sub_job(body: dict) -> dict:
    for sub in body.get("sub_job_configs") or ():
        if sub.get("job_type") == "training":
            return sub
    raise ValueError("job config has no training sub-job")


def save_voice(client: Any, job_id: str) -> dict[str, Any]:
    """Save a weights-only checkpoint: the custom-voice model, with the codec it speaks through."""
    saved = save_checkpoint(client, job_id, checkpoint_type="weights-only")
    if not saved.get("checkpoint_id"):
        raise RuntimeError(f"the save of job {job_id} returned no checkpoint id: {saved}")
    return saved


def cli_connection_flags(config: Config) -> str:
    """The ``cortex-training`` CLI's global flags for the connection this run used."""
    if config.config:
        return f"--config {config.config} "
    if config.connection:
        return f"--connection {config.connection} "
    return ""


def train(config: Config) -> dict[str, Any]:
    # setup_logging replaces these handlers once the job runs; until then this
    # keeps the created job id in the log, so an interrupted start can be cancelled.
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    body = job_body(config)
    training = training_sub_job(body)["training_config"]
    if training.get("model_provider") != "qwen3_tts":
        raise ValueError(f"the job trains with model_provider={training.get('model_provider')!r}, not 'qwen3_tts'")
    batch_size = int(training["train_batch_size"])
    speaker = (training.get("qwen3_tts") or {}).get("speaker_name", "speaker")

    data = SpeechData.load(config.data_path)
    steps_per_epoch = len(data.train) // batch_size
    total_steps = config.max_steps or max(1, math.floor(config.epochs * steps_per_epoch))
    logger.info(
        "training %d steps on %d utterances (%d steps per epoch, %d per step) as speaker %r",
        total_steps,
        len(data.train),
        steps_per_epoch,
        batch_size,
        speaker,
    )
    batches = epoch_batches(len(data.train), batch_size, config.seed)

    client = make_client(config.config, config.connection)
    saved: dict[str, Any] = {}
    with running_job(client, body, job_id=config.job_id) as job_id:
        ml_logger = setup_logging(config, client=client, job_id=job_id)
        for step in range(total_steps):
            started = time.time()
            rows = [data.train[i] for i in next(batches)]
            fwd_bwd = forward_backward(client, job_id, speech_batch(rows, data.ref_mel), processing={"loss_fn": LOSS_FN})
            step_result = optimizer_step(client, job_id)
            reported = fwd_bwd.get("metrics") or {}
            metrics: dict[str, float] = {
                "loss": float(fwd_bwd["avg_loss"]),
                "talker_loss": float(reported["qwen3_tts_talker_loss"]),
                "code_predictor_loss": float(reported["qwen3_tts_sub_talker_loss"]),
                "progress": step / total_steps,
                "epoch": step / max(steps_per_epoch, 1),
                "time_step": time.time() - started,
            }
            for key, value in (step_result.get("metrics") or {}).items():
                metrics[f"optim/{key}"] = value
            ml_logger.log_metrics(metrics=metrics, step=step)
            if step % 10 == 0 or step == total_steps - 1:
                logger.info(
                    "step %d/%d loss %.4f talker %.4f code predictor %.4f (%.1fs)",
                    step + 1,
                    total_steps,
                    metrics["loss"],
                    metrics["talker_loss"],
                    metrics["code_predictor_loss"],
                    metrics["time_step"],
                )
            if config.save_every and (step + 1) % config.save_every == 0 and step + 1 < total_steps:
                saved = save_voice(client, job_id)
                logger.info("saved step %d: job_id=%s checkpoint_id=%s", step + 1, job_id, saved["checkpoint_id"])

        saved = save_voice(client, job_id)
    ml_logger.close()
    logger.info(
        "saved the voice %r: job_id=%s checkpoint_id=%s\n"
        "Download it and speak the held-out transcripts:\n"
        "  cortex-training %sdownload-checkpoint %s %s --output-dir ./voice\n"
        "  python -m recipes.qwen3_tts.speak checkpoint=./voice data_path=%s",
        speaker,
        job_id,
        saved["checkpoint_id"],
        cli_connection_flags(config),
        job_id,
        saved["checkpoint_id"],
        config.data_path,
    )
    return {"job_id": job_id, "checkpoint": saved, "speaker": speaker}


def main(config: Config) -> dict[str, Any]:
    return train(config)


if __name__ == "__main__":
    chz.nested_entrypoint(main)
