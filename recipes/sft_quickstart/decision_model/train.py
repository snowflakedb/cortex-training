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

"""Decision-model SFT: train a model to answer a decision row with one option key, on rows from ``prepare.py``.

Every row trains on the answer key and the end-of-turn token only. With
``soft_loss=kl``, ``brier`` or ``softce_brier``, rows that carry
``teacher_probs`` also train the option distribution toward the teacher's
(see ``losses.py``). ``init_*`` starts from a saved checkpoint instead of the
base model.
"""

from __future__ import annotations

import logging
import math
import time
from typing import Any

import chz
from recipes.logging import setup_logging
from recipes.sft_quickstart.decision_model.losses import SOFT_LOSSES
from recipes.sft_quickstart.decision_model.losses import decision_items
from recipes.sft_quickstart.decision_model.losses import decision_loss
from recipes.sft_quickstart.decision_model.prepare import read_jsonl
from recipes.sft_quickstart.decision_model.task import batch_schedule
from recipes.sft_quickstart.decision_model.task import key_items
from recipes.sft_quickstart.decision_model.task import save_steps
from recipes.sft_quickstart.runner import CausalCrossEntropy
from recipes.sft_quickstart.runner import collate_sequences
from recipes.sft_quickstart.runner import job_body
from recipes.sft_quickstart.runner import lr_multiplier
from recipes.utils import TrainSequence
from recipes.utils import build_renderer
from recipes.utils import example_connection_args
from recipes.utils import forward_backward_step
from recipes.utils import inference_job_args
from recipes.utils import log_saved_checkpoints
from recipes.utils import make_client
from recipes.utils import optimizer_step
from recipes.utils import running_job
from recipes.utils import save_checkpoint
from recipes.utils import save_example_checkpoints

logger = logging.getLogger(__name__)


@chz.chz
class Config:
    # Legacy JSON connection file. Omit it to use `connection` or the default profile.
    config: str | None = None
    # Snowflake connection profile name (connections.toml). Use config or connection, not both.
    connection: str | None = None
    # Attach to a running training job, for example to resume with start_step=.
    job_id: str | None = None
    # None: cancel a job this run created, keep one it attached to (but cancel it after a resume).
    keep_job: bool | None = None

    # The job comes from model-catalog/models/; job_config= replaces it with a file.
    model: str = "Qwen/Qwen3.5-4B"
    context: str = "standard"
    hardware: str = "h200"
    lora: bool = False
    job_config: str | None = None
    # None keeps the job's value. For a continuation from init_*, use a learning rate well below the first run's.
    lr: float | None = None
    train_batch_size: int | None = None
    max_seq_len: int | None = None
    lr_schedule: str = "cosine"
    warmup_ratio: float = 0.03

    # train.jsonl from prepare.py.
    dataset: str = ""
    # Passes over the data; max_steps, when set, wins.
    epochs: float = 1.0
    max_steps: int | None = None
    # Sort each run of this many batches by length to cut padding; 0 keeps a plain shuffle.
    bucket_chunk: int = 0
    seed: int = 0

    # Start from a saved checkpoint: a resumable checkpoint of a training job (both ids), or Hugging Face
    # weights on a stage (init_stage_path=@DB.SCHEMA.STAGE/path). A weights-only checkpoint can't start training.
    init_source_job_id: str | None = None
    init_checkpoint_id: str | None = None
    init_stage_path: str | None = None

    # Extra weights-only saves at these fractions of the run, for example "0.5" or "0.25,0.5,0.75".
    save_at: str = ""
    # Also save a resumable checkpoint at the end, so a later run can start from it with init_*.
    save_final_resumable: bool = True
    # Resume a run whose client stopped: job_id= the run's job, start_step= the steps it finished. Keep every
    # other setting (and max_steps or epochs) as in the first run so batches and the learning rate carry on.
    start_step: int = 0

    # none: SFT on the answer key. kl, brier or softce_brier: also train toward each row's teacher_probs.
    soft_loss: str = "none"
    soft_lambda: float = 0.5
    # softce_brier only: the soft target is soft_mix * onehot(answer) + (1 - soft_mix) * teacher.
    soft_mix: float = 0.8
    # Rows with more options than this train on the answer only.
    max_soft_options: int = 32

    debug_image_tag: str | None = None
    enable_thinking: bool = False
    renderer_name: str | None = None

    log_path: str = "/tmp/cortex-training-recipes/decision-model"
    wandb_project: str | None = None
    wandb_name: str | None = None
    sf_tracking: bool = False


def init_checkpoint_info(config: Config) -> dict[str, str] | None:
    """The training sub-job's ``source_checkpoint_info`` for ``init_*``, or None to start from the base model."""
    if config.init_stage_path:
        if config.init_source_job_id or config.init_checkpoint_id:
            raise ValueError("pass init_stage_path or init_source_job_id with init_checkpoint_id, not both")
        return {"external_stage_path": config.init_stage_path}
    if bool(config.init_source_job_id) != bool(config.init_checkpoint_id):
        raise ValueError("init_source_job_id and init_checkpoint_id go together")
    if config.init_source_job_id:
        return {"source_job_id": config.init_source_job_id, "checkpoint_id": str(config.init_checkpoint_id)}
    return None


def training_body(config: Config) -> dict[str, Any]:
    body = job_body(config)
    source = init_checkpoint_info(config)
    if source is not None:
        (training,) = [sub for sub in body["sub_job_configs"] if sub["job_type"] == "training"]
        training["source_checkpoint_info"] = source
        logger.info("Initializing the training job from %s", source)
    return body


def check_config(config: Config) -> None:
    if not config.dataset:
        raise ValueError("pass dataset=PATH to train.jsonl from recipes.sft_quickstart.decision_model.prepare")
    if config.soft_loss != "none" and config.soft_loss not in SOFT_LOSSES:
        raise ValueError(f"soft_loss must be none or one of {SOFT_LOSSES}, got {config.soft_loss!r}")
    if config.start_step and not config.job_id:
        raise ValueError("start_step needs job_id= (the job of the run you are resuming)")


def answer_sequence(ids: list[int], start: int) -> TrainSequence:
    """A sequence whose loss covers the answer key and the end-of-turn token, and nothing else."""
    loss_mask = [0.0] * len(ids)
    for position in range(start - 1, len(ids) - 1):
        loss_mask[position] = 1.0
    return TrainSequence(input_ids=ids, loss_mask=loss_mask)


def main(config: Config) -> dict[str, Any]:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    check_config(config)
    rows = read_jsonl(config.dataset)
    for row in rows:
        if not {"messages", "keys", "gold"} <= set(row):
            raise ValueError(f"{config.dataset}: rows need messages, keys and gold; write them with prepare.py")

    body = training_body(config)
    (training_sub,) = [sub for sub in body["sub_job_configs"] if sub["job_type"] == "training"]
    training = training_sub["training_config"]
    batch_size = int(training["train_batch_size"])
    max_seq_len = int(training["max_seq_len"])
    learning_rate = float(training["optimizer"]["lr"])
    tokenizer, renderer, renderer_name = build_renderer(
        training_sub["model_name"], renderer_name=config.renderer_name, enable_thinking=config.enable_thinking
    )
    pad_token_id = tokenizer.pad_token_id or tokenizer.eos_token_id
    logger.info("Using renderer %s", renderer_name)

    total_steps = config.max_steps or max(1, math.ceil(config.epochs * len(rows) / batch_size))
    lengths = [sum(len(message["content"]) for message in row["messages"]) for row in rows]
    schedule = batch_schedule(
        lengths, batch_size=batch_size, steps=total_steps, bucket_chunk=config.bucket_chunk, seed=config.seed
    )
    saves = save_steps(config.save_at, total_steps)
    soft = config.soft_loss != "none"
    loss_fn = decision_loss(config.soft_loss, lam=config.soft_lambda, mix=config.soft_mix) if soft else None
    logger.info(
        "%d rows, batch %d: %d steps (from step %d), %s loss",
        len(rows), batch_size, total_steps, config.start_step, config.soft_loss if soft else "answer-key SFT",
    )

    skipped = 0

    def row_items(row_index: int, row: dict[str, Any]) -> list[tuple[list[int], int]] | None:
        nonlocal skipped
        probs = row.get("teacher_probs") if soft else None
        keys = row["keys"] if probs and 1 < len(row["keys"]) <= config.max_soft_options else [row["gold"]]
        items = key_items(row["messages"], keys, renderer, tokenizer)
        if max(len(ids) for ids, _ in items) > max_seq_len:
            # The answer is the last token, so a truncated row trains on nothing.
            skipped += 1
            return None
        return items

    client = make_client(config.config, config.connection)
    keep_job = config.keep_job if config.keep_job is not None else (False if config.start_step else None)
    step_loss = CausalCrossEntropy()
    with (
        running_job(client, body, job_id=config.job_id, keep_job=keep_job) as job_id,
        setup_logging(config, client=client, job_id=job_id) as ml_logger,
    ):
        for step in range(config.start_step, total_steps):
            start_time = time.time()
            current_lr = learning_rate * lr_multiplier(
                step, total_steps, schedule=config.lr_schedule, warmup_ratio=config.warmup_ratio
            )
            batch = [(i, rows[i]) for i in schedule[step]]
            if soft:
                data = []
                for slot, (_, row) in enumerate(batch):
                    items = row_items(slot, row)
                    if items is not None:
                        keys = row["keys"] if len(items) > 1 else [row["gold"]]
                        data += decision_items(slot, items, keys, row["gold"], row.get("teacher_probs"))
                if not data:
                    raise ValueError(f"step {step}: every row in the batch is longer than max_seq_len={max_seq_len}")
                result = client.forward_backward_custom(job_id, data, loss_fn)
                step_result = optimizer_step(client, job_id, learning_rate=current_lr)
                metrics = {**result["metrics"], "train_loss": float(result["loss"])}
                if "logprob_max_abs_diff" in result:
                    metrics["logprob_max_abs_diff"] = result["logprob_max_abs_diff"]
            else:
                sequences = []
                for slot, (_, row) in enumerate(batch):
                    items = row_items(slot, row)
                    if items is not None:
                        sequences.append(answer_sequence(*items[0]))
                if not sequences:
                    raise ValueError(f"step {step}: every row in the batch is longer than max_seq_len={max_seq_len}")
                kwargs, context = collate_sequences(sequences, pad_token_id=pad_token_id, max_seq_len=max_seq_len)
                result, step_result = forward_backward_step(
                    client, job_id, kwargs, context=step_loss.context(context), learning_rate=current_lr,
                    processing=step_loss.processing(),
                )
                metrics = {**(result.get("metrics") or {}), **step_loss.metrics(result, float(context["loss_mask"].sum()))}
            metrics.update(step_result.get("metrics") or {})
            metrics.update(lr=current_lr, skipped_rows=skipped, progress=step / total_steps, time_total=time.time() - start_time)
            ml_logger.log_metrics(metrics=metrics, step=step)
            if step + 1 in saves and step + 1 < total_steps:
                saved_now = save_checkpoint(client, job_id, checkpoint_type="weights-only")
                logger.info("Weights-only checkpoint_id=%s after step %d", saved_now.get("checkpoint_id"), step + 1)

        saved = save_example_checkpoints(client, job_id)
        if config.save_final_resumable:
            try:
                resumable = save_checkpoint(client, job_id, checkpoint_type="resumable")
                logger.info("Resumable checkpoint_id=%s (start a later run from it with init_*)", resumable.get("checkpoint_id"))
            except Exception as exc:  # noqa: BLE001 - the weights-only checkpoint is already saved; don't lose the run
                logger.warning("The resumable save failed (the weights-only checkpoint is saved): %r", exc)
        log_saved_checkpoints(
            connection_args=example_connection_args(config.config, config.connection), job_id=job_id, saved=saved
        )
        checkpoint_id = saved["weights-only"].get("checkpoint_id")
        job_args = inference_job_args(body, context=config.context if config.job_config is None else None)
        args = " ".join(f"{name}={str(value).lower() if isinstance(value, bool) else value}" for name, value in job_args.items())
        logger.info(
            "Score it on held-out rows with:\n  python -m recipes.sft_quickstart.decision_model.score %s "
            "source_job_id=%s checkpoint_id=%s rows=VAL_JSONL out=PREDS_JSONL",
            args, job_id, checkpoint_id,
        )

    if skipped:
        logger.warning("%d row draws were longer than max_seq_len=%d and were skipped", skipped, max_seq_len)
    logger.info("Training completed")
    return {"job_id": job_id, "checkpoint_id": checkpoint_id}


if __name__ == "__main__":
    chz.nested_entrypoint(main)
