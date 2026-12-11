# Copyright 2025 Snowflake Inc.
# SPDX-License-Identifier: Apache-2.0

"""Reusable supervised fine-tuning workflow runner."""

from __future__ import annotations

import inspect
import logging
import math
import os
import time
from pathlib import Path
from typing import Any
from typing import Protocol

import torch

from recipes.logging import setup_logging
from recipes.utils import build_job
from recipes.utils import build_renderer
from recipes.utils import collate
from recipes.utils import encoded_media_batch
from recipes.utils import forward
from recipes.utils import forward_backward_step
from recipes.utils import inference_job_args
from recipes.utils import log_saved_checkpoints
from recipes.utils import make_client
from recipes.utils import media_batch_inputs
from recipes.utils import example_connection_args
from recipes.utils import running_job
from recipes.utils import save_example_checkpoints

from cortex_training.client import DEBUG_OPTIONS_ENV

logger = logging.getLogger(__name__)
logging.getLogger("httpx").setLevel(logging.WARN)
logging.getLogger("urllib3").setLevel(logging.WARN)
logging.getLogger("tinker_cookbook.renderers.base").setLevel(logging.ERROR)

_EXAMPLE_DIR = Path(__file__).resolve().parent


class Config(Protocol):
    # Legacy JSON connection file. Omit it to use `connection` or the default profile.
    config: str | None = None
    # Snowflake connection profile name (connections.toml). Use config or connection, not both.
    connection: str | None = None
    job_id: str | None
    model: str
    context: str
    hardware: str
    lora: bool
    job_config: str | None
    lr: float | None
    train_batch_size: int | None
    max_seq_len: int | None
    pad_to_max_length: bool
    max_steps: int
    debug_image_tag: str | None
    enable_thinking: bool
    renderer_name: str | None


class Task(Protocol):
    name: str

    def load_dataset(self, *, n_train: int): ...

    def build_sequence(
        self,
        row,
        renderer,
        *,
        max_seq_len: int,
    ): ...

    def sample_prompt(self) -> str | None: ...


def job_body(config: Config) -> dict:
    """The training job: the catalog file, sft/overrides.json, the example's own
    overrides.json (see :func:`_example_overrides`), then ``config``.

    A config with ``external_stage_path`` starts the training sub-job from the weights at that
    stage path (see docs/guides/training/external-weights.md), also with ``job_config=``. One
    with ``freeze_vision`` set sends ``training_config.freeze_vision`` (docs/reference/rest-api.md),
    for a server whose trainer loads the vision tower frozen when asked.
    """
    body = build_job(
        "training",
        model=config.model,
        context=config.context,
        hardware=config.hardware,
        lora=config.lora,
        job_config=config.job_config,
        example_dir=_EXAMPLE_DIR,
        overrides=_example_overrides(config),
        search_dirs=(_EXAMPLE_DIR,),
        lr=config.lr,
        train_batch_size=config.train_batch_size,
        max_seq_len=config.max_seq_len,
        debug_image_tag=config.debug_image_tag,
    )
    stage_path = getattr(config, "external_stage_path", None)
    freeze_vision = bool(getattr(config, "freeze_vision", False))
    for sub in body.get("sub_job_configs") or ():
        if sub.get("job_type") != "training":
            continue
        if stage_path:
            sub["source_checkpoint_info"] = {"external_stage_path": stage_path}
        if freeze_vision:
            sub.setdefault("training_config", {})["freeze_vision"] = True
    return body


def freeze_vision_dropped(job: dict) -> bool:
    """Whether a running job's record shows a training sub-job config without ``freeze_vision``.

    Once a job runs, service versions that report it list each sub-job's effective config, without
    the keys the service did not use; the others echo the submitted config, which keeps the field.
    So a missing field means it was not applied, and a present one does not prove it was.
    """
    for sub in job.get("sub_jobs") or ():
        if sub.get("job_type") == "training":
            return not (sub.get("training_config") or {}).get("freeze_vision")
    return False


def _example_overrides(config: Config) -> list[Path]:
    """The ``overrides.json`` next to the entry point that defines ``config``'s class.

    It applies after ``sft/overrides.json`` to that example only, for example
    ``sft/dare/overrides.json`` for DARE. An example without one gets none.
    """
    path = Path(inspect.getfile(type(config))).resolve().parent / "overrides.json"
    return [path] if path.is_file() else []


def causal_cross_entropy_processing() -> dict[str, Any]:
    return {
        "loss_fn": "causal_cross_entropy",
        "post": ["compute_logprobs"],
        "config": {},
    }


def weighted_cross_entropy_processing() -> dict[str, Any]:
    return {"loss_fn": "weighted_cross_entropy", "post": ["compute_logprobs"]}


def collate_sequences(
    sequences: list[Any],
    *,
    pad_token_id: int,
    max_seq_len: int,
    pad_to_max_seq_len: bool = False,
) -> tuple[dict[str, Any], dict[str, torch.Tensor]]:
    """``collate``, plus the media keys of the sequences that carry media (``TrainSequence.media``)."""
    kwargs, context = collate(
        sequences,
        pad_token_id=pad_token_id,
        max_seq_len=max_seq_len,
        pad_to_max_seq_len=pad_to_max_seq_len,
    )
    media = [getattr(sequence, "media", None) for sequence in sequences]
    if any(item is not None for item in media):
        kwargs.update(media_batch_inputs(kwargs["input_ids"], media))
    return kwargs, context


def batch_media_processing(config: Config, kwargs: dict[str, Any]) -> dict | None:
    """The frame's ``media_processing`` for a batch with encoded media, else None.

    A supervised job has no sampling sub-job to copy media settings from, so they come from
    ``config.media_processing`` when the example's config defines one; ``{}`` (no example
    defines one yet) is vLLM's defaults.
    """
    if not encoded_media_batch(kwargs):
        return None
    return dict(getattr(config, "media_processing", None) or {})


def per_step_normalized(
    context: dict[str, torch.Tensor], tokens_per_step: float
) -> dict[str, torch.Tensor]:
    """``context`` for ``weighted_cross_entropy`` so that the step's loss is ``sum(loss_mask * NLL) / tokens_per_step``.

    The server sums ``weight * NLL`` over the whole request without normalizing, however it
    splits the rows across ranks, so a constant per-step denominator reproduces a trainer that
    divides every step by the same token count instead of by that step's own.
    """
    if not tokens_per_step > 0:
        raise ValueError(
            f"loss_tokens_per_step must be positive, got {tokens_per_step!r}"
        )
    return {
        **context,
        "logprob_weights_shifted": context["loss_mask"] / float(tokens_per_step),
    }


def lr_multiplier(
    step: int, total_steps: int, *, schedule: str = "linear", warmup_ratio: float = 0.0
) -> float:
    if schedule not in ("linear", "cosine", "constant"):
        raise ValueError(
            f"lr_schedule must be linear, cosine, or constant, got {schedule!r}"
        )
    warmup_steps = math.ceil(warmup_ratio * total_steps)
    if step < warmup_steps:
        return (step + 1) / warmup_steps
    if schedule == "constant":
        return 1.0
    progress = (step - warmup_steps) / max(total_steps - warmup_steps, 1)
    if schedule == "cosine":
        return 0.5 * (1.0 + math.cos(math.pi * progress))
    return max(0.0, 1.0 - progress)


def next_token_labels(input_ids: torch.Tensor, loss_mask: torch.Tensor) -> torch.Tensor:
    """``input_ids[i + 1]`` wherever ``loss_mask[i]`` weights a prediction, else -100."""
    return input_ids.roll(-1, dims=-1).masked_fill(loss_mask <= 0, -100)


def heldout_nll(
    client: Any,
    job_id: str,
    sequences: list[Any],
    *,
    batch_size: int,
    pad_token_id: int,
    max_seq_len: int,
    pad_to_max_seq_len: bool = False,
    media_processing: dict | None = None,
) -> float:
    """Token-weighted mean NLL over whole batches, from no-grad forward passes.

    ``media_processing`` goes with batches that carry encoded media.
    """
    total_nll = 0.0
    total_weight = 0.0
    for start in range(0, len(sequences), batch_size):
        kwargs, context = collate_sequences(
            sequences[start : start + batch_size],
            pad_token_id=pad_token_id,
            max_seq_len=max_seq_len,
            pad_to_max_seq_len=pad_to_max_seq_len,
        )
        loss_mask = context["loss_mask"]
        # forward reads labels as sent, for every model provider.
        kwargs["labels"] = next_token_labels(kwargs["input_ids"], loss_mask)
        logprobs = forward(
            client,
            job_id,
            kwargs,
            media_processing=media_processing if encoded_media_batch(kwargs) else None,
        )["logprobs"]
        total_nll -= float((logprobs.float() * loss_mask).sum())
        total_weight += float(loss_mask.sum())
    return total_nll / total_weight


def train(config: Config, task: Task) -> dict[str, Any]:
    # setup_logging replaces these handlers once the job runs; until then this
    # keeps the created job id in the log, so an interrupted start can be cancelled.
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s"
    )
    if config.debug_image_tag:
        os.environ[DEBUG_OPTIONS_ENV] = "1"
        logger.info("Using debug image_tag=%s", config.debug_image_tag)

    body = job_body(config)
    training_sub = next(
        (
            sub
            for sub in body.get("sub_job_configs") or ()
            if sub.get("job_type") == "training"
        ),
        {},
    )
    training = training_sub.get("training_config") or {}
    freeze_vision = bool(training.get("freeze_vision"))
    batch_size = int(training.get("train_batch_size"))
    max_seq_len = int(training.get("max_seq_len"))
    learning_rate = float((training.get("optimizer") or {}).get("lr"))
    model_name = training_sub.get("model_name")

    tokenizer, renderer, renderer_name = build_renderer(
        model_name,
        renderer_name=config.renderer_name,
        enable_thinking=config.enable_thinking,
    )
    pad_token_id = tokenizer.pad_token_id or tokenizer.eos_token_id
    logger.info(
        "Using renderer: %s (enable_thinking=%s)",
        renderer_name,
        config.enable_thinking,
    )

    logger.info("Loading %s dataset...", task.name)
    train_dataset = task.load_dataset(n_train=config.max_steps * batch_size)

    n_train_batches = len(train_dataset) // batch_size
    n_dropped = len(train_dataset) % batch_size
    if n_dropped:
        logger.info(
            "Dropping last %d examples to keep batch size uniform at %d",
            n_dropped,
            batch_size,
        )
    total_steps = min(n_train_batches, config.max_steps)
    logger.info(
        "Train batches: %d; training for %d steps",
        n_train_batches,
        total_steps,
    )

    eval_every = int(getattr(config, "eval_every", 0))
    load_eval_dataset = getattr(task, "load_eval_dataset", None)
    eval_dataset = (
        load_eval_dataset() if eval_every > 0 and callable(load_eval_dataset) else None
    )
    eval_sequences = []
    if eval_dataset is not None:
        n_eval = len(eval_dataset) - len(eval_dataset) % batch_size
        if n_eval == 0:
            logger.warning(
                "Held-out set has %d examples, fewer than one batch of %d; skipping valid_nll",
                len(eval_dataset),
                batch_size,
            )
        eval_sequences = [
            task.build_sequence(row, renderer, max_seq_len=max_seq_len)
            for row in eval_dataset.select(range(n_eval))
        ]
        if eval_sequences:
            logger.info(
                "valid_nll on %d held-out examples every %d steps", n_eval, eval_every
            )

    # Set, every step's loss is sum(loss_mask * NLL) / loss_tokens_per_step; unset, the token-weighted mean.
    tokens_per_step = getattr(config, "loss_tokens_per_step", None)
    weighted = tokens_per_step is not None
    if weighted and not tokens_per_step > 0:
        raise ValueError(
            f"loss_tokens_per_step must be positive, got {tokens_per_step!r}"
        )

    client = make_client(config.config, config.connection)
    connection_args = example_connection_args(config.config, config.connection)

    def evaluate(job_id: str) -> dict[str, float]:
        eval_start = time.time()
        valid_nll = heldout_nll(
            client,
            job_id,
            eval_sequences,
            batch_size=batch_size,
            pad_token_id=pad_token_id,
            max_seq_len=max_seq_len,
            pad_to_max_seq_len=config.pad_to_max_length,
            media_processing=dict(getattr(config, "media_processing", None) or {}),
        )
        logger.info("valid_nll %.4f", valid_nll)
        return {"valid_nll": valid_nll, "time_valid": time.time() - eval_start}

    with running_job(client, body, job_id=config.job_id) as job_id:
        if freeze_vision:
            if freeze_vision_dropped(client.get_job(job_id)):
                raise RuntimeError(
                    "the running job's training config has no freeze_vision: this service version ignores it and"
                    " would train the vision tower too"
                )
            logger.warning(
                "freeze_vision sent; a service version that echoes the submitted config cannot confirm it was"
                " applied, so check the trainer's frozen-parameter count in the job's logs"
            )
        ml_logger = setup_logging(config, client=client, job_id=job_id)
        for step in range(total_steps):
            metrics: dict[str, float] = {}
            if eval_sequences and step % eval_every == 0:
                metrics.update(evaluate(job_id))
            start_time = time.time()

            current_lr = learning_rate * lr_multiplier(
                step,
                n_train_batches,
                schedule=getattr(config, "lr_schedule", "linear"),
                warmup_ratio=getattr(config, "warmup_ratio", 0.0),
            )

            batch_start = step * batch_size
            batch_rows = train_dataset.select(
                range(batch_start, batch_start + batch_size)
            )
            sequences = [
                task.build_sequence(
                    row,
                    renderer,
                    max_seq_len=max_seq_len,
                )
                for row in batch_rows
            ]
            kwargs, context = collate_sequences(
                sequences,
                pad_token_id=pad_token_id,
                max_seq_len=max_seq_len,
                pad_to_max_seq_len=config.pad_to_max_length,
            )
            loss_weight_sum = float(context["loss_mask"].sum())
            if weighted:
                context = per_step_normalized(context, tokens_per_step)
            fwd_bwd_result, step_result = forward_backward_step(
                client,
                job_id,
                kwargs,
                context=context,
                learning_rate=current_lr,
                processing=(
                    weighted_cross_entropy_processing()
                    if weighted
                    else causal_cross_entropy_processing()
                ),
                media_processing=batch_media_processing(config, kwargs),
            )

            step_metrics = fwd_bwd_result.get("metrics") or {}
            if weighted:
                if "weighted_cross_entropy_objective_sum" not in step_metrics:
                    raise RuntimeError(
                        "the weighted_cross_entropy result has no weighted_cross_entropy_objective_sum"
                    )
                # sum(loss_mask * NLL) / tokens_per_step, the loss the step trained on.
                objective = float(step_metrics["weighted_cross_entropy_objective_sum"])
                metrics["train_loss"] = objective
                train_loss = objective * tokens_per_step / max(loss_weight_sum, 1e-12)
            else:
                train_loss = float(fwd_bwd_result["avg_loss"])
            metrics.update(step_metrics)
            metrics.update(step_result.get("metrics") or {})
            metrics.update(
                train_nll=train_loss,
                loss_weight_sum=loss_weight_sum,
                global_steps=step_result.get("global_steps", step + 1),
                progress=step / n_train_batches,
                time_total=time.time() - start_time,
            )
            ml_logger.log_metrics(metrics=metrics, step=step)

        if eval_sequences:
            ml_logger.log_metrics(metrics=evaluate(job_id), step=total_steps)

        saved = save_example_checkpoints(client, job_id)
        eval_command = getattr(task, "eval_command", None)
        if callable(eval_command):
            # A task with its own evaluation (e.g. DARE) prints that command.
            log_saved_checkpoints(
                connection_args=connection_args,
                job_id=job_id,
                saved=saved,
            )
            checkpoint_id = str(
                saved["weights-only"].get("checkpoint_id") or ""
            ).strip()
            if checkpoint_id:
                logger.info(
                    "Evaluate this weights-only checkpoint with:\n  %s",
                    eval_command(
                        connection_args=connection_args,
                        job_id=job_id,
                        checkpoint_id=checkpoint_id,
                        job_args=inference_job_args(
                            body,
                            context=config.context
                            if config.job_config is None
                            else None,
                        ),
                    ),
                )
        else:
            sample_prompt = task.sample_prompt()
            log_saved_checkpoints(
                connection_args=connection_args,
                job_id=job_id,
                saved=saved,
                sampling_command="sample",
                job_args=inference_job_args(
                    body,
                    context=config.context if config.job_config is None else None,
                ),
                sample_prompt=sample_prompt,
                enable_thinking=config.enable_thinking,
                renderer_name=config.renderer_name,
                temperature=0 if sample_prompt else None,
            )

    ml_logger.close()
    logger.info("Training completed")
    return {
        "job_id": job_id,
        "checkpoint_id": saved["weights-only"].get("checkpoint_id"),
    }
