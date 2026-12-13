# Copyright 2025 Snowflake Inc.
# SPDX-License-Identifier: Apache-2.0

"""Reusable supervised fine-tuning workflow runner."""

from __future__ import annotations

import inspect
import logging
import math
import os
import time
from dataclasses import dataclass
from dataclasses import replace
from pathlib import Path
from typing import Any
from typing import Protocol

import torch

import recipes.utils as recipes_utils
from recipes.logging import setup_logging
from recipes.utils import build_job
from recipes.utils import build_renderer
from recipes.utils import collate
from recipes.utils import encoded_media_batch
from recipes.utils import expand_media_prompts
from recipes.utils import forward
from recipes.utils import forward_backward_step
from recipes.utils import inference_job_args
from recipes.utils import log_saved_checkpoints
from recipes.utils import make_client
from recipes.utils import media_batch_inputs
from recipes.utils import example_connection_args
from recipes.utils import running_job
from recipes.utils import save_example_checkpoints
from recipes.utils import sequence_from_rollout

from cortex_training.client import DEBUG_OPTIONS_ENV
from cortex_training.client import encoded_media_items
from cortex_training.client import media_processing_from_job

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


class GenerationConfig(Protocol):
    """The fields :func:`train_generation` reads: a generation task's config has no renderer or padding fields."""

    config: str | None
    connection: str | None
    job_id: str | None
    model: str
    context: str
    hardware: str
    lora: bool
    job_config: str | None
    lr: float | None
    train_batch_size: int | None
    max_seq_len: int | None
    max_steps: int
    debug_image_tag: str | None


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

    # Optional: step_loss() -> StepLoss, the loss every step trains on; CausalCrossEntropy otherwise.
    # Optional: media_example(row) -> (MediaPrompt, answer token ids), in place of build_sequence, for
    # rows whose media the job's sampler expands (see uses_sampler_expansion).
    # Optional: generation_example(row, *, step, position) -> GenerationExample, in place of build_sequence, for
    # rows that train a generation tower (see uses_generation); catalog_variant names the catalog files its job
    # comes from.


def uses_sampler_expansion(task: Any) -> bool:
    """Whether ``task`` builds its rows from media prompts the job's sampler expands.

    Such a task has ``media_example(row)``, which returns the row's
    :class:`~recipes.utils.MediaPrompt` (one image or video in the model's chat
    format) and its answer's token ids. Its job gets a sampling sub-job beside the
    training one; each batch's prompts go to it as one generate of one token,
    and each row is the sampler's ``prompt_token_ids`` then the answer, so its
    placeholder tokens are what the training job expands the same encoded item
    to. The frames' ``media_processing`` is the sampling sub-job's. Tasks without
    the hook train exactly as before.
    """
    return callable(getattr(task, "media_example", None))


GENERATION_KINDS = ("video", "image")


@dataclass(frozen=True)
class GenerationExample:
    """One generation row: a caption's token ids and the encoded video or image it should produce.

    ``num_cond_frames`` latent frames at the start of the item are clean conditioning: 0 generates from the
    caption alone (text-to-video, text-to-image), 1 continues from the first frame (image-to-video), 2 from the
    first two (video-to-video). ``caption_ids`` are the caption in the model's prompt framing; a dropped caption
    (unconditional generation) is the framing around an empty caption, so every row has caption tokens. ``fps`` is
    the rate a video's frames are taken at, for a tower that conditions on it.
    """

    caption_ids: list[int]
    kind: str
    media: bytes
    num_cond_frames: int = 0
    fps: float | None = None

    def __post_init__(self) -> None:
        if self.kind not in GENERATION_KINDS:
            raise ValueError(f"kind must be one of {GENERATION_KINDS}, got {self.kind!r}")
        if not self.media:
            raise ValueError("a generation row needs its encoded media")
        if not self.caption_ids:
            raise ValueError("a generation row needs caption tokens; send a dropped caption in its prompt framing")
        if isinstance(self.num_cond_frames, bool) or not isinstance(self.num_cond_frames, int):
            raise ValueError(f"num_cond_frames must be an int, got {self.num_cond_frames!r}")
        if self.num_cond_frames < 0 or (self.kind == "image" and self.num_cond_frames):
            raise ValueError(f"num_cond_frames must be >= 0, and 0 for an image, got {self.num_cond_frames}")
        if self.fps is not None and (self.kind == "image" or not self.fps > 0):
            raise ValueError(f"fps is a video's positive frame rate, got {self.fps!r} for a {self.kind}")


def uses_generation(task: Any) -> bool:
    """Whether ``task`` trains a generation tower: it has ``generation_example(row)``.

    Such a task's job is the catalog's training file for its ``catalog_variant``; each step sends the rows'
    captions and target media as a generation batch (see :func:`generation_batch_inputs`) with the task's
    ``generation_loss()``. ``generation_example(row, step=, position=)`` gets the step and the row's position in
    it, for per-sample draws. No renderer or sampler is used. Tasks without the hook train exactly as before.
    """
    return callable(getattr(task, "generation_example", None))


# A generation batch's leaves for its target media, by kind: the encoded items and each item's row. They are their
# own leaves, not the reasoner's media inputs (``video_bytes``, ``image_bytes``): the server encodes them to latents.
GENERATION_TARGET_KEYS = {
    "video": ("target_video_bytes", "target_video_row"),
    "image": ("target_image_bytes", "target_image_row"),
}


def generation_batch_inputs(examples: list[GenerationExample], *, pad_token_id: int) -> dict[str, Any]:
    """A generation batch (``flow_matching``): right-padded caption ``input_ids`` and their ``attention_mask``, each
    row's target item in ``target_video_bytes`` / ``target_image_bytes`` with its row in ``target_video_row`` /
    ``target_image_row``, and per row ``num_cond_frames``, ``is_image`` and ``fps`` (0 where none)."""
    if not examples:
        raise ValueError("a generation batch needs at least one row")
    width = max(len(example.caption_ids) for example in examples)
    input_ids = torch.full((len(examples), width), pad_token_id, dtype=torch.long)
    attention_mask = torch.zeros((len(examples), width), dtype=torch.long)
    for row, example in enumerate(examples):
        input_ids[row, : len(example.caption_ids)] = torch.tensor(example.caption_ids, dtype=torch.long)
        attention_mask[row, : len(example.caption_ids)] = 1
    kwargs: dict[str, Any] = {"input_ids": input_ids, "attention_mask": attention_mask}
    for kind, (bytes_key, row_key) in GENERATION_TARGET_KEYS.items():
        rows = [row for row, example in enumerate(examples) if example.kind == kind]
        if rows:
            kwargs[bytes_key] = encoded_media_items([examples[row].media for row in rows])
            kwargs[row_key] = torch.tensor(rows, dtype=torch.long)
    kwargs["num_cond_frames"] = torch.tensor([example.num_cond_frames for example in examples], dtype=torch.long)
    kwargs["is_image"] = torch.tensor([example.kind == "image" for example in examples], dtype=torch.bool)
    kwargs["fps"] = torch.tensor([example.fps or 0.0 for example in examples], dtype=torch.float32)
    return kwargs


def flow_matching_processing(
    *,
    resolution: str = "256",
    loss_scale: float = 1.0,
    image_loss_scale: float = 1.0,
    normalize_by_active: bool = False,
) -> dict[str, Any]:
    """The ``flow_matching`` loss's processing: the training ``resolution`` the server encodes the target media at,
    and the loss's scales; the defaults are the Cosmos3-Nano SFT recipe's."""
    return {
        "loss_fn": "flow_matching",
        "config": {
            "resolution": resolution,
            "loss_scale": loss_scale,
            "image_loss_scale": image_loss_scale,
            "normalize_by_active": normalize_by_active,
        },
    }


class StepLoss(Protocol):
    """How a training step's loss is requested and logged."""

    def processing(self) -> dict[str, Any]:
        """The step's ``processing`` (``loss_fn`` and its settings)."""
        ...

    def context(self, context: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        """The step's ``context``, from the collated one (``loss_mask`` and the rest)."""
        ...

    def metrics(self, result: dict[str, Any], loss_weight_sum: float) -> dict[str, float]:
        """The step's loss metrics from the forward-backward result; ``train_nll`` at least."""
        ...


class CausalCrossEntropy:
    """``causal_cross_entropy``: each step's token-weighted mean NLL."""

    def processing(self) -> dict[str, Any]:
        return causal_cross_entropy_processing()

    def context(self, context: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        return context

    def metrics(self, result: dict[str, Any], loss_weight_sum: float) -> dict[str, float]:
        return {"train_nll": float(result["avg_loss"])}


def job_body(config: Config, task: Any = None) -> dict:
    """The training job: the catalog file, sft/overrides.json, the example's own
    overrides.json and, for a full-weight run, overrides-full.json (see
    :func:`_example_overrides`), then ``config``.

    For a task that :func:`uses_sampler_expansion`, the job also has the
    catalog's sampling sub-job for the model (the training and inference files
    combined, as for RL). A task's ``catalog_variant`` (e.g. ``"generator"``)
    picks the catalog's ``<hardware>-training-<variant>-<lora|full>.json``.
    """
    return _job_body(build_job, config, task)


def _job_body(build: Any, config: Config, task: Any) -> dict:
    # A task's catalog variant is passed only when it has one, so other tasks call build_job as before.
    variant = getattr(task, "catalog_variant", None)
    return build(
        "rl" if uses_sampler_expansion(task) else "training",
        **({"variant": variant} if variant is not None else {}),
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


def _example_overrides(config: Config) -> list[Path]:
    """The ``overrides.json`` next to the entry point that defines ``config``'s class, then,
    for a full-weight run, the ``overrides-full.json`` beside it.

    They apply after ``sft/overrides.json`` to that example only, for example
    ``sft/dare/overrides.json`` for DARE. An example without them gets none.
    """
    folder = Path(inspect.getfile(type(config))).resolve().parent
    names = ("overrides.json",) if config.lora else ("overrides.json", "overrides-full.json")
    return [folder / name for name in names if (folder / name).is_file()]


def causal_cross_entropy_processing() -> dict[str, Any]:
    return {
        "loss_fn": "causal_cross_entropy",
        "post": ["compute_logprobs"],
        "config": {},
    }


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


def batch_media_processing(kwargs: dict[str, Any], sampler_settings: dict | None = None) -> dict | None:
    """The frame's ``media_processing`` for a batch with encoded media, else None.

    ``sampler_settings`` are the sampling sub-job's, for a job that has one (see
    :func:`uses_sampler_expansion`); a training-only job has none to copy and
    sends ``{}`` (vLLM's defaults).
    """
    if not encoded_media_batch(kwargs):
        return None
    return dict(sampler_settings) if sampler_settings is not None else {}


def sampler_expanded_sequences(client: Any, job_id: str, examples: list[tuple[Any, list[int]]]) -> list[Any]:
    """Supervised rows from ``(MediaPrompt, answer ids)`` pairs: the sampler's expansion of each prompt,
    then its answer, trained on the answer only, with the prompt as the row's media."""
    expanded = expand_media_prompts(client, job_id, [prompt for prompt, _ in examples])
    sequences = []
    for ids, (prompt, answer) in zip(expanded, examples):
        # A supervised row: no advantage, so collate sends none.
        sequences.append(replace(sequence_from_rollout(ids, answer), advantage=None, media=prompt))
    return sequences


def lr_multiplier(
    step: int,
    total_steps: int,
    *,
    schedule: str = "linear",
    warmup_ratio: float = 0.0,
    warmup_start_ratio: float | None = None,
    min_lr_ratio: float = 0.0,
) -> float:
    """The rate's multiplier at ``step``: a linear warmup over ``ceil(warmup_ratio * total_steps)`` steps, then
    ``schedule``'s decay over the rest.

    The warmup runs ``(step + 1) / warmup_steps``, or, with ``warmup_start_ratio``, from that multiplier at step 0
    to 1 at ``warmup_steps``. A linear or cosine decay ends at ``min_lr_ratio`` instead of 0.
    """
    if schedule not in ("linear", "cosine", "constant"):
        raise ValueError(f"lr_schedule must be linear, cosine, or constant, got {schedule!r}")
    warmup_steps = math.ceil(warmup_ratio * total_steps)
    if step < warmup_steps:
        if warmup_start_ratio is None:
            return (step + 1) / warmup_steps
        return warmup_start_ratio + (1.0 - warmup_start_ratio) * step / warmup_steps
    if schedule == "constant":
        return 1.0
    progress = (step - warmup_steps) / max(total_steps - warmup_steps, 1)
    if schedule == "cosine":
        decay = 0.5 * (1.0 + math.cos(math.pi * progress))
    else:
        decay = max(0.0, 1.0 - progress)
    return decay if min_lr_ratio == 0.0 else min_lr_ratio + (1.0 - min_lr_ratio) * decay


def config_lr_multiplier(config: Config, step: int, n_train_batches: int) -> float:
    """``lr_multiplier`` with ``config``'s schedule fields, over ``lr_cycle_steps`` when set (a schedule cycle of its
    own, as in NVIDIA's; past its end the rate stays at the cycle's last value), else over the run's
    ``n_train_batches``."""
    cycle = getattr(config, "lr_cycle_steps", None)
    if cycle:
        step = min(step, cycle)
    return lr_multiplier(
        step,
        cycle or n_train_batches,
        schedule=getattr(config, "lr_schedule", "linear"),
        warmup_ratio=getattr(config, "warmup_ratio", 0.0),
        warmup_start_ratio=getattr(config, "warmup_start_ratio", None),
        min_lr_ratio=getattr(config, "min_lr_ratio", 0.0),
    )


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
    sampler_settings: dict | None = None,
) -> float:
    """Token-weighted mean NLL over whole batches, from no-grad forward passes."""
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
            media_processing=batch_media_processing(kwargs, sampler_settings),
        )["logprobs"]
        total_nll -= float((logprobs.float() * loss_mask).sum())
        total_weight += float(loss_mask.sum())
    return total_nll / total_weight


def train(config: Config, task: Task) -> dict[str, Any]:
    # setup_logging replaces these handlers once the job runs; until then this
    # keeps the created job id in the log, so an interrupted start can be cancelled.
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    if config.debug_image_tag:
        os.environ[DEBUG_OPTIONS_ENV] = "1"
        logger.info("Using debug image_tag=%s", config.debug_image_tag)

    if uses_generation(task):
        return train_generation(config, task)

    expands_media = uses_sampler_expansion(task)
    body = job_body(config, task)
    training_sub = next(
        (
            sub
            for sub in body.get("sub_job_configs") or ()
            if sub.get("job_type") == "training"
        ),
        {},
    )
    training = training_sub.get("training_config") or {}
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
    eval_dataset = load_eval_dataset() if eval_every > 0 and callable(load_eval_dataset) else None
    eval_sequences = []
    eval_examples: list[tuple[Any, list[int]]] = []
    if eval_dataset is not None:
        n_eval = len(eval_dataset) - len(eval_dataset) % batch_size
        if n_eval == 0:
            logger.warning(
                "Held-out set has %d examples, fewer than one batch of %d; skipping valid_nll",
                len(eval_dataset),
                batch_size,
            )
        if expands_media:
            # Built once the job runs: the sampler expands their media.
            eval_examples = [task.media_example(row) for row in eval_dataset.select(range(n_eval))]
        else:
            eval_sequences = [
                task.build_sequence(row, renderer, max_seq_len=max_seq_len)
                for row in eval_dataset.select(range(n_eval))
            ]
        if n_eval:
            logger.info("valid_nll on %d held-out examples every %d steps", n_eval, eval_every)

    make_step_loss = getattr(task, "step_loss", None)
    step_loss: StepLoss = make_step_loss() if callable(make_step_loss) else CausalCrossEntropy()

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
            sampler_settings=sampler_settings,
        )
        logger.info("valid_nll %.4f", valid_nll)
        return {"valid_nll": valid_nll, "time_valid": time.time() - eval_start}

    # The sampling sub-job's media settings, for a task that uses_sampler_expansion: read from the job
    # when attached to one (its sampler runs with its own), else from the body.
    sampler_settings: dict | None = None

    with running_job(client, body, job_id=config.job_id) as job_id:
        ml_logger = setup_logging(config, client=client, job_id=job_id)
        if expands_media:
            sampler_settings = (
                client.sampling_media_processing(job_id) if config.job_id is not None else media_processing_from_job(body)
            )
            logger.info("Training media settings, copied from the sampling sub-job: %s", sampler_settings or "defaults")
            if eval_examples:
                eval_sequences = sampler_expanded_sequences(client, job_id, eval_examples)
        for step in range(total_steps):
            metrics: dict[str, float] = {}
            if eval_sequences and step % eval_every == 0:
                metrics.update(evaluate(job_id))
            start_time = time.time()

            current_lr = learning_rate * config_lr_multiplier(config, step, n_train_batches)

            batch_start = step * batch_size
            batch_rows = train_dataset.select(
                range(batch_start, batch_start + batch_size)
            )
            if expands_media:
                sequences = sampler_expanded_sequences(
                    client, job_id, [task.media_example(row) for row in batch_rows]
                )
            else:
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
            fwd_bwd_result, step_result = forward_backward_step(
                client,
                job_id,
                kwargs,
                context=step_loss.context(context),
                learning_rate=current_lr,
                processing=step_loss.processing(),
                media_processing=batch_media_processing(kwargs, sampler_settings),
            )

            metrics.update(fwd_bwd_result.get("metrics") or {})
            metrics.update(step_result.get("metrics") or {})
            metrics.update(step_loss.metrics(fwd_bwd_result, loss_weight_sum))
            metrics.update(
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
            checkpoint_id = str(saved["weights-only"].get("checkpoint_id") or "").strip()
            if checkpoint_id:
                logger.info(
                    "Evaluate this weights-only checkpoint with:\n  %s",
                    eval_command(
                        connection_args=connection_args,
                        job_id=job_id,
                        checkpoint_id=checkpoint_id,
                        job_args=inference_job_args(
                            body,
                            context=config.context if config.job_config is None else None,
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
    return {"job_id": job_id, "checkpoint_id": saved["weights-only"].get("checkpoint_id")}


def train_generation(config: GenerationConfig, task: Any) -> dict[str, Any]:
    """The SFT loop of a task that :func:`uses_generation`: each step sends ``train_batch_size`` generation rows
    with the task's loss and media settings, logs ``train_loss``, and the run ends with a saved checkpoint.

    The task's ``load_dataset`` runs before the client is made: a task reading a rows file reads only that file
    there and each row's media and caption ids when its step runs, but one that downloads and encodes its rows (the
    Cosmos3 generator task's default RoboVQA rows) reads all their media first. The ``resolution`` the server
    encodes the media at is a field of the loss's ``config``; the frame's ``media_processing`` stays unset."""
    body = _job_body(recipes_utils.build_job, config, task)
    training_sub = next(
        (sub for sub in body.get("sub_job_configs") or () if sub.get("job_type") == "training"),
        {},
    )
    training = training_sub.get("training_config") or {}
    batch_size = int(training.get("train_batch_size"))
    learning_rate = float((training.get("optimizer") or {}).get("lr"))
    processing = task.generation_loss() if callable(getattr(task, "generation_loss", None)) else flow_matching_processing()

    logger.info("Loading %s dataset...", task.name)
    train_dataset = task.load_dataset(n_train=config.max_steps * batch_size)
    n_train_batches = len(train_dataset) // batch_size
    if len(train_dataset) % batch_size:
        logger.info("Dropping last %d examples to keep batch size uniform at %d", len(train_dataset) % batch_size, batch_size)
    total_steps = min(n_train_batches, config.max_steps)
    logger.info("Train batches: %d; training for %d steps", n_train_batches, total_steps)

    client = recipes_utils.make_client(config.config, config.connection)
    connection_args = recipes_utils.example_connection_args(config.config, config.connection)
    with recipes_utils.running_job(client, body, job_id=config.job_id) as job_id:
        ml_logger = setup_logging(config, client=client, job_id=job_id)
        for step in range(total_steps):
            start_time = time.time()
            current_lr = learning_rate * config_lr_multiplier(config, step, n_train_batches)
            # Any sequence of rows: a list or a datasets.Dataset.
            examples = [
                task.generation_example(train_dataset[step * batch_size + position], step=step, position=position)
                for position in range(batch_size)
            ]
            fwd_bwd_result, step_result = recipes_utils.forward_backward_step(
                client,
                job_id,
                generation_batch_inputs(examples, pad_token_id=int(task.pad_token_id)),
                learning_rate=current_lr,
                processing=processing,
            )
            metrics: dict[str, float] = {}
            metrics.update(fwd_bwd_result.get("metrics") or {})
            metrics.update(step_result.get("metrics") or {})
            metrics.update(
                train_loss=float(fwd_bwd_result["avg_loss"]),
                learning_rate=current_lr,
                global_steps=step_result.get("global_steps", step + 1),
                progress=step / n_train_batches,
                time_total=time.time() - start_time,
            )
            ml_logger.log_metrics(metrics=metrics, step=step)
        saved = recipes_utils.save_example_checkpoints(client, job_id)
        # The checkpoint generates video and images, which the printed text sampling command cannot do.
        recipes_utils.log_saved_checkpoints(connection_args=connection_args, job_id=job_id, saved=saved)

    ml_logger.close()
    logger.info("Training completed")
    return {"job_id": job_id, "checkpoint_id": saved["weights-only"].get("checkpoint_id")}
