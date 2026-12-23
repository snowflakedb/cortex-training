# Copyright 2025 Snowflake Inc.
# SPDX-License-Identifier: Apache-2.0

"""pi0.5 LIBERO fine-tuning on Cortex Training, with openpi's ``pi05_libero`` settings.

Each step sends one batch of frames (camera images, prompt tokens with the state, and the action
chunk that follows each frame) to the training job, which runs the ``pi05_flow`` loss, and
then steps the optimizer at openpi's learning rate for that step. The client owns the data
order and the schedule; the job holds the weights. The run saves a weights-only checkpoint.
Each step's batch is built while the step before it runs on the job.
"""

from __future__ import annotations

import logging
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import chz
from recipes.logging import setup_logging
from recipes.sft_quickstart.pi05_libero.task import DEFAULT_IMAGE_DTYPE
from recipes.sft_quickstart.pi05_libero.task import DEFAULT_TOKENIZER
from recipes.sft_quickstart.pi05_libero.task import LIBERO_CAMERAS
from recipes.sft_quickstart.pi05_libero.task import LeRobotDataset
from recipes.sft_quickstart.pi05_libero.task import Pi05Batcher
from recipes.sft_quickstart.pi05_libero.task import Pi05Flow
from recipes.sft_quickstart.pi05_libero.task import frame_order
from recipes.sft_quickstart.pi05_libero.task import load_tokenizer
from recipes.sft_quickstart.pi05_libero.task import openpi_learning_rate
from recipes.utils import build_job
from recipes.utils import forward_backward_step
from recipes.utils import make_client
from recipes.utils import running_job
from recipes.utils import save_checkpoint
from recipes.utils import save_example_checkpoints
from recipes.utils import source_checkpoint_info

logger = logging.getLogger(__name__)
logging.getLogger("httpx").setLevel(logging.WARN)
logging.getLogger("urllib3").setLevel(logging.WARN)

EXAMPLE_DIR = Path(__file__).resolve().parent


@chz.chz
class Config:
    # A local copy of HuggingFaceVLA/libero (images in the parquet files) or lerobot/libero (videos).
    data: str | None = None
    # Where the parquet images' memory-mapped Arrow copy goes; None is the Hugging Face cache.
    cache_dir: str | None = None
    # Legacy JSON connection file. Omit it to use `connection` or the default profile.
    config: str | None = None
    # Snowflake connection profile name (connections.toml). Use config or connection, not both.
    connection: str | None = None
    job_id: str | None = None

    # The job comes from model-catalog/models/ and overrides.json; job_config= replaces both with a file.
    model: str = "lerobot/pi05_base"
    context: str = "standard"
    hardware: str = "h200"
    lora: bool = False
    job_config: str | None = None
    # None keeps the job's value: openpi's batch of 256 and peak lr 5e-5.
    lr: float | None = None
    train_batch_size: int | None = None
    max_seq_len: int | None = None

    # openpi pi05_libero: 30,000 steps, a linear warmup over 10,000 steps from lr / 10,001, then a
    # cosine "decay" to the same lr (a constant rate).
    max_steps: int = 30000
    warmup_steps: int = 10000
    decay_steps: int = 1000000
    decay_lr: float | None = None
    # Supervised steps of the model's 50-step chunk: all of them, as LeRobot's pi0.5 trains. openpi's
    # pi05_libero supervises 10 (its action_horizon); action_horizon=10 marks steps 10 to 49 as padding.
    action_horizon: int = 50
    # openpi keeps an EMA of the weights (0.999); the service has none, so a value is refused.
    ema_decay: float | None = None

    # The PaliGemma tokenizer; lerobot/pi05_base ships none.
    tokenizer: str = DEFAULT_TOKENIZER
    # The dataset feature of each of 1 to 3 camera slots; an empty name is an empty slot. The default is the two
    # LIBERO cameras, with no empty third slot: the model skips an empty slot, so it would only cost upload and compute.
    cameras: str = ",".join(LIBERO_CAMERAS)
    max_text_tokens: int = 200
    # bfloat16 halves the upload (images are most of it); float32 is the processor's own dtype.
    image_dtype: str = DEFAULT_IMAGE_DTYPE
    # "lerobot": bilinear resize with centred black bars, as pi0.5 was trained; "transformers": PI0ImageProcessor.
    image_resize: str = "lerobot"
    seed: int = 0
    save_every: int = 0
    # "resumable" saves every save_every steps hold the optimizer state too, so a cut run can restart from one.
    save_type: str = "weights-only"
    # Restart a cut run: a new job from resume_job_id's resumable checkpoint resume_checkpoint_id, saved at step
    # start_step (its global_step<N> tag), with this run's other settings unchanged (rows, rates and n_gpus).
    resume_job_id: str | None = None
    resume_checkpoint_id: str | None = None
    start_step: int = 0

    debug_image_tag: str | None = None
    log_path: str = "/tmp/cortex-training-recipes/pi05-libero"
    wandb_project: str | None = None
    wandb_name: str | None = None
    sf_tracking: bool = False


def job_body(config: Config, *, example_dir: Path = EXAMPLE_DIR) -> dict:
    """The training job: the catalog, ``example_dir``'s overrides.json, ``config``, and the resume checkpoint if set."""
    body = build_job(
        "training",
        model=config.model,
        context=config.context,
        hardware=config.hardware,
        lora=config.lora,
        job_config=config.job_config,
        example_dir=example_dir,
        search_dirs=(example_dir,),
        lr=config.lr,
        train_batch_size=config.train_batch_size,
        max_seq_len=config.max_seq_len,
        debug_image_tag=config.debug_image_tag,
    )
    source = source_checkpoint_info(config.resume_job_id, config.resume_checkpoint_id)
    if source is not None:
        training_sub_job(body)["source_checkpoint_info"] = source
    return body


def training_sub_job(body: dict) -> dict:
    for sub in body.get("sub_job_configs") or ():
        if sub.get("job_type") == "training":
            return sub
    raise ValueError("job config has no training sub-job")


def camera_slots(cameras: str) -> tuple[str | None, ...]:
    """``cameras=``'s comma-separated feature names, None for each empty one."""
    return tuple(name.strip() or None for name in cameras.split(","))


def make_batcher(config: Config, *, max_seq_len: int) -> Pi05Batcher:
    """The batcher over ``config.data``, checked against the job's ``max_seq_len``."""
    if not config.data:
        raise SystemExit("data= is required; see recipes/sft_quickstart/pi05_libero/README.md")
    batcher = Pi05Batcher(
        dataset=LeRobotDataset(config.data, cache_dir=config.cache_dir),
        tokenizer=load_tokenizer(config.tokenizer),
        cameras=camera_slots(config.cameras),
        action_horizon=config.action_horizon,
        max_text_tokens=config.max_text_tokens,
        image_dtype=config.image_dtype,
        image_resize=config.image_resize,
    )
    if batcher.seq_len > max_seq_len:
        raise ValueError(f"the prompts take {batcher.seq_len} tokens, over the job's max_seq_len={max_seq_len}")
    return batcher


def train(
    config: Config, *, batcher_factory: Callable[..., Pi05Batcher] | None = None, example_dir: Path = EXAMPLE_DIR
) -> dict[str, Any]:
    """Run ``config``'s training job; ``batcher_factory`` (``make_batcher`` by default) builds its batches.

    A recipe on other LeRobot data passes its own factory, called as ``make_batcher`` is, and its folder.
    """
    # setup_logging replaces these handlers once the job runs; until then this
    # keeps the created job id in the log, so an interrupted start can be cancelled.
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    if config.ema_decay is not None:
        raise ValueError("ema_decay: the service keeps no moving average of the weights; omit it")
    if config.save_type not in ("weights-only", "resumable"):
        raise ValueError(f"save_type must be weights-only or resumable, got {config.save_type!r}")
    if not 0 <= config.start_step < config.max_steps:
        raise ValueError(f"start_step={config.start_step} must be in [0, max_steps={config.max_steps})")
    resuming = config.resume_job_id is not None or config.resume_checkpoint_id is not None
    if resuming and config.job_id is not None:
        # An attached job is never created, so the checkpoint would not reach it.
        raise ValueError("resume_job_id and resume_checkpoint_id create a new job; omit job_id")
    if resuming and not config.start_step:
        raise ValueError("resuming needs start_step=, the step the checkpoint was saved at")
    if config.start_step and not resuming and config.job_id is None:
        raise ValueError("start_step needs resume_job_id and resume_checkpoint_id (or job_id of a job at that step)")
    body = job_body(config, example_dir=example_dir)
    training = training_sub_job(body)["training_config"]
    batch_size = int(training["train_batch_size"])
    n_gpus = int(training["n_gpus"])
    if batch_size % n_gpus:
        # Each data-parallel rank takes an equal share of the batch's rows.
        raise ValueError(f"train_batch_size={batch_size} must be a multiple of the job's n_gpus={n_gpus}")
    peak_lr = float(training["optimizer"]["lr"])
    decay_lr = peak_lr if config.decay_lr is None else config.decay_lr
    batcher = (batcher_factory or make_batcher)(config, max_seq_len=int(training["max_seq_len"]))
    order = frame_order(len(batcher.dataset), config.max_steps * batch_size, seed=config.seed)
    logger.info(
        "training %d steps of %d frames (%.1f passes over %d frames), peak lr %g",
        config.max_steps,
        batch_size,
        len(order) / len(batcher.dataset),
        len(batcher.dataset),
        peak_lr,
    )
    step_loss = Pi05Flow(action_dim=int(batcher.dataset.action.shape[-1]))

    def step_batch(step: int) -> dict[str, Any]:
        return batcher.batch(order[step * batch_size : (step + 1) * batch_size].tolist())

    client = make_client(config.config, config.connection)
    with (
        running_job(client, body, job_id=config.job_id) as job_id,
        setup_logging(config, client=client, job_id=job_id) as ml_logger,
        ThreadPoolExecutor(1, thread_name_prefix="pi05-next-batch") as prefetch,
    ):
        next_batch = None
        for step in range(config.start_step, config.max_steps):
            started = time.time()
            lr = openpi_learning_rate(
                step, peak_lr=peak_lr, warmup_steps=config.warmup_steps, decay_steps=config.decay_steps, decay_lr=decay_lr
            )
            kwargs = (next_batch or prefetch.submit(step_batch, step)).result()
            # Time spent waiting on the batch: above zero, the client and not the job sets the step time.
            batch_wait = time.time() - started
            if step + 1 < config.max_steps:
                next_batch = prefetch.submit(step_batch, step + 1)
            loss_weight_sum = float((~kwargs["pi05_action_is_pad"]).sum())
            fwd_bwd, step_result = forward_backward_step(
                client,
                job_id,
                kwargs,
                context=step_loss.context({}),
                learning_rate=lr,
                processing=step_loss.processing(),
            )
            metrics: dict[str, float] = dict(fwd_bwd.get("metrics") or {})
            metrics.update(step_result.get("metrics") or {})
            metrics.update(step_loss.metrics(fwd_bwd, loss_weight_sum))
            metrics.update(lr=lr, progress=step / config.max_steps, time_step=time.time() - started, time_batch_wait=batch_wait)
            ml_logger.log_metrics(metrics=metrics, step=step)
            if step_result.get("global_steps") not in (None, step + 1):
                # The job restored another step than start_step: the rates and rows would no longer match.
                raise RuntimeError(f"job {job_id} is at global step {step_result['global_steps']}, not {step + 1}")
            if config.save_every and (step + 1) % config.save_every == 0 and step + 1 < config.max_steps:
                saved = save_checkpoint(client, job_id, checkpoint_type=config.save_type)
                logger.info("saved step %d: %s checkpoint_id=%s", step + 1, config.save_type, saved.get("checkpoint_id"))
        saved = save_example_checkpoints(client, job_id)
        logger.info("saved the final weights: job_id=%s checkpoint_id=%s", job_id, saved["weights-only"].get("checkpoint_id"))
    return {"job_id": job_id, "checkpoint_id": saved["weights-only"].get("checkpoint_id")}


def main(config: Config) -> dict[str, Any]:
    return train(config)


if __name__ == "__main__":
    chz.nested_entrypoint(main)
