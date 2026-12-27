"""Synthetic video QA SFT on Inkling 2 Small (LoRA, H200) through the shared SFT runner."""

import logging
from typing import Any

import chz
from recipes.inkling_image_tag import check_inkling_image_tag
from recipes.sft_quickstart.inkling_sft.task import DEFAULT_MAX_TOKENS_PER_MB
from recipes.sft_quickstart.inkling_sft.train import INKLING_2_SMALL
from recipes.sft_quickstart.runner import job_body
from recipes.sft_quickstart.runner import train
from recipes.sft_quickstart.video_inkling.task import VideoInklingTask
from recipes.sft_quickstart.video_inkling.task import check_batch

CONTEXTS = ("standard", "long")


@chz.chz
class Config:
    # Legacy JSON connection file. Omit it to use `connection` or the default profile.
    config: str | None = None
    # Snowflake connection profile name (connections.toml). Use config or connection, not both.
    connection: str | None = None
    job_id: str | None = None

    # The job comes from model-catalog/models/ (Inkling 2 Small trains with LoRA on H200, in the
    # standard 65,536-token or the long 262,144-token context); job_config= replaces it with a file.
    model: str = INKLING_2_SMALL
    context: str = "standard"
    hardware: str = "h200"
    lora: bool = True
    job_config: str | None = None
    # None takes the catalog's LoRA layout for the context: its lr, train_batch_size and max_seq_len.
    # A step takes at most 32 rows at 32 frames a row (task.max_rows_per_step: a training batch's 1,024 media
    # items over the frames a row); the catalog's layouts take 4.
    lr: float | None = None
    train_batch_size: int | None = None
    max_seq_len: int | None = None
    max_steps: int = 1000
    lr_schedule: str = "cosine"
    warmup_ratio: float = 0.013
    eval_every: int = 0
    pad_to_max_length: bool = False

    # The clips CLI's JSONL file and the directory its relative frame paths are under. Without data, the
    # rows are the generator's first train_clips clips of the train split, made in memory.
    data: str | None = None
    image_root: str | None = None
    train_clips: int = 4096
    # Inkling 2's tokenizer and chat template (model id or directory); None uses `model`.
    tokenizer: str | None = None
    # The chat template's thinking effort, the same for every row.
    reasoning_effort: str = "none"
    # Encode every row the run uses before creating the job, so a row or step the job would refuse (a row over
    # max_seq_len, too many frames a step) fails up front, by name, rather than at its step. No step is refused
    # for a frame across sequence-parallel windows: the job lets Inkling 2 images cross them.
    preflight: bool = False

    # The serving image the jobs run on, with Inkling 2 image support; passing a tag also turns on the create-job
    # debug options for the run. The example names none: main refuses a run without one.
    debug_image_tag: str | None = None
    enable_thinking: bool = False
    renderer_name: str | None = None

    log_path: str = "/tmp/cortex-training-recipes/video-inkling-sft"
    wandb_project: str | None = None
    wandb_name: str | None = None
    sf_tracking: bool = False


def training_config(config: Config) -> dict[str, Any]:
    """The job body's training sub-job ``training_config``."""
    return next(
        sub["training_config"] for sub in job_body(config)["sub_job_configs"] if sub.get("job_type") == "training"
    )


def make_task(config: Config) -> VideoInklingTask:
    if config.context not in CONTEXTS:
        raise ValueError(f"context must be one of {CONTEXTS}, got {config.context!r}")
    training = training_config(config)
    sp_size = int(training.get("sp_size") or 1)
    return VideoInklingTask(
        tokenizer_path=config.tokenizer or config.model,
        data=config.data,
        image_root=config.image_root,
        train_clips=config.train_clips,
        reasoning_effort=config.reasoning_effort,
        sp_size=sp_size,
        dp_size=max(1, int(training.get("n_gpus") or sp_size) // sp_size),
        max_tokens_per_mb=int((training.get("mb_spec") or {}).get("max_tokens_per_mb") or DEFAULT_MAX_TOKENS_PER_MB),
    )


def main(config: Config) -> dict[str, Any]:
    check_inkling_image_tag(config.model, config.debug_image_tag)
    task = make_task(config)
    training = training_config(config)
    check_batch(int(training["train_batch_size"]), task.num_frames)
    if config.preflight:
        logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
        task.preflight(
            n_train=config.max_steps * int(training["train_batch_size"]),
            max_seq_len=int(training["max_seq_len"]),
            train_batch_size=int(training["train_batch_size"]),
        )
    return train(config, task)


if __name__ == "__main__":
    chz.nested_entrypoint(main)
