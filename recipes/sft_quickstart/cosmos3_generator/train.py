"""Fine-tune Cosmos3-Nano's generation tower on video and image rows, on the shared SFT runner.

The job comes from the catalog's generator files: LoRA (lora=true, the default) or full fine-tuning of the
generation tower (lora=false), each with NVIDIA's settings for Cosmos3-Nano. The reasoner stays frozen in both.
"""

from typing import Any

import chz
from recipes.sft_quickstart.cosmos3_generator.task import Cosmos3GenerationTask
from recipes.sft_quickstart.runner import train


@chz.chz
class Config:
    # Legacy JSON connection file. Omit it to use `connection` or the default profile.
    config: str | None = None
    # Snowflake connection profile name (connections.toml). Use config or connection, not both.
    connection: str | None = None
    job_id: str | None = None

    # The job comes from model-catalog/models/ (<hardware>-training-generator-<lora|full>.json); job_config=
    # replaces it with a file holding one training sub-job.
    model: str = "nvidia/Cosmos3-Nano"
    context: str = "standard"
    hardware: str = "h200"
    # True trains a LoRA adapter on the generation tower's attention and MLP (rank 32, alpha 64). False trains
    # every weight of the generation tower; the reasoner stays frozen.
    lora: bool = True
    job_config: str | None = None
    # None keeps the job's: the catalog's rate (5e-4 LoRA, 1e-4 full), train_batch_size and window.
    lr: float | None = None
    train_batch_size: int | None = None
    max_seq_len: int | None = None
    # None keeps the method's (LORA_SCHEDULE, FULL_SCHEDULE), NVIDIA's: a linear warmup from 0 over 50 steps, then
    # a cosine decay toward 0 over a cycle of lr_cycle_steps; a run stops at max_steps.
    max_steps: int | None = None
    lr_schedule: str | None = None
    warmup_ratio: float | None = None
    warmup_start_ratio: float | None = None
    min_lr_ratio: float | None = None
    lr_cycle_steps: int | None = None
    pad_to_max_length: bool = False

    # Rows: every row of train_data=, or the first 16 RoboVQA pairs (even pairs videos, odd ones images); num_rows= takes
    # that many from the start. train_data= is a JSON Lines file
    # of {"video": path, "caption": text} or {"image": path, "caption": text}; cycled through for training.
    num_rows: int | None = None
    train_data: str | None = None
    # The training resolution the job processes the media at: 256, 480 or 720.
    resolution: str = "256"
    # Seeds each row's conditioning and caption-dropout draws, by step and position, so a run repeats.
    seed: int = 0
    cache_dir: str = "/tmp/cortex-training-recipes/cosmos3-generator-sft/data"

    # Passing a tag also turns on the create-job debug options for the run.
    debug_image_tag: str | None = None
    # Unused: the rows are captions and media, built without a chat renderer.
    enable_thinking: bool = False
    renderer_name: str | None = None

    log_path: str = "/tmp/cortex-training-recipes/cosmos3-generator-sft"
    wandb_project: str | None = None
    wandb_name: str | None = None
    sf_tracking: bool = False


# Steps and schedule by method, from NVIDIA's Cosmos3-Nano configs (cosmos-framework): a linear warmup from 0 over
# 50 steps, then a cosine decay to 0 over the rest of the cycle. Full: vision_sft_nano (cycle 1000, max_iter 500). LoRA: the
# video LoRA example (cycle 200, max_iter 150).
FULL_SCHEDULE = {
    "max_steps": 500,
    "lr_schedule": "cosine",
    "warmup_ratio": 0.05,
    "warmup_start_ratio": 0.0,
    "min_lr_ratio": 0.0,
    "lr_cycle_steps": 1000,
}
LORA_SCHEDULE = {
    "max_steps": 150,
    "lr_schedule": "cosine",
    "warmup_ratio": 0.25,
    "warmup_start_ratio": 0.0,
    "min_lr_ratio": 0.0,
    "lr_cycle_steps": 200,
}


def resolved(config: Config) -> Config:
    """``config`` with each unset step or schedule field taken from its method's defaults."""
    defaults = LORA_SCHEDULE if config.lora else FULL_SCHEDULE
    return chz.replace(config, **{key: value for key, value in defaults.items() if getattr(config, key) is None})


def main(config: Config) -> dict[str, Any]:
    config = resolved(config)
    task = Cosmos3GenerationTask(
        config.model,
        num_rows=config.num_rows,
        cache_dir=config.cache_dir,
        train_data=config.train_data,
        resolution=config.resolution,
        seed=config.seed,
    )
    return train(config, task)


if __name__ == "__main__":
    chz.nested_entrypoint(main)
