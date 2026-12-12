"""Fine-tune Cosmos3-Nano's reasoner with RoboVQA image and video rows, on the shared SFT runner.

The job comes from the catalog's LoRA files (lora=true, the default) or its full-parameter files (lora=false): a
training sub-job and, since the task's prompts are expanded by the job's sampler, a sampling sub-job.
"""

from typing import Any

import chz
from recipes.sft_quickstart.cosmos3.task import Cosmos3MediaTask
from recipes.sft_quickstart.runner import train


@chz.chz
class Config:
    # Legacy JSON connection file. Omit it to use `connection` or the default profile.
    config: str | None = None
    # Snowflake connection profile name (connections.toml). Use config or connection, not both.
    connection: str | None = None
    job_id: str | None = None

    # The job comes from model-catalog/models/; job_config= replaces it with a file holding a training and a
    # sampling sub-job.
    model: str = "nvidia/Cosmos3-Nano"
    context: str = "standard"
    hardware: str = "h200"
    # True trains a LoRA adapter (the catalog's LoRA files). False fine-tunes every language-model weight from the
    # full-parameter files, at their rate, with overrides-full.json's optimizer; the trainer keeps the vision tower
    # frozen.
    lora: bool = True
    job_config: str | None = None
    # None keeps the job's: the catalog's rate and train_batch_size (8), and its window.
    lr: float | None = None
    train_batch_size: int | None = None
    max_seq_len: int | None = None
    # None keeps the method's (LORA_SCHEDULE, FULL_SCHEDULE): a LoRA run trains 8 steps at the job's rate on every
    # step; a full run trains 50 steps, warmed up from 0.05x over 5, then a cosine decay to 0.1x.
    max_steps: int | None = None
    lr_schedule: str | None = None
    warmup_ratio: float | None = None
    warmup_start_ratio: float | None = None
    min_lr_ratio: float | None = None
    eval_every: int = 0
    pad_to_max_length: bool = False

    # Rows: the first num_rows RoboVQA pairs, cycled through for training, then num_eval_rows held out for
    # valid_nll (with eval_every > 0). Even pairs are video rows and odd ones image rows.
    num_rows: int = 8
    num_eval_rows: int = 0
    cache_dir: str = "/tmp/cortex-training-recipes/cosmos3-sft/data"

    # Passing a tag also turns on the create-job debug options for the run.
    debug_image_tag: str | None = None
    enable_thinking: bool = False
    # The task builds its prompts in Cosmos3-Nano's (Qwen-VL) chat format; the renderer supplies the tokenizer's
    # pad token.
    renderer_name: str | None = "qwen3"

    log_path: str = "/tmp/cortex-training-recipes/cosmos3-sft"
    wandb_project: str | None = None
    wandb_name: str | None = None
    sf_tracking: bool = False


# Steps and schedule by method. The full run's are NVIDIA's Cosmos3-Nano reasoner full-SFT config's (cosmos-framework,
# videophy2_sft_nano.toml).
LORA_SCHEDULE = {"max_steps": 8, "lr_schedule": "constant", "warmup_ratio": 0.0, "min_lr_ratio": 0.0}
FULL_SCHEDULE = {
    "max_steps": 50,
    "lr_schedule": "cosine",
    "warmup_ratio": 0.1,
    "warmup_start_ratio": 0.05,
    "min_lr_ratio": 0.1,
}


def resolved(config: Config) -> Config:
    """``config`` with each unset step or schedule field taken from its method's defaults."""
    defaults = LORA_SCHEDULE if config.lora else FULL_SCHEDULE
    return chz.replace(config, **{key: value for key, value in defaults.items() if getattr(config, key) is None})


def main(config: Config) -> dict[str, Any]:
    config = resolved(config)
    task = Cosmos3MediaTask(
        config.model, num_rows=config.num_rows, num_eval_rows=config.num_eval_rows, cache_dir=config.cache_dir
    )
    return train(config, task)


if __name__ == "__main__":
    chz.nested_entrypoint(main)
