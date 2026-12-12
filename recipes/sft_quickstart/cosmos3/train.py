"""Fine-tune a LoRA adapter on Cosmos3-Nano's reasoner with RoboVQA image and video rows, on the shared SFT runner.

The job comes from the catalog's LoRA files: a training sub-job and, since the task's prompts are expanded by the
job's sampler, a sampling sub-job.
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
    # Trains a LoRA adapter (the catalog's LoRA files).
    lora: bool = True
    job_config: str | None = None
    # None keeps the job's: the catalog's rate and train_batch_size (8), and its window.
    lr: float | None = None
    train_batch_size: int | None = None
    max_seq_len: int | None = None
    max_steps: int = 8
    # The job's rate on every step.
    lr_schedule: str = "constant"
    warmup_ratio: float = 0.0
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


def main(config: Config) -> dict[str, Any]:
    task = Cosmos3MediaTask(
        config.model, num_rows=config.num_rows, num_eval_rows=config.num_eval_rows, cache_dir=config.cache_dir
    )
    return train(config, task)


if __name__ == "__main__":
    chz.nested_entrypoint(main)
