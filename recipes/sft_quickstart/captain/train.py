"""CaPtain robot-agent SFT entrypoint for the shared SFT runner."""

from typing import Any

import chz
from recipes.sft_quickstart.captain.task import CaptainTask
from recipes.sft_quickstart.runner import train


@chz.chz
class Config:
    # Legacy JSON connection file. Omit it to use `connection` or the default profile.
    config: str | None = None
    # Snowflake connection profile name (connections.toml). Use config or connection, not both.
    connection: str | None = None
    job_id: str | None = None

    # The job comes from model-catalog/models/; job_config= replaces it with a file.
    model: str = "Qwen/Qwen3.5-4B"
    context: str = "standard"
    hardware: str = "h200"
    lora: bool = False
    job_config: str | None = None
    # Weights to start from instead of the catalog model's, such as CaPtain's untied base
    # (see README.md). A stage path like @DB.SCHEMA.STAGE/path.
    external_stage_path: str | None = None
    # CaPtain trains the language model only. Sends training_config.freeze_vision, which
    # needs a server version whose trainer supports it (see README.md).
    freeze_vision: bool = False
    # CaPtain's settings: 16 rows a step, lr 1e-5 with 30 warmup steps and a cosine decay,
    # 1.5 epochs of the 24,440-row mix. A few rows encode slightly past 65,536 tokens.
    lr: float | None = 1e-05
    train_batch_size: int | None = 16
    max_seq_len: int | None = 66048
    max_steps: int = 2292
    lr_schedule: str = "cosine"
    warmup_ratio: float = 0.013
    # Every step's loss is sum(weight * NLL) / loss_tokens_per_step, CaPtain's constant
    # normalizer: its sup_tokens.py value for the full mix at 16 rows a step. None uses
    # each step's own token-weighted mean instead.
    loss_tokens_per_step: float | None = 13205.9
    eval_every: int = 0
    pad_to_max_length: bool = False

    # A checkout of the CaPtain repository, the data's JSONL file and the directory its
    # image paths are relative to.
    captain_repo: str | None = None
    data: str | None = None
    image_root: str | None = None
    # The processor that tokenizes rows and images; None uses `model`.
    processor: str | None = None
    qa_loss_weight: float = 0.5
    mask_text_hints: float = 0.2
    mask_seed: int = 0
    # "server" sends each image's file bytes for the training job to preprocess; "client"
    # sends the processor's pixel tensors (hundreds of MB a row for this data).
    media_preprocessing: str = "server"

    debug_image_tag: str | None = None
    enable_thinking: bool = False
    renderer_name: str | None = None

    log_path: str = "/tmp/cortex-training-recipes/captain-sft"
    wandb_project: str | None = None
    wandb_name: str | None = None
    sf_tracking: bool = False


def main(config: Config) -> dict[str, Any]:
    if not config.captain_repo or not config.data:
        raise SystemExit("captain_repo= and data= are required; see recipes/sft_quickstart/captain/README.md")
    task = CaptainTask(
        captain_repo=config.captain_repo,
        data=config.data,
        image_root=config.image_root,
        processor=config.processor or config.model,
        qa_loss_weight=config.qa_loss_weight,
        mask_text_hints=config.mask_text_hints,
        mask_seed=config.mask_seed,
        media_preprocessing=config.media_preprocessing,
    )
    return train(config, task)


if __name__ == "__main__":
    chz.nested_entrypoint(main)
