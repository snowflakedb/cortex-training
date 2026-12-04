"""Synthetic video QA entrypoint for the shared GRPO runner (experimental; needs CORTEX_TRAINING_ENABLE_MEDIA_INPUT=1)."""

import chz
from recipes.rl_quickstart.runner import train
from recipes.rl_quickstart.video_grpo.task import VideoQATask


@chz.chz
class Config:
    # Legacy JSON connection file. Omit it to use `connection` or the default profile.
    config: str | None = None
    # Snowflake connection profile name (connections.toml). Use config or connection, not both.
    connection: str | None = None
    job_id: str | None = None

    # The job comes from model-catalog/models/; job_config= replaces it with a file.
    model: str = "nvidia/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-BF16"
    context: str = "standard"
    hardware: str = "h200"
    lora: bool = True
    job_config: str | None = None
    # None uses tinker-cookbook's top recommended renderer for the model.
    renderer_name: str | None = None
    # None keeps the job's value.
    lr: float | None = None
    train_batch_size: int | None = None
    max_seq_len: int | None = None

    n_train: int = 512
    # Held-out clips rendered and evaluated.
    n_test: int | None = 64
    # Where the training batch's clips are preprocessed: "server" sends each MP4 for the training job to decode
    # and process with the sampling job's media settings, as the sampler did; "client" sends the pixels this
    # client makes with the model's Hugging Face processor.
    media_preprocessing: str = "server"
    # Each row carries its own clip (with client preprocessing, about 50 MB of bf16 pixels for Super VL's
    # 4,096 video tokens), so batches stay small; 16 rows still give every one of 8 data-parallel ranks a row.
    problems_per_batch: int = 4
    group_size: int = 4
    max_tokens: int = 16
    temperature: float = 1.0
    top_p: float = 1.0

    max_steps: int = 20
    eps_clip: float = 0.2
    loss_agg_mode: str = "token-mean"
    entropy_coeff: float = 0.0
    remove_constant_reward_groups: bool = True

    debug_image_tag: str | None = None
    eval_every: int = 5
    eval_temperature: float | None = 0.0
    eval_max_tokens: int | None = None
    # Full-parameter weight sync format, vllm or hf; None uses the server default.
    # LoRA jobs always sync lora.
    weight_sync_format: str | None = None
    weight_sync_bucket_size: int | None = None

    log_path: str = "/tmp/cortex-training-recipes/video-grpo"
    wandb_project: str | None = None
    wandb_name: str | None = None
    sf_tracking: bool = False


def main(config: Config) -> None:
    n_test = 64 if config.n_test is None else config.n_test
    task = VideoQATask(
        model=config.model,
        n_train=config.n_train,
        n_test=n_test,
        media_preprocessing=config.media_preprocessing,
    )
    train(config, task)


if __name__ == "__main__":
    chz.nested_entrypoint(main)
