"""Geometry3K entrypoint for the shared GRPO runner (experimental; needs CORTEX_TRAINING_ENABLE_MEDIA_INPUT=1)."""

from pathlib import Path

import chz
from recipes.rl_quickstart.geometry_grpo.task import GeometryTask
from recipes.rl_quickstart.runner import train

FLASH_NEXT = "Qwen/Qwen3.8-Flash-Next"
# Flash-Next's former catalog LoRA layout (4 training GPUs with EP4, 4 sampling GPUs with TP4), with sequence
# parallelism off: under SP the trainer refuses an image whose tokens straddle a window cut, and a diagram problem
# fits one rank's 16k-token window.
FLASH_NEXT_JOB = str(Path(__file__).with_name("qwen3.8-flash-next-lora.json"))
FLASH_NEXT_RENDERER = "qwen3_5_disable_thinking"


@chz.chz
class Config:
    # Legacy JSON connection file. Omit it to use `connection` or the default profile.
    config: str | None = None
    # Snowflake connection profile name (connections.toml). Use config or connection, not both.
    connection: str | None = None
    job_id: str | None = None

    # The job comes from model-catalog/models/; job_config= replaces it with a file. Qwen3.8 Flash-Next, which the
    # catalog does not list, takes this example's FLASH_NEXT_JOB unless job_config is set. Also runs on
    # nvidia/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-BF16, from the catalog.
    model: str = FLASH_NEXT
    context: str = "standard"
    hardware: str = "h200"
    lora: bool = True
    job_config: str | None = None
    # None uses tinker-cookbook's top recommended renderer for the model; Qwen3.8 Flash-Next, which tinker does not
    # list, gets Qwen3.5's chat format (FLASH_NEXT_RENDERER).
    renderer_name: str | None = None
    # None keeps the job's value.
    lr: float | None = None
    train_batch_size: int | None = None
    max_seq_len: int | None = None

    n_train: int = 2101
    # Test-split problems evaluated.
    n_test: int | None = 128
    # Where the training batch's diagrams are preprocessed: "server" sends each PNG for the training job to
    # process with the sampling job's media settings, as the sampler did; "client" sends the pixels this client
    # makes with the model's Hugging Face processor (Qwen-VL layout only).
    media_preprocessing: str = "server"
    # A diagram is a few hundred image tokens, so a step can take more groups than the video example's.
    problems_per_batch: int = 8
    group_size: int = 8
    max_tokens: int = 1024
    temperature: float = 1.0
    top_p: float = 1.0

    max_steps: int = 30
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

    log_path: str = "/tmp/cortex-training-recipes/geometry-grpo"
    wandb_project: str | None = None
    wandb_name: str | None = None
    sf_tracking: bool = False


def main(config: Config) -> None:
    if config.model == FLASH_NEXT:
        config = chz.replace(
            config,
            job_config=config.job_config or (None if config.job_id else FLASH_NEXT_JOB),
            renderer_name=config.renderer_name or FLASH_NEXT_RENDERER,
        )
    n_test = 128 if config.n_test is None else config.n_test
    task = GeometryTask(
        model=config.model,
        n_train=config.n_train,
        n_test=n_test,
        media_preprocessing=config.media_preprocessing,
    )
    train(config, task)


if __name__ == "__main__":
    chz.nested_entrypoint(main)
