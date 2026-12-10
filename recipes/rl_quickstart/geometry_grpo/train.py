"""Geometry3K entrypoint for the shared GRPO runner (experimental; needs a server with media turned on)."""

from pathlib import Path

import chz
from recipes.rl_quickstart.geometry_grpo.task import GeometryTask
from recipes.rl_quickstart.runner import train

QWEN3_8_27B = "Qwen/Qwen3.8-27B"
QWEN3_6_35B_A3B = "Qwen/Qwen3.6-35B-A3B"
# The example's job file for a model and lora: the catalog's standard H200 job with the RL overrides. Under sequence
# parallelism, it packs up to 32768 tokens per micro-batch, since with the default 10240 a long rollout's image can
# find no window cut it doesn't straddle.
EXAMPLE_JOBS = {
    (QWEN3_8_27B, True): str(Path(__file__).with_name("qwen3.8-27b-lora.json")),
    (QWEN3_8_27B, False): str(Path(__file__).with_name("qwen3.8-27b-full.json")),
    (QWEN3_6_35B_A3B, True): str(Path(__file__).with_name("qwen3.6-35b-a3b-lora.json")),
    (QWEN3_6_35B_A3B, False): str(Path(__file__).with_name("qwen3.6-35b-a3b-full.json")),
}
# Qwen3.5's chat format without thinking, for every model with an example job: tinker-cookbook's default renderers
# for them think, which 1,024 response tokens can't hold.
EXAMPLE_RENDERER = "qwen3_5_disable_thinking"
# A serving image with the media support these models need (Arctic Platform's Qwen3.5 vision-language loading, and
# a vision tower whose attention stays local under sequence parallelism), which the deployed image does not have yet.
EXAMPLE_IMAGE_TAG = "release_20261210_115329_df2c5ddb9c4"


@chz.chz
class Config:
    # Legacy JSON connection file. Omit it to use `connection` or the default profile.
    config: str | None = None
    # Snowflake connection profile name (connections.toml). Use config or connection, not both.
    connection: str | None = None
    job_id: str | None = None

    # A model and lora in EXAMPLE_JOBS takes the example's job file; job_config= replaces it with a file. Another
    # model's job comes from model-catalog/models/.
    model: str = QWEN3_6_35B_A3B
    context: str = "standard"
    hardware: str = "h200"
    lora: bool = True
    job_config: str | None = None
    # None uses EXAMPLE_RENDERER for a model in EXAMPLE_JOBS, and tinker-cookbook's top recommended renderer for
    # another.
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
    # A diagram is a few hundred image tokens, so a step can take many groups.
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

    # Passing a tag also turns on the create-job debug options for the run.
    debug_image_tag: str | None = EXAMPLE_IMAGE_TAG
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
    if any(model == config.model for model, _ in EXAMPLE_JOBS):
        config = chz.replace(
            config,
            job_config=config.job_config or (None if config.job_id else EXAMPLE_JOBS.get((config.model, config.lora))),
            renderer_name=config.renderer_name or EXAMPLE_RENDERER,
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
