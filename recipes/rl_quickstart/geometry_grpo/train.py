"""Geometry3K entrypoint for the shared GRPO runner (experimental; needs a server with media turned on)."""

import chz
from recipes.inkling_image_tag import QWEN_IMAGE_TAG
from recipes.inkling_image_tag import check_inkling_image_tag
from recipes.rl_quickstart.geometry_grpo.task import GeometryTask
from recipes.rl_quickstart.runner import train

QWEN3_8_27B = "Qwen/Qwen3.8-27B"
QWEN3_6_35B_A3B = "Qwen/Qwen3.6-35B-A3B"
QWEN4_35B_A3B = "Qwen/Qwen4-35B-A3B"
EXAMPLE_MODELS = (QWEN3_6_35B_A3B, QWEN3_8_27B)
# Experimental, on H200 only (its catalog entry): takes tinker-cookbook's renderer for it (tml_v0) when the
# installed cookbook has one, else its own tokenizer and eos; no Qwen renderer default. Full-weight (lora=false)
# syncs weights as hf: its training adapter has no direct vLLM export, so a vllm sync is refused.
INKLING_2_SMALL = "thinkingmachines/Inkling-2-Small-MXFP8"
INKLING_FULL_WEIGHT_SYNC_FORMAT = "hf"
# Qwen3.5's chat format without thinking, for the example's models: tinker-cookbook's default renderers for them
# think, which 1,024 response tokens can't hold.
EXAMPLE_RENDERER = "qwen3_5_disable_thinking"
# Renderers without thinking for the models whose tinker-cookbook default thinks.
RENDERERS = {
    QWEN3_6_35B_A3B: EXAMPLE_RENDERER,
    QWEN3_8_27B: EXAMPLE_RENDERER,
    QWEN4_35B_A3B: "qwen4_disable_thinking",
}
# A serving image with the media support these models need (Arctic Platform's Qwen3.5 vision-language loading, a
# vision tower whose attention stays local under sequence parallelism, and one that attends with SDPA under
# FlashAttention 4), which the deployed image does not have yet.
EXAMPLE_IMAGE_TAG = QWEN_IMAGE_TAG


@chz.chz
class Config:
    # Legacy JSON connection file. Omit it to use `connection` or the default profile.
    config: str | None = None
    # Snowflake connection profile name (connections.toml). Use config or connection, not both.
    connection: str | None = None
    job_id: str | None = None

    # The job comes from model-catalog/models/, rl/overrides.json and this example's overrides.json; job_config=
    # replaces those with a file.
    model: str = QWEN3_6_35B_A3B
    context: str = "standard"
    hardware: str = "h200"
    lora: bool = True
    job_config: str | None = None
    # None uses the model's renderer in RENDERERS, and tinker-cookbook's top recommended renderer for another model
    # (for a model it has none for, such as Inkling 2 Small on an older cookbook, the model's tokenizer and eos).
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
    # makes with the model's Hugging Face processor (Qwen-VL layout only; Inkling 2 Small refuses it).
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

    # None uses EXAMPLE_IMAGE_TAG for a model in EXAMPLE_MODELS, and the image the service picks for another model.
    # Passing a tag also turns on the create-job debug options for the run. EXAMPLE_IMAGE_TAG is for the Qwen
    # models only: an Inkling 2 model must name its own image (debug_image_tag=), or main refuses the run.
    debug_image_tag: str | None = None
    eval_every: int = 5
    save_every: int = 0
    eval_temperature: float | None = 0.0
    eval_max_tokens: int | None = None
    # Request per-token sampler log-probs and send them as old_log_probs_shifted so the server logs
    # trainer-vs-sampler log-prob agreement and activates GRPO importance weighting / clipping.
    use_sampler_logprobs: bool = False
    # Client poll timeout in seconds; None keeps the client default (1800s).
    poll_timeout: float | None = None
    # Job idle reclamation timeout in seconds (300-604800, or 0 to disable); None keeps the server default (1800s).
    idle_timeout_seconds: int | None = None
    # Full-parameter weight sync format, vllm or hf; None uses the server default (hf for Inkling 2 Small, which
    # refuses vllm). LoRA jobs always sync lora.
    weight_sync_format: str | None = None
    weight_sync_bucket_size: int | None = None

    log_path: str = "/tmp/cortex-training-recipes/geometry-grpo"
    wandb_project: str | None = None
    wandb_name: str | None = None
    sf_tracking: bool = False


def full_weight_sync_format(config: Config) -> Config:
    """``config`` with Inkling 2 Small's full-weight sync format: hf by default, and vllm refused."""
    if config.lora or config.model != INKLING_2_SMALL:
        return config
    if config.weight_sync_format not in (None, INKLING_FULL_WEIGHT_SYNC_FORMAT):
        raise ValueError(
            f"Inkling 2 Small with lora=false syncs weights as {INKLING_FULL_WEIGHT_SYNC_FORMAT} only: its training "
            f"adapter has no direct vLLM export, so weight_sync_format={config.weight_sync_format} is refused. "
            f"Omit weight_sync_format or pass weight_sync_format={INKLING_FULL_WEIGHT_SYNC_FORMAT}."
        )
    return chz.replace(config, weight_sync_format=INKLING_FULL_WEIGHT_SYNC_FORMAT)


def main(config: Config) -> None:
    check_inkling_image_tag(config.model, config.debug_image_tag)
    config = full_weight_sync_format(config)
    config = chz.replace(config, renderer_name=config.renderer_name or RENDERERS.get(config.model))
    if config.model in EXAMPLE_MODELS:
        config = chz.replace(config, debug_image_tag=config.debug_image_tag or EXAMPLE_IMAGE_TAG)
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
