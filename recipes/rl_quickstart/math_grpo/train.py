"""MATH task entrypoint for the shared GRPO runner."""

import chz
from recipes.rl_quickstart.math_grpo.task import DATASET_NAMES
from recipes.rl_quickstart.math_grpo.task import FORMAT_COEF
from recipes.rl_quickstart.math_grpo.task import MathTask
from recipes.rl_quickstart.math_grpo.task import check_dataset
from recipes.rl_quickstart.runner import train


@chz.chz
class Config:
    # Legacy JSON connection file. Omit it to use `connection` or the default profile.
    config: str | None = None
    # Snowflake connection profile name (connections.toml). Use config or connection, not both.
    connection: str | None = None
    job_id: str | None = None

    # The job comes from model-catalog/models/; job_config= replaces it with a file.
    model: str = "Qwen/Qwen3-8B"
    context: str = "standard"
    hardware: str = "h200"
    lora: bool = True
    job_config: str | None = None
    # None keeps the job's value.
    lr: float | None = None
    train_batch_size: int | None = None
    max_seq_len: int | None = None

    problems_per_batch: int = 64
    group_size: int = 16
    max_tokens: int = 4096
    temperature: float = 1.0
    top_p: float = 1.0
    format_coef: float = FORMAT_COEF
    # False drops the few-shot turn before each problem.
    fewshot: bool = True
    # Training set: "math" (Hendrycks MATH), "polaris" (Polaris-53K) or "deepmath" (DeepMath-103K).
    # All three evaluate on MATH-500.
    dataset: str = "math"

    max_steps: int = 10
    eps_clip: float = 0.2
    loss_agg_mode: str = "token-mean"
    entropy_coeff: float = 0.0
    remove_constant_reward_groups: bool = True

    debug_image_tag: str | None = None
    eval_every: int = 10
    save_every: int = 0
    n_test: int | None = None
    eval_temperature: float | None = None
    eval_max_tokens: int | None = None
    # Request the sampler's log-prob of every sampled token and send them as old_log_probs_shifted, so the
    # server logs trainer-vs-sampler agreement and activates GRPO importance weighting and eps_clip clipping.
    use_sampler_logprobs: bool = False
    # Log mismatch/* metrics (sampler vs trainer log-probs of the sampled tokens) each step.
    mismatch_metrics: bool = False
    # Client-side correction: "none", "tis" (advantage times min(pi_old / mu, tis_cap)), or "geo_mask"
    # (drop a sequence whose geometric-mean ratio leaves [geo_mask_low, geo_mask_high]).
    correction: str = "none"
    tis_cap: float = 2.0
    geo_mask_low: float = 0.99
    geo_mask_high: float = 1.01
    # Restore weights, optimizer state, and the data cursor from job_id's newest resumable checkpoint (opt-in).
    resume: bool = False
    # Opt-in: every N steps, save a resumable checkpoint (weights and optimizer state) for resume=True; 0 = off.
    resumable_every: int = 0
    # Client poll timeout in seconds; None keeps the client default (1800s).
    poll_timeout: float | None = None
    # Job idle reclamation timeout in seconds (300-604800, or 0 to disable); None keeps the server default (1800s).
    idle_timeout_seconds: int | None = None
    # Full-parameter weight sync format, vllm or hf; None uses the server default.
    # LoRA jobs always sync lora.
    weight_sync_format: str | None = None
    weight_sync_bucket_size: int | None = None
    # None uses tinker-cookbook's top recommended renderer for the model.
    renderer_name: str | None = None

    log_path: str = "/tmp/cortex-training-recipes/rl-loop"
    wandb_project: str | None = None
    wandb_name: str | None = None
    sf_tracking: bool = False


    @chz.validate
    def _check_dataset(self) -> None:
        check_dataset(self.dataset)


def make_task(config: Config) -> MathTask:
    return MathTask(
        format_coef=config.format_coef,
        name=DATASET_NAMES[config.dataset],
        fewshot=config.fewshot,
        dataset=config.dataset,
    )


def main(config: Config) -> None:
    train(config, make_task(config))


if __name__ == "__main__":
    chz.nested_entrypoint(main)
