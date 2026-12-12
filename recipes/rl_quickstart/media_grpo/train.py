"""Image and video multiple-choice GRPO entrypoint for the shared GRPO runner.

Cosmos-Reason1's RL recipe (its ``rl.toml``) on Cosmos3-Nano: 8 rollouts a
question, PPO clip 0.2, no KL term, and the ``single_choice`` plus ``format``
reward from cosmos-rl's ``reward.py``.
"""

import os

import chz
from recipes.rl_quickstart.media_grpo.task import MediaChoiceTask
from recipes.rl_quickstart.runner import train


@chz.chz
class Config:
    # Legacy JSON connection file. Omit it to use `connection` or the default profile.
    config: str | None = None
    # Snowflake connection profile name (connections.toml). Use config or connection, not both.
    connection: str | None = None
    job_id: str | None = None

    # JSONL question files; each row's media path is relative to its file's folder.
    train_data: str
    eval_data: str | None = None

    # The job comes from model-catalog/models/; job_config= replaces it with a file.
    model: str = "nvidia/Cosmos3-Nano"
    context: str = "standard"
    hardware: str = "h200"
    lora: bool = True
    job_config: str | None = None
    # None keeps the job's value.
    lr: float | None = None
    train_batch_size: int | None = None
    max_seq_len: int | None = None

    problems_per_batch: int = 8
    group_size: int = 8
    max_tokens: int = 1024
    temperature: float = 1.0
    top_p: float = 1.0

    max_steps: int = 10
    eps_clip: float = 0.2
    loss_agg_mode: str = "token-mean"
    entropy_coeff: float = 0.0
    remove_constant_reward_groups: bool = True

    debug_image_tag: str | None = None
    eval_every: int = 0
    n_test: int | None = None
    eval_temperature: float | None = None
    eval_max_tokens: int | None = None
    # Full-parameter weight sync format, vllm or hf; None uses the server default.
    # LoRA jobs always sync lora.
    weight_sync_format: str | None = None
    weight_sync_bucket_size: int | None = None
    # Unused: this task builds its prompts in Cosmos3-Nano's chat format itself.
    renderer_name: str | None = None

    log_path: str = "/tmp/cortex-training-recipes/media-grpo"
    # Hugging Face download cache for the tokenizer and model config; None keeps the default.
    cache_dir: str | None = None
    wandb_project: str | None = None
    wandb_name: str | None = None
    sf_tracking: bool = False


def main(config: Config) -> None:
    if config.cache_dir is not None:
        os.environ.setdefault("HF_HOME", config.cache_dir)
    train(config, MediaChoiceTask(config.train_data, config.eval_data))


if __name__ == "__main__":
    chz.nested_entrypoint(main)
