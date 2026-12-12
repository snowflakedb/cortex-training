"""Image and video multiple-choice GRPO entrypoint for the shared GRPO runner.

Cosmos-Reason1's RL recipe (its ``rl.toml``) on Cosmos3-Nano: 8 rollouts a
question, PPO clip 0.2, no KL term, and the ``single_choice`` plus ``format``
reward from cosmos-rl's ``reward.py``.
"""

import chz
from recipes.rl_quickstart.media_grpo.task import MediaChoiceTask
from recipes.rl_quickstart.runner import train

# Qwen3's chat format, whose stop token, <|im_end|>, is Cosmos3-Nano's too.
EXAMPLE_RENDERER = "qwen3"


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

    # The job comes from model-catalog/models/, rl/overrides.json (plus rl/overrides-full.json for lora=false), then
    # media_grpo/overrides.json, which puts the catalog's optimizer and packing back; job_config= replaces those with a
    # file.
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
    # The runner's renderer gives the stop token (<|im_end|>); this task builds its prompts in Cosmos3-Nano's chat
    # format itself. tinker-cookbook lists no renderer for Cosmos3-Nano, so the default names Qwen3's.
    renderer_name: str | None = EXAMPLE_RENDERER

    log_path: str = "/tmp/cortex-training-recipes/media-grpo"
    # Hugging Face download cache for the task's tokenizer and model config; None keeps the default.
    cache_dir: str | None = None
    wandb_project: str | None = None
    wandb_name: str | None = None
    sf_tracking: bool = False


def main(config: Config) -> None:
    train(config, MediaChoiceTask(config.model, config.train_data, config.eval_data, cache_dir=config.cache_dir))


if __name__ == "__main__":
    chz.nested_entrypoint(main)
