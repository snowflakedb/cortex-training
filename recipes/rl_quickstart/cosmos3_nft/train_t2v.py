"""Text-to-video DiffusionNFT on Cosmos3-Nano's generation tower.

NVIDIA's DiffusionNFT settings (its ``NFTObjectiveConfig``): beta 1, KL weight 1 to the frozen reference, policy loss
scale 5, advantages clipped to [-5, 5] and mapped linearly to an optimality weight, 4 rollouts a caption. A LoRA
adapter (rank 32, alpha 64) on the tower's attention and MLP projections, AdamW at 3e-5 with no weight decay and no
gradient clipping; the vLLM-Omni sampling sub-job takes the adapter after every step.
"""

import chz
from recipes import utils
from recipes.rl_quickstart.cosmos3_nft.nft import SHIFT_BY_RESOLUTION
from recipes.rl_quickstart.cosmos3_nft.nft import VIDEO_KEYS
from recipes.rl_quickstart.cosmos3_nft.nft import resolution_of
from recipes.rl_quickstart.cosmos3_nft.nft import train
from recipes.utils import make_client

_IMPORTED_MAKE_CLIENT = make_client


@chz.chz
class Config:
    # Legacy JSON connection file. Omit it to use `connection` or the default profile.
    config: str | None = None
    # Snowflake connection profile name (connections.toml). Use config or connection, not both.
    connection: str | None = None
    job_id: str | None = None

    # JSONL of {"prompt": str} lines: the captions rollouts are generated from.
    prompts_file: str

    # The job comes from model-catalog/models/ (the LoRA files) and cosmos3_nft/overrides-lora.json; job_config=
    # replaces those with a file.
    model: str = "nvidia/Cosmos3-Nano"
    context: str = "standard"
    hardware: str = "h200"
    lora: bool = True
    job_config: str | None = None
    # None keeps the job's value.
    lr: float | None = None
    train_batch_size: int | None = None
    max_seq_len: int | None = None

    max_steps: int = 10
    # Rollouts a step = prompts_per_step x group_size (8 at the defaults, one a training GPU).
    prompts_per_step: int = 2
    group_size: int = 4
    seed: int = 42

    # Rollout settings. flow_shift None uses the training shift of the resolution (3, 5 and 10 at 256, 480 and
    # 720 lines); resolution None reads it from the shorter side of size.
    size: str = "832x480"
    num_frames: int = 61
    fps: float = 16.0
    num_inference_steps: int = 20
    guidance_scale: float = 3.0
    flow_shift: float | None = None
    resolution: str | None = None

    # "compressibility", "incompressibility", or "package.module:function" taking (prompt, file_bytes).
    reward: str = "compressibility"
    # Share of training rows whose caption is dropped (replaced by the framed empty caption).
    caption_dropout: float = 0.0
    # The old policy is set to the current one every refresh_old_every steps (from step 0).
    refresh_old_every: int = 10

    # DiffusionNFT settings; the defaults are NVIDIA's NFTObjectiveConfig.
    nft_beta: float = 1.0
    nft_kl_beta: float = 1.0
    nft_policy_loss_scale: float = 5.0
    nft_advantage_high: float = 5.0
    nft_advantage_low: float = -5.0
    nft_r_map: str = "linear"
    nft_r_tau: float = 0.5
    nft_uniform_timestep: bool = False

    debug_image_tag: str | None = None
    log_path: str = "/tmp/cortex-training-recipes/cosmos3-nft-t2v"
    # Hugging Face download cache for the tokenizer; None keeps the default.
    cache_dir: str | None = None
    wandb_project: str | None = None
    wandb_name: str | None = None
    sf_tracking: bool = False


def rollout_settings(config: Config) -> tuple[dict, str]:
    """The generate settings of every rollout but its seed, and the items' training resolution."""
    resolution = resolution_of(config.size, config.resolution)
    flow_shift = SHIFT_BY_RESOLUTION[resolution] if config.flow_shift is None else float(config.flow_shift)
    settings = {
        "output_modality": "video",
        "size": config.size,
        "num_frames": int(config.num_frames),
        "fps": float(config.fps),
        "num_inference_steps": int(config.num_inference_steps),
        "guidance_scale": float(config.guidance_scale),
        "flow_shift": flow_shift,
    }
    for name in ("num_frames", "num_inference_steps"):
        if settings[name] < 1:
            raise ValueError(f"{name} must be a positive integer, got {settings[name]}")
    if not settings["fps"] > 0:
        raise ValueError(f"fps must be positive, got {config.fps}")
    return settings, resolution


def client_factory(config_path, connection):
    """The client: this module's ``make_client``, or ``recipes.utils.make_client`` when only that one was replaced."""
    factory = make_client if make_client is not _IMPORTED_MAKE_CLIENT else utils.make_client
    return factory(config_path, connection)


def main(config: Config) -> None:
    settings, resolution = rollout_settings(config)
    train(
        config,
        kind="video",
        rollout_settings=settings,
        keys=VIDEO_KEYS,
        resolution=resolution,
        client_factory=client_factory,
    )


if __name__ == "__main__":
    chz.nested_entrypoint(main)
