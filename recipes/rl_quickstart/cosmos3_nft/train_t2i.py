"""Text-to-image DiffusionNFT on Cosmos3-Nano's generation tower.

The text-to-video entry's loop, job shape and LoRA adapter, with the settings of NVIDIA's public text-to-image
DiffusionNFT profile (``NFT_T2I_PUBLIC_HPSV3_CONTRACT`` in cosmos-framework's ``posttrain/config/experiment/nft``):
AdamW at 3e-4 with betas (0.9, 0.95) (``overrides-lora-t2i.json``), no KL anchor (kl_beta 0; the other
``NFTObjectiveConfig`` settings as video), 8 rollouts a caption at 720x720, 20 steps and guidance 1. The reward is the
recipe's stand-in, the JPEG compressibility of each decoded image. One caption a step by default, so each
forward-backward carries one caption group (one row a training GPU). The vLLM-Omni sampling sub-job takes the adapter
after every step.
"""

import math

import chz
from recipes import utils
from recipes.rl_quickstart.cosmos3_nft.nft import IMAGE_KEYS
from recipes.rl_quickstart.cosmos3_nft.nft import T2I_OVERRIDES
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
    # Rollouts a step = prompts_per_step x group_size (8 at the defaults, one a training GPU). With one caption a
    # step, each forward-backward carries exactly one caption group.
    prompts_per_step: int = 1
    group_size: int = 8
    seed: int = 42

    # Rollout settings. The image wire has no flow_shift: the sampler uses its own. resolution None reads it from
    # the shorter side of size (256, 480 or 720 lines); an image's sides need not be even.
    size: str = "720x720"
    num_inference_steps: int = 20
    guidance_scale: float = 1.0
    resolution: str | None = None

    # "jpeg_compressibility" (minus the decoded image's JPEG size in kB), "jpeg_incompressibility", the file-size
    # "compressibility" and "incompressibility", or "package.module:function" taking (prompt, file_bytes).
    reward: str = "jpeg_compressibility"
    # Share of training rows whose caption is dropped (replaced by the framed empty caption).
    caption_dropout: float = 0.0
    # The old policy is set to the current one every refresh_old_every steps (from step 0).
    refresh_old_every: int = 10

    # DiffusionNFT settings; the defaults are NVIDIA's NFTObjectiveConfig but kl_beta, 0 (no KL anchor) as in
    # NVIDIA's public text-to-image recipe.
    nft_beta: float = 1.0
    nft_kl_beta: float = 0.0
    nft_policy_loss_scale: float = 5.0
    nft_advantage_high: float = 5.0
    nft_advantage_low: float = -5.0
    nft_r_map: str = "linear"
    nft_r_tau: float = 0.5
    nft_uniform_timestep: bool = False

    debug_image_tag: str | None = None
    log_path: str = "/tmp/cortex-training-recipes/cosmos3-nft-t2i"
    # Hugging Face download cache for the tokenizer; None keeps the default.
    cache_dir: str | None = None
    wandb_project: str | None = None
    wandb_name: str | None = None
    sf_tracking: bool = False

    @property
    def entry_overrides(self) -> tuple:
        """The job files this entry adds after overrides-lora.json (NVIDIA's text-to-image optimizer)."""
        return (T2I_OVERRIDES,)


def rollout_settings(config: Config) -> tuple[dict, str]:
    """The generate settings of every rollout but its seed, and the images' training resolution."""
    resolution = resolution_of(config.size, config.resolution, even=False)
    settings = {
        "output_modality": "image",
        "size": config.size,
        "num_inference_steps": int(config.num_inference_steps),
        "guidance_scale": float(config.guidance_scale),
    }
    if settings["num_inference_steps"] < 1:
        raise ValueError(f"num_inference_steps must be a positive integer, got {config.num_inference_steps}")
    if not math.isfinite(settings["guidance_scale"]):
        raise ValueError(f"guidance_scale must be a finite number, got {config.guidance_scale}")
    return settings, resolution


def client_factory(config_path, connection):
    """The client: this module's ``make_client``, or ``recipes.utils.make_client`` when only that one was replaced."""
    factory = make_client if make_client is not _IMPORTED_MAKE_CLIENT else utils.make_client
    return factory(config_path, connection)


def main(config: Config) -> None:
    settings, resolution = rollout_settings(config)
    train(
        config,
        kind="image",
        rollout_settings=settings,
        keys=IMAGE_KEYS,
        resolution=resolution,
        client_factory=client_factory,
    )


if __name__ == "__main__":
    chz.nested_entrypoint(main)
