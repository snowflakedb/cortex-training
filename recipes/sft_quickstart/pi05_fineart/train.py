# Copyright 2025 Snowflake Inc.
# SPDX-License-Identifier: Apache-2.0

"""pi0.5 FineART fine-tuning on Cortex Training, with openpi's ``pi05_aloha_pen_uncap`` settings.

The training loop, the batches and the ``pi05_flow`` loss are the pi0.5 LIBERO recipe's; this file picks the
FineART episodes (the fixed train split by default), its three cameras, its prompt and openpi's schedule for
a bimanual ALOHA-type robot. The loss's ``action_dim`` is FineART's action width, 14.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import chz
from recipes.sft_quickstart.pi05_fineart.data import FINEART_CAMERAS
from recipes.sft_quickstart.pi05_fineart.data import FineArtDataset
from recipes.sft_quickstart.pi05_fineart.data import parse_episodes
from recipes.sft_quickstart.pi05_libero import train as pi05_train
from recipes.sft_quickstart.pi05_libero.task import Pi05Batcher
from recipes.sft_quickstart.pi05_libero.task import load_tokenizer

EXAMPLE_DIR = Path(__file__).resolve().parent


@chz.chz
class Config(pi05_train.Config):
    # A local FineART copy (fetch.py writes one): meta/, the data files and the episodes' videos.
    data: str | None = None
    # The episodes to train on: the fixed split (train or heldout), or episodes= (comma-separated indices).
    split: str = "train"
    episodes: str | None = None
    # Only the first N of them, taken one task at a time; None is all.
    limit: int | None = None
    # "task": the episode's task (openpi's and LeRobot's pi0.5 prompt); "task+subtask" adds the active subtask.
    prompt: str = "task"

    # openpi pi05_aloha_pen_uncap: batch 64, 20,000 steps, the default CosineDecaySchedule (a warmup over
    # 1,000 steps to 2.5e-5, then a cosine decay to 2.5e-6 at step 30,000). Here 12,000 steps on the same
    # schedule: on this stack (DeepSpeed ZeRO-2, bf16 compute) every run went unstable after about step 12,000
    # (the median gradient norm up from about 0.086, spikes to 22, the loss from 0.025 to 0.035 and above),
    # with bf16 or fp32 master weights, at two learning rates and with clipping at 1.0 or 0.25, and every run
    # was clean through step 12,000. openpi trains 20,000 steps in JAX; the cause is not identified.
    lr: float | None = 2.5e-5
    train_batch_size: int | None = 64
    max_steps: int = 12000
    warmup_steps: int = 1000
    decay_steps: int = 30000
    decay_lr: float | None = 2.5e-6

    cameras: str = ",".join(FINEART_CAMERAS)
    log_path: str = "/tmp/cortex-training-recipes/pi05-fineart"


def make_batcher(config: Config, *, max_seq_len: int) -> Pi05Batcher:
    """The batcher over ``config``'s FineART episodes, checked against the job's ``max_seq_len``."""
    if not config.data:
        raise SystemExit("data= is required; see recipes/sft_quickstart/pi05_fineart/README.md")
    dataset = FineArtDataset(
        config.data,
        episodes=parse_episodes(config.episodes, split=config.split, limit=config.limit),
        prompt=config.prompt,
        cache_dir=config.cache_dir,
    )
    batcher = Pi05Batcher(
        dataset=dataset,
        tokenizer=load_tokenizer(config.tokenizer),
        cameras=pi05_train.camera_slots(config.cameras),
        action_horizon=config.action_horizon,
        max_text_tokens=config.max_text_tokens,
        image_dtype=config.image_dtype,
        image_resize=config.image_resize,
    )
    if batcher.seq_len > max_seq_len:
        raise ValueError(f"the prompts take {batcher.seq_len} tokens, over the job's max_seq_len={max_seq_len}")
    return batcher


def main(config: Config) -> dict[str, Any]:
    return pi05_train.train(config, batcher_factory=make_batcher, example_dir=EXAMPLE_DIR)


if __name__ == "__main__":
    chz.nested_entrypoint(main)
