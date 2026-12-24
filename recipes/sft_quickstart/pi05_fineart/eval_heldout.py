# Copyright 2025 Snowflake Inc.
# SPDX-License-Identifier: Apache-2.0

"""Open-loop held-out evaluation of pi0.5 on FineART: the base policy against a fine-tuned one.

FineART has no simulator, so the policy is scored open loop: from each start frame of a held-out episode it
samples a 50-step action chunk with its own flow-matching sampler, from noise fixed by the seed and the frame
(the same noise for every policy), and :func:`~recipes.sft_quickstart.pi05_fineart.metric.heldout_error`
compares the chunk, mapped back to FineART's action units, with the recorded actions. The start frames are
every 50th frame of the episode's idle-free segments (``meta/sampling/sampling_index.npz``), at most
``max_chunks_per_episode`` of them spread over the episode.

The report gives each policy's pooled L1 and L2, the mean of the per-episode L1 with its standard error over
episodes, the macro mean over tasks, and the per-episode difference to the base with its standard error. "hold"
(the state at the start frame repeated) is the baseline any policy should beat.

    python -m recipes.sft_quickstart.pi05_fineart.eval_heldout data=~/data/fineart base=~/pi05_base \\
        adapter=checkpoint limit=20 max_chunks_per_episode=2
"""

from __future__ import annotations

import json
import logging
import math
import os
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import chz
import numpy as np
import torch
from recipes.sft_quickstart.pi05_fineart.data import FINEART_CAMERAS
from recipes.sft_quickstart.pi05_fineart.data import FineArtDataset
from recipes.sft_quickstart.pi05_fineart.data import parse_episodes
from recipes.sft_quickstart.pi05_fineart.metric import heldout_error
from recipes.sft_quickstart.pi05_libero.task import ACTION_KEY
from recipes.sft_quickstart.pi05_libero.task import CHUNK_SIZE
from recipes.sft_quickstart.pi05_libero.task import DEFAULT_TOKENIZER
from recipes.sft_quickstart.pi05_libero.task import MAX_ACTION_DIM
from recipes.sft_quickstart.pi05_libero.task import STATE_KEY
from recipes.sft_quickstart.pi05_libero.task import Pi05Batcher
from recipes.sft_quickstart.pi05_libero.task import action_window
from recipes.sft_quickstart.pi05_libero.task import load_tokenizer

logger = logging.getLogger(__name__)

# The metric's stride between start frames: one chunk length.
START_STRIDE = 50
SAMPLING_INDEX = "meta/sampling/sampling_index.npz"
DTYPES = {"float32": torch.float32, "bfloat16": torch.bfloat16}


@chz.chz
class Config:
    # A local FineART copy holding the held-out episodes' rows and videos (fetch.py split=heldout).
    data: str | None = None
    # The base policy (a local lerobot/pi05_base snapshot).
    base: str | None = None
    # The tuned policy: a LoRA run's checkpoint (or its default/), or a full-weight run's checkpoint. Neither:
    # the base alone.
    adapter: str | None = None
    full: str | None = None
    split: str = "heldout"
    episodes: str | None = None
    # The first N held-out episodes, one task at a time; None is all 277.
    limit: int | None = 20
    # Start frames scored per episode, spread over its idle-free frames; None is every one.
    max_chunks_per_episode: int | None = 2
    # Chunks per forward pass.
    batch_size: int = 1
    # The flow-matching noise of each chunk comes from (seed, start frame).
    seed: int = 0
    num_steps: int = 10
    dtype: str = "float32"
    device: str = "cpu"
    tokenizer: str = DEFAULT_TOKENIZER
    cameras: str = ",".join(FINEART_CAMERAS)
    image_resize: str = "lerobot"
    prompt: str = "task"
    # Write the report (with every chunk's scores) as JSON here.
    output: str | None = None


def start_frames(sampling_index: dict[str, np.ndarray], episodes: np.ndarray, stride: int = START_STRIDE) -> dict[int, np.ndarray]:
    """Each episode's start frames (global ``index``): every ``stride``-th frame of its idle-free segments."""
    starts: dict[int, list[np.ndarray]] = {int(episode): [] for episode in episodes}
    for seg_start, seg_len, seg_episode in zip(
        sampling_index["seg_start"], sampling_index["seg_len"], sampling_index["seg_episode"]
    ):
        if int(seg_episode) in starts:
            starts[int(seg_episode)].append(np.arange(int(seg_start), int(seg_start) + int(seg_len), stride))
    return {episode: np.sort(np.concatenate(parts)) if parts else np.zeros(0, np.int64) for episode, parts in starts.items()}


def spread(frames: np.ndarray, limit: int | None) -> np.ndarray:
    """At most ``limit`` of ``frames``: the middle one of each of ``limit`` equal parts.

    One start frame is the middle of the episode's, not its first, where the robot is often still at rest.
    """
    if limit is not None and limit < 1:
        raise ValueError(f"max_chunks_per_episode must be at least 1, got {limit}")
    if limit is None or len(frames) <= limit:
        return frames
    return frames[((np.arange(limit) + 0.5) * len(frames) / limit).astype(int)]


def quantile_unnormalize(values: torch.Tensor, q01: torch.Tensor, q99: torch.Tensor) -> torch.Tensor:
    """The inverse of the batch's quantile normalization: -1 maps to ``q01`` and 1 to ``q99``."""
    return (values + 1.0) / 2.0 * torch.where(q99 - q01 == 0, 1e-08, q99 - q01) + q01


def chunk_noise(seed: int, frame: int) -> torch.Tensor:
    """The fixed ``[50, 32]`` starting noise of the chunk at global frame ``frame``."""
    generator = torch.Generator().manual_seed(seed * 1_000_003 + frame)
    return torch.randn(CHUNK_SIZE, MAX_ACTION_DIM, generator=generator)


def standard_error(values: list[float]) -> float:
    return float(np.std(values, ddof=1) / math.sqrt(len(values))) if len(values) > 1 else float("nan")


Sampler = Callable[[dict[str, torch.Tensor], torch.Tensor], torch.Tensor]


def model_sampler(model: Any, *, num_steps: int) -> Sampler:
    """``(batch, noise) -> [B, 50, 32]`` normalized actions from ``model``'s own sampler."""
    from recipes.sft_quickstart.pi05_libero.policy import sample_actions

    def sample(batch: dict[str, torch.Tensor], noise: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            return sample_actions(model, batch, noise=noise, num_steps=num_steps).float().cpu()

    return sample


def evaluate(
    batcher: Pi05Batcher,
    samplers: dict[str, Sampler],
    *,
    sampling_index: dict[str, np.ndarray],
    max_chunks_per_episode: int | None,
    seed: int,
    batch_size: int = 1,
) -> dict[str, Any]:
    """Score each sampler (and the ``hold`` baseline) on the held-out start frames of ``batcher``'s dataset."""
    dataset = batcher.dataset
    q01, q99 = dataset.quantiles(ACTION_KEY)
    action_dim = int(q01.shape[0])
    if dataset.quantiles(STATE_KEY)[0].shape[0] != action_dim:
        raise ValueError("the hold baseline needs the state and the actions to have the same width")
    starts = start_frames(sampling_index, dataset.episodes)
    rows: list[tuple[int, int, int]] = []  # (episode, global frame, dataset row)
    for episode, frames in starts.items():
        for frame in spread(frames, max_chunks_per_episode):
            row = int(np.searchsorted(dataset.index, frame))
            if row >= len(dataset) or int(dataset.index[row]) != int(frame) or int(dataset.episode_index[row]) != episode:
                raise ValueError(f"start frame {frame} of episode {episode} is not in {dataset.root}")
            rows.append((episode, int(frame), row))
    if not rows:
        raise ValueError("no start frames: the episodes have no idle-free segments in the sampling index")

    targets, pads = [], []
    for _, _, row in rows:
        window, past_end = action_window(row, int(dataset.episode_end[row]))
        targets.append(dataset.action[window].numpy())
        pads.append(np.asarray(past_end))
    predictions: dict[str, list[np.ndarray]] = {"hold": [np.repeat(dataset.state[row][None].numpy(), CHUNK_SIZE, 0) for *_, row in rows]}
    for name, sample in samplers.items():
        predictions[name] = []
        started = time.time()
        for begin in range(0, len(rows), batch_size):
            part = rows[begin : begin + batch_size]
            batch = batcher.batch([row for *_, row in part])
            noise = torch.stack([chunk_noise(seed, frame) for _, frame, _ in part])
            actions = sample(batch, noise)
            predictions[name].extend(quantile_unnormalize(actions[..., :action_dim], q01, q99).numpy())
            logger.info("%s: %d of %d chunks, %.1fs", name, begin + len(part), len(rows), time.time() - started)

    episodes = sorted({episode for episode, *_ in rows})
    tasks = {episode: int(dataset.task_index[row]) for episode, _, row in rows}
    report: dict[str, Any] = {"chunks": len(rows), "episodes": len(episodes), "policies": {}}
    per_episode: dict[str, dict[int, float]] = {}
    for name, predicted in predictions.items():
        pooled = heldout_error(np.stack(predicted), np.stack(targets), np.stack(pads), q01.numpy(), q99.numpy())
        per_episode[name] = {}
        for episode in episodes:
            picked = [i for i, (e, *_) in enumerate(rows) if e == episode]
            score = heldout_error(
                np.stack([predicted[i] for i in picked]),
                np.stack([targets[i] for i in picked]),
                np.stack([pads[i] for i in picked]),
                q01.numpy(),
                q99.numpy(),
            )
            per_episode[name][episode] = score["l1"]
        by_task: dict[int, list[float]] = {}
        for episode, value in per_episode[name].items():
            by_task.setdefault(tasks[episode], []).append(value)
        values = list(per_episode[name].values())
        report["policies"][name] = {
            "l1": pooled["l1"],
            "l2": pooled["l2"],
            "l1_per_dim": [float(value) for value in pooled["l1_per_dim"]],
            "n_steps": pooled["n_steps"],
            "episode_l1_mean": float(np.mean(values)),
            "episode_l1_se": standard_error(values),
            "task_macro_l1": float(np.mean([np.mean(group) for group in by_task.values()])),
        }
    reference = "base" if "base" in per_episode else "hold"
    for name in per_episode:
        if name != reference:
            differences = [per_episode[name][episode] - per_episode[reference][episode] for episode in episodes]
            report["policies"][name][f"minus_{reference}_l1_mean"] = float(np.mean(differences))
            report["policies"][name][f"minus_{reference}_l1_se"] = standard_error(differences)
    report["per_episode_l1"] = {name: {str(episode): value for episode, value in scores.items()} for name, scores in per_episode.items()}
    return report


def format_report(report: dict[str, Any]) -> str:
    lines = [
        f"{report['episodes']} episodes, {report['chunks']} chunks",
        f"{'policy':<8} {'L1':>8} {'L2':>8} {'episode L1 (SE)':>20} {'task macro L1':>14} {'diff to reference (SE)':>24}",
    ]
    for name, scores in report["policies"].items():
        diff = next((key for key in scores if key.startswith("minus_") and key.endswith("_l1_mean")), None)
        diff_text = "" if diff is None else f"{scores[diff]:+.4f} ({scores[diff.replace('_mean', '_se')]:.4f})"
        lines.append(
            f"{name:<8} {scores['l1']:>8.4f} {scores['l2']:>8.4f} "
            f"{scores['episode_l1_mean']:>11.4f} ({scores['episode_l1_se']:.4f}) {scores['task_macro_l1']:>14.4f} {diff_text:>24}"
        )
    return "\n".join(lines)


def load_samplers(config: Config) -> dict[str, Sampler]:
    """The base policy, and the tuned one when ``adapter=`` or ``full=`` names it."""
    from recipes.sft_quickstart.pi05_libero.policy import load_full
    from recipes.sft_quickstart.pi05_libero.policy import load_policy

    if config.adapter and config.full:
        raise ValueError("adapter= and full= name two tuned policies; give one")
    if config.dtype not in DTYPES:
        raise ValueError(f"dtype must be one of {sorted(DTYPES)}, got {config.dtype!r}")
    dtype = DTYPES[config.dtype]
    samplers: dict[str, Sampler] = {}
    if config.base:
        base, _ = load_full(config.base, dtype=dtype)
        samplers["base"] = model_sampler(base.to(config.device), num_steps=config.num_steps)
    if config.adapter:
        if not config.base:
            raise ValueError("adapter= needs base= (the adapter's base policy)")
        tuned = load_policy(config.base, config.adapter, dtype=dtype)
        samplers["tuned"] = model_sampler(tuned.to(config.device), num_steps=config.num_steps)
    elif config.full:
        tuned, _ = load_full(config.full, dtype=dtype)
        samplers["tuned"] = model_sampler(tuned.to(config.device), num_steps=config.num_steps)
    if not samplers:
        raise ValueError("base= (and adapter= or full=) name no policy to evaluate")
    return samplers


def main(config: Config) -> dict[str, Any]:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    if not config.data:
        raise SystemExit("data= is required; see recipes/sft_quickstart/pi05_fineart/README.md")
    dataset = FineArtDataset(
        config.data, episodes=parse_episodes(config.episodes, split=config.split, limit=config.limit), prompt=config.prompt
    )
    batcher = Pi05Batcher(
        dataset=dataset,
        tokenizer=load_tokenizer(config.tokenizer),
        cameras=tuple(name.strip() or None for name in config.cameras.split(",")),
        image_dtype="float32",
        image_resize=config.image_resize,
    )
    index_path = Path(os.path.expanduser(config.data)) / SAMPLING_INDEX
    with np.load(index_path) as loaded:
        sampling_index = {key: loaded[key] for key in ("seg_start", "seg_len", "seg_episode")}
    report = evaluate(
        batcher,
        load_samplers(config),
        sampling_index=sampling_index,
        max_chunks_per_episode=config.max_chunks_per_episode,
        seed=config.seed,
        batch_size=config.batch_size,
    )
    logger.info("held-out open-loop action error (normalized units)\n%s", format_report(report))
    if config.output:
        Path(os.path.expanduser(config.output)).write_text(json.dumps(report, indent=1))
    return report


if __name__ == "__main__":
    chz.nested_entrypoint(main)
