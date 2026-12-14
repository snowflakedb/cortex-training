# Copyright 2025 Snowflake Inc.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""The DiffusionNFT loop for Cosmos3-Nano's generation tower, shared by text-to-video (``train_t2v``) and
text-to-image (``train_t2i``).

One job holds a ``cosmos3_generator`` training sub-job and a vLLM-Omni sampling sub-job. Each step:

1. ``generate`` on the sampling sub-job: ``group_size`` copies of each of ``prompts_per_step`` captions, each copy
   with its own seed, and only the generation keys of the wire (see ``rollout_params``);
2. a reward per rollout, and group-relative advantages (each reward minus its group's mean, over the group's
   standard deviation, clipped to the NFT advantage bounds);
3. one ``forward_backward`` with ``processing.loss_fn`` ``diffusion_nft`` on a batch of the framed caption ids, the
   rollouts' files as returned, and the advantages (see ``nft_batch``), with NVIDIA's DiffusionNFT settings
   (``NFTSettings``), the items' resolution, whether the old policy is refreshed this step, and its refresh cadence
   in ``processing.config``. The rows are group-major: the ``group_size`` copies of a caption are consecutive, so a
   step with one caption (``prompts_per_step`` 1) sends exactly one caption group, the objective batch NVIDIA's
   ``unpack_nft_batch`` takes;
4. ``optimizer_step`` at the job's learning rate, then ``weight_sync`` of the LoRA adapter from the training to the
   sampling sub-job, so the next step's rollouts come from the updated policy.

The loss, the old and reference policies, and the encoding of each rollout's file run on the service. The caption ids
are framed here as NVIDIA's ``tokenize_caption`` frames a generation caption, with the SFT recipe's helper
(``recipes.utils.framed_generation_caption``); the service takes them as given.

The service splits the batch into objective batches: each maximal run of consecutive rows with the same caption ids is
one objective batch. So the loop keeps every caption group one run: a group's rows share its caption ids (caption
dropout drops whole groups), and two consecutive groups never share caption ids (``caption_groups``).
"""

from __future__ import annotations

import importlib
import json
import logging
import math
import random
import statistics
import time
from collections.abc import Callable
from collections.abc import Sequence
from dataclasses import asdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch

from cortex_training.client import encoded_media_items
from recipes import utils as recipes_utils
from recipes.logging import setup_logging
from recipes.sft_quickstart.cosmos3_generator.task import sampled_fps
from recipes.utils import build_job
from recipes.utils import forward_backward
from recipes.utils import framed_generation_caption
from recipes.utils import merge_job_config
from recipes.utils import optimizer_step
from recipes.utils import running_job
from recipes.utils import save_example_checkpoints
from recipes.utils import sync_weights

logger = logging.getLogger(__name__)

EXAMPLE_DIR = Path(__file__).resolve().parent
# The job settings every LoRA run of this recipe adds to the catalog's Cosmos3-Nano generator LoRA files.
LORA_OVERRIDES = EXAMPLE_DIR / "overrides-lora.json"
# The catalog variant the job is built from: the generation tower's training file and its vLLM-Omni sampling file.
CATALOG_VARIANT = "generator"
# The text-to-image entry's job settings (its optimizer), applied after LORA_OVERRIDES.
T2I_OVERRIDES = EXAMPLE_DIR / "overrides-lora-t2i.json"

LOSS_FN = "diffusion_nft"

# The resolutions the generation tower trains at, by their number of lines, and the flow-matching shift of each
# (Cosmos3-Nano's training shift, which the sampler's flow_shift defaults to here).
SHIFT_BY_RESOLUTION = {"256": 3.0, "480": 5.0, "720": 10.0}

# The generate keys a text-to-video and a text-to-image rollout send, in wire order.
VIDEO_KEYS = (
    "output_modality",
    "size",
    "num_frames",
    "fps",
    "num_inference_steps",
    "guidance_scale",
    "flow_shift",
    "seed",
)
IMAGE_KEYS = ("output_modality", "size", "num_inference_steps", "guidance_scale", "seed")

# The training batch's keys; nothing of the reasoner's (encoded media for the reasoner, token types or labels).
BATCH_KEYS = ("input_ids", "attention_mask", "num_cond_frames", "is_image", "fps", "advantages")


@dataclass(frozen=True)
class NFTSettings:
    """DiffusionNFT's algorithm settings, defaulting to NVIDIA's ``NFTObjectiveConfig``.

    ``beta`` mixes the policy and old velocities into the positive and negative directions, ``kl_beta`` weighs the
    KL anchor to the frozen reference, ``policy_loss_scale`` scales the policy term, ``advantage_low`` and
    ``advantage_high`` clip the advantages before the linear map to an optimality weight in ``[0, 1]`` (``r_map``
    ``"sigmoid"`` maps ``advantage / r_tau`` through a sigmoid instead), and ``uniform_timestep`` draws the noise
    level uniformly rather than from the training schedule.
    """

    beta: float = 1.0
    kl_beta: float = 1.0
    policy_loss_scale: float = 5.0
    advantage_high: float = 5.0
    advantage_low: float = -5.0
    r_map: str = "linear"
    r_tau: float = 0.5
    uniform_timestep: bool = False

    def __post_init__(self) -> None:
        for name in ("beta", "kl_beta", "policy_loss_scale", "advantage_high", "advantage_low", "r_tau"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
                raise ValueError(f"nft {name} must be a finite number, got {value!r}")
        if self.beta <= 0:
            raise ValueError(f"nft beta must be > 0, got {self.beta}")
        if self.kl_beta < 0:
            raise ValueError(f"nft kl_beta must be >= 0, got {self.kl_beta}")
        if self.policy_loss_scale <= 0:
            raise ValueError(f"nft policy_loss_scale must be > 0, got {self.policy_loss_scale}")
        if self.advantage_high <= self.advantage_low:
            raise ValueError(
                f"nft advantage_high must exceed advantage_low, got {self.advantage_high} <= {self.advantage_low}"
            )
        if self.r_map not in ("linear", "sigmoid"):
            raise ValueError(f"nft r_map must be 'linear' or 'sigmoid', got {self.r_map!r}")
        if self.r_map == "sigmoid" and self.r_tau <= 0:
            raise ValueError(f"nft r_tau must be > 0 for the sigmoid map, got {self.r_tau}")
        if not isinstance(self.uniform_timestep, bool):
            raise ValueError(f"nft uniform_timestep must be a bool, got {self.uniform_timestep!r}")


def nft_settings(config: Any) -> NFTSettings:
    """The ``NFTSettings`` a run's config names (its ``nft_*`` fields)."""
    return NFTSettings(
        beta=config.nft_beta,
        kl_beta=config.nft_kl_beta,
        policy_loss_scale=config.nft_policy_loss_scale,
        advantage_high=config.nft_advantage_high,
        advantage_low=config.nft_advantage_low,
        r_map=config.nft_r_map,
        r_tau=config.nft_r_tau,
        uniform_timestep=config.nft_uniform_timestep,
    )


def processing_block(
    settings: NFTSettings, *, resolution: str, refresh_old: bool, old_refresh_every: int
) -> dict[str, Any]:
    """The ``processing`` of a DiffusionNFT forward-backward.

    ``config`` holds ``settings``, the batch's ``resolution`` (the training noise schedule's), ``refresh_old``,
    whether the old policy is set to the current one before this step's loss, and ``old_refresh_every``, the number
    of steps between those refreshes.
    """
    return {
        "loss_fn": LOSS_FN,
        "config": {
            **asdict(settings),
            "resolution": resolution,
            "refresh_old": bool(refresh_old),
            "old_refresh_every": int(old_refresh_every),
        },
    }


# ─── Rollouts ────────────────────────────────────────────────────────────────


def parse_size(size: str, *, even: bool = True) -> tuple[int, int]:
    """``"WxH"`` as ``(width, height)``; both must be positive, and even when ``even`` (a video's H.264 file needs
    that; an image's PNG does not)."""
    parts = str(size).lower().split("x")
    if len(parts) != 2 or not all(part.isdigit() for part in parts):
        raise ValueError(f"size must be 'WxH' with positive integers, got {size!r}")
    width, height = (int(part) for part in parts)
    if width <= 0 or height <= 0:
        raise ValueError(f"size must have a positive width and height, got {size!r}")
    if even and (width % 2 or height % 2):
        raise ValueError(f"size must have a positive, even width and height, got {size!r}")
    return width, height


def resolution_of(size: str, resolution: str | None = None, *, even: bool = True) -> str:
    """The training resolution of items of ``size``: ``resolution`` when given, else the shorter side's lines.

    ``even`` is ``parse_size``'s. Raises ``ValueError`` when the resolution is not one the generation tower trains at
    (256, 480 or 720 lines).
    """
    width, height = parse_size(size, even=even)
    value = str(min(width, height)) if resolution is None else str(resolution)
    if value not in SHIFT_BY_RESOLUTION:
        raise ValueError(
            f"resolution must be one of {sorted(SHIFT_BY_RESOLUTION)} (lines); size {size!r} gives {value!r}. "
            "Pick a size whose shorter side is 256, 480 or 720, or set resolution= to the one it trains at."
        )
    return value


def rollout_seed(base_seed: int, step: int, index: int, batch_size: int) -> int:
    """The seed of rollout ``index`` of step ``step``: distinct for every rollout of a run."""
    return int(base_seed) + step * batch_size + index


def rollout_params(base: dict[str, Any], keys: Sequence[str], seeds: Sequence[int]) -> list[dict[str, Any]]:
    """One ``sampling_params`` per rollout: ``base`` limited to ``keys``, each with its own seed."""
    extra = set(base) - set(keys)
    if extra:
        raise ValueError(f"rollout settings carry keys the wire does not take: {sorted(extra)}")
    missing = [key for key in keys if key != "seed" and key not in base]
    if missing:
        raise ValueError(f"rollout settings miss {missing}")
    return [{key: (seed if key == "seed" else base[key]) for key in keys} for seed in seeds]


def rollout_file(result: Any, kind: str, index: int) -> torch.Tensor:
    """The file a generate result carries for ``kind``, as returned: a 1-D ``uint8`` tensor of its bytes."""
    media = result.get("media") if isinstance(result, dict) else None
    if not isinstance(media, list) or len(media) != 1 or not isinstance(media[0], dict):
        raise RuntimeError(f"rollout {index}: expected one {kind} in the result's media, got {media!r}")
    item = media[0]
    if item.get("type") != kind:
        raise RuntimeError(f"rollout {index}: expected a {kind}, got a {item.get('type')!r}")
    data = item.get("data")
    if isinstance(data, (bytes, bytearray, memoryview)):
        (data,) = encoded_media_items([data])
    if not torch.is_tensor(data) or data.dtype != torch.uint8 or data.dim() != 1 or data.numel() == 0:
        raise RuntimeError(f"rollout {index}: the {kind} is not a non-empty 1-D uint8 tensor of its file's bytes")
    return data.contiguous()


# ─── Rewards ─────────────────────────────────────────────────────────────────

Reward = Callable[[str, bytes], float]


def compressibility_reward(prompt: str, data: bytes) -> float:
    """DDPO's compressibility reward on the rollout's own file: minus its size in kB (smaller files score higher)."""
    del prompt
    return -len(data) / 1000.0


def incompressibility_reward(prompt: str, data: bytes) -> float:
    """DDPO's incompressibility reward: the rollout's file size in kB (more detail scores higher)."""
    del prompt
    return len(data) / 1000.0


# DDPO's JPEG quality for its image compressibility rewards.
JPEG_QUALITY = 95


def jpeg_size_kb(data: bytes) -> float:
    """The size in kB of the image file ``data`` (PNG, JPEG or any format Pillow reads) decoded and re-encoded as an
    RGB JPEG at ``JPEG_QUALITY``."""
    import io

    from PIL import Image

    with Image.open(io.BytesIO(data)) as image:
        buffer = io.BytesIO()
        image.convert("RGB").save(buffer, format="JPEG", quality=JPEG_QUALITY)
    return buffer.tell() / 1000.0


def jpeg_compressibility_reward(prompt: str, data: bytes) -> float:
    """DDPO's image compressibility reward: minus the decoded image's JPEG size in kB (simpler images score higher)."""
    del prompt
    return -jpeg_size_kb(data)


def jpeg_incompressibility_reward(prompt: str, data: bytes) -> float:
    """DDPO's image incompressibility reward: the decoded image's JPEG size in kB (more detail scores higher)."""
    del prompt
    return jpeg_size_kb(data)


BUILTIN_REWARDS: dict[str, Reward] = {
    "compressibility": compressibility_reward,
    "incompressibility": incompressibility_reward,
    "jpeg_compressibility": jpeg_compressibility_reward,
    "jpeg_incompressibility": jpeg_incompressibility_reward,
}


# The packages a built-in reward imports when it scores, as (module, the package that installs it); the others need
# none. ``load_reward`` imports them first, so a missing one stops the run before its job is created.
REWARD_PACKAGES: dict[str, tuple[tuple[str, str], ...]] = {
    "jpeg_compressibility": (("PIL", "pillow"),),
    "jpeg_incompressibility": (("PIL", "pillow"),),
    "luma_rel": (("av", "av"),),
}


def check_reward_packages(name: str) -> None:
    """Import the packages reward ``name`` needs; raises ``ImportError`` naming the missing package."""
    for module, package in REWARD_PACKAGES.get(name, ()):
        try:
            importlib.import_module(module)
        except ImportError as error:
            raise ImportError(
                f"reward {name!r} needs the {package} package, which is not installed: uv pip install {package}"
            ) from error


def load_reward(name: str) -> Reward:
    """A built-in reward by name, or ``"package.module:function"`` taking ``(prompt, file_bytes)``.

    A built-in reward's packages (``REWARD_PACKAGES``) are imported here, before a job is created.
    ``"luma_rel"`` gives a new ``LumaTargetReward`` (its targets live for the run that loads it).
    """
    if name in BUILTIN_REWARDS:
        check_reward_packages(name)
        return BUILTIN_REWARDS[name]
    if name == LUMA_REWARD:
        check_reward_packages(name)
        return LumaTargetReward()
    module_name, sep, function_name = name.partition(":")
    if not sep or not module_name or not function_name:
        raise ValueError(
            f"reward must be one of {sorted([*BUILTIN_REWARDS, LUMA_REWARD])} or 'package.module:function', "
            f"got {name!r}"
        )
    function = getattr(importlib.import_module(module_name), function_name)
    if not callable(function):
        raise ValueError(f"reward {name!r} is not callable")
    return function


# ─── The per-caption luma target reward (luma_rel) ───────────────────────────
#
# A sanity reward for the RL plumbing that does not trade motion: minus the distance from a clip's mean luma to its
# caption's target. The target of a caption is set the first time one of its groups is scored, to that group's mean
# luma plus LUMA_TARGET_DELTA, capped at LUMA_TARGET_CAP, and then frozen for the run. Selected with
# ``reward=luma_rel`` (text-to-video only). The -kB ``compressibility`` reward and the default are unchanged.

LUMA_REWARD = "luma_rel"
LUMA_TARGET_DELTA = 0.10
LUMA_TARGET_CAP = 0.85
# Rec. 601 luma weights of R, G and B.
LUMA_WEIGHTS = (0.299, 0.587, 0.114)


def decode_video_frames(data: bytes) -> Any:
    """The frames of the video file ``data`` (any container PyAV reads), as a ``[T, H, W, 3]`` uint8 RGB array."""
    import io

    import av
    import numpy as np

    with av.open(io.BytesIO(data)) as container:
        frames = [frame.to_ndarray(format="rgb24") for frame in container.decode(video=0)]
    if not frames:
        raise ValueError("the video file holds no frames")
    return np.stack(frames)


def mean_luma(frames: Any) -> float:
    """The mean Rec. 601 luma, in ``[0, 1]``, of ``[T, H, W, 3]`` uint8 RGB frames."""
    import numpy as np

    x = np.asarray(frames, dtype=np.float32) / 255.0
    r, g, b = LUMA_WEIGHTS
    return float((r * x[..., 0] + g * x[..., 1] + b * x[..., 2]).mean())


def clip_stats(frames: Any, data: bytes) -> dict[str, float]:
    """The guard metrics of one clip, from its decoded ``frames`` and its file ``data``.

    ``luma``: the mean luma in ``[0, 1]``; ``motion``: the mean absolute difference of consecutive frames (RGB in
    ``[0, 1]``; 0 for a one-frame clip); ``frame_var``: the mean over frames of each frame's pixel variance (RGB in
    ``[0, 1]``); ``kB``: the file's size in kB (what ``compressibility`` scores); ``clamped``: the share of pixel
    values at 0 or 255.
    """
    import numpy as np

    u8 = np.asarray(frames)
    if u8.dtype != np.uint8 or u8.ndim != 4 or u8.shape[-1] != 3 or u8.shape[0] < 1:
        raise ValueError(f"frames must be [T, H, W, 3] uint8, got {u8.dtype} {u8.shape}")
    x = u8.astype(np.float32) / 255.0
    motion = float(np.abs(np.diff(x, axis=0)).mean()) if x.shape[0] > 1 else 0.0
    frame_var = float(x.reshape(x.shape[0], -1).var(axis=1).mean())
    clamped = float(((u8 == 0) | (u8 == 255)).mean())
    return {
        "luma": mean_luma(u8),
        "motion": motion,
        "frame_var": frame_var,
        "kB": len(data) / 1000.0,
        "clamped": clamped,
    }


def luma_target(lumas: Sequence[float], *, delta: float = LUMA_TARGET_DELTA, cap: float = LUMA_TARGET_CAP) -> float:
    """A caption's target from its first scored group's lumas: their mean plus ``delta``, capped at ``cap``."""
    values = [float(value) for value in lumas]
    if not values or not all(math.isfinite(value) for value in values):
        raise ValueError(f"a luma target needs finite lumas, got {values}")
    return min(statistics.fmean(values) + delta, cap)


class LumaTargetReward:
    """The ``luma_rel`` reward: ``-|clip mean luma - target|``, with one frozen target per caption.

    The target of a caption is set by the first group of it that ``score_group`` sees (``luma_target`` of that
    group's lumas, before the group's rewards are computed) and never changes after. ``targets`` maps each caption to
    its target. The training loop holds one instance for the run.
    ``on_target`` is called as ``(caption, target)`` when a target is set.
    """

    group_reward = True

    def __init__(
        self,
        *,
        delta: float = LUMA_TARGET_DELTA,
        cap: float = LUMA_TARGET_CAP,
        on_target: Callable[[str, float], None] | None = None,
    ) -> None:
        for name, value in (("delta", delta), ("cap", cap)):
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
                raise ValueError(f"luma {name} must be a finite number, got {value!r}")
        if not 0.0 < cap <= 1.0:
            raise ValueError(f"luma cap must be in (0, 1], got {cap}")
        self.delta = float(delta)
        self.cap = float(cap)
        self.targets: dict[str, float] = {}
        self.on_target = on_target

    def rewards_from_lumas(self, caption: str, lumas: Sequence[float]) -> list[float]:
        """The rewards of one group of ``caption`` from its clips' lumas, setting the caption's target first if it
        has none."""
        values = [float(value) for value in lumas]
        if caption not in self.targets:
            self.targets[caption] = luma_target(values, delta=self.delta, cap=self.cap)
            if self.on_target is not None:
                self.on_target(caption, self.targets[caption])
        target = self.targets[caption]
        return [-abs(value - target) for value in values]

    def score_group(self, caption: str, files: Sequence[bytes]) -> tuple[list[float], list[dict[str, float]]]:
        """The rewards and ``clip_stats`` of one group of ``caption``'s clips (their files), from one decode each."""
        stats = [clip_stats(decode_video_frames(data), data) for data in files]
        return self.rewards_from_lumas(caption, [row["luma"] for row in stats]), stats

    def __call__(self, prompt: str, data: bytes) -> float:
        """One clip's reward against its caption's frozen target; a caption with no target yet is refused (its
        first group must go through ``score_group``)."""
        if prompt not in self.targets:
            raise ValueError(f"caption {prompt!r} has no luma target yet; score its first group with score_group")
        return -abs(mean_luma(decode_video_frames(data)) - self.targets[prompt])


def is_group_reward(reward: Any) -> bool:
    """Whether ``reward`` scores a caption's group at once (``score_group``), as ``LumaTargetReward`` does."""
    return bool(getattr(reward, "group_reward", False))


def score_groups(
    reward: Any, captions: Sequence[str], files: Sequence[bytes], group_size: int
) -> tuple[list[float], list[dict[str, float]]]:
    """A group reward's rewards and clip stats for a step's rollouts: ``group_size`` consecutive copies of each
    caption, scored group by group in order (so a caption's first group sets its target)."""
    if group_size < 1 or len(captions) % group_size or len(captions) != len(files):
        raise ValueError(f"{len(captions)} captions and {len(files)} files do not split into groups of {group_size}")
    rewards: list[float] = []
    stats: list[dict[str, float]] = []
    for start in range(0, len(captions), group_size):
        group = captions[start : start + group_size]
        if len(set(group)) != 1:
            raise ValueError(f"a group must hold one caption, got {sorted(set(group))}")
        group_rewards, group_stats = reward.score_group(group[0], files[start : start + group_size])
        rewards.extend(float(value) for value in group_rewards)
        stats.extend(group_stats)
    return rewards, stats


CLIP_METRICS = ("luma", "motion", "frame_var", "kB", "clamped")
# Files a group-reward run writes in its log_path: every clip's stats, and the frozen targets.
CLIPS_FILE = "clips.jsonl"
LUMA_TARGETS_FILE = "luma_targets.json"


# Added to a group's standard deviation, so a group of near-equal rewards keeps small advantages.
ADVANTAGE_STD_EPS = 1e-4


def group_advantages(rewards: Sequence[float], group_size: int, *, low: float, high: float) -> list[float]:
    """Group-relative advantages: each reward minus its group's mean, over the group's sample standard deviation
    (plus ``ADVANTAGE_STD_EPS``), clipped to ``[low, high]``.

    The rollouts of a group are consecutive; a group whose rewards are all equal gets advantage 0.
    """
    if group_size < 1 or len(rewards) % group_size:
        raise ValueError(f"{len(rewards)} rewards do not split into groups of {group_size}")
    advantages: list[float] = []
    for start in range(0, len(rewards), group_size):
        group = [float(value) for value in rewards[start : start + group_size]]
        if not all(math.isfinite(value) for value in group):
            raise ValueError(f"rewards must be finite, got {group}")
        mean = statistics.fmean(group)
        scale = (statistics.stdev(group) if len(group) > 1 else 0.0) + ADVANTAGE_STD_EPS
        advantages.extend(min(max((value - mean) / scale, low), high) for value in group)
    return advantages


# ─── Captions and the training batch ─────────────────────────────────────────


def frame_caption(tokenizer: Any, caption: str) -> list[int]:
    """``caption`` as the generation tower takes it: one user turn of the Qwen chat template, then the generation
    prompt, without a system prompt (as NVIDIA's ``tokenize_caption`` frames it), from
    ``recipes.utils.framed_generation_caption``, so the SFT recipe gives a caption the same ids. An empty caption is
    the framing alone."""
    return [
        int(token)
        for token in framed_generation_caption(lambda text: tokenizer.encode(text, add_special_tokens=False), caption)
    ]


def caption_groups(
    captions: Sequence[str], frame: Callable[[str], list[int]], dropped: Sequence[bool], group_size: int
) -> list[list[int]]:
    """Each row's caption ids: ``captions`` holds one caption per group (``prompts_per_step`` of them), and each group
    is ``group_size`` rows of its caption's ids, or of the empty caption's when ``dropped`` says so.

    Raises ``ValueError`` when two consecutive groups would have the same ids, which would merge them into one of the
    service's objective batches; ``PromptStream`` and ``dropped_groups`` keep that from happening.
    """
    if len(captions) != len(dropped):
        raise ValueError(f"{len(captions)} caption groups and {len(dropped)} dropout draws")
    ids = [frame("" if drop else caption) for caption, drop in zip(captions, dropped)]
    for index in range(1, len(ids)):
        if ids[index] == ids[index - 1]:
            raise ValueError(
                f"caption groups {index - 1} and {index} of the step have the same caption ids; the service would "
                "train them as one objective batch"
            )
    return [row for row in ids for _ in range(group_size)]


def dropped_groups(rng: random.Random, groups: int, rate: float) -> list[bool]:
    """Which of a step's ``groups`` caption groups have their caption dropped, each with probability ``rate``.

    A group right after a dropped group is never dropped: both would be the empty caption, one objective batch. That
    lowers the share of dropped groups below ``rate`` (to ``rate / (1 + rate)`` over many groups a step); a step of
    one group drops it at ``rate``.
    """
    dropped: list[bool] = []
    for _ in range(groups):
        draw = rng.random() < rate if rate else False
        dropped.append(draw and not (dropped and dropped[-1]))
    return dropped


def caption_tensors(rows: Sequence[Sequence[int]], pad_token_id: int) -> tuple[torch.Tensor, torch.Tensor]:
    """``input_ids`` and ``attention_mask``, both ``[B, N]`` int64: the rows right-padded to the longest."""
    if not rows or any(not row for row in rows):
        raise ValueError("every row needs caption ids")
    width = max(len(row) for row in rows)
    input_ids = torch.full((len(rows), width), int(pad_token_id), dtype=torch.long)
    attention_mask = torch.zeros((len(rows), width), dtype=torch.long)
    for index, row in enumerate(rows):
        input_ids[index, : len(row)] = torch.tensor(list(row), dtype=torch.long)
        attention_mask[index, : len(row)] = 1
    return input_ids, attention_mask


def nft_batch(
    caption_rows: Sequence[Sequence[int]],
    files: Sequence[torch.Tensor],
    advantages: Sequence[float],
    *,
    kind: str,
    pad_token_id: int,
    fps: float | None = None,
) -> dict[str, Any]:
    """The DiffusionNFT training batch: one row per rollout.

    ``input_ids`` and ``attention_mask`` ``[B, N]`` (the framed caption ids), ``target_<kind>_bytes`` (each row's file
    as the rollout returned it, a 1-D ``uint8`` tensor) with ``target_<kind>_row`` (the row of each file),
    ``num_cond_frames`` ``[B]`` (0: the item is generated from text alone), ``is_image`` ``[B]``, ``fps`` ``[B]``
    float32 and ``advantages`` ``[B]`` float32.

    ``fps`` is the rate the video rollouts were generated at (required for video, refused for images); each video row
    carries it as the SFT recipe carries a clip's rate, at most 30 frames per second (``sampled_fps``), and each image
    row carries 0, as the SFT recipe's image rows do.
    """
    if kind not in ("video", "image"):
        raise ValueError(f"kind must be 'video' or 'image', got {kind!r}")
    if kind == "video" and not (fps is not None and fps > 0):
        raise ValueError(f"a video batch needs the rollouts' positive fps, got {fps!r}")
    if kind == "image" and fps is not None:
        raise ValueError(f"an image batch has no fps, got {fps!r}")
    if not len(caption_rows) == len(files) == len(advantages):
        raise ValueError(f"{len(caption_rows)} captions, {len(files)} files and {len(advantages)} advantages")
    input_ids, attention_mask = caption_tensors(caption_rows, pad_token_id)
    rows = len(caption_rows)
    return {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        f"target_{kind}_bytes": list(files),
        f"target_{kind}_row": torch.arange(rows, dtype=torch.long),
        "num_cond_frames": torch.zeros(rows, dtype=torch.long),
        "is_image": torch.full((rows,), kind == "image", dtype=torch.bool),
        "fps": torch.full((rows,), sampled_fps(float(fps)) if kind == "video" else 0.0, dtype=torch.float32),
        "advantages": torch.tensor([float(value) for value in advantages], dtype=torch.float32),
    }


def load_prompts(path: str) -> list[str]:
    """The distinct captions of a JSONL file of ``{"prompt": str}`` lines, in file order; blank lines are skipped, a
    repeated caption is kept once, and empty captions are refused."""
    prompts: list[str] = []
    seen: set[str] = set()
    with open(path, encoding="utf-8") as handle:
        for number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            row = json.loads(line)
            prompt = row.get("prompt") if isinstance(row, dict) else None
            if not isinstance(prompt, str) or not prompt.strip():
                raise ValueError(f"{path}:{number}: each line needs a non-empty string 'prompt'")
            if prompt not in seen:
                seen.add(prompt)
                prompts.append(prompt)
    if not prompts:
        raise ValueError(f"{path} holds no prompts")
    return prompts


class PromptStream:
    """The captions of each step: the distinct prompts shuffled with ``seed``, reshuffled after each pass.

    No caption follows itself: when a new pass would start with the caption taken last, the pass's next caption is
    taken first. So consecutive captions always differ, within a step and across a pass boundary. Needs at least two
    distinct prompts to take more than one caption a step.
    """

    def __init__(self, prompts: Sequence[str], seed: int) -> None:
        self._prompts = list(dict.fromkeys(prompts))
        self._rng = random.Random(seed)
        self._order: list[str] = []
        self._last: str | None = None

    def take(self, count: int) -> list[str]:
        if count > 1 and len(self._prompts) < 2:
            raise ValueError(
                f"{count} captions a step need at least 2 distinct prompts, got {len(self._prompts)}: consecutive "
                "caption groups with one caption would be one objective batch. Add prompts or set prompts_per_step=1."
            )
        taken: list[str] = []
        while len(taken) < count:
            if not self._order:
                self._order = self._prompts[:]
                self._rng.shuffle(self._order)
                if len(self._order) > 1 and self._order[0] == self._last:
                    self._order[0], self._order[1] = self._order[1], self._order[0]
            self._last = self._order.pop(0)
            taken.append(self._last)
        return taken


def load_tokenizer(model: str, cache_dir: str | None = None) -> Any:
    """``model``'s Hugging Face tokenizer."""
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(model, cache_dir=cache_dir)


# ─── The job ─────────────────────────────────────────────────────────────────


def job_body(config: Any, extra_overrides: Sequence[Path] | None = None) -> dict[str, Any]:
    """The RL job: the catalog's Cosmos3-Nano generator LoRA files (``h200-training-generator-lora.json`` and
    ``h200-inference-generator-lora.json``, the adapter, the provider and the sampling engine) with
    ``overrides-lora.json`` (the optimizer and clipping) and then ``extra_overrides`` (an entry's own; None takes
    ``config.entry_overrides``, such as the image entry's ``overrides-lora-t2i.json``, or none), then ``config``'s
    settings (``max_seq_len`` on the training sub-job only: the vLLM-Omni sampling sub-job sets no text-engine field).

    A ``job_config`` file is used as is instead, plus ``config``'s settings. Only LoRA runs are defined
    (``lora=false`` is refused).
    """
    if extra_overrides is None:
        extra_overrides = tuple(getattr(config, "entry_overrides", ()))
    if not config.lora:
        raise ValueError("cosmos3_nft trains a LoRA adapter on the generation tower; lora=false is not supported")
    body = build_job(
        "rl",
        model=config.model,
        context=config.context,
        hardware=config.hardware,
        lora=True,
        variant=CATALOG_VARIANT,
        job_config=config.job_config,
        example_dir=EXAMPLE_DIR,
        search_dirs=(EXAMPLE_DIR,),
        overrides=(LORA_OVERRIDES, *extra_overrides),
        lr=config.lr,
        train_batch_size=config.train_batch_size,
        rollout_batch_size=config.prompts_per_step * config.group_size,
        debug_image_tag=config.debug_image_tag,
    )
    if config.max_seq_len is not None:
        # The training window only: build_job's max_seq_len= also sets the sampling sub-job's, and a vLLM-Omni
        # sampler takes none (the server refuses the text engine's fields on it).
        window = {"job_type": "training", "training_config": {"max_seq_len": config.max_seq_len}}
        body = merge_job_config(body, {"sub_job_configs": [window]})
    return body


def job_learning_rate(body: dict[str, Any]) -> float:
    """The training sub-job's ``optimizer.lr``."""
    for sub_job in body.get("sub_job_configs") or ():
        if sub_job.get("job_type") == "training":
            lr = ((sub_job.get("training_config") or {}).get("optimizer") or {}).get("lr")
            if isinstance(lr, (int, float)) and not isinstance(lr, bool):
                return float(lr)
    raise ValueError("the job's training sub-job sets no optimizer.lr")


def training_gpus(body: dict[str, Any]) -> int | None:
    """The training sub-job's ``n_gpus``, or None when the job does not set it."""
    for sub_job in body.get("sub_job_configs") or ():
        if sub_job.get("job_type") == "training":
            n_gpus = (sub_job.get("training_config") or {}).get("n_gpus")
            if isinstance(n_gpus, int) and not isinstance(n_gpus, bool):
                return n_gpus
    return None


def check_config(config: Any, n_gpus: int | None = None) -> None:
    """Refuse settings the loop cannot run, before a job is created.

    With ``n_gpus``, the training sub-job's GPU count, also refuses a step of fewer rollouts
    (``prompts_per_step * group_size``) than training GPUs: the service refuses a ``diffusion_nft`` batch with fewer
    rows than data-parallel ranks (REST reference, section 10.8), and every training GPU is one (``sp_size`` 1).
    """
    for name in ("max_steps", "prompts_per_step", "group_size", "refresh_old_every"):
        value = getattr(config, name)
        if isinstance(value, bool) or not isinstance(value, int) or value < 1:
            raise ValueError(f"{name} must be a positive integer, got {value!r}")
    if config.group_size < 2:
        raise ValueError("group_size must be at least 2: advantages are relative to a prompt's group")
    if not 0.0 <= float(config.caption_dropout) < 1.0:
        raise ValueError(f"caption_dropout must be in [0, 1), got {config.caption_dropout!r}")
    rows = config.prompts_per_step * config.group_size
    if n_gpus is not None and rows < n_gpus:
        raise ValueError(
            f"prompts_per_step * group_size is {rows} rollouts a step, fewer than the job's {n_gpus} training GPUs; "
            "the service needs at least one row per data-parallel rank"
        )


# ─── The loop ────────────────────────────────────────────────────────────────


def train(
    config: Any,
    *,
    kind: str,
    rollout_settings: dict[str, Any],
    keys: Sequence[str],
    resolution: str,
    extra_overrides: Sequence[Path] | None = None,
) -> None:
    """Run ``config.max_steps`` DiffusionNFT steps of ``kind`` (``"video"`` or ``"image"``) rollouts.

    ``rollout_settings`` are the generate settings of every rollout but its seed, limited to ``keys``; ``resolution``
    is the items' training resolution; ``extra_overrides`` are the entry's job files after ``overrides-lora.json``
    (None: ``job_body``'s default, ``config.entry_overrides``). The client is
    ``recipes.utils.make_client(config.config, config.connection)``, looked up when the run starts (tests replace it
    there).
    """
    check_config(config)
    settings = nft_settings(config)
    reward = load_reward(config.reward)
    group_reward = is_group_reward(reward)
    log_dir = Path(config.log_path)
    if group_reward:
        if kind != "video":
            raise ValueError(f"reward {config.reward!r} scores decoded video frames; it is text-to-video only")
        log_dir.mkdir(parents=True, exist_ok=True)
        targets_path = log_dir / LUMA_TARGETS_FILE

        def save_targets(caption: str, target: float) -> None:
            logger.info("luma target of %r: %.4f (frozen)", caption, target)
            targets_path.write_text(json.dumps(reward.targets, indent=1, sort_keys=True), encoding="utf-8")

        reward.on_target = save_targets
        (log_dir / CLIPS_FILE).write_text("", encoding="utf-8")  # this run's clips only: a reused log_path starts empty
    prompt_list = load_prompts(config.prompts_file)
    prompts = PromptStream(prompt_list, config.seed)
    if config.prompts_per_step > 1 and len(prompt_list) < 2:
        raise ValueError(
            f"prompts_per_step={config.prompts_per_step} needs at least 2 distinct prompts in {config.prompts_file}, "
            f"got {len(prompt_list)}: consecutive caption groups with one caption would be one objective batch. Add "
            "prompts or set prompts_per_step=1."
        )
    rollout_params(rollout_settings, keys, [config.seed])  # refuse bad settings before the job starts
    tokenizer = load_tokenizer(config.model, config.cache_dir)
    pad_token_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    dropout = random.Random(config.seed + 1)

    body = job_body(config, extra_overrides)
    check_config(config, training_gpus(body))
    learning_rate = job_learning_rate(body)
    batch_size = config.prompts_per_step * config.group_size
    client = recipes_utils.make_client(config.config, config.connection)

    with running_job(client, body, job_id=config.job_id) as job_id:
        ml_logger = setup_logging(config, client=client, job_id=job_id)
        sampling_sub_job = f"{job_id}:sampling:0"
        for step in range(config.max_steps):
            t_start = time.time()
            step_captions = prompts.take(config.prompts_per_step)
            captions = [caption for caption in step_captions for _ in range(config.group_size)]
            seeds = [rollout_seed(config.seed, step, index, batch_size) for index in range(batch_size)]
            request_id = client.generate(
                job_id,
                prompts=captions,
                sampling_params=rollout_params(rollout_settings, keys, seeds),
                sub_job_id=sampling_sub_job,
            )
            results = client.poll_request(job_id, request_id)["results"]
            if len(results) != batch_size:
                raise RuntimeError(f"asked for {batch_size} rollouts, got {len(results)} results")
            files = [rollout_file(result, kind, index) for index, result in enumerate(results)]
            clips: list[dict[str, float]] = []
            if group_reward:
                rewards, clips = score_groups(
                    reward, captions, [file.numpy().tobytes() for file in files], config.group_size
                )
            else:
                rewards = [float(reward(caption, file.numpy().tobytes())) for caption, file in zip(captions, files)]
            advantages = group_advantages(
                rewards, config.group_size, low=settings.advantage_low, high=settings.advantage_high
            )

            caption_rows = caption_groups(
                step_captions,
                lambda caption: frame_caption(tokenizer, caption),
                dropped_groups(dropout, len(step_captions), float(config.caption_dropout)),
                config.group_size,
            )
            batch = nft_batch(
                caption_rows, files, advantages, kind=kind, pad_token_id=pad_token_id, fps=rollout_settings.get("fps")
            )
            refresh_old = step % config.refresh_old_every == 0
            fwd_bwd = forward_backward(
                client,
                job_id,
                batch,
                processing=processing_block(
                    settings,
                    resolution=resolution,
                    refresh_old=refresh_old,
                    old_refresh_every=config.refresh_old_every,
                ),
            )
            step_result = optimizer_step(client, job_id, learning_rate=learning_rate)
            sync_weights(client, job_id, weight_format="lora")

            metrics: dict[str, float] = {
                "progress/step": step,
                "optim/lr": learning_rate,
                "reward/mean": statistics.fmean(rewards),
                "reward/std": statistics.pstdev(rewards),
                "rollouts/total": batch_size,
                "train/avg_loss": float(fwd_bwd["avg_loss"]),
            }
            if clips:
                for name in CLIP_METRICS:
                    metrics[f"clip/{name}"] = statistics.fmean(row[name] for row in clips)
                metrics["reward/luma_target"] = statistics.fmean(reward.targets[caption] for caption in captions)
                with open(log_dir / CLIPS_FILE, "a", encoding="utf-8") as handle:
                    for index, (caption, seed, value, row) in enumerate(zip(captions, seeds, rewards, clips)):
                        record = {"step": step, "index": index, "caption": caption, "seed": seed, "reward": value}
                        record.update(target=reward.targets[caption], **row)
                        handle.write(json.dumps(record) + "\n")
            metrics.update(fwd_bwd.get("metrics") or {})
            metrics.update(step_result.get("metrics") or {})
            metrics["time/total"] = time.time() - t_start
            ml_logger.log_metrics(metrics, step=step)

        saved = save_example_checkpoints(client, job_id)
        logger.info("Saved checkpoints of job %s: %s", job_id, json.dumps(saved, default=str))
    ml_logger.close()
    logger.info("Training completed")
