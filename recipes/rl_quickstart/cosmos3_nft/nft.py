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
are framed here as NVIDIA's ``tokenize_caption`` frames a generation caption (see ``frame_caption``); the service takes
them as given.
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
from recipes.logging import setup_logging
from recipes.utils import build_job
from recipes.utils import forward_backward
from recipes.utils import optimizer_step
from recipes.utils import running_job
from recipes.utils import save_example_checkpoints
from recipes.utils import sync_weights

logger = logging.getLogger(__name__)

EXAMPLE_DIR = Path(__file__).resolve().parent
# The job settings every LoRA run of this recipe adds to the catalog's Cosmos3-Nano files.
LORA_OVERRIDES = EXAMPLE_DIR / "overrides-lora.json"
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

# What a framed caption starts and ends with: one user turn, then the generation prompt.
USER_TURN_START = "<|im_start|>user\n"
GENERATION_PROMPT = "<|im_end|>\n<|im_start|>assistant\n"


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


def load_reward(name: str) -> Reward:
    """A built-in reward by name, or ``"package.module:function"`` taking ``(prompt, file_bytes)``."""
    if name in BUILTIN_REWARDS:
        return BUILTIN_REWARDS[name]
    module_name, sep, function_name = name.partition(":")
    if not sep or not module_name or not function_name:
        raise ValueError(f"reward must be one of {sorted(BUILTIN_REWARDS)} or 'package.module:function', got {name!r}")
    function = getattr(importlib.import_module(module_name), function_name)
    if not callable(function):
        raise ValueError(f"reward {name!r} is not callable")
    return function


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
    """``caption`` as the generation tower takes it: one user turn of the model's chat template, then the generation
    prompt, without a system prompt (as NVIDIA's ``tokenize_caption`` frames it). An empty caption is framed the same.

    Raises ``ValueError`` when the tokenizer's template frames the turn otherwise (a system turn, for example).
    """
    text = tokenizer.apply_chat_template(
        [{"role": "user", "content": caption}], tokenize=False, add_generation_prompt=True
    )
    expected = f"{USER_TURN_START}{caption}{GENERATION_PROMPT}"
    if text != expected:
        raise ValueError(
            f"the tokenizer's chat template frames a caption as {text!r}, not as one user turn then the generation "
            f"prompt ({expected!r})"
        )
    ids = tokenizer(text, add_special_tokens=False)["input_ids"]
    return [int(token) for token in ids]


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
) -> dict[str, Any]:
    """The DiffusionNFT training batch: one row per rollout.

    ``input_ids`` and ``attention_mask`` ``[B, N]`` (the framed caption ids), ``target_<kind>_bytes`` (each row's file
    as the rollout returned it, a 1-D ``uint8`` tensor) with ``target_<kind>_row`` (the row of each file),
    ``num_cond_frames`` ``[B]`` (0: the item is generated from text alone), ``is_image`` ``[B]`` and ``advantages``
    ``[B]`` float32.
    """
    if kind not in ("video", "image"):
        raise ValueError(f"kind must be 'video' or 'image', got {kind!r}")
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
        "advantages": torch.tensor([float(value) for value in advantages], dtype=torch.float32),
    }


def load_prompts(path: str) -> list[str]:
    """The captions of a JSONL file of ``{"prompt": str}`` lines; blank lines are skipped, empty captions refused."""
    prompts: list[str] = []
    with open(path, encoding="utf-8") as handle:
        for number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            row = json.loads(line)
            prompt = row.get("prompt") if isinstance(row, dict) else None
            if not isinstance(prompt, str) or not prompt.strip():
                raise ValueError(f"{path}:{number}: each line needs a non-empty string 'prompt'")
            prompts.append(prompt)
    if not prompts:
        raise ValueError(f"{path} holds no prompts")
    return prompts


class PromptStream:
    """The captions of each step: the prompts shuffled with ``seed``, reshuffled after each pass."""

    def __init__(self, prompts: Sequence[str], seed: int) -> None:
        self._prompts = list(prompts)
        self._rng = random.Random(seed)
        self._order: list[str] = []

    def take(self, count: int) -> list[str]:
        taken: list[str] = []
        while len(taken) < count:
            if not self._order:
                self._order = self._prompts[:]
                self._rng.shuffle(self._order)
            taken.append(self._order.pop(0))
        return taken


def load_tokenizer(model: str, cache_dir: str | None = None) -> Any:
    """``model``'s Hugging Face tokenizer."""
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(model, cache_dir=cache_dir)


# ─── The job ─────────────────────────────────────────────────────────────────


def job_body(config: Any, extra_overrides: Sequence[Path] | None = None) -> dict[str, Any]:
    """The RL job: the catalog's Cosmos3-Nano LoRA files with ``overrides-lora.json`` and then ``extra_overrides``
    (an entry's own; None takes ``config.entry_overrides``, such as the image entry's ``overrides-lora-t2i.json``, or
    none), then ``config``'s settings.

    A ``job_config`` file is used as is instead, plus ``config``'s settings. Only LoRA runs are defined
    (``lora=false`` is refused).
    """
    if extra_overrides is None:
        extra_overrides = tuple(getattr(config, "entry_overrides", ()))
    if not config.lora:
        raise ValueError("cosmos3_nft trains a LoRA adapter on the generation tower; lora=false is not supported")
    return build_job(
        "rl",
        model=config.model,
        context=config.context,
        hardware=config.hardware,
        lora=True,
        job_config=config.job_config,
        example_dir=EXAMPLE_DIR,
        search_dirs=(EXAMPLE_DIR,),
        overrides=(LORA_OVERRIDES, *extra_overrides),
        lr=config.lr,
        train_batch_size=config.train_batch_size,
        max_seq_len=config.max_seq_len,
        rollout_batch_size=config.prompts_per_step * config.group_size,
        debug_image_tag=config.debug_image_tag,
    )


def job_learning_rate(body: dict[str, Any]) -> float:
    """The training sub-job's ``optimizer.lr``."""
    for sub_job in body.get("sub_job_configs") or ():
        if sub_job.get("job_type") == "training":
            lr = ((sub_job.get("training_config") or {}).get("optimizer") or {}).get("lr")
            if isinstance(lr, (int, float)) and not isinstance(lr, bool):
                return float(lr)
    raise ValueError("the job's training sub-job sets no optimizer.lr")


def check_config(config: Any) -> None:
    """Refuse settings the loop cannot run, before a job is created."""
    for name in ("max_steps", "prompts_per_step", "group_size", "refresh_old_every"):
        value = getattr(config, name)
        if isinstance(value, bool) or not isinstance(value, int) or value < 1:
            raise ValueError(f"{name} must be a positive integer, got {value!r}")
    if config.group_size < 2:
        raise ValueError("group_size must be at least 2: advantages are relative to a prompt's group")
    if not 0.0 <= float(config.caption_dropout) < 1.0:
        raise ValueError(f"caption_dropout must be in [0, 1), got {config.caption_dropout!r}")


# ─── The loop ────────────────────────────────────────────────────────────────


def train(
    config: Any,
    *,
    kind: str,
    rollout_settings: dict[str, Any],
    keys: Sequence[str],
    resolution: str,
    client_factory: Callable[[str | None, str | None], Any],
    extra_overrides: Sequence[Path] | None = None,
) -> None:
    """Run ``config.max_steps`` DiffusionNFT steps of ``kind`` (``"video"`` or ``"image"``) rollouts.

    ``rollout_settings`` are the generate settings of every rollout but its seed, limited to ``keys``; ``resolution``
    is the items' training resolution. ``client_factory`` makes the client from ``config.config`` and
    ``config.connection``; ``extra_overrides`` are the entry's job files after ``overrides-lora.json`` (None:
    ``job_body``'s default, ``config.entry_overrides``).
    """
    check_config(config)
    settings = nft_settings(config)
    reward = load_reward(config.reward)
    prompts = PromptStream(load_prompts(config.prompts_file), config.seed)
    rollout_params(rollout_settings, keys, [config.seed])  # refuse bad settings before the job starts
    tokenizer = load_tokenizer(config.model, config.cache_dir)
    pad_token_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    empty_caption = frame_caption(tokenizer, "")
    dropout = random.Random(config.seed + 1)

    body = job_body(config, extra_overrides)
    learning_rate = job_learning_rate(body)
    batch_size = config.prompts_per_step * config.group_size
    client = client_factory(config.config, config.connection)

    with running_job(client, body, job_id=config.job_id) as job_id:
        ml_logger = setup_logging(config, client=client, job_id=job_id)
        sampling_sub_job = f"{job_id}:sampling:0"
        for step in range(config.max_steps):
            t_start = time.time()
            captions = [caption for caption in prompts.take(config.prompts_per_step) for _ in range(config.group_size)]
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
            rewards = [float(reward(caption, file.numpy().tobytes())) for caption, file in zip(captions, files)]
            advantages = group_advantages(
                rewards, config.group_size, low=settings.advantage_low, high=settings.advantage_high
            )

            caption_rows = [
                empty_caption
                if config.caption_dropout and dropout.random() < config.caption_dropout
                else frame_caption(tokenizer, caption)
                for caption in captions
            ]
            batch = nft_batch(caption_rows, files, advantages, kind=kind, pad_token_id=pad_token_id)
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
                "train/avg_loss": float(fwd_bwd.get("avg_loss", float("nan"))),
            }
            metrics.update(fwd_bwd.get("metrics") or {})
            metrics.update(step_result.get("metrics") or {})
            metrics["time/total"] = time.time() - t_start
            ml_logger.log_metrics(metrics, step=step)

        saved = save_example_checkpoints(client, job_id)
        logger.info("Saved checkpoints of job %s: %s", job_id, json.dumps(saved, default=str))
    ml_logger.close()
    logger.info("Training completed")
