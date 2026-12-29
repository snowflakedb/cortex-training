# Copyright 2025 Snowflake Inc.
# SPDX-License-Identifier: Apache-2.0

"""pi0.5 LIBERO task: LeRobot-format frames as the batches a pi0.5 training job takes.

``lerobot/pi05_base`` is a vision-language-action policy: a PaliGemma prefix (camera
images, the task and the discretized robot state as text) and an action expert that
denoises a 50-step chunk of actions with a flow-matching loss. Each training sample is one
frame of a LeRobot dataset (format ``v3.0``) and the 50 actions that follow it in its
episode:

- ``pi05_observation_images`` ``[n_cam, 3, 224, 224]`` float in [-1, 1], one to three camera slots (the two
  LIBERO cameras by default): each camera resized to fit
  224 x 224 with its aspect ratio kept and padded, as LeRobot's and openpi's pi0.5 do (bilinear,
  centred black bars), or as the Hugging Face ``PI0ImageProcessor`` does; ``pi05_observation_image_mask``
  ``[n_cam]`` bool is False for an empty slot;
- ``pi05_actions`` ``[50, 32]``, mapped to [-1, 1] with the dataset's ``q01`` and ``q99`` quantiles
  (``meta/stats.json``) and zero-padded to 32; ``pi05_action_is_pad`` ``[50]`` marks the steps past
  the episode's end, which repeat its last action as LeRobot's delta windows do, and the steps
  from ``action_horizon`` on;
- ``input_ids`` and ``attention_mask`` ``[L]``: the prompt ``PI05Processor`` builds, ``<image>``
  tokens for each present camera, ``<bos>``, then ``Task: {task}, State: {256-bin state};\\nAction: ``,
  right-padded to ``L`` = 256 tokens per present camera plus ``max_text_tokens``. The state,
  normalized like the actions, reaches the model only through this prompt.

:class:`Pi05Flow` is the step loss (``pi05_flow``). The LIBERO data is
``HuggingFaceVLA/libero`` (images in the parquet files) or ``lerobot/libero`` (AV1 videos,
decoded with PyAV): 1,693 episodes of the four LIBERO suites at 10 fps, two 256-pixel
cameras, an 8-dimensional state and 7-dimensional actions.
"""

from __future__ import annotations

import io
import json
import logging
import math
import os
import threading
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from dataclasses import field
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

logger = logging.getLogger(__name__)

# PI05Config() and PI05Processor (transformers 5.25.0): chunk_size, max_action_dim and
# max_state_dim, the SigLIP input size, the tokens per image (PI0ImageProcessor.image_seq_length),
# and the id the model's embed_prefix looks for (vlm_config.image_token_id).
CHUNK_SIZE = 50
MAX_ACTION_DIM = 32
IMAGE_SIZE = 224
IMAGE_SEQ_LENGTH = 256
IMAGE_TOKEN = "<image>"
IMAGE_TOKEN_ID = 257152
# pi05_base's camera slots, as openpi names them: base_0_rgb, left_wrist_0_rgb, right_wrist_0_rgb. A batch
# carries 1 to 3 of them. The model encodes every slot and reads only the present ones (embed_prefix), so an
# empty slot changes nothing but the upload and the vision compute.
MAX_CAMERA_SLOTS = 3
# The PaliGemma tokenizer LeRobot's pi0.5 uses (PI05Config.text_tokenizer_name); pi05_base ships none.
DEFAULT_TOKENIZER = "google/paligemma-3b-pt-224"
# The text budget of LeRobot's and openpi's pi0.5 tokenizer (tokenizer_max_length, max_token_len).
MAX_TEXT_TOKENS = 200
# HuggingFaceVLA/libero and lerobot/libero name the agent-view camera `image` and the wrist camera `image2`:
# openpi's base and left wrist slots. openpi's third slot (right wrist) is empty and masked for LIBERO;
# it is left out here, as LeRobot's pi0.5 adds no empty camera by default (empty_cameras=0).
LIBERO_CAMERAS = ("observation.images.image", "observation.images.image2")
STATE_KEY = "observation.state"
ACTION_KEY = "action"
# LeRobot's tolerance for a decoded video frame's timestamp (LeRobotDataset tolerance_s).
VIDEO_TOLERANCE_S = 1e-4
# How long before a frame asked for an h264 video decodes every frame again (VideoFrames.frame).
SKIP_NONREF_UNTIL_S = 1.0
BATCH_KEYS = (
    "pi05_observation_images",
    "pi05_observation_image_mask",
    "pi05_actions",
    "pi05_action_is_pad",
    "input_ids",
    "attention_mask",
)
# "lerobot": LeRobot's and openpi's resize_with_pad; "transformers": PI0ImageProcessor.
IMAGE_RESIZES = ("lerobot", "transformers")
IMAGE_DTYPES = {"float32": torch.float32, "bfloat16": torch.bfloat16}
# bfloat16 halves the upload (images are most of it); float32 is the processor's own dtype.
DEFAULT_IMAGE_DTYPE = "bfloat16"


def quantile_normalize(values: torch.Tensor, q01: torch.Tensor, q99: torch.Tensor) -> torch.Tensor:
    """``PI05Processor.normalize`` with quantiles: ``q01`` maps to -1 and ``q99`` to 1."""
    return 2.0 * (values - q01) / torch.where(q99 - q01 == 0, 1e-08, q99 - q01) - 1.0


def discretize_state(state: torch.Tensor) -> list[int]:
    """The 256-bin state of the prompt, as ``PI05Processor.build_prompts`` bins it (below -1 is -1)."""
    bins = torch.linspace(-1, 1, 256 + 1)[:-1]
    return (torch.bucketize(state.reshape(-1), bins, right=True) - 1).tolist()


def build_prompt(task: str, state: torch.Tensor, *, num_cameras: int, bos_token: str) -> str:
    """``PI05Processor.build_prompts`` for one sample with ``num_cameras`` images and its normalized state.

    The state is binned at its own width (8 for LIBERO), not zero-padded to 32: openpi tokenizes it
    before ``PadStatesAndActions``, and LeRobot's and transformers' pi0.5 processors bin it unpadded.
    """
    task = task.strip().replace("_", " ").replace("\n", " ")
    state_prompt = f", State: {' '.join(map(str, discretize_state(state)))}"
    return f"{IMAGE_TOKEN * IMAGE_SEQ_LENGTH * num_cameras}{bos_token}Task: {task}{state_prompt};\nAction: "


def prepare_tokenizer(tokenizer: Any) -> int:
    """Set up ``tokenizer`` as ``PI05Processor.__init__`` does, and return the ``<image>`` token id.

    Adds ``<image>`` as a special token, the ``<loc....>`` and ``<seg...>`` tokens, and turns off
    the automatic ``<bos>`` and ``<eos>``: the prompt writes ``<bos>`` itself.
    """
    from transformers import AddedToken

    tokenizer.add_special_tokens({"additional_special_tokens": [AddedToken(IMAGE_TOKEN, normalized=False, special=True)]})
    tokenizer.add_tokens([f"<loc{i:0>4}>" for i in range(1024)] + [f"<seg{i:0>3}>" for i in range(128)])
    tokenizer.add_bos_token = False
    tokenizer.add_eos_token = False
    return int(tokenizer.convert_tokens_to_ids(IMAGE_TOKEN))


def load_tokenizer(name: str) -> Any:
    """The PaliGemma tokenizer at ``name``, prepared as ``PI05Processor`` prepares it.

    Raises:
        ValueError: ``<image>`` does not get the id the model looks for, so the images would not
            reach the model.
    """
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(name)
    image_token_id = prepare_tokenizer(tokenizer)
    if image_token_id != IMAGE_TOKEN_ID:
        raise ValueError(
            f"{name} gives {IMAGE_TOKEN} the id {image_token_id}, but pi0.5 looks for {IMAGE_TOKEN_ID}; "
            f"use the PaliGemma tokenizer ({DEFAULT_TOKENIZER})"
        )
    return tokenizer


def _check_image(image: np.ndarray) -> None:
    if image.ndim != 3 or image.shape[-1] != 3 or image.dtype != np.uint8:
        raise ValueError(f"a camera image must be [H, W, 3] uint8, got {image.shape} {image.dtype}")


def resize_with_pad(image: np.ndarray) -> torch.Tensor:
    """An ``[H, W, 3]`` uint8 image as LeRobot's pi0.5 makes it: ``[3, 224, 224]`` float in [-1, 1].

    LeRobot's pi0.5 preprocessing on the frame its dataset gives it (float in [0, 1]): its
    ``resize_with_pad_torch`` (a copy of openpi's) resizes it (bilinear) to fit 224 x 224 with
    its aspect ratio kept, clamps it to [0, 1] and pads it with black (0) bars centred on both
    sides, all in float32 with no rounding, then the model scales it to [-1, 1], so the bars are
    -1. A 224 x 224 image is only scaled.
    """
    _check_image(image)
    height, width = image.shape[:2]
    pixels = torch.from_numpy(np.array(image)).permute(2, 0, 1)[None].to(torch.float32) / 255.0
    if (height, width) != (IMAGE_SIZE, IMAGE_SIZE):
        ratio = max(width / IMAGE_SIZE, height / IMAGE_SIZE)
        size = (int(height / ratio), int(width / ratio))
        pixels = F.interpolate(pixels, size=size, mode="bilinear", align_corners=False).clamp(0.0, 1.0)
        top, left = (IMAGE_SIZE - size[0]) // 2, (IMAGE_SIZE - size[1]) // 2
        pixels = F.pad(pixels, (left, IMAGE_SIZE - size[1] - left, top, IMAGE_SIZE - size[0] - top), value=0.0)
    return pixels[0] * 2.0 - 1.0


def resize_image(image: np.ndarray) -> torch.Tensor:
    """An ``[H, W, 3]`` uint8 image as ``PI0ImageProcessor`` makes it: ``[3, 224, 224]`` float in [-1, 1].

    It is resized (bicubic, antialiased) to fit 224 x 224 with its aspect ratio kept, scaled
    with mean and std 0.5, and padded on the bottom and right with 0 after scaling (grey, not
    the black bars pi0.5 was trained with).
    """
    _check_image(image)
    height, width = image.shape[:2]
    scale = min(IMAGE_SIZE / height, IMAGE_SIZE / width)
    size = (int(height * scale), int(width * scale))
    pixels = torch.from_numpy(np.array(image)).permute(2, 0, 1)[None]
    if size != (height, width):
        pixels = F.interpolate(pixels, size=size, mode="bicubic", align_corners=False, antialias=True)
    pixels = pixels[0].float() / 255.0 * 2.0 - 1.0
    return F.pad(pixels, (0, IMAGE_SIZE - size[1], 0, IMAGE_SIZE - size[0]))


def decode_image(cell: Any) -> np.ndarray:
    """An image column's cell (``{"bytes", "path"}``, a PIL image, or an array) as ``[H, W, 3]`` uint8 RGB."""
    from PIL import Image

    if isinstance(cell, dict):
        if cell.get("bytes"):
            cell = Image.open(io.BytesIO(cell["bytes"]))
        elif cell.get("path"):
            cell = Image.open(cell["path"])
        else:
            raise ValueError("an image cell has neither bytes nor a path")
    if isinstance(cell, Image.Image):
        return np.asarray(cell.convert("RGB"))
    return np.asarray(cell, dtype=np.uint8)


def cpu_count() -> int:
    """The CPUs this process may run on."""
    return len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count() or 1


def action_window(row: int, episode_end: int, chunk_size: int = CHUNK_SIZE) -> tuple[list[int], list[bool]]:
    """The rows of a frame's action chunk, clamped to its episode, and which of them are past its end.

    LeRobot's ``delta_window``: the steps past the episode's last row repeat that row.
    """
    positions = [row + step for step in range(chunk_size)]
    return [min(position, episode_end - 1) for position in positions], [position >= episode_end for position in positions]


class VideoFrames:
    """Frames of LeRobot ``v3.0`` video files, by file and timestamp, decoded with PyAV."""

    def __init__(self, max_open: int = 8):
        self._containers: OrderedDict[Path, Any] = OrderedDict()
        self._max_open = max_open

    def _container(self, path: Path) -> Any:
        try:
            import av
        except ImportError as error:
            raise ImportError("the video copy of a LeRobot dataset needs PyAV: uv pip install av") from error
        if path in self._containers:
            self._containers.move_to_end(path)
        else:
            self._containers[path] = av.open(str(path))
            if len(self._containers) > self._max_open:
                self._containers.popitem(last=False)[1].close()
        return self._containers[path]

    def frame(self, path: Path, timestamp: float, tolerance: float = VIDEO_TOLERANCE_S) -> np.ndarray:
        """The frame shown at ``timestamp`` seconds in ``path``, as ``[H, W, 3]`` uint8 RGB.

        Raises:
            ValueError: no frame lies within ``tolerance`` seconds of ``timestamp``.
        """
        container = self._container(path)
        stream = container.streams.video[0]
        codec = stream.codec_context
        container.seek(max(0, int(timestamp / stream.time_base)), stream=stream, backward=True, any_frame=False)
        # From the keyframe, h264 frames no other frame is predicted from (nal_ref_idc 0) are skipped until
        # SKIP_NONREF_UNTIL_S before the timestamp: every frame decoded is the same, for about a fifth less work.
        skip_until = timestamp - SKIP_NONREF_UNTIL_S if codec.name == "h264" else -math.inf

        def decoded() -> Any:
            for packet in container.demux(stream):
                if codec.skip_frame != "DEFAULT" and (packet.pts is None or float(packet.pts * stream.time_base) >= skip_until):
                    codec.skip_frame = "DEFAULT"
                yield from packet.decode()

        best, best_gap = None, math.inf
        codec.skip_frame = "NONREF" if skip_until > -math.inf else "DEFAULT"
        try:
            for frame in decoded():
                gap = abs(float(frame.time) - timestamp)
                if gap < best_gap:
                    best, best_gap = frame, gap
                if float(frame.time) > timestamp + tolerance:
                    break
        finally:
            codec.skip_frame = "DEFAULT"
        if best is None or best_gap > tolerance:
            raise ValueError(f"{path} has no frame within {tolerance}s of {timestamp}s (closest is {best_gap}s away)")
        return best.to_ndarray(format="rgb24")


class LeRobotDataset:
    """A local LeRobot dataset in format ``v3.0``: its frames, tasks, statistics and camera images.

    Only the low-dimensional columns are held in memory. Camera images are read per frame: from
    the parquet files' image columns through a memory-mapped Arrow copy that ``datasets`` writes
    to ``cache_dir`` on first use (the Hugging Face cache by default), as LeRobot reads them, or
    from the videos.

    ``episodes`` keeps only the frames of those episodes (by ``episode_index``), for data files that
    several splits share; None keeps every frame.
    """

    def __init__(self, root: str | Path, *, cache_dir: str | Path | None = None, episodes: Any = None):
        import pyarrow.parquet as pq

        self.root = Path(root).expanduser()
        self.cache_dir = None if cache_dir is None else str(cache_dir)
        info_path = self.root / "meta" / "info.json"
        if not info_path.is_file():
            raise FileNotFoundError(f"{info_path} not found; data= is a local LeRobot dataset directory")
        self.info = json.loads(info_path.read_text())
        version = str(self.info.get("codebase_version", ""))
        if not version.startswith("v3."):
            raise ValueError(f"{self.root} is LeRobot format {version or 'unknown'}; this task reads format v3.0")
        self.features: dict[str, dict] = self.info["features"]
        self.fps = float(self.info["fps"])
        stats_path = self.root / "meta" / "stats.json"
        if not stats_path.is_file():
            raise FileNotFoundError(f"{stats_path} not found; the state and actions are normalized with its quantiles")
        self.stats = json.loads(stats_path.read_text())
        tasks = pq.read_table(self.root / "meta" / "tasks.parquet").to_pandas()
        self.tasks = {int(task_index): str(task) for task, task_index in zip(tasks.index, tasks["task_index"])}

        self.files = sorted((self.root / "data").glob("*/*.parquet"))
        if not self.files:
            raise FileNotFoundError(f"{self.root / 'data'} holds no parquet files")
        columns = ["index", "episode_index", "timestamp", "task_index", STATE_KEY, ACTION_KEY]
        missing = [name for name in columns if name not in self.features]
        if missing:
            raise ValueError(f"{self.root} has no {missing} features")
        self.episodes = None if episodes is None else np.unique(np.asarray(list(episodes), dtype=np.int64))
        if self.episodes is not None and not len(self.episodes):
            raise ValueError("episodes names no episode")
        # Row-group statistics skip the parts of shared data files that hold other episodes.
        filters = None if self.episodes is None else [("episode_index", "in", self.episodes.tolist())]
        tables = [pq.read_table(path, columns=columns, filters=filters) for path in self.files]
        frames = {name: np.concatenate([table.column(name).to_numpy(zero_copy_only=False) for table in tables]) for name in columns}
        order = np.argsort(frames["index"], kind="stable")
        if not np.array_equal(order, np.arange(len(order))):
            raise ValueError(f"{self.root}'s data files are not in frame order")
        if self.episodes is not None:
            missing = np.setdiff1d(self.episodes, frames["episode_index"])
            if len(missing):
                raise ValueError(f"{self.root} has no frames of {len(missing)} of the episodes asked for: {missing[:10].tolist()}")
        self.index = frames["index"].astype(np.int64)
        self.episode_index = frames["episode_index"].astype(np.int64)
        self.timestamp = frames["timestamp"].astype(np.float64)
        self._timestamp_type = frames["timestamp"].dtype.type
        self.task_index = frames["task_index"].astype(np.int64)
        self.state = torch.from_numpy(np.stack(frames[STATE_KEY]).astype(np.float32))
        self.action = torch.from_numpy(np.stack(frames[ACTION_KEY]).astype(np.float32))
        # Each frame's episode ends where the episode index next changes (rows are in frame order).
        starts = np.flatnonzero(np.diff(self.episode_index, prepend=-1))
        ends = np.append(starts[1:], len(self.episode_index))
        if len(np.unique(self.episode_index)) != len(starts):
            raise ValueError(f"{self.root}'s episodes are not contiguous")
        self.episode_end = np.repeat(ends, ends - starts)
        self._episodes: dict[int, dict] | None = None
        self._images: dict[str, Any] = {}
        # image() can run on several threads: each has its own open video files, and the lazy loads take a lock.
        self._local = threading.local()
        self._load_lock = threading.Lock()

    def __len__(self) -> int:
        return len(self.episode_index)

    def quantiles(self, key: str) -> tuple[torch.Tensor, torch.Tensor]:
        """``key``'s ``q01`` and ``q99`` from ``meta/stats.json``.

        Raises:
            ValueError: the statistics have no quantiles for ``key`` (LeRobot writes them from
                version 0.4).
        """
        stats = self.stats.get(key) or {}
        if "q01" not in stats or "q99" not in stats:
            raise ValueError(f"{self.root}/meta/stats.json has no q01 and q99 for {key}; pi0.5 normalizes with quantiles")
        return torch.tensor(stats["q01"], dtype=torch.float32), torch.tensor(stats["q99"], dtype=torch.float32)

    def task(self, row: int) -> str:
        return self.tasks[int(self.task_index[row])]

    def image(self, row: int, key: str) -> np.ndarray:
        """Camera ``key`` at frame ``row`` as ``[H, W, 3]`` uint8 RGB."""
        dtype = (self.features.get(key) or {}).get("dtype")
        if dtype == "image":
            return decode_image(self._image_cell(row, key))
        if dtype == "video":
            path, offset = self._video_file(row, key)
            # LeRobot stores the frame timestamps as float32, which near 2,600 s resolves only 2.4e-4 s, more than
            # LeRobot's tolerance: allow one unit in the last place of the stored value on top, so the frame it
            # names is found. Below half a frame period no other frame can be accepted; past it, refuse.
            stored = self._timestamp_type(self.timestamp[row])
            tolerance = VIDEO_TOLERANCE_S + float(np.spacing(np.abs(stored)))
            if tolerance >= 0.5 / self.fps:
                raise ValueError(f"{self.root}'s timestamp {float(stored)}s at row {row} is too coarse to name one video frame")
            return self._videos().frame(path, offset + float(stored), tolerance)
        raise ValueError(f"{self.root} has no image or video feature {key!r}")

    def _videos(self) -> VideoFrames:
        """The calling thread's video reader: PyAV containers are not shared between threads."""
        videos = getattr(self._local, "videos", None)
        if videos is None:
            videos = self._local.videos = VideoFrames()
        return videos

    def _image_cell(self, row: int, key: str) -> Any:
        if self.episodes is not None:
            raise ValueError(f"{self.root}: image columns are read from whole data files; select episodes only with videos")
        with self._load_lock:
            if key not in self._images:
                import datasets

                # The data files in order, so a row of the Arrow copy is the frame of the same row.
                images = datasets.load_dataset(
                    "parquet",
                    data_files=[str(path) for path in self.files],
                    split="train",
                    columns=[key],
                    cache_dir=self.cache_dir,
                )
                if len(images) != len(self):
                    raise ValueError(f"{self.root}'s {key} column has {len(images)} rows, not {len(self)}")
                self._images[key] = images
        return self._images[key][row][key]

    def _video_file(self, row: int, key: str) -> tuple[Path, float]:
        """The video file holding camera ``key`` of frame ``row``'s episode, and the episode's start in it."""
        import pyarrow.parquet as pq

        with self._load_lock:
            if self._episodes is None:
                paths = sorted((self.root / "meta" / "episodes").glob("*/*.parquet"))
                if not paths:
                    raise FileNotFoundError(f"{self.root / 'meta' / 'episodes'} holds no parquet files")
                self._episodes = {
                    int(episode["episode_index"]): episode
                    for path in paths
                    for episode in pq.read_table(path).to_pylist()
                }
        episode = self._episodes[int(self.episode_index[row])]
        path = self.root / self.info["video_path"].format(
            video_key=key,
            chunk_index=int(episode[f"videos/{key}/chunk_index"]),
            file_index=int(episode[f"videos/{key}/file_index"]),
        )
        return path, float(episode[f"videos/{key}/from_timestamp"])


def camera_pixels(image: np.ndarray, image_resize: str = "lerobot") -> torch.Tensor:
    """One camera's ``[H, W, 3]`` uint8 image as its ``[3, 224, 224]`` slot of ``pi05_observation_images``."""
    return resize_with_pad(image) if image_resize == "lerobot" else resize_image(image)


def pad_last(values: torch.Tensor, size: int) -> torch.Tensor:
    """``values`` zero-padded on its last dimension to ``size``."""
    if values.shape[-1] > size:
        raise ValueError(f"pi0.5 takes at most {size} action dimensions, got {values.shape[-1]}")
    return F.pad(values, (0, size - values.shape[-1]))


def build_sample(
    *,
    images: list[np.ndarray | None],
    task: str,
    state: torch.Tensor,
    actions: torch.Tensor,
    past_end: torch.Tensor,
    state_quantiles: tuple[torch.Tensor, torch.Tensor],
    action_quantiles: tuple[torch.Tensor, torch.Tensor],
    tokenizer: Any,
    action_horizon: int = CHUNK_SIZE,
    max_text_tokens: int = MAX_TEXT_TOKENS,
    image_dtype: str = DEFAULT_IMAGE_DTYPE,
    image_resize: str = "lerobot",
) -> dict[str, torch.Tensor]:
    """One sample's tensors (:data:`BATCH_KEYS`, no batch dimension) from its raw frame.

    ``images`` holds the uint8 ``[H, W, 3]`` image of each of the 1 to 3 camera slots (or the ``[3, 224, 224]``
    tensor :func:`camera_pixels` makes of it), None for an empty one; ``state`` is the raw state, ``actions``
    the raw ``[50, d]`` chunk and ``past_end`` marks its steps past the episode's end. :class:`Pi05Batcher` checks the settings before calling it.
    """
    state = quantile_normalize(state, *state_quantiles)
    actions = quantile_normalize(actions, *action_quantiles)
    action_is_pad = past_end.bool() | (torch.arange(CHUNK_SIZE) >= action_horizon)

    # An empty slot is black (-1) as in LeRobot, or zeros as PI05Processor pads it; the model skips it either way.
    pixels = torch.full((len(images), 3, IMAGE_SIZE, IMAGE_SIZE), -1.0 if image_resize == "lerobot" else 0.0)
    for slot, image in enumerate(images):
        if image is not None:
            pixels[slot] = image if isinstance(image, torch.Tensor) else camera_pixels(image, image_resize)
    image_mask = torch.tensor([image is not None for image in images])
    num_cameras = int(image_mask.sum())

    prompt = build_prompt(task, state, num_cameras=num_cameras, bos_token=tokenizer.bos_token)
    token_ids = list(tokenizer(prompt)["input_ids"])
    seq_len = IMAGE_SEQ_LENGTH * num_cameras + max_text_tokens
    if len(token_ids) > seq_len:
        raise ValueError(
            f"the prompt is {len(token_ids) - IMAGE_SEQ_LENGTH * num_cameras} text tokens, over "
            f"max_text_tokens={max_text_tokens} (task {task!r})"
        )
    padding = seq_len - len(token_ids)
    return {
        "pi05_observation_images": pixels.to(IMAGE_DTYPES[image_dtype]),
        "pi05_observation_image_mask": image_mask,
        "pi05_actions": pad_last(actions, MAX_ACTION_DIM),
        "pi05_action_is_pad": action_is_pad,
        "input_ids": torch.tensor(token_ids + [tokenizer.pad_token_id] * padding, dtype=torch.long),
        "attention_mask": torch.tensor([1] * len(token_ids) + [0] * padding, dtype=torch.long),
    }


@dataclass
class Pi05Batcher:
    """Builds the per-sample tensors of a pi0.5 batch from a :class:`LeRobotDataset`.

    ``cameras`` names the dataset feature of each of 1 to 3 camera slots, None for an empty slot.
    ``action_horizon`` steps of each chunk are supervised (all 50 by default): the rest are marked in
    ``pi05_action_is_pad``. ``image_resize`` is ``"lerobot"`` (the preprocessing pi0.5 was trained with) or
    ``"transformers"`` (``PI0ImageProcessor``'s). ``workers`` threads read and resize the camera images
    of a batch (0 is one per CPU, 1 reads them on the calling thread); the images are the same either way.
    """

    dataset: LeRobotDataset
    tokenizer: Any
    cameras: tuple[str | None, ...] = LIBERO_CAMERAS
    action_horizon: int = CHUNK_SIZE
    max_text_tokens: int = MAX_TEXT_TOKENS
    image_dtype: str = DEFAULT_IMAGE_DTYPE
    image_resize: str = "lerobot"
    workers: int = 0
    _state_quantiles: tuple[torch.Tensor, torch.Tensor] = field(init=False, repr=False)
    _action_quantiles: tuple[torch.Tensor, torch.Tensor] = field(init=False, repr=False)
    _pool: ThreadPoolExecutor | None = field(default=None, init=False, repr=False)

    def __post_init__(self) -> None:
        if not 1 <= len(self.cameras) <= MAX_CAMERA_SLOTS:
            raise ValueError(
                f"cameras names 1 to {MAX_CAMERA_SLOTS} slots (None for an empty one), got {list(self.cameras)}"
            )
        present = [key for key in self.cameras if key]
        if not present:
            raise ValueError("cameras names no camera")
        for key in present:
            if (self.dataset.features.get(key) or {}).get("dtype") not in ("image", "video"):
                raise ValueError(f"{key!r} is not an image or video feature of {self.dataset.root}")
        if not 1 <= self.action_horizon <= CHUNK_SIZE:
            raise ValueError(f"action_horizon must be 1 to {CHUNK_SIZE}, got {self.action_horizon}")
        if getattr(self.tokenizer, "pad_token_id", None) is None:
            raise ValueError("the tokenizer has no pad token to right-pad the prompts with")
        if self.image_dtype not in IMAGE_DTYPES:
            raise ValueError(f"image_dtype must be one of {sorted(IMAGE_DTYPES)}, got {self.image_dtype!r}")
        if self.image_resize not in IMAGE_RESIZES:
            raise ValueError(f"image_resize must be one of {list(IMAGE_RESIZES)}, got {self.image_resize!r}")
        if isinstance(self.workers, bool) or not isinstance(self.workers, int) or self.workers < 0:
            raise ValueError(f"workers must be an int of at least 0, got {self.workers!r}")
        self._state_quantiles = self.dataset.quantiles(STATE_KEY)
        self._action_quantiles = self.dataset.quantiles(ACTION_KEY)
        pad_last(self.dataset.action[:1], MAX_ACTION_DIM)
        for key, values in ((STATE_KEY, self.dataset.state), (ACTION_KEY, self.dataset.action)):
            stats_dim = self.dataset.quantiles(key)[0].shape[-1]
            if stats_dim != values.shape[-1]:
                raise ValueError(f"{key} has {values.shape[-1]} dimensions but its statistics have {stats_dim}")

    @property
    def num_cameras(self) -> int:
        return sum(1 for key in self.cameras if key)

    @property
    def seq_len(self) -> int:
        """``L``: the image tokens of the present cameras plus ``max_text_tokens``."""
        return IMAGE_SEQ_LENGTH * self.num_cameras + self.max_text_tokens

    def sample(self, row: int, images: list[torch.Tensor | None] | None = None) -> dict[str, torch.Tensor]:
        """The tensors of frame ``row``: :data:`BATCH_KEYS` without the batch dimension.

        ``images`` are the row's :meth:`camera_images` if they are already made; None makes them here.
        """
        dataset = self.dataset
        rows, past_end = action_window(row, int(dataset.episode_end[row]))
        return build_sample(
            images=self.camera_images(row) if images is None else images,
            task=dataset.task(row),
            state=dataset.state[row],
            actions=dataset.action[rows],
            past_end=torch.tensor(past_end),
            state_quantiles=self._state_quantiles,
            action_quantiles=self._action_quantiles,
            tokenizer=self.tokenizer,
            action_horizon=self.action_horizon,
            max_text_tokens=self.max_text_tokens,
            image_dtype=self.image_dtype,
            image_resize=self.image_resize,
        )

    def camera_images(self, row: int) -> list[torch.Tensor | None]:
        """Each camera slot of frame ``row`` as its ``[3, 224, 224]`` image (:func:`camera_pixels`), None if empty."""
        return [camera_pixels(self.dataset.image(row, key), self.image_resize) if key else None for key in self.cameras]

    def batch(self, rows: list[int]) -> dict[str, torch.Tensor]:
        """The forward-backward ``kwargs`` of ``rows``: each of :data:`BATCH_KEYS` stacked on a batch dimension."""
        # The images (video decoding, most of the time) on the worker threads; the prompts on this one.
        workers = self.workers or cpu_count()
        if workers > 1 and len(rows) > 1:
            if self._pool is None:
                self._pool = ThreadPoolExecutor(workers, thread_name_prefix="pi05-images")
            images = list(self._pool.map(self.camera_images, rows))
        else:
            images = [None] * len(rows)
        samples = [self.sample(row, row_images) for row, row_images in zip(rows, images)]
        return {key: torch.stack([sample[key] for sample in samples]) for key in BATCH_KEYS}


def frame_order(n_frames: int, n_samples: int, *, seed: int) -> np.ndarray:
    """``n_samples`` frame rows: shuffled passes over all ``n_frames``, a new order each pass."""
    rng = np.random.default_rng(seed)
    passes = -(-n_samples // n_frames)
    return np.concatenate([rng.permutation(n_frames) for _ in range(passes)])[:n_samples]


def openpi_learning_rate(step: int, *, peak_lr: float, warmup_steps: int, decay_steps: int, decay_lr: float) -> float:
    """openpi's ``CosineDecaySchedule``: optax ``warmup_cosine_decay_schedule`` from ``peak_lr / (warmup_steps + 1)``."""
    if step < warmup_steps:
        init = peak_lr / (warmup_steps + 1)
        return init + (peak_lr - init) * step / warmup_steps
    progress = min(step - warmup_steps, decay_steps - warmup_steps) / max(decay_steps - warmup_steps, 1)
    return decay_lr + (peak_lr - decay_lr) * 0.5 * (1.0 + math.cos(math.pi * progress))


@dataclass(frozen=True)
class Pi05Flow:
    """The ``pi05_flow`` step loss: the flow-matching velocity error over the supervised action steps.

    ``action_dim`` is the dataset's action width (7 for LIBERO): the loss compares only those of
    the 32 padded action dimensions.
    """

    action_dim: int

    def __post_init__(self) -> None:
        if isinstance(self.action_dim, bool) or not isinstance(self.action_dim, int):
            raise ValueError(f"action_dim must be an int, got {self.action_dim!r}")
        if not 1 <= self.action_dim <= MAX_ACTION_DIM:
            raise ValueError(f"action_dim must be 1 to {MAX_ACTION_DIM}, got {self.action_dim}")

    def processing(self) -> dict[str, Any]:
        return {"loss_fn": "pi05_flow", "config": {"action_dim": self.action_dim}}

    def context(self, context: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        return context

    def metrics(self, result: dict[str, Any], loss_weight_sum: float) -> dict[str, float]:
        """``train_loss``, the step's flow-matching loss, and ``action_steps``, the supervised steps it covers."""
        if "avg_loss" not in result:
            raise RuntimeError("the pi05_flow result has no avg_loss")
        return {"train_loss": float(result["avg_loss"]), "action_steps": loss_weight_sum}
