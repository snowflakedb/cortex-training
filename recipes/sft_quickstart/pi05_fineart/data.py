# Copyright 2025 Snowflake Inc.
# SPDX-License-Identifier: Apache-2.0

"""FineART as pi0.5 frames: the fixed splits, the episode-selected dataset, its cameras and its prompt.

`lerobot/FineART <https://huggingface.co/datasets/lerobot/FineART>`_ (cc-by-4.0) is a bimanual
Trossen Stationary AI dataset in LeRobot format ``v3.0``: 40,543 episodes of 151 tasks at 30 fps, four
360 x 640 h264 cameras, a 14-dimensional state and 14-dimensional actions. Its data parquet files hold
about 192 episodes each (one row group per episode), shared by the train and held-out splits, so the
dataset reads only the frames of the episodes it is given, by ``episode_index``.

The batches are the pi0.5 LIBERO recipe's (:class:`~recipes.sft_quickstart.pi05_libero.task.Pi05Batcher`):
the three cameras openpi's ALOHA policy feeds (``cam_high`` as the base camera and the two wrist cameras;
``cam_low`` is dropped), each resized to fit 224 x 224 with black bars (a 360 x 640 frame becomes 126 x 224
with 49 rows above and below), and the episode's task as the prompt.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from recipes.sft_quickstart.pi05_libero.task import ACTION_KEY
from recipes.sft_quickstart.pi05_libero.task import STATE_KEY
from recipes.sft_quickstart.pi05_libero.task import LeRobotDataset

REPO_ID = "lerobot/FineART"
# The dataset revision the splits and the recipe were made from.
REVISION = "15746b76ddc21ffd38d73888fefe2e7a1496385b"
LICENSE = "cc-by-4.0"
# openpi's AlohaInputs and pi05_aloha_pen_uncap: cam_high is base_0_rgb, the wrists fill the wrist slots.
FINEART_CAMERAS = (
    "observation.images.cam_high",
    "observation.images.cam_left_wrist",
    "observation.images.cam_right_wrist",
)
# The fixed splits (seeded, per task): 3,096 train episodes over 151 tasks, 277 held-out over 141.
SPLIT_FILES = {"train": "train_subset_episodes.json", "heldout": "heldout_episodes.json"}
SPLIT_DIR = Path(__file__).resolve().parent
PROMPT_MODES = ("task", "task+subtask")
PERSISTENT_KEY = "language_persistent"


def load_split(name: str) -> dict[str, Any]:
    """The split file ``name`` (``train`` or ``heldout``): ``episodes`` (sorted) and ``by_task``."""
    if name not in SPLIT_FILES:
        raise ValueError(f"split must be one of {sorted(SPLIT_FILES)}, got {name!r}")
    split = json.loads((SPLIT_DIR / SPLIT_FILES[name]).read_text())
    if split.get("source_revision") != REVISION:
        raise ValueError(f"{SPLIT_FILES[name]} was made from revision {split.get('source_revision')!r}, not {REVISION}")
    return split


def split_episodes(name: str, limit: int | None = None) -> list[int]:
    """The episodes of split ``name``, or its first ``limit`` taken one task at a time.

    With a limit the episodes are taken round-robin over the tasks (the first episode of each task in
    task order, then the second, ...), so a small subset still spans many tasks. The result is sorted.
    """
    split = load_split(name)
    if limit is None:
        return sorted(int(episode) for episode in split["episodes"])
    if limit < 1:
        raise ValueError(f"limit must be at least 1, got {limit}")
    by_task = [sorted(split["by_task"][task]) for task in sorted(split["by_task"], key=int)]
    picked: list[int] = []
    for depth in range(max(len(episodes) for episodes in by_task)):
        for episodes in by_task:
            if depth < len(episodes) and len(picked) < limit:
                picked.append(int(episodes[depth]))
    return sorted(picked)


def parse_episodes(value: str | None, *, split: str, limit: int | None) -> list[int]:
    """``episodes=`` (comma-separated indices) if given, else the split's episodes up to ``limit``."""
    if value:
        episodes = sorted({int(part) for part in value.split(",") if part.strip()})
        if not episodes:
            raise ValueError("episodes= names no episode")
        return episodes if limit is None else episodes[:limit]
    return split_episodes(split, limit)


def feature_width(info: dict[str, Any], key: str) -> int:
    """The width of the 1-D feature ``key`` in ``meta/info.json`` (14 for FineART's state and actions)."""
    shape = ((info.get("features") or {}).get(key) or {}).get("shape")
    if not shape or len(shape) != 1:
        raise ValueError(f"meta/info.json has no 1-D feature {key!r} (shape {shape!r})")
    return int(shape[0])


def active_subtask(t: float, persistent: list[dict]) -> str | None:
    """Text of the subtask row active at episode-relative time ``t`` (seconds), or None before the first row.

    A row is active from its ``timestamp`` until the next row's ``timestamp``; the last runs to the episode end
    (FineART dataset card, "Subtask annotations"). Only rows with style ``subtask`` are used.
    """
    rows = sorted((row for row in persistent if row.get("style") == "subtask"), key=lambda row: row["timestamp"])
    active = None
    for row in rows:
        if row["timestamp"] <= t:
            active = row
        else:
            break
    return None if active is None else active["content"]


def task_prompt(task: str, t: float | None = None, persistent: list[dict] | None = None, mode: str = "task") -> str:
    """The ``task`` string of pi0.5's prompt (``Task: {task}, State: ...;\\nAction: ``) for one frame.

    ``mode`` ``"task"``: the episode's task from ``meta/tasks.parquet``, what the recipe conditions on.
    ``"task+subtask"``: ``"<task>. <active subtask>"`` while a subtask is active, else the task; an
    experiment, not a vendor recipe.
    """
    task = task.strip()
    if mode == "task":
        return task
    if mode == "task+subtask":
        if t is None or persistent is None:
            raise ValueError("task+subtask needs t and persistent")
        subtask = active_subtask(t, persistent)
        return task if subtask is None else f"{task.rstrip('.')}. {subtask.strip()}"
    raise ValueError(f"unknown prompt mode {mode!r}; use one of {list(PROMPT_MODES)}")


class FineArtDataset(LeRobotDataset):
    """A local FineART copy, restricted to ``episodes``, with its prompt per frame.

    The state and action widths come from ``meta/info.json`` and must match the data and the statistics.
    ``prompt`` is one of :data:`PROMPT_MODES`.
    """

    def __init__(self, root: str | Path, *, episodes: Any, prompt: str = "task", cache_dir: str | Path | None = None):
        if prompt not in PROMPT_MODES:
            raise ValueError(f"prompt must be one of {list(PROMPT_MODES)}, got {prompt!r}")
        if episodes is None:
            raise ValueError("FineART's data files are shared by its splits: name the episodes to read")
        super().__init__(root, cache_dir=cache_dir, episodes=episodes)
        self.prompt = prompt
        self.state_dim = feature_width(self.info, STATE_KEY)
        self.action_dim = feature_width(self.info, ACTION_KEY)
        for key, values, width in ((STATE_KEY, self.state, self.state_dim), (ACTION_KEY, self.action, self.action_dim)):
            if values.shape[-1] != width:
                raise ValueError(f"{key} has {values.shape[-1]} dimensions in the data but {width} in meta/info.json")
        missing = [key for key in FINEART_CAMERAS if (self.features.get(key) or {}).get("dtype") != "video"]
        if missing:
            raise ValueError(f"{self.root} has no FineART video features {missing}")
        self._persistent: dict[int, list[dict]] | None = None

    def task(self, row: int) -> str:
        task = super().task(row)
        if self.prompt == "task":
            return task_prompt(task)
        persistent = self.persistent()[int(self.episode_index[row])]
        return task_prompt(task, t=float(self.timestamp[row]), persistent=persistent, mode=self.prompt)

    def persistent(self) -> dict[int, list[dict]]:
        """Each episode's ``language_persistent`` rows (the same on every frame), read once from its first frame."""
        if self._persistent is None:
            import pyarrow.parquet as pq

            if PERSISTENT_KEY not in self.features:
                raise ValueError(f"{self.root} has no {PERSISTENT_KEY} feature for the task+subtask prompt")
            self._persistent = {}
            filters = [("episode_index", "in", self.episodes.tolist()), ("frame_index", "=", 0)]
            for path in self.files:
                table = pq.read_table(path, columns=["episode_index", PERSISTENT_KEY], filters=filters)
                for episode, rows in zip(table.column("episode_index").to_pylist(), table.column(PERSISTENT_KEY).to_pylist()):
                    self._persistent[int(episode)] = list(rows or ())
            missing = np.setdiff1d(self.episodes, list(self._persistent))
            if len(missing):
                raise ValueError(f"{self.root} has no first frame for episodes {missing[:10].tolist()}")
        return self._persistent
