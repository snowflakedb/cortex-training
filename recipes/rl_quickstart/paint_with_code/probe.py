# Copyright 2025 Snowflake Inc.
# SPDX-License-Identifier: Apache-2.0

"""Aesthetic probes: the CPU HPSv3 probe for live runs (tests use task.StubProbe).

DRAFT (call 1). TODO(published): check the hpsv3 1.0.0 call and output layout
against paint_flowers' helpers (mu is taken as column 0 of the reward tensor).
"""

from __future__ import annotations

import logging
import os
import tempfile
from pathlib import Path

logger = logging.getLogger(__name__)

HPSV3_PROMPT = "a loose watercolour flower"
# Torch CPU threads for the probe; unset leaves torch's default.
THREADS_ENV = "PAINT_PROBE_THREADS"


class HPSv3Probe:
    """The published HPSv3 checkpoint, run on CPU. Returns mu, or None when the probe fails."""

    def __init__(self, *, prompt: str = HPSV3_PROMPT, threads: int | None = None) -> None:
        self.prompt = prompt
        self.threads = threads if threads is not None else _env_threads()
        self._inferencer = None

    def _load(self):
        if self._inferencer is None:
            import torch
            from hpsv3 import HPSv3RewardInferencer

            if self.threads:
                torch.set_num_threads(self.threads)
            self._inferencer = HPSv3RewardInferencer(device="cpu")
        return self._inferencer

    def __call__(self, png: bytes) -> float | None:
        try:
            inferencer = self._load()
            with tempfile.TemporaryDirectory(prefix="paint-probe-") as workdir:
                path = Path(workdir) / "image.png"
                path.write_bytes(png)
                rewards = inferencer.reward([str(path)], [self.prompt])
            return float(rewards[0][0])
        except Exception:  # noqa: BLE001 - any probe failure is an infrastructure drop
            logger.warning("HPSv3 probe failed; the sample is dropped", exc_info=True)
            return None


def _env_threads() -> int | None:
    value = os.environ.get(THREADS_ENV)
    return int(value) if value else None
