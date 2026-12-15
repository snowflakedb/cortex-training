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
"""The speech data of the Qwen3-TTS recipe: what ``prepare_data.py`` writes and ``train.py`` sends.

A training row is a transcript's token ids and its utterance as Qwen3-TTS-Tokenizer-12Hz codes (``[frames, 16]``,
12.5 frames a second). Every batch also carries the reference clip's mel features (``[frames, 128]``), from which the
model takes the voice it learns.
"""

from __future__ import annotations

import random
from collections.abc import Iterator
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch

LOSS_FN = "qwen3_tts_sft"
NUM_CODE_GROUPS = 16
MEL_BINS = 128
SAMPLE_RATE = 24000
FRAMES_PER_SECOND = 12.5
# The chat template's closing tokens Qwen3-TTS's fine-tuning drops from a transcript's ids.
TEMPLATE_TAIL = 5


def assistant_text(text: str) -> str:
    """The chat-template text Qwen3-TTS tokenizes a transcript as."""
    return f"<|im_start|>assistant\n{text}<|im_end|>\n<|im_start|>assistant\n"


def transcript_ids(tokenizer: Any, text: str) -> list[int]:
    """A transcript's token ids as Qwen3-TTS's fine-tuning reads them."""
    return list(tokenizer(assistant_text(text))["input_ids"][:-TEMPLATE_TAIL])


@dataclass(frozen=True)
class Utterance:
    text: str
    text_ids: list[int]
    audio_codes: torch.Tensor

    def __post_init__(self) -> None:
        if self.audio_codes.ndim != 2 or self.audio_codes.shape[1] != NUM_CODE_GROUPS:
            raise ValueError(f"audio_codes must be [frames, {NUM_CODE_GROUPS}], got {list(self.audio_codes.shape)}")

    @property
    def seconds(self) -> float:
        return self.audio_codes.shape[0] / FRAMES_PER_SECOND


@dataclass(frozen=True)
class SpeechData:
    """The prepared data: training utterances, held-out transcripts to speak, and the reference voice."""

    train: list[Utterance]
    heldout: list[str]
    ref_mel: torch.Tensor
    ref_text: str

    def __post_init__(self) -> None:
        if self.ref_mel.ndim != 2 or self.ref_mel.shape[1] != MEL_BINS:
            raise ValueError(f"ref_mel must be [frames, {MEL_BINS}], got {list(self.ref_mel.shape)}")

    def save(self, path: str | Path) -> None:
        torch.save(
            {
                "train": [{"text": u.text, "text_ids": u.text_ids, "audio_codes": u.audio_codes} for u in self.train],
                "heldout": self.heldout,
                "ref_mel": self.ref_mel,
                "ref_text": self.ref_text,
            },
            path,
        )

    @classmethod
    def load(cls, path: str | Path) -> SpeechData:
        data = torch.load(path, weights_only=True)
        return cls(
            train=[Utterance(row["text"], list(row["text_ids"]), row["audio_codes"]) for row in data["train"]],
            heldout=list(data["heldout"]),
            ref_mel=data["ref_mel"],
            ref_text=data["ref_text"],
        )


def speech_batch(utterances: Sequence[Utterance], ref_mel: torch.Tensor) -> dict[str, Any]:
    """The forward/backward keyword arguments of one ``qwen3_tts_sft`` batch."""
    return {
        "text_ids": [torch.tensor(u.text_ids, dtype=torch.long) for u in utterances],
        "audio_codes": [u.audio_codes.long() for u in utterances],
        "ref_mel": ref_mel.float(),
    }


def epoch_batches(n_rows: int, batch_size: int, seed: int) -> Iterator[list[int]]:
    """Row indices, one shuffled pass after another; a pass's final partial batch is dropped."""
    if n_rows < batch_size:
        raise ValueError(f"{n_rows} utterances is fewer than train_batch_size={batch_size}")
    rng = random.Random(seed)
    while True:
        order = list(range(n_rows))
        rng.shuffle(order)
        for start in range(0, n_rows - batch_size + 1, batch_size):
            yield order[start : start + batch_size]
