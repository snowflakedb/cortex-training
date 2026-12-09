# Copyright 2025 Snowflake Inc.
# SPDX-License-Identifier: Apache-2.0

"""The judge's reference pool, loaded at run time (not vendored).

HF `FineEnvs/watercolour-reference-pool` (CC-BY-4.0): rows whose reference
photo is cc-by-sa are dropped, leaving 167 of 178 (73 love, 94 okay).

DRAFT (call 1). TODO(published): the column names for the image and the
love/okay label, and how the 4 references (2 love, 2 okay) are drawn.
"""

from __future__ import annotations

import io
import random

DATASET = "FineEnvs/watercolour-reference-pool"
DROPPED_LICENCES = frozenset({"cc-by-sa"})
N_LOVE = 2
N_OKAY = 2


def keep_row(row: dict) -> bool:
    return str(row.get("reference_photo_licence", "")).strip().lower() not in DROPPED_LICENCES


def _png(image) -> bytes:
    if isinstance(image, (bytes, bytearray)):
        return bytes(image)
    if isinstance(image, dict) and image.get("bytes"):
        return bytes(image["bytes"])
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return buffer.getvalue()


class ReferencePool:
    """Callable returning 4 reference PNGs (2 love, 2 okay), drawn once with `seed`."""

    def __init__(self, rows=None, *, seed: int = 0, label_key: str = "label", image_key: str = "image") -> None:
        self._rows = rows
        self.seed = seed
        self.label_key = label_key
        self.image_key = image_key

    def rows(self) -> list[dict]:
        if self._rows is None:
            from datasets import load_dataset

            self._rows = list(load_dataset(DATASET, split="train"))
        return [row for row in self._rows if keep_row(row)]

    def __call__(self) -> list[bytes]:
        rows = self.rows()
        love = [row for row in rows if row.get(self.label_key) == "love"]
        okay = [row for row in rows if row.get(self.label_key) == "okay"]
        rng = random.Random(self.seed)
        picked = rng.sample(love, N_LOVE) + rng.sample(okay, N_OKAY)
        return [_png(row[self.image_key]) for row in picked]
