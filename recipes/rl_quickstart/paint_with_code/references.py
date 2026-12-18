# Copyright 2025 Snowflake Inc.
# SPDX-License-Identifier: Apache-2.0

"""The judge's reference pool, loaded at run time (not vendored).

Hugging Face ``FineEnvs/watercolour-reference-pool`` (CC-BY-4.0). Rows whose
``reference_photo_licence`` is ``cc-by-sa`` are dropped, leaving 167 of 178
(73 love, 94 okay). As in Modal's example, each call draws 2 "love" and 2 "okay"
references at random (``tier`` column, ``image`` column).
"""

from __future__ import annotations

import io
import random
import threading

DATASET = "FineEnvs/watercolour-reference-pool"
DROPPED_LICENCES = frozenset({"cc-by-sa"})
JUDGE_REFS = 4


def keep_row(row: dict) -> bool:
    return str(row.get("reference_photo_licence") or "").strip().lower() not in DROPPED_LICENCES


def _png(image) -> bytes:
    if isinstance(image, (bytes, bytearray)):
        return bytes(image)
    if isinstance(image, dict) and image.get("bytes"):
        return bytes(image["bytes"])
    buffer = io.BytesIO()
    image.convert("RGB").save(buffer, format="PNG")
    return buffer.getvalue()


class ReferencePool:
    """``references()`` for ``PaintTask``: ``k // 2`` love and the rest okay, drawn per call."""

    def __init__(self, rows=None, *, k: int = JUDGE_REFS, seed: int | None = None) -> None:
        self._rows = rows
        self._pools: dict[str, list[bytes]] | None = None
        self._lock = threading.Lock()
        self.k = k
        self._rng = random.Random(seed)

    def pools(self) -> dict[str, list[bytes]]:
        with self._lock:
            if self._pools is None:
                rows = self._rows
                if rows is None:
                    from datasets import load_dataset

                    rows = load_dataset(DATASET, split="train")
                pools: dict[str, list[bytes]] = {"love": [], "okay": []}
                for row in rows:
                    tier = str(row["tier"])
                    if tier in pools and keep_row(row):
                        pools[tier].append(_png(row["image"]))
                self._pools = pools
            return self._pools

    def __call__(self) -> list[bytes]:
        pools = self.pools()
        n_love = self.k // 2
        n_okay = self.k - n_love
        if len(pools["love"]) < n_love or len(pools["okay"]) < n_okay:
            raise RuntimeError("reference pool is missing love or okay images")
        with self._lock:
            return self._rng.sample(pools["love"], n_love) + self._rng.sample(pools["okay"], n_okay)
