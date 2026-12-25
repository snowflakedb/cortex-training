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

"""Turn a decision JSONL into chat SFT rows: ``out_dir/train.jsonl`` and, with ``val_fraction``, ``out_dir/val.jsonl``.

Each input line is ``{"state": str (optional), "question": str, "options":
[str or {"key", "text"}], "answer": str}``, plus optional ``id``, ``group`` and
``teacher_probs``. The whole file is validated before anything is written.
"""

from __future__ import annotations

import json
import logging
from collections import Counter
from pathlib import Path
from typing import Any

import chz
from recipes.sft_quickstart.decision_model.task import DEFAULT_SYSTEM_PROMPT
from recipes.sft_quickstart.decision_model.task import dedupe_rows
from recipes.sft_quickstart.decision_model.task import label_shares
from recipes.sft_quickstart.decision_model.task import prepare_rows

logger = logging.getLogger(__name__)


@chz.chz
class Config:
    # The decision JSONL to convert.
    input: str
    out_dir: str
    # letters (A, B, ...) or numbers (1, 2, ...) key string options by position; text uses each option's
    # text as its key (for short labels). Options given as {key, text} always keep their own keys.
    key_style: str = "letters"
    # Shuffle each row's option order (seeded), so the model can't learn a position.
    shuffle_options: bool = False
    # Put the answer at each position equally often, per option count.
    balance_gold: bool = False
    # Share of groups held out to val.jsonl; rows with the same `group` (or, without one, the same id) stay together.
    # 1.0 writes every row to val.jsonl, for a test file.
    val_fraction: float = 0.0
    seed: int = 0
    # Drop rows that repeat an earlier row's state, question, options and answer (whatever their ids), before
    # the split, so a duplicate can't land on both sides.
    dedupe: bool = True
    # A file whose text replaces the default system prompt.
    system_prompt_file: str | None = None


def read_jsonl(path: str | Path) -> list[dict[str, Any]]:
    rows = []
    for number, line in enumerate(Path(path).expanduser().read_text(encoding="utf-8").splitlines(), 1):
        if line.strip():
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path} line {number}: not JSON ({exc})") from exc
    return rows


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8") as handle:
        handle.writelines(json.dumps(row, ensure_ascii=False) + "\n" for row in rows)


def main(config: Config) -> dict[str, Any]:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    system_prompt = (
        Path(config.system_prompt_file).expanduser().read_text(encoding="utf-8").strip()
        if config.system_prompt_file
        else DEFAULT_SYSTEM_PROMPT
    )
    rows = read_jsonl(config.input)
    if config.dedupe:
        rows, dropped, conflicts = dedupe_rows(rows)
    else:
        dropped, conflicts = 0, []
    if conflicts:
        logger.warning(
            "%d rows share a state, question and options with another row but have a different answer; check "
            "their labels: %s", len(conflicts), ", ".join(conflicts[:20]) + (" ..." if len(conflicts) > 20 else ""),
        )
    train, val = prepare_rows(
        rows,
        key_style=config.key_style,
        system_prompt=system_prompt,
        shuffle_options=config.shuffle_options,
        balance_gold=config.balance_gold,
        val_fraction=config.val_fraction,
        seed=config.seed,
    )
    out = Path(config.out_dir).expanduser()
    out.mkdir(parents=True, exist_ok=True)
    written = {}
    for name, rows in (("train", train), ("val", val)):
        if rows:
            write_jsonl(out / f"{name}.jsonl", rows)
            written[name] = str(out / f"{name}.jsonl")
    positions = Counter(row["keys"].index(row["gold"]) for row in train + val)
    summary = {
        "train_rows": len(train),
        "val_rows": len(val),
        "train_groups": len({row["group"] for row in train}),
        "val_groups": len({row["group"] for row in val}),
        "duplicates_dropped": dropped,
        "conflicting_rows": len(conflicts),
        "gold_position_counts": dict(sorted(positions.items())),
        # Compare these with the label shares you expect where the model will run, after every filter or cap.
        "train_label_shares": label_shares(train) if train else {},
        "val_label_shares": label_shares(val) if val else {},
        "rows_with_teacher_probs": sum("teacher_probs" in row for row in train + val),
        "files": written,
    }
    logger.info("%s", json.dumps(summary))
    return summary


if __name__ == "__main__":
    chz.nested_entrypoint(main)
