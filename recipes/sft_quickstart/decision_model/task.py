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

"""Decision rows: validate bring-your-own decision data and render it as chat SFT rows.

A decision row is a state (optional), a question, and a fixed list of options.
The model answers with the key of exactly one option. Training and scoring both
read the answer as the option key followed by the end-of-turn token, so a key
that is a token prefix of another (``option_3`` and ``option_36``) still loses
when the model means the longer one.
"""

from __future__ import annotations

import hashlib
import random
import string
from collections.abc import Iterable
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

DEFAULT_SYSTEM_PROMPT = (
    "You make one decision at a time. Read the state and the question, then answer with the key "
    "of exactly one option from the list. Reply with the key only: no explanation, no punctuation."
)

KEY_STYLES = ("letters", "numbers", "text")


@dataclass(frozen=True)
class Option:
    # ``source`` is how the input row names the option: its explicit key, or its text.
    source: str
    text: str
    key: str | None = None


def _row_name(row: dict[str, Any], index: int) -> str:
    return str(row.get("id") or f"row {index + 1}")


def parse_options(raw: Any, where: str) -> tuple[list[Option], bool]:
    """The row's options, and whether they carry explicit keys.

    Options are either all strings or all ``{"key": ..., "text": ...}`` mappings.
    """
    if not isinstance(raw, list) or len(raw) < 2:
        raise ValueError(f"{where}: options must be a list of at least 2 entries")
    if all(isinstance(item, str) for item in raw):
        options = [Option(source=item, text=item) for item in raw]
        explicit = False
    elif all(isinstance(item, dict) for item in raw):
        options = []
        for item in raw:
            key, text = item.get("key"), item.get("text", "")
            if not isinstance(key, str) or not isinstance(text, str):
                raise ValueError(f"{where}: each option needs a string key and a string text, got {item!r}")
            options.append(Option(source=key, text=text, key=key))
        explicit = True
    else:
        raise ValueError(f"{where}: options must be all strings or all {{key, text}} objects")
    sources = [option.source for option in options]
    if len(set(sources)) != len(sources):
        raise ValueError(f"{where}: duplicate options {sorted({s for s in sources if sources.count(s) > 1})}")
    return options, explicit


def check_key(key: str, where: str) -> None:
    if not key or key != key.strip() or any(ch in key for ch in "\n\r\t"):
        raise ValueError(f"{where}: option key {key!r} must be non-empty, with no surrounding or inner whitespace breaks")


def positional_keys(n: int, key_style: str) -> list[str]:
    if key_style == "letters":
        if n > len(string.ascii_uppercase):
            raise ValueError(f"{n} options is more than 26 letters; use key_style=numbers")
        return list(string.ascii_uppercase[:n])
    return [str(i + 1) for i in range(n)]


def arrange_options(
    options: Sequence[Option],
    gold_source: str,
    *,
    explicit: bool,
    key_style: str,
    rng: random.Random | None = None,
    gold_position: int | None = None,
) -> tuple[list[Option], str]:
    """Order and key the options; returns ``(options with keys, gold key)``.

    ``rng`` shuffles the order. ``gold_position`` then moves the gold option to
    that index, which ``balance_gold`` uses to spread the answer evenly over
    positions. Explicit keys travel with their text; letter and number keys are
    reassigned by position after the reorder, and ``text`` keys are the text.
    """
    ordered = list(options)
    if rng is not None:
        rng.shuffle(ordered)
    if gold_position is not None:
        gold = next(option for option in ordered if option.source == gold_source)
        ordered.remove(gold)
        ordered.insert(gold_position % (len(ordered) + 1), gold)
    if explicit:
        keyed = list(ordered)
    elif key_style == "text":
        keyed = [Option(source=o.source, text=o.text, key=o.text) for o in ordered]
    else:
        keys = positional_keys(len(ordered), key_style)
        keyed = [Option(source=o.source, text=o.text, key=k) for o, k in zip(ordered, keys)]
    gold_key = next(option.key for option in keyed if option.source == gold_source)
    assert gold_key is not None
    return keyed, gold_key


def render_user(state: str | None, question: str, options: Sequence[Option], *, show_text: bool) -> str:
    """The user turn: the state, the question, one line per option, and the answer instruction."""
    parts = []
    if state:
        parts.append(f"State:\n{state.strip()}")
    parts.append(f"Question:\n{question.strip()}")
    lines = [f"- {o.key}: {o.text}" if show_text and o.text and o.text != o.key else f"- {o.key}" for o in options]
    parts.append("Options:\n" + "\n".join(lines))
    parts.append("Answer with one option key.")
    return "\n\n".join(parts)


def map_teacher_probs(raw: Any, options: Sequence[Option], where: str) -> dict[str, float] | None:
    """Teacher probabilities keyed like the input options, renormalized onto the final keys."""
    if raw is None:
        return None
    if not isinstance(raw, dict):
        raise ValueError(f"{where}: teacher_probs must be an object of option -> probability")
    by_source = {option.source: option.key for option in options}
    unknown = sorted(set(raw) - set(by_source))
    if unknown:
        raise ValueError(f"{where}: teacher_probs names options that are not in the row: {unknown}")
    values = {by_source[name]: float(p) for name, p in raw.items()}
    if any(p < 0 for p in values.values()) or sum(values.values()) <= 0:
        raise ValueError(f"{where}: teacher_probs must be non-negative with a positive sum")
    total = sum(values.values())
    return {option.key: values.get(option.key, 0.0) / total for option in options}


def group_of(row: dict[str, Any], index: int) -> str:
    return str(row.get("group") or row.get("id") or f"row-{index}")


def in_val_split(group: str, val_fraction: float, seed: int) -> bool:
    """Whether a group goes to the held-out split. Every row of a group lands on the same side."""
    if val_fraction <= 0:
        return False
    if val_fraction >= 1:
        return True
    digest = hashlib.sha256(f"{seed}:{group}".encode()).digest()
    return int.from_bytes(digest[:8], "big") / 2**64 < val_fraction


def decision_row(
    row: dict[str, Any],
    index: int,
    *,
    key_style: str = "letters",
    system_prompt: str = DEFAULT_SYSTEM_PROMPT,
    rng: random.Random | None = None,
    gold_position: int | None = None,
) -> dict[str, Any]:
    """Validate one input row and render it as a chat SFT row.

    The output keeps ``id``, ``group``, ``keys``, ``gold`` and ``label`` (the
    answer as the input names it) beside ``messages`` (training reads only
    ``messages``), and ``teacher_probs`` on the final keys when the input has them.
    """
    if key_style not in KEY_STYLES:
        raise ValueError(f"key_style must be one of {KEY_STYLES}, got {key_style!r}")
    where = _row_name(row, index)
    question = row.get("question")
    if not isinstance(question, str) or not question.strip():
        raise ValueError(f"{where}: question must be a non-empty string")
    state = row.get("state")
    if state is not None and not isinstance(state, str):
        raise ValueError(f"{where}: state must be a string when present")
    options, explicit = parse_options(row.get("options"), where)
    answer = row.get("answer")
    if not isinstance(answer, str) or answer not in {option.source for option in options}:
        named = "keys" if explicit else "option texts"
        raise ValueError(f"{where}: answer {answer!r} is not one of the row's {named}")
    keyed, gold_key = arrange_options(
        options, answer, explicit=explicit, key_style=key_style, rng=rng, gold_position=gold_position
    )
    for option in keyed:
        check_key(str(option.key), where)
    keys = [str(option.key) for option in keyed]
    if len(set(keys)) != len(keys):
        raise ValueError(f"{where}: options render to duplicate keys {keys}")
    out: dict[str, Any] = {
        "id": str(row.get("id") or f"row-{index}"),
        "group": group_of(row, index),
        "keys": keys,
        "gold": gold_key,
        # The answer as the input names it (its key, or its text), for label-prior checks.
        "label": answer,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": render_user(state, question, keyed, show_text=explicit or key_style != "text")},
            {"role": "assistant", "content": gold_key},
        ],
    }
    probs = map_teacher_probs(row.get("teacher_probs"), keyed, where)
    if probs is not None:
        out["teacher_probs"] = probs
    return out


def content_key(row: dict[str, Any], index: int = 0) -> tuple[Any, ...]:
    """What a row renders to, ignoring its id, group and option order: the state, question, options and answer.

    Two rows with the same key render to the same training example (up to the
    option shuffle), even when their ids differ.
    """
    options, _ = parse_options(row.get("options"), _row_name(row, index))
    return (
        (row.get("state") or "").strip(),
        str(row.get("question") or "").strip(),
        tuple(sorted((option.source, option.text) for option in options)),
        row.get("answer"),
    )


def dedupe_rows(rows: Sequence[dict[str, Any]]) -> tuple[list[dict[str, Any]], int, list[str]]:
    """``(kept rows, duplicates dropped, ids of conflicting rows)``.

    A row whose :func:`content_key` matches an earlier row is dropped. Rows
    that match on everything but the answer are kept, and their ids are
    returned so the labels can be checked: they are the same question with two
    answers.
    """
    seen: set[tuple[Any, ...]] = set()
    answers: dict[tuple[Any, ...], set[Any]] = {}
    first_id: dict[tuple[Any, ...], str] = {}
    kept, dropped, conflicts = [], 0, []
    for index, row in enumerate(rows):
        key = content_key(row, index)
        if key in seen:
            dropped += 1
            continue
        seen.add(key)
        prompt = key[:-1]
        if prompt in answers:
            conflicts += [first_id[prompt], _row_name(row, index)]
        answers.setdefault(prompt, set()).add(key[-1])
        first_id.setdefault(prompt, _row_name(row, index))
        kept.append(row)
    return kept, dropped, sorted(set(conflicts))


def label_shares(rows: Sequence[dict[str, Any]]) -> dict[str, float]:
    """The share of rows with each answer label, most common first."""
    counts: dict[str, int] = {}
    for row in rows:
        counts[str(row["label"])] = counts.get(str(row["label"]), 0) + 1
    return {label: count / len(rows) for label, count in sorted(counts.items(), key=lambda item: (-item[1], item[0]))}


def prepare_rows(
    rows: Iterable[dict[str, Any]],
    *,
    key_style: str = "letters",
    system_prompt: str = DEFAULT_SYSTEM_PROMPT,
    shuffle_options: bool = False,
    balance_gold: bool = False,
    val_fraction: float = 0.0,
    seed: int = 0,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Render input rows into ``(train, val)``; raises on the first invalid row.

    ``balance_gold`` puts the gold option at position ``i mod K`` for the
    ``i``-th row with ``K`` options, so no position is the answer more often
    than another (the remaining options keep the shuffled or input order).
    """
    rng = random.Random(seed) if shuffle_options else None
    seen_by_k: dict[int, int] = {}
    train: list[dict[str, Any]] = []
    val: list[dict[str, Any]] = []
    ids: set[str] = set()
    for index, row in enumerate(rows):
        gold_position = None
        if balance_gold:
            k = len(row.get("options") or [])
            gold_position = seen_by_k.get(k, 0) % max(k, 1)
            seen_by_k[k] = seen_by_k.get(k, 0) + 1
        out = decision_row(
            row, index, key_style=key_style, system_prompt=system_prompt, rng=rng, gold_position=gold_position
        )
        if out["id"] in ids:
            raise ValueError(f"duplicate id {out['id']!r}")
        ids.add(out["id"])
        (val if in_val_split(out["group"], val_fraction, seed) else train).append(out)
    return train, val


def batch_schedule(
    lengths: Sequence[int], *, batch_size: int, steps: int, bucket_chunk: int = 0, seed: int = 0
) -> list[list[int]]:
    """Row indices for every step, the same for the same inputs so a resumed run continues where it stopped.

    Rows are drawn epoch by epoch, each epoch in a new seeded order. With
    ``bucket_chunk=C``, each run of ``C`` batches is sorted by length before it
    is cut into batches, and then the order of all batches is shuffled: rows in
    one batch have similar lengths, so less of each padded batch is padding.
    """
    if not lengths:
        raise ValueError("no rows to train on")
    if batch_size <= 0 or steps <= 0:
        raise ValueError(f"batch_size and steps must be positive, got {batch_size} and {steps}")
    rng = random.Random(seed)
    order: list[int] = []
    while len(order) < steps * batch_size:
        epoch = list(range(len(lengths)))
        rng.shuffle(epoch)
        order += epoch
    order = order[: steps * batch_size]
    if bucket_chunk <= 0:
        return [order[i : i + batch_size] for i in range(0, len(order), batch_size)]
    chunk_rows = bucket_chunk * batch_size
    batches = []
    for start in range(0, len(order), chunk_rows):
        chunk = sorted(order[start : start + chunk_rows], key=lengths.__getitem__)
        batches += [chunk[i : i + batch_size] for i in range(0, len(chunk), batch_size)]
    rng.shuffle(batches)
    return batches


def save_steps(save_at: str, total_steps: int) -> set[int]:
    """The step counts after which to save, from comma-separated fractions of the run such as ``0.25,0.5``."""
    steps = set()
    for part in filter(None, (piece.strip() for piece in save_at.split(","))):
        fraction = float(part)
        if not 0 < fraction < 1:
            raise ValueError(f"save_at fractions must be between 0 and 1 (the final save is always made), got {part}")
        steps.add(max(1, round(fraction * total_steps)))
    return steps


def key_items(messages: Sequence[dict[str, str]], keys: Sequence[str], renderer: Any, tokenizer: Any) -> list[tuple[list[int], int]]:
    """For each key: the token ids of prompt + key + end of turn, and where the key starts.

    The ids come from the training renderer (``build_supervised_example`` with
    the assistant turn set to the key), so training and scoring read the same
    tokens. Raises when the trained span is not exactly the key plus one
    end-of-turn token, for example when the renderer adds an empty thinking block.
    """
    from tinker_cookbook import renderers

    items = []
    for key in keys:
        conversation = [*messages[:-1], {"role": "assistant", "content": key}]
        model_input, weights = renderer.build_supervised_example(
            conversation, train_on_what=renderers.TrainOnWhat.LAST_ASSISTANT_MESSAGE
        )
        ids = [int(token) for token in model_input.to_ints()]
        marked = [i for i, weight in enumerate(weights.tolist()) if weight > 0]
        if not marked:
            raise ValueError("the renderer marks no assistant tokens to train on")
        first, last = marked[0], marked[-1]
        decoded = tokenizer.decode(ids[first:last])
        if decoded != key or last - first < 1:
            raise ValueError(
                f"the trained span for key {key!r} decodes to {decoded!r} plus the end token; the renderer adds "
                "tokens to the answer (for example a thinking block). Use enable_thinking=false or a renderer_name "
                "without one."
            )
        items.append((ids[: last + 1], first))
    return items
