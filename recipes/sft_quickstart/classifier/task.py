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

"""Label-token classifiers: a chat model trained to answer with one of K label strings.

A row is a chat whose last message is the assistant's answer, a label such as
``YES``. With hard labels, training is ordinary SFT on that answer. With soft
labels, each row also carries ``label_probs`` (for example a teacher's
distribution), and the loss compares the model's probability of every label's
tokens against it, which needs one forward pass per label.
"""

from __future__ import annotations

import math
import re
from collections.abc import Sequence
from typing import Any

import torch

LABEL_PROBS_KEY = "label_probs"
LABEL_MODES = ("hard", "soft")
NORMALIZE_MODES = ("vocab", "labels")


def parse_labels(spec: str) -> tuple[str, ...]:
    """``"YES,NO"`` to ``("YES", "NO")``; at least two distinct, non-empty labels."""
    labels = tuple(label.strip() for label in spec.split(","))
    if len(labels) < 2 or any(not label for label in labels) or len(set(labels)) != len(labels):
        raise ValueError(f"labels must be two or more distinct comma-separated names, got {spec!r}")
    return labels


def gold_label(row: dict[str, Any], labels: Sequence[str]) -> str:
    messages = row["messages"]
    if not messages or messages[-1]["role"] != "assistant":
        raise ValueError("each row's last message must be the assistant's label")
    label = str(messages[-1]["content"]).strip()
    if label not in labels:
        raise ValueError(f"label {label!r} is not one of {list(labels)}")
    return label


def with_answer(messages: Sequence[dict[str, Any]], label: str) -> list[dict[str, Any]]:
    """The chat with its final assistant answer replaced by ``label``."""
    return [*messages[:-1], {**messages[-1], "content": label}]


def target_distribution(
    row: dict[str, Any], labels: Sequence[str], *, label_smoothing: float = 0.0
) -> list[float]:
    """The row's ``label_probs`` (renormalized), or its gold label one-hot with ``label_smoothing``."""
    if not 0.0 <= label_smoothing < 1.0:
        raise ValueError(f"label_smoothing must be in [0, 1), got {label_smoothing}")
    probs = row.get(LABEL_PROBS_KEY)
    if probs:
        unknown = set(probs) - set(labels)
        if unknown:
            raise ValueError(f"{LABEL_PROBS_KEY} has labels {sorted(unknown)} not in {list(labels)}")
        values = [float(probs.get(label, 0.0)) for label in labels]
        if any(value < 0 for value in values) or sum(values) <= 0:
            raise ValueError(f"{LABEL_PROBS_KEY} must be non-negative with a positive sum, got {probs}")
        total = sum(values)
        return [value / total for value in values]
    gold = gold_label(row, labels)
    k = len(labels)
    return [(1.0 - label_smoothing) * (label == gold) + label_smoothing / k for label in labels]


def label_spans(sequences: Sequence[Any]) -> list[tuple[int, int]]:
    """Each rendered answer's ``[start, end)`` label tokens.

    ``start`` is where the assistant's answer begins, the first token the SFT loss
    mask trains on (``loss_mask[i]`` weights token ``i + 1``). ``end`` is where the
    K renderings meet again at their shared end-of-turn tokens. Starting at the
    answer rather than at the first differing token keeps a token that labels
    share, such as ``N`` in ``NO`` and ``NA``, inside every label's span.
    """
    starts = []
    for sequence in sequences:
        trained = [i for i, weight in enumerate(sequence.loss_mask) if weight > 0]
        if not trained:
            raise ValueError("a rendered answer has no trained tokens; check the row's last assistant message")
        starts.append(trained[0] + 1)
    ids = [list(sequence.input_ids) for sequence in sequences]
    room = min(len(seq) - start for seq, start in zip(ids, starts))
    suffix = 0
    while suffix < room and len({seq[len(seq) - 1 - suffix] for seq in ids}) == 1:
        suffix += 1
    spans = [(start, len(seq) - suffix) for seq, start in zip(ids, starts)]
    if any(end <= start for start, end in spans) or len({tuple(seq[a:b]) for seq, (a, b) in zip(ids, spans)}) != len(ids):
        raise ValueError("label renderings collapse to the same tokens; check labels")
    return spans


def build_items(
    row: dict[str, Any],
    row_index: int,
    *,
    labels: Sequence[str],
    label_mode: str,
    label_smoothing: float,
    to_sequence: Any,
) -> list[dict[str, Any]]:
    """``forward_backward_custom`` items for one row.

    ``to_sequence(messages)`` renders a chat into a ``TrainSequence``. Hard mode
    gives one item, the gold answer, with the usual SFT loss mask. Soft mode
    gives one item per label, each with the span of its label tokens and its
    target probability.
    """
    if label_mode not in LABEL_MODES:
        raise ValueError(f"label_mode must be one of {LABEL_MODES}, got {label_mode!r}")
    if label_mode == "hard":
        if label_smoothing:
            raise ValueError("label_smoothing needs label_mode=soft, which scores every label")
        sequence = to_sequence(with_answer(row["messages"], gold_label(row, labels)))
        return [{"input_ids": sequence.input_ids, "loss_mask": sequence.loss_mask[:-1], "row": row_index}]
    targets = target_distribution(row, labels, label_smoothing=label_smoothing)
    sequences = [to_sequence(with_answer(row["messages"], label)) for label in labels]
    spans = label_spans(sequences)
    return [
        {"input_ids": sequence.input_ids, "span": span, "row": row_index, "label": k, "target": targets[k]}
        for k, (sequence, span) in enumerate(zip(sequences, spans))
    ]


def label_logprob(item_logprobs: torch.Tensor, span: tuple[int, int]) -> torch.Tensor:
    # Element j of the log-probabilities scores token j + 1, so tokens [start, end) are [start - 1, end - 1).
    start, end = span
    return item_logprobs[start - 1 : end - 1].sum()


def hard_loss(data: list[dict[str, Any]], logprobs: list[torch.Tensor]) -> tuple[torch.Tensor, dict[str, float]]:
    """Token-mean negative log-likelihood of the gold answers, as conversational SFT trains."""
    selected = [lp[torch.tensor(item["loss_mask"]) > 0] for item, lp in zip(data, logprobs)]
    tokens = torch.cat(selected)
    if tokens.numel() == 0:
        raise ValueError("no item has a token to train on; check loss_mask")
    loss = -tokens.mean()
    return loss, {"train_nll": float(loss.detach()), "loss_weight_sum": float(tokens.numel())}


def soft_loss(normalize: str = "vocab"):
    """A ``loss_fn`` for soft-label items: ``-sum_k q_k log p(label_k)``, averaged over rows.

    ``normalize="vocab"`` uses each label's full-vocabulary probability, which also
    pushes probability mass onto the label set. ``normalize="labels"`` first
    renormalizes over the K labels (a K-way softmax), as a classification head would.
    """
    if normalize not in NORMALIZE_MODES:
        raise ValueError(f"normalize must be one of {NORMALIZE_MODES}, got {normalize!r}")

    def loss_fn(data: list[dict[str, Any]], logprobs: list[torch.Tensor]) -> tuple[torch.Tensor, dict[str, float]]:
        rows: dict[int, list[tuple[int, float, torch.Tensor]]] = {}
        for item, item_logprobs in zip(data, logprobs):
            rows.setdefault(item["row"], []).append(
                (item["label"], item["target"], label_logprob(item_logprobs, tuple(item["span"])))
            )
        row_losses, correct, label_mass = [], 0, 0.0
        for entries in rows.values():
            entries.sort(key=lambda entry: entry[0])
            targets = torch.tensor([target for _, target, _ in entries])
            scores = torch.stack([score for _, _, score in entries])
            log_mass = torch.logsumexp(scores, dim=0)
            if normalize == "labels":
                scores = scores - log_mass
            row_losses.append(-(targets * scores).sum())
            correct += int(torch.argmax(scores.detach()) == torch.argmax(targets))
            label_mass += math.exp(float(log_mass.detach()))
        loss = torch.stack(row_losses).mean()
        n = len(row_losses)
        return loss, {"train_soft_ce": float(loss.detach()), "train_acc": correct / n, "label_mass": label_mass / n}

    return loss_fn


def parse_prediction(text: str, labels: Sequence[str]) -> str | None:
    """The first label named in ``text``; longer labels win, so ``SATISFIED`` doesn't match inside ``DISSATISFIED``."""
    by_length = sorted(labels, key=len, reverse=True)
    pattern = re.compile(r"(?<![A-Za-z0-9_])(" + "|".join(re.escape(label) for label in by_length) + r")(?![A-Za-z0-9_])")
    match = pattern.search(text.upper() if all(label.isupper() for label in labels) else text)
    return match.group(1) if match else None


def classification_metrics(golds: Sequence[str], preds: Sequence[str | None], labels: Sequence[str]) -> dict[str, Any]:
    """Accuracy, per-label precision, recall and F1, macro-F1, the confusion matrix, and the unparsed share."""
    if len(golds) != len(preds):
        raise ValueError(f"{len(preds)} predictions for {len(golds)} labels")
    per_label, f1s = {}, []
    for label in labels:
        tp = sum(gold == label and pred == label for gold, pred in zip(golds, preds))
        fp = sum(gold != label and pred == label for gold, pred in zip(golds, preds))
        fn = sum(gold == label and pred != label for gold, pred in zip(golds, preds))
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        per_label[label] = {"precision": precision, "recall": recall, "f1": f1, "support": tp + fn}
        f1s.append(f1)
    confusion = {gold: {pred: 0 for pred in [*labels, None]} for gold in labels}
    for gold, pred in zip(golds, preds):
        confusion[gold][pred] += 1
    n = len(golds)
    return {
        "n": n,
        "accuracy": sum(gold == pred for gold, pred in zip(golds, preds)) / n if n else 0.0,
        "macro_f1": sum(f1s) / len(f1s),
        "per_label": per_label,
        "confusion": {gold: {str(pred): count for pred, count in row.items()} for gold, row in confusion.items()},
        "unparsed_rate": sum(pred is None for pred in preds) / n if n else 0.0,
    }
