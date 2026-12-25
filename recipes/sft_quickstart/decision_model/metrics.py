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

"""Decision metrics over scored rows, and a paired bootstrap between two runs.

A scored row is ``{"id", "group", "gold", "keys", "logprobs"}``, where
``logprobs[k]`` is the summed log-probability of key ``k`` plus the end-of-turn
token. The prediction is the argmax key, and the option probabilities are the
softmax of those scores over the row's keys.
"""

from __future__ import annotations

import math
import random
from collections.abc import Callable
from collections.abc import Sequence
from typing import Any


def option_probs(logprobs: dict[str, float]) -> dict[str, float]:
    top = max(logprobs.values())
    weights = {key: math.exp(value - top) for key, value in logprobs.items()}
    total = sum(weights.values())
    return {key: weight / total for key, weight in weights.items()}


def prediction(row: dict[str, Any]) -> str:
    # Ties go to the earlier key, so the result does not depend on dict order beyond the row's own key order.
    return max(row["keys"], key=lambda key: (row["logprobs"][key], -row["keys"].index(key)))


def macro_f1(golds: Sequence[str], preds: Sequence[str]) -> float:
    """Unweighted mean F1 over the labels that occur as gold or prediction."""
    labels = sorted(set(golds) | set(preds))
    scores = []
    for label in labels:
        tp = sum(g == label and p == label for g, p in zip(golds, preds))
        fp = sum(g != label and p == label for g, p in zip(golds, preds))
        fn = sum(g == label and p != label for g, p in zip(golds, preds))
        scores.append(2 * tp / (2 * tp + fp + fn) if tp + fp + fn else 0.0)
    return sum(scores) / len(scores) if scores else 0.0


def calibration(rows: Sequence[dict[str, Any]], bins: int = 10) -> tuple[float, float]:
    """``(ECE, Brier)``: top-label expected calibration error over equal-width bins, and the multiclass Brier score."""
    buckets: list[list[tuple[float, bool]]] = [[] for _ in range(bins)]
    brier = 0.0
    for row in rows:
        probs = option_probs(row["logprobs"])
        pred = prediction(row)
        buckets[min(int(probs[pred] * bins), bins - 1)].append((probs[pred], pred == row["gold"]))
        brier += sum((p - (key == row["gold"])) ** 2 for key, p in probs.items())
    n = len(rows)
    ece = sum(
        len(b) / n * abs(sum(c for c, _ in b) / len(b) - sum(ok for _, ok in b) / len(b)) for b in buckets if b
    )
    return ece, brier / n


def decision_metrics(rows: Sequence[dict[str, Any]]) -> dict[str, float]:
    """Accuracy, macro-F1, chance and chance-corrected accuracy, ECE and Brier."""
    if not rows:
        raise ValueError("no scored rows")
    golds = [row["gold"] for row in rows]
    preds = [prediction(row) for row in rows]
    accuracy = sum(g == p for g, p in zip(golds, preds)) / len(rows)
    # A uniform guess over each row's own options.
    chance = sum(1 / len(row["keys"]) for row in rows) / len(rows)
    ece, brier = calibration(rows)
    return {
        "n": len(rows),
        "accuracy": accuracy,
        "macro_f1": macro_f1(golds, preds),
        "chance_accuracy": chance,
        "chance_corrected_accuracy": (accuracy - chance) / (1 - chance) if chance < 1 else 0.0,
        "ece": ece,
        "brier": brier,
    }


METRICS: dict[str, Callable[[Sequence[dict[str, Any]]], float]] = {
    "accuracy": lambda rows: sum(prediction(row) == row["gold"] for row in rows) / len(rows),
    "macro_f1": lambda rows: macro_f1([row["gold"] for row in rows], [prediction(row) for row in rows]),
    "brier": lambda rows: calibration(rows)[1],
}


def paired_bootstrap(
    run_a: Sequence[dict[str, Any]],
    run_b: Sequence[dict[str, Any]],
    *,
    metric: str = "accuracy",
    n_boot: int = 2000,
    seed: int = 0,
) -> dict[str, Any]:
    """The difference ``metric(a) - metric(b)`` on the rows both runs scored, with a 95% bootstrap interval.

    Resampling is by ``group`` (each draw takes whole groups, with both runs'
    rows for them), so rows from one group don't count as independent evidence.
    """
    if metric not in METRICS:
        raise ValueError(f"metric must be one of {sorted(METRICS)}, got {metric!r}")
    by_id_b = {row["id"]: row for row in run_b}
    pairs = [(row, by_id_b[row["id"]]) for row in run_a if row["id"] in by_id_b]
    if not pairs:
        raise ValueError("the two runs share no row ids")
    if any(a["gold"] != b["gold"] for a, b in pairs):
        raise ValueError("the two runs disagree on a gold answer; were they scored on the same file?")
    groups: dict[str, list[tuple[dict[str, Any], dict[str, Any]]]] = {}
    for a, b in pairs:
        groups.setdefault(str(a.get("group") or a["id"]), []).append((a, b))
    names = sorted(groups)
    score = METRICS[metric]
    observed = score([a for a, _ in pairs]) - score([b for _, b in pairs])
    rng = random.Random(seed)
    diffs = []
    for _ in range(n_boot):
        drawn = [pair for name in rng.choices(names, k=len(names)) for pair in groups[name]]
        diffs.append(score([a for a, _ in drawn]) - score([b for _, b in drawn]))
    diffs.sort()
    return {
        "metric": metric,
        "n": len(pairs),
        "groups": len(names),
        "diff": observed,
        "ci95": [diffs[int(0.025 * (n_boot - 1))], diffs[int(0.975 * (n_boot - 1))]],
        # Share of resamples on the other side of zero from the observed difference, doubled.
        "p_two_sided": min(1.0, 2 * sum((d <= 0) if observed > 0 else (d >= 0) for d in diffs) / n_boot),
    }
