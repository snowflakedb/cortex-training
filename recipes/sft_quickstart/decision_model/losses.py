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

"""Soft-label losses for decision rows, for ``forward_backward_custom``.

Each row with teacher probabilities becomes one item per option: the prompt,
that option's key, and the end-of-turn token. An option's score ``s_k`` is the
summed log-probability of those key and end-of-turn tokens, the same score
``score.py`` reads, and the student's option distribution is
``q = softmax(s)``. Every row also trains on the gold answer's token-mean
negative log-likelihood (the SFT target). Per row, with teacher ``p``:

- ``kl``: ``CE + lam * KL(p || q)``
- ``brier``: ``CE + lam * sum_k (q_k - p_k)^2``
- ``softce_brier``: with ``t = mix * onehot(gold) + (1 - mix) * p``,
  ``CE + softCE(t, q) + lam * sum_k (q_k - t_k)^2``

The loss is the mean over rows. A row without teacher probabilities trains on
``CE`` alone.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import torch

SOFT_LOSSES = ("kl", "brier", "softce_brier")


def soft_term(kind: str, log_q: torch.Tensor, p: torch.Tensor, gold: int, *, lam: float, mix: float) -> torch.Tensor:
    """The soft part of one row's loss, from the student's log option distribution and the teacher's."""
    q = log_q.exp()
    if kind == "kl":
        return lam * (p * (torch.log(p.clamp_min(1e-12)) - log_q)).sum()
    if kind == "brier":
        return lam * ((q - p) ** 2).sum()
    if kind == "softce_brier":
        target = (1 - mix) * p
        target = target + mix * torch.nn.functional.one_hot(torch.tensor(gold), p.numel()).to(p.dtype)
        return -(target * log_q).sum() + lam * ((q - target) ** 2).sum()
    raise ValueError(f"soft_loss must be one of {SOFT_LOSSES}, got {kind!r}")


def decision_items(row_index: int, key_ids: Sequence[tuple[list[int], int]], keys: Sequence[str], gold: str,
                   teacher_probs: dict[str, float] | None) -> list[dict[str, Any]]:
    """The ``forward_backward_custom`` items for one row, from ``task.key_items``.

    A row with teacher probabilities sends every option; one without sends the gold option only.
    """
    chosen = range(len(keys)) if teacher_probs else [keys.index(gold)]
    return [
        {
            "input_ids": key_ids[i][0],
            "row": row_index,
            "start": key_ids[i][1],
            "gold": keys[i] == gold,
            "p": (teacher_probs or {}).get(keys[i], 0.0),
        }
        for i in chosen
    ]


def decision_loss(kind: str, *, lam: float = 0.5, mix: float = 0.8):
    """A ``loss_fn(data, logprobs) -> (loss, metrics)`` over items from :func:`decision_items`."""
    if kind not in SOFT_LOSSES:
        raise ValueError(f"soft_loss must be one of {SOFT_LOSSES}, got {kind!r}")
    if not 0.0 <= mix <= 1.0:
        raise ValueError(f"mix must be between 0 and 1, got {mix}")

    def loss_fn(data: list[dict[str, Any]], logprobs: list[torch.Tensor]) -> tuple[torch.Tensor, dict[str, float]]:
        rows: dict[int, list[tuple[dict[str, Any], torch.Tensor]]] = {}
        for item, item_logprobs in zip(data, logprobs):
            # logprobs[j] is the log-probability of token j + 1: the key and end token start at start - 1.
            rows.setdefault(item["row"], []).append((item, item_logprobs[item["start"] - 1 :]))
        losses = []
        nll, tokens, soft_rows, agree, kl_sum, brier_sum = 0.0, 0, 0, 0, 0.0, 0.0
        for entries in rows.values():
            gold = next(i for i, (item, _) in enumerate(entries) if item["gold"])
            gold_tokens = entries[gold][1]
            ce = -gold_tokens.mean()
            nll -= float(gold_tokens.detach().sum())
            tokens += gold_tokens.numel()
            if len(entries) == 1:
                losses.append(ce)
                continue
            log_q = torch.log_softmax(torch.stack([span.sum() for _, span in entries]), 0)
            p = torch.tensor([item["p"] for item, _ in entries], dtype=log_q.dtype)
            p = p / p.sum()
            losses.append(ce + soft_term(kind, log_q, p, gold, lam=lam, mix=mix))
            soft_rows += 1
            agree += int(int(log_q.argmax()) == gold)
            with torch.no_grad():
                kl_sum += float((p * (torch.log(p.clamp_min(1e-12)) - log_q)).sum())
                brier_sum += float(((log_q.exp() - p) ** 2).sum())
        metrics = {"train_nll": nll / max(tokens, 1), "soft_rows": float(soft_rows)}
        if soft_rows:
            metrics.update(option_acc=agree / soft_rows, teacher_kl=kl_sum / soft_rows, teacher_brier=brier_sum / soft_rows)
        return torch.stack(losses).mean(), metrics

    return loss_fn
