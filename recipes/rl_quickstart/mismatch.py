# Copyright 2025 Snowflake Inc.
# SPDX-License-Identifier: Apache-2.0

"""Trainer-versus-sampler mismatch metrics and client-side off-policy corrections.

Every quantity is computed over the sampled (response) tokens of the trained rows, the
positions where a row's ``loss_mask`` is positive. For such a token:

- ``mu`` is the sampler's log-probability of the token, from ``generate`` with ``logprobs=0``.
- ``pi`` is the trainer's log-probability of the same token under the weights that sampled
  it (``pi_old``), from a no-grad ``forward`` before the step's ``forward_backward``.
- ``d = pi - mu`` and ``ratio = exp(d) = pi_old / mu``.

All metrics are token means over the selected tokens unless stated otherwise.
"""

from __future__ import annotations

import math
from collections.abc import Sequence

import torch

# Ratio band of ``clip_frac``.
CLIP_LOW = 0.8
CLIP_HIGH = 1.2
# Response-depth bucket width, in tokens.
DEPTH_BUCKET = 50
# ``first300`` covers response depths 0 to 299.
FIRST_TOKENS = 300
CORRECTIONS = ("none", "tis", "geo_mask")


def next_token_labels(input_ids: torch.Tensor, loss_mask: torch.Tensor) -> torch.Tensor:
    """Labels for a no-grad ``forward``: ``labels[i, j] = input_ids[i, j + 1]`` where the loss mask is on, else -100."""
    labels = torch.full_like(input_ids, -100)
    labels[:, :-1] = input_ids[:, 1:]
    return torch.where(loss_mask > 0, labels, torch.full_like(labels, -100))


def trainer_logprobs(result: dict, shape: Sequence[int]) -> torch.Tensor:
    """The ``[B, S]`` trainer log-probabilities of a ``forward`` result."""
    values = result.get("logprobs")
    if values is None:
        raise ValueError("the trainer's forward result has no 'logprobs'")
    tensor = values if isinstance(values, torch.Tensor) else torch.tensor(values, dtype=torch.float32)
    tensor = tensor.to(torch.float32)
    if tuple(tensor.shape) != tuple(shape):
        raise ValueError(f"the trainer's forward logprobs are {tuple(tensor.shape)}, expected {tuple(shape)}")
    return tensor


def _quantile(values: torch.Tensor, q: float) -> float:
    # torch.quantile refuses inputs above 2**24 elements; sort and interpolate linearly as it does.
    ordered = torch.sort(values.double().flatten()).values
    position = q * (ordered.numel() - 1)
    low = int(position)
    high = min(low + 1, ordered.numel() - 1)
    return float(ordered[low] + (ordered[high] - ordered[low]) * (position - low))


def _summary(d: torch.Tensor) -> dict[str, float]:
    """The metric set over the 1-D tensor ``d = pi - mu`` of selected tokens."""
    ratio = torch.exp(d.double())
    log_ratio = d.double()
    abs_diff = log_ratio.abs()
    return {
        # KL(mu || pi) estimated with k3 on samples from mu: mean(ratio - 1 - log ratio).
        "k3_kl": float((ratio - 1.0 - log_ratio).mean()),
        # Population standard deviation of the per-token ratio pi / mu.
        "is_ratio_std": float(ratio.std(unbiased=False)) if ratio.numel() > 1 else 0.0,
        # Fraction of tokens whose ratio is outside [0.8, 1.2].
        "clip_frac": float(((ratio < CLIP_LOW) | (ratio > CLIP_HIGH)).double().mean()),
        # 99th and 99.9th percentiles of |pi - mu|.
        "logprob_diff_p99": _quantile(abs_diff, 0.99),
        "logprob_diff_p999": _quantile(abs_diff, 0.999),
        # mean(mu - pi): KL(mu || pi) estimated with k1.
        "kl_sample_train_v1": float((-log_ratio).mean()),
        # mean(0.5 * (mu - pi)^2): KL estimated with k2.
        "kl_sample_train_v2": float((0.5 * log_ratio.pow(2)).mean()),
        # max |pi - mu|.
        "max_abs_diff": float(abs_diff.max()),
    }


def mismatch_metrics(
    sampler_shifted: torch.Tensor,
    trainer_shifted: torch.Tensor,
    loss_mask: torch.Tensor,
    image_counts: Sequence[int],
) -> dict[str, float]:
    """Mismatch metrics of the rows in ``loss_mask`` (rows with an all-zero mask add nothing).

    Returns ``mismatch/<name>`` over every selected token, ``mismatch/depth_<start>_<end>/<name>``
    for each 50-token bucket of response depth that has tokens, ``mismatch/first300/<name>`` for
    depths 0 to 299, and ``mismatch/images_<n>/<name>`` for the rows with ``n`` images.
    """
    if len(image_counts) != loss_mask.shape[0]:
        raise ValueError(f"{len(image_counts)} image counts for {loss_mask.shape[0]} rows")
    mask = loss_mask > 0
    if not bool(mask.any()):
        return {}
    d = (trainer_shifted - sampler_shifted).to(torch.float64)
    # Response depth of each selected token: 0 for the first sampled token of the row.
    depth = torch.cumsum(mask.long(), dim=1) - 1
    out: dict[str, float] = {}

    def add(prefix: str, selected: torch.Tensor) -> None:
        if bool(selected.any()):
            for name, value in _summary(d[selected]).items():
                out[f"{prefix}{name}"] = value

    add("mismatch/", mask)
    max_depth = int(depth[mask].max())
    for start in range(0, max_depth + 1, DEPTH_BUCKET):
        add(f"mismatch/depth_{start}_{start + DEPTH_BUCKET}/", mask & (depth >= start) & (depth < start + DEPTH_BUCKET))
    add("mismatch/first300/", mask & (depth < FIRST_TOKENS))
    counts = torch.tensor([int(count) for count in image_counts], dtype=torch.long)
    for n in sorted(set(counts.tolist())):
        add(f"mismatch/images_{n}/", mask & (counts == n).unsqueeze(1))
    return out


def apply_tis(
    advantages: torch.Tensor,
    sampler_shifted: torch.Tensor,
    trainer_shifted: torch.Tensor,
    loss_mask: torch.Tensor,
    cap: float,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Scale each selected token's advantage by ``min(pi_old / mu, cap)``.

    Returns the new advantages and ``correction/frac_capped``, the fraction of selected tokens
    whose ratio was above ``cap``.
    """
    if not cap > 0 or not math.isfinite(cap):
        raise ValueError(f"tis_cap must be a positive finite number, got {cap}")
    mask = loss_mask > 0
    ratio = torch.exp((trainer_shifted - sampler_shifted).to(torch.float64))
    weight = torch.where(mask, ratio.clamp(max=cap), torch.ones_like(ratio))
    selected = int(mask.sum())
    capped = int((mask & (ratio > cap)).sum())
    return (advantages.double() * weight).to(advantages.dtype), {
        "correction/frac_capped": capped / selected if selected else 0.0
    }


def apply_geo_mask(
    loss_mask: torch.Tensor,
    sampler_shifted: torch.Tensor,
    trainer_shifted: torch.Tensor,
    low: float,
    high: float,
    rows: int,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Zero the loss mask of each of the first ``rows`` rows whose geometric-mean ratio leaves ``[low, high]``.

    A row's geometric-mean ratio is ``exp(mean(pi - mu))`` over its selected tokens. Returns the new
    loss mask and ``correction/frac_masked``, the fraction of those rows (with any selected token)
    that were masked.
    """
    if not 0 < low <= 1 <= high:
        raise ValueError(f"geo_mask needs 0 < geo_mask_low <= 1 <= geo_mask_high, got [{low}, {high}]")
    mask = loss_mask > 0
    d = (trainer_shifted - sampler_shifted).to(torch.float64)
    out = loss_mask.clone()
    considered = masked = 0
    for row in range(rows):
        if not bool(mask[row].any()):
            continue
        considered += 1
        geo = math.exp(float(d[row][mask[row]].mean()))
        if geo < low or geo > high:
            out[row] = 0.0
            masked += 1
    return out, {"correction/frac_masked": masked / considered if considered else 0.0}
