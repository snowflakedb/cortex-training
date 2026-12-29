# Copyright 2025 Snowflake Inc.
# SPDX-License-Identifier: Apache-2.0

"""Open-loop held-out action error for pi0.5 on FineART: the formula is in this folder's README, "Held-out evaluation"."""

from __future__ import annotations

import numpy as np

EPS = 1e-8  # same guard as LeRobot's QUANTILES normalizer when q99 == q01


def quantile_normalize(x: np.ndarray, q01: np.ndarray, q99: np.ndarray) -> np.ndarray:
    """LeRobot QUANTILES mode: 2 * (x - q01) / (q99 - q01) - 1, no clipping."""
    denom = q99 - q01
    denom = np.where(denom == 0, EPS, denom)
    return 2.0 * (x - q01) / denom - 1.0


def heldout_error(pred, target, is_pad, q01, q99) -> dict:
    """Mean L1 and L2 action error per action dim over the valid steps of predicted chunks.

    pred, target: [..., H, D'] actions in the dataset's (unnormalized, absolute) action space; only the first
        D = len(q01) dims are scored, so pi0.5's 32-dim padded output can be passed as is.
    is_pad: [..., H] bool, True where the target step lies past the episode end (LeRobot `action_is_pad`).
    q01, q99: [D] action quantiles from meta/stats.json.

    Returns l1_per_dim [D], l2_per_dim [D] (root mean squared error), l1 and l2 (means over dims) and
    n_steps (valid steps scored). Raises ValueError when there is nothing valid to score.
    """
    q01 = np.asarray(q01, dtype=np.float64)
    q99 = np.asarray(q99, dtype=np.float64)
    if q01.ndim != 1 or q01.shape != q99.shape:
        raise ValueError(f"q01/q99 must be 1-D and equal shape, got {q01.shape} and {q99.shape}")
    d = q01.shape[0]
    pred = np.asarray(pred, dtype=np.float64)
    target = np.asarray(target, dtype=np.float64)
    is_pad = np.asarray(is_pad, dtype=bool)
    if pred.shape[:-1] != target.shape[:-1] or pred.shape[-1] < d or target.shape[-1] < d:
        raise ValueError(f"pred {pred.shape} and target {target.shape} must share [..., H] and have >= {d} dims")
    if is_pad.shape != pred.shape[:-1]:
        raise ValueError(f"is_pad {is_pad.shape} must equal pred.shape[:-1] {pred.shape[:-1]}")
    diff = quantile_normalize(pred[..., :d], q01, q99) - quantile_normalize(target[..., :d], q01, q99)
    if not np.all(np.isfinite(diff[~is_pad])):
        raise ValueError("non-finite prediction or target on a valid step")
    valid = (~is_pad)[..., None].astype(np.float64)
    n = valid.sum()
    if n == 0:
        raise ValueError("every step is padding; nothing to score")
    diff = np.where(valid > 0, diff, 0.0)
    axes = tuple(range(diff.ndim - 1))
    l1 = (np.abs(diff) * valid).sum(axis=axes) / n
    l2 = np.sqrt((diff**2 * valid).sum(axis=axes) / n)
    return {"l1_per_dim": l1, "l2_per_dim": l2, "l1": float(l1.mean()), "l2": float(l2.mean()), "n_steps": int(n)}
