"""Turn a multi-turn tool trajectory into training rows (the prefix merge rule).

A :class:`Turn` is one sampled step: ``observation`` is the sampler's ``prompt_token_ids`` for that step (placeholders
expanded), ``action`` the sampled tokens, and ``images`` every image in that observation, in placeholder order.

Turn ``t+1`` merges into the row of turn ``t`` when that row's tokens (previous observation plus action) are an exact
token prefix of turn ``t+1``'s observation and the row's images are a prefix of turn ``t+1``'s images. Otherwise a new
row starts (the fallback). Dropping old images from the context (``drop_images_older_than``) removes their placeholder
tokens, so the prefix breaks and the fallback is taken; a row is never stitched together from contexts that differ.
"""

from __future__ import annotations

import logging
from collections.abc import Mapping, MutableMapping, Sequence
from dataclasses import dataclass, field

logger = logging.getLogger(__name__)

ROWS_MERGED = "cad/rows_merged"
ROWS_NEW_FALLBACK = "cad/rows_new_fallback"


@dataclass(frozen=True)
class Turn:
    """One sampled step of a tool trajectory."""

    observation: tuple[int, ...]
    action: tuple[int, ...]
    images: tuple[bytes, ...] = ()
    # The sampler's logprob of each action token, when the run requested them.
    logprobs: tuple[float, ...] | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "observation", tuple(int(t) for t in self.observation))
        object.__setattr__(self, "action", tuple(int(t) for t in self.action))
        object.__setattr__(self, "images", tuple(self.images))
        if not self.observation:
            raise ValueError("a turn needs a non-empty observation")
        if not self.action:
            raise ValueError("a turn needs a non-empty action")
        if self.logprobs is not None:
            object.__setattr__(self, "logprobs", tuple(float(value) for value in self.logprobs))
            if len(self.logprobs) != len(self.action):
                raise ValueError(f"{len(self.logprobs)} logprobs for {len(self.action)} action tokens")


@dataclass
class Row:
    """A training row: tokens, a loss mask (1 on action tokens, 0 on observation tokens) and its images in order."""

    tokens: list[int] = field(default_factory=list)
    loss_mask: list[int] = field(default_factory=list)
    images: list[bytes] = field(default_factory=list)
    # The sampler's logprob at each action token and 0.0 elsewhere, when every turn in the row carries them.
    logprobs: list[float] | None = None


def _starts_with(seq: Sequence, prefix: Sequence) -> bool:
    return len(seq) >= len(prefix) and tuple(seq[: len(prefix)]) == tuple(prefix)


def as_turn(turn: Turn | Mapping) -> Turn:
    """A :class:`Turn`, from a ``Turn`` or a mapping with ``observation``, ``action`` and ``images``."""
    if isinstance(turn, Turn):
        return turn
    return Turn(
        observation=turn["observation"],
        action=turn["action"],
        images=tuple(turn.get("images") or ()),
        logprobs=turn.get("logprobs"),
    )


def trajectory_to_rows(
    turns: Sequence[Turn | Mapping],
    *,
    drop_images_older_than: int | None = None,
    metrics: MutableMapping[str, float] | None = None,
) -> list[Row]:
    """The rows a trajectory trains on, merging turns whose context is an exact prefix of the next.

    Args:
        turns: The trajectory's turns, in order: :class:`Turn` or mappings with ``observation``, ``action``
            and ``images``.
        drop_images_older_than: The ``drop_images_older_than`` the trajectory was sampled with. With it set, a
            turn whose images are not a continuation of the row's (images were dropped) always starts a new row,
            even if its tokens happen to line up.
        metrics: When given, ``cad/rows_merged`` (rows holding more than one turn) and ``cad/rows_new_fallback``
            (turns that started a new row because the prefix rule failed) are added to it.

    Returns:
        The rows, in turn order.

    Raises:
        ValueError: ``drop_images_older_than`` is not a positive integer.
    """
    if drop_images_older_than is not None and drop_images_older_than < 1:
        raise ValueError(f"drop_images_older_than must be a positive integer or None, got {drop_images_older_than}")
    rows: list[Row] = []
    turns_per_row: list[int] = []
    fallback = 0
    for index, turn in enumerate(turns):
        turn = as_turn(turn)
        row = rows[-1] if rows else None
        if row is not None and _starts_with(turn.observation, row.tokens) and _starts_with(turn.images, row.images):
            new_obs = turn.observation[len(row.tokens):]
            row.tokens.extend(new_obs)
            row.loss_mask.extend([0] * len(new_obs))
            row.images.extend(turn.images[len(row.images):])
            if row.logprobs is not None:
                row.logprobs.extend([0.0] * len(new_obs))
            turns_per_row[-1] += 1
        else:
            if row is not None:
                fallback += 1
                logger.info(
                    "turn %d does not extend the previous row's context%s; starting a new row",
                    index,
                    " (old images dropped)" if drop_images_older_than is not None else "",
                )
            row = Row(
                tokens=list(turn.observation),
                loss_mask=[0] * len(turn.observation),
                images=list(turn.images),
                logprobs=[0.0] * len(turn.observation),
            )
            rows.append(row)
            turns_per_row.append(1)
        row.tokens.extend(turn.action)
        row.loss_mask.extend([1] * len(turn.action))
        if row.logprobs is not None:
            row.logprobs = None if turn.logprobs is None else row.logprobs + list(turn.logprobs)
    merged = sum(1 for count in turns_per_row if count > 1)
    if metrics is not None:
        metrics[ROWS_MERGED] = metrics.get(ROWS_MERGED, 0) + merged
        metrics[ROWS_NEW_FALLBACK] = metrics.get(ROWS_NEW_FALLBACK, 0) + fallback
    logger.debug("%s=%d %s=%d", ROWS_MERGED, merged, ROWS_NEW_FALLBACK, fallback)
    return rows


def count_placeholders(tokens: Sequence[int], placeholder_token_id: int) -> int:
    """How many images a token sequence holds: the number of runs of ``placeholder_token_id``."""
    runs = 0
    previous = None
    for token in tokens:
        if token == placeholder_token_id and previous != placeholder_token_id:
            runs += 1
        previous = token
    return runs
