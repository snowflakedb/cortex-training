"""The Cosmos3-Nano loop on image and video rows: expand, train, save, and sample with the trained weights.

One job holds a training and a sampling sub-job (the catalog's training-LoRA and inference-LoRA files, or its
full-parameter files for a full run, whose steps are the same). For each row the sampling sub-job expands the
prompt's image or video into the model's media tokens, the training sub-job trains on those tokens and the same
encoded bytes, processed with the sampling sub-job's media settings, and the answer's loss is logged. The adapter
(or the full model) is then saved as a checkpoint, synced to the sampling sub-job, and an inference job started
from the checkpoint answers a held-back row.
"""

from __future__ import annotations

import logging
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from recipes.cosmos3_lora.media import MediaRow, chunked_prompt, media_processing, training_batch

logger = logging.getLogger(__name__)

# Qwen3-VL chat framing around one image or video. The media chunk sits between the vision start and end tokens.
USER_PREFIX = "<|im_start|>user\n<|vision_start|>"
USER_SUFFIX = "<|vision_end|>{question}<|im_end|>\n<|im_start|>assistant\n"
ANSWER_SUFFIX = "<|im_end|>\n"

SFT_PROCESSING = {"loss_fn": "causal_cross_entropy", "post": ["compute_logprobs"], "config": {}}


@dataclass(frozen=True)
class Tokens:
    """The tokenizer pieces the loop needs: ``encode`` (text to ids, no special-token handling) and ids."""

    encode: Callable[[str], list[int]]
    placeholder_ids: Mapping[str, int]
    pad_token_id: int


def media_prompt(row: MediaRow, tokens: Tokens) -> dict[str, Any]:
    """``row`` as a chunked user turn ending where the assistant's answer starts."""
    return chunked_prompt(
        tokens.encode(USER_PREFIX), row.kind, row.media, tokens.encode(USER_SUFFIX.format(question=row.question))
    )


def sampling_sub_job_id(job_id: str) -> str:
    return f"{job_id}:sampling:0"


def expand_prompts(client: Any, job_id: str, rows: Sequence[MediaRow], tokens: Tokens) -> list[list[int]]:
    """Each row's prompt as the sampling sub-job expands it: its ``prompt_token_ids``, media tokens included."""
    request_id = client.generate(
        job_id,
        [media_prompt(row, tokens) for row in rows],
        {"max_tokens": 1, "temperature": 0.0},
        sub_job_id=sampling_sub_job_id(job_id),
    )
    results = client.poll_request(job_id, request_id)["results"]
    if len(results) != len(rows):
        raise RuntimeError(f"sent {len(rows)} prompts, got {len(results)} results")
    expanded = []
    for index, result in enumerate(results):
        ids = result.get("prompt_token_ids")
        if not ids:
            raise RuntimeError(f"result {index} has no prompt_token_ids: the sampler did not take its media")
        expanded.append([int(token) for token in ids])
    return expanded


def train_steps(
    client: Any,
    job_id: str,
    job: Mapping[str, Any],
    rows: Sequence[MediaRow],
    tokens: Tokens,
    *,
    batch_size: int,
    steps: int,
    learning_rate: float | None = None,
    log: Callable[[dict[str, Any], int], None] | None = None,
) -> list[float]:
    """``steps`` training steps over ``rows``, ``batch_size`` rows a step (cycling); returns each step's loss."""
    from recipes.utils import forward_backward_step

    if not rows:
        raise ValueError("no rows to train on")
    settings = media_processing(job)
    logger.info("Training media settings, copied from the sampling sub-job: %s", settings or "processor defaults")
    expanded = expand_prompts(client, job_id, rows, tokens)
    answers = [tokens.encode(row.answer + ANSWER_SUFFIX) for row in rows]
    losses = []
    for step in range(steps):
        picked = [(step * batch_size + offset) % len(rows) for offset in range(batch_size)]
        kwargs, loss_mask = training_batch(
            [rows[i] for i in picked],
            [expanded[i] for i in picked],
            [answers[i] for i in picked],
            tokens.placeholder_ids,
            tokens.pad_token_id,
        )
        result, step_result = forward_backward_step(
            client,
            job_id,
            kwargs,
            context={"input_ids": kwargs["input_ids"], "loss_mask": loss_mask},
            learning_rate=learning_rate,
            processing=SFT_PROCESSING,
            media_processing=settings,
        )
        loss = float(result["avg_loss"])
        losses.append(loss)
        kinds = sorted({rows[i].kind for i in picked})
        logger.info("step %d: train_nll=%.4f rows=%s kinds=%s", step, loss, picked, kinds)
        if log is not None:
            log({"train_nll": loss, "global_steps": step_result.get("global_steps", step + 1)}, step)
    return losses


def sample(client: Any, job_id: str, row: MediaRow, tokens: Tokens, *, max_tokens: int = 64) -> str:
    """The sampling sub-job's greedy answer to ``row``."""
    request_id = client.generate(
        job_id,
        [media_prompt(row, tokens)],
        {"max_tokens": max_tokens, "temperature": 0.0},
        sub_job_id=sampling_sub_job_id(job_id),
    )
    results = client.poll_request(job_id, request_id)["results"]
    return str(results[0].get("text") or "")
