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

"""Score a checkpoint on held-out decision rows by restricted-option log-probabilities; prints one JSON line of metrics.

Each option is sent to a sampling endpoint as its own sequence, prompt + key +
end-of-turn, with ``prompt_logprobs``. The option score is the summed
log-probability of the key and end-of-turn tokens, the prediction is the
highest-scoring key, and the option probabilities are the softmax of the
scores. Nothing is decoded, so the model can't answer outside the options.

``preds=`` re-reads a scores file instead of starting an endpoint, and
``baseline=`` adds a paired bootstrap interval against another run's scores.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import chz
from recipes.distillation.teacher import TEACHER_SCORING_PARAMS
from recipes.distillation.teacher import teacher_completion_logprobs
from recipes.inference.endpoint import inference_endpoint_body
from recipes.sft_quickstart.decision_model.metrics import decision_metrics
from recipes.sft_quickstart.decision_model.metrics import option_probs
from recipes.sft_quickstart.decision_model.metrics import prediction
from recipes.sft_quickstart.decision_model.metrics import paired_bootstrap
from recipes.sft_quickstart.decision_model.prepare import read_jsonl
from recipes.sft_quickstart.decision_model.prepare import write_jsonl
from recipes.sft_quickstart.decision_model.task import key_items
from recipes.utils import build_renderer
from recipes.utils import generate_results
from recipes.utils import make_client
from recipes.utils import running_job

logger = logging.getLogger(__name__)


@chz.chz
class Config:
    # Legacy JSON connection file. Omit it to use `connection` or the default profile.
    config: str | None = None
    # Snowflake connection profile name (connections.toml). Use config or connection, not both.
    connection: str | None = None
    # Attach to a running inference endpoint instead of starting one.
    job_id: str | None = None
    keep_job: bool | None = None

    # The endpoint, as for recipes.inference.generate. train.py prints these for its checkpoint.
    model: str = "Qwen/Qwen3.5-4B"
    context: str = "standard"
    hardware: str = "h200"
    lora: bool = False
    job_config: str | None = None
    max_seq_len: int | None = None
    source_job_id: str | None = None
    checkpoint_id: str | None = None
    debug_image_tag: str | None = None
    # Must match the training run.
    enable_thinking: bool = False
    renderer_name: str | None = None

    # Held-out rows from prepare.py (val.jsonl, or a test file prepared with val_fraction=1).
    rows: str | None = None
    # Where to write per-row scores: {id, group, gold, keys, logprobs, probs, pred}.
    out: str | None = None
    # Score an existing scores file instead of starting an endpoint.
    preds: str | None = None
    # Another run's scores file on the same rows: adds a paired bootstrap interval of the difference.
    baseline: str | None = None
    bootstrap_metric: str = "accuracy"
    n_boot: int = 2000
    max_prompts_per_request: int | None = 256


def option_sequences(rows: list[dict[str, Any]], renderer: Any, tokenizer: Any) -> list[tuple[int, str, list[int], int]]:
    """``(row index, key, prompt + key + end ids, key start)`` for every option of every row."""
    sequences = []
    for index, row in enumerate(rows):
        for key, (ids, start) in zip(row["keys"], key_items(row["messages"], row["keys"], renderer, tokenizer)):
            sequences.append((index, key, ids, start))
    return sequences


def scored_rows(rows: list[dict[str, Any]], sequences: list[tuple[int, str, list[int], int]], results: list[dict]) -> list[dict[str, Any]]:
    """Per-row option scores from the endpoint's ``prompt_logprobs``."""
    logprobs: list[dict[str, float]] = [{} for _ in rows]
    for (index, key, ids, start), result in zip(sequences, results):
        logprobs[index][key] = sum(teacher_completion_logprobs(result, ids, start, where=f"row {index} key {key!r}"))
    out = []
    for row, scores in zip(rows, logprobs):
        record = {"id": row["id"], "group": row.get("group"), "gold": row["gold"], "keys": row["keys"], "logprobs": scores}
        record.update(probs=option_probs(scores), pred=prediction(record))
        out.append(record)
    return out


def score_on_endpoint(config: Config) -> list[dict[str, Any]]:
    if not config.rows:
        raise ValueError("pass rows=PATH (held-out rows from prepare.py), or preds=PATH to re-score a scores file")
    rows = read_jsonl(config.rows)
    body, _ = inference_endpoint_body(
        model=config.model, context=config.context, hardware=config.hardware, lora=config.lora,
        job_config=config.job_config, max_seq_len=config.max_seq_len, source_job_id=config.source_job_id,
        checkpoint_id=config.checkpoint_id, debug_image_tag=config.debug_image_tag,
    )
    (sampling,) = [sub for sub in body["sub_job_configs"] if sub["job_type"] == "sampling"]
    tokenizer, renderer, _ = build_renderer(
        sampling["model_name"], renderer_name=config.renderer_name, enable_thinking=config.enable_thinking
    )
    sequences = option_sequences(rows, renderer, tokenizer)
    logger.info("%d rows, %d option sequences", len(rows), len(sequences))
    client = make_client(config.config, config.connection)
    with running_job(client, body, job_id=config.job_id, keep_job=config.keep_job) as job_id:
        results = generate_results(
            client, job_id, [ids for _, _, ids, _ in sequences], TEACHER_SCORING_PARAMS, config.max_prompts_per_request
        )
    return scored_rows(rows, sequences, results)


def main(config: Config) -> dict[str, Any]:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    if config.preds:
        records = read_jsonl(config.preds)
    else:
        records = score_on_endpoint(config)
        if config.out:
            Path(config.out).expanduser().parent.mkdir(parents=True, exist_ok=True)
            write_jsonl(Path(config.out).expanduser(), records)
            logger.info("Wrote %d scored rows to %s", len(records), config.out)
    report: dict[str, Any] = decision_metrics(records)
    if config.baseline:
        report["vs_baseline"] = paired_bootstrap(
            records, read_jsonl(config.baseline), metric=config.bootstrap_metric, n_boot=config.n_boot
        )
    logger.info("%s", json.dumps(report))
    return report


if __name__ == "__main__":
    chz.nested_entrypoint(main)
