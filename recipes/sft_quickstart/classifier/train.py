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

"""Label-token classifier SFT with hard or soft labels, the loss computed in this process."""

import logging
import time
from functools import partial
from typing import Any

import chz
from recipes.logging import setup_logging
from recipes.sft_quickstart.classifier.task import build_items
from recipes.sft_quickstart.classifier.task import hard_loss
from recipes.sft_quickstart.classifier.task import parse_labels
from recipes.sft_quickstart.classifier.task import soft_loss
from recipes.sft_quickstart.conversational.task import ConversationalTask
from recipes.sft_quickstart.runner import job_body
from recipes.sft_quickstart.runner import lr_multiplier
from recipes.utils import build_renderer
from recipes.utils import example_connection_args
from recipes.utils import inference_job_args
from recipes.utils import log_saved_checkpoints
from recipes.utils import make_client
from recipes.utils import optimizer_step
from recipes.utils import running_job
from recipes.utils import save_example_checkpoints
from recipes.utils import sequence_from_conversation
from tinker_cookbook import renderers

logger = logging.getLogger(__name__)


@chz.chz
class Config:
    # Legacy JSON connection file. Omit it to use `connection` or the default profile.
    config: str | None = None
    # Snowflake connection profile name (connections.toml). Use config or connection, not both.
    connection: str | None = None
    job_id: str | None = None
    # Seconds to wait for the job to start running; None keeps the client default (1800).
    poll_timeout: float | None = None

    # The job comes from model-catalog/models/; job_config= replaces it with a file.
    model: str = "Qwen/Qwen3-8B"
    context: str = "standard"
    hardware: str = "h200"
    lora: bool = True
    job_config: str | None = None
    # None keeps the job's value.
    lr: float | None = None
    train_batch_size: int | None = None
    max_seq_len: int | None = None

    # A local .jsonl/.json file, or a Hugging Face dataset, with a `messages` chat per row whose last
    # message is the assistant's label; soft mode also reads an optional `label_probs` mapping per row.
    dataset: str = ""
    dataset_split: str = "train"
    # Comma-separated label strings, exactly as the assistant writes them.
    labels: str = "YES,NO"
    # hard: SFT on the gold label. soft: match each row's label_probs (or a smoothed one-hot) over all labels.
    label_mode: str = "hard"
    label_smoothing: float = 0.0
    # Soft mode only: vocab (full-vocabulary label probabilities) or labels (a softmax over the labels).
    normalize: str = "vocab"
    max_steps: int = 100

    debug_image_tag: str | None = None
    enable_thinking: bool = False
    renderer_name: str | None = None

    log_path: str = "/tmp/cortex-training-recipes/classifier"
    wandb_project: str | None = None
    wandb_name: str | None = None
    sf_tracking: bool = False


def main(config: Config) -> dict[str, Any]:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    if not config.dataset:
        raise ValueError("pass dataset=PATH (rows with a `messages` chat ending in the assistant's label)")
    labels = parse_labels(config.labels)
    loss_fn = hard_loss if config.label_mode == "hard" else soft_loss(config.normalize)

    body = job_body(config)
    (training_sub,) = [sub for sub in body["sub_job_configs"] if sub["job_type"] == "training"]
    training = training_sub["training_config"]
    batch_size = int(training["train_batch_size"])
    max_seq_len = int(training["max_seq_len"])
    learning_rate = float(training["optimizer"]["lr"])

    _, renderer, _ = build_renderer(
        training_sub["model_name"], renderer_name=config.renderer_name, enable_thinking=config.enable_thinking
    )
    to_sequence = partial(
        sequence_from_conversation,
        renderer=renderer,
        train_on_what=renderers.TrainOnWhat.LAST_ASSISTANT_MESSAGE,
        max_seq_len=max_seq_len,
    )
    task = ConversationalTask(
        dataset=config.dataset,
        dataset_split=config.dataset_split,
        train_on_what=renderers.TrainOnWhat.LAST_ASSISTANT_MESSAGE,
        name="classifier",
    )
    dataset = task.load_dataset(n_train=config.max_steps * batch_size)
    total_steps = min(len(dataset) // batch_size, config.max_steps)
    logger.info(
        "Training %d steps on labels %s, label_mode=%s%s",
        total_steps,
        list(labels),
        config.label_mode,
        f", normalize={config.normalize}, label_smoothing={config.label_smoothing}" if config.label_mode == "soft" else "",
    )

    overrides = {} if config.poll_timeout is None else {"poll_timeout": config.poll_timeout}
    client = make_client(config.config, config.connection, **overrides)
    with running_job(client, body, job_id=config.job_id) as job_id:
        ml_logger = setup_logging(config, client=client, job_id=job_id)
        for step in range(total_steps):
            start_time = time.time()
            rows = dataset.select(range(step * batch_size, (step + 1) * batch_size))
            data = [
                item
                for index, row in enumerate(rows)
                for item in build_items(
                    row,
                    index,
                    labels=labels,
                    label_mode=config.label_mode,
                    label_smoothing=config.label_smoothing,
                    to_sequence=to_sequence,
                )
            ]
            result = client.forward_backward_custom(job_id, data, loss_fn)
            step_result = optimizer_step(client, job_id, learning_rate=learning_rate * lr_multiplier(step, total_steps))

            metrics = {**result["metrics"], **(step_result.get("metrics") or {})}
            metrics.update(train_loss=result["loss"], time_total=time.time() - start_time)
            ml_logger.log_metrics(metrics=metrics, step=step)

        saved = save_example_checkpoints(client, job_id)
        log_saved_checkpoints(
            connection_args=example_connection_args(config.config, config.connection),
            job_id=job_id,
            saved=saved,
            sampling_command="sample",
            job_args=inference_job_args(body, context=config.context if config.job_config is None else None),
            sample_prompt=None,
            temperature=None,
        )

    ml_logger.close()
    logger.info("Training completed")
    return {"job_id": job_id, "checkpoint_id": saved["weights-only"].get("checkpoint_id")}


if __name__ == "__main__":
    chz.nested_entrypoint(main)
