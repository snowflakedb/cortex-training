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

"""Context router SFT: train a one-word YES/NO topic-switch classifier on rows from `prepare.py`."""

from typing import Any

import chz
from recipes.sft_quickstart.conversational.task import ConversationalTask
from recipes.sft_quickstart.runner import train
from tinker_cookbook import renderers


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
    model: str = "Qwen/Qwen3.5-9B"
    context: str = "standard"
    hardware: str = "h200"
    lora: bool = True
    job_config: str | None = None
    # The router trains LoRA at the catalog's LoRA learning rate, on a larger batch than the catalog
    # default and a context long enough for long conversations; None keeps the job's value.
    lr: float | None = 1e-04
    train_batch_size: int | None = 32
    max_seq_len: int | None = 32768

    # The JSONL `prepare.py` writes (or any rows in the same format).
    dataset: str = ""
    dataset_split: str = "train"
    train_on_what: renderers.TrainOnWhat = renderers.TrainOnWhat.ALL_ASSISTANT_MESSAGES
    pad_to_max_length: bool = False
    # About one epoch of 4,200 rows at batch 32.
    max_steps: int = 132

    debug_image_tag: str | None = None
    enable_thinking: bool = False
    renderer_name: str | None = None

    log_path: str = "/tmp/cortex-training-recipes/context-router"
    wandb_project: str | None = None
    wandb_name: str | None = None
    sf_tracking: bool = False


def main(config: Config) -> dict[str, Any]:
    if not config.dataset:
        raise ValueError("pass dataset=PATH to the router JSONL written by recipes.sft_quickstart.context_router.prepare")
    task = ConversationalTask(
        dataset=config.dataset,
        dataset_split=config.dataset_split,
        train_on_what=config.train_on_what,
        name="context_router",
    )
    return train(config, task)


if __name__ == "__main__":
    chz.nested_entrypoint(main)
