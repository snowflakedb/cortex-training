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

"""Score `recipes.inference.generate` completions against classifier labels; logs one JSON line of metrics."""

from __future__ import annotations

import json
import logging
from pathlib import Path

import chz
from recipes.sft_quickstart.classifier.task import classification_metrics
from recipes.sft_quickstart.classifier.task import gold_label
from recipes.sft_quickstart.classifier.task import parse_labels
from recipes.sft_quickstart.classifier.task import parse_prediction

logger = logging.getLogger(__name__)


@chz.chz
class Config:
    # The labeled rows the prompts came from; each row's last message is its label.
    labels_file: str
    # The `out=` file of recipes.inference.generate, in the same row order.
    completions: str
    labels: str = "YES,NO"


def main(config: Config) -> dict:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    labels = parse_labels(config.labels)
    lines = Path(config.labels_file).expanduser().read_text().splitlines()
    golds = [gold_label(json.loads(line), labels) for line in lines if line.strip()]
    completions = [
        json.loads(line)["completion"]
        for line in Path(config.completions).expanduser().read_text().splitlines()
        if line.strip()
    ]
    metrics = classification_metrics(golds, [parse_prediction(text, labels) for text in completions], labels)
    logger.info("%s", json.dumps(metrics))
    return metrics


if __name__ == "__main__":
    chz.nested_entrypoint(main)
