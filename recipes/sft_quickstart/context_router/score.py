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

"""Score `recipes.inference.generate` completions against router labels; prints one JSON line of metrics."""

from __future__ import annotations

import json
import logging
from pathlib import Path

import chz
from recipes.sft_quickstart.context_router.task import score

logger = logging.getLogger(__name__)


@chz.chz
class Config:
    # The router JSONL the prompts came from; each row's last message is the YES or NO label.
    labels: str
    # The `out=` file of recipes.inference.generate, in the same row order.
    completions: str


def main(config: Config) -> dict[str, float]:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    golds = [
        json.loads(line)["messages"][-1]["content"].strip()
        for line in Path(config.labels).expanduser().read_text().splitlines()
        if line.strip()
    ]
    completions = [
        json.loads(line)["completion"]
        for line in Path(config.completions).expanduser().read_text().splitlines()
        if line.strip()
    ]
    metrics = score(golds, completions)
    logger.info("%s", json.dumps(metrics))
    return metrics


if __name__ == "__main__":
    chz.nested_entrypoint(main)
