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

"""Keep router rows whose prompt fits the context under every sweep tokenizer; optionally shuffle; print stats.

  python -m recipes.sft_quickstart.context_router.experiments.prep_rows IN.jsonl OUT.jsonl [--shuffle]

Characters ÷ 4 undercounts code-heavy text, and the label is the row's last token, so an
over-long row would either fail `generate` outright or train on a truncated prompt with no label.
"""

from __future__ import annotations

import collections
import json
import math
import random
import sys

from transformers import AutoTokenizer

from recipes.sft_quickstart.context_router.task import decision_type

TOKENIZERS = ["Qwen/Qwen3-4B-Instruct-2507", "Qwen/Qwen3-8B", "Qwen/Qwen3.5-9B", "Qwen/Qwen3-30B-A3B"]
LIMIT = 32768 - 64  # room for the generated label and end-of-turn token
BATCH = 32


def main() -> None:
    src, dst = sys.argv[1], sys.argv[2]
    tokenizers = [AutoTokenizer.from_pretrained(name) for name in TOKENIZERS]
    rows = [json.loads(line) for line in open(src) if line.strip()]

    def fits(row: dict) -> bool:
        prompt = row["messages"][:-1]
        return all(
            len(tok.encode(tok.apply_chat_template(prompt, tokenize=False, add_generation_prompt=True))) <= LIMIT
            for tok in tokenizers
        )

    kept = [row for row in rows if fits(row)]
    if "--shuffle" in sys.argv:
        random.Random(0).shuffle(kept)
    with open(dst, "w") as handle:
        handle.writelines(json.dumps(row) + "\n" for row in kept)
    print(json.dumps({
        "rows_in": len(rows),
        "rows_kept": len(kept),
        "labels": collections.Counter(row["messages"][-1]["content"] for row in kept),
        "kinds": collections.Counter(decision_type(row) for row in kept),
        "steps_per_epoch": math.ceil(len(kept) / BATCH),
    }))


if __name__ == "__main__":
    main()
