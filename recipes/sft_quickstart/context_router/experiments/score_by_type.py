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

"""Score completions on TACO router rows: overall metrics plus accuracy per decision type.

  python -m recipes.sft_quickstart.context_router.experiments.score_by_type ROWS.jsonl COMPLETIONS.jsonl [...]

Decision types come from the row metadata `prepare.py` writes: the switch kind (`same_goal_new_entity`,
`same_entity_new_goal`, `plain`) for NO rows, and hard versus ordinary continuation for YES rows.
"""

from __future__ import annotations

import collections
import json
import sys

from recipes.sft_quickstart.context_router.task import decision_type
from recipes.sft_quickstart.context_router.task import parse_label
from recipes.sft_quickstart.context_router.task import score


def main() -> None:
    rows = [json.loads(line) for line in open(sys.argv[1]) if line.strip()]
    golds = [row["messages"][-1]["content"] for row in rows]
    for path in sys.argv[2:]:
        completions = [json.loads(line)["completion"] for line in open(path) if line.strip()]
        metrics = score(golds, completions)
        hits, totals = collections.Counter(), collections.Counter()
        for row, gold, text in zip(rows, golds, completions):
            totals[decision_type(row)] += 1
            hits[decision_type(row)] += parse_label(text) == gold
        by_kind = {name: round(hits[name] / totals[name], 4) for name in sorted(totals)}
        print(json.dumps({"run": path, **{k: round(v, 4) for k, v in metrics.items()}, "by_kind": by_kind}))


if __name__ == "__main__":
    main()
