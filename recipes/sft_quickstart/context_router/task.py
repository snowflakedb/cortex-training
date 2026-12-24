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

"""Context router rows and scoring: decide whether a new question continues the conversation (YES) or breaks to a new topic (NO).

The prompt and the numbered Question/Answer format match the router in
Snowflake-AI-Research/SessionBreak (Apache-2.0), so a checkpoint trained here
can serve as that router. Rows come from TACO packets, which carry the user
turns and a topic index per turn but no assistant replies.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from typing import Any

ROUTER_SYSTEM_PROMPT = """You are given a multi-turn conversation between a user and a coding/analysis assistant, written as numbered Questions (from the user) and Answers (from the assistant). The LAST line is a new Question with no answer yet.

Decide whether the LAST question is RELATED to any of the previous turns in the same conversation.
- YES: it is a follow-up that depends on, refers to, or continues the earlier context (e.g. references like "it"/"that"/"the error above", asks to modify/continue/explain prior work, or is clearly the same task or topic as an earlier turn).
- NO: it starts a completely new, self-contained topic that does not depend on anything earlier.

Answer with a single word: YES or NO."""


def build_qa_text(questions: Sequence[str], answers: Sequence[str]) -> str:
    """Numbered Question/Answer lines; ``questions[-1]`` is the new question, with no answer yet."""
    lines = []
    for index, question in enumerate(questions):
        lines.append(f"Question {index + 1}: {question}")
        if index < len(answers):
            lines.append(f"Answer {index + 1}: {answers[index]}")
    lines.append("")
    lines.append("Does the last question have relation to any of the previous turns?")
    return "\n".join(lines)


def turn_labels(turns: Sequence[dict[str, Any]]) -> list[str]:
    """NO when a turn opens a topic no earlier turn had, else YES. The first turn is always NO."""
    seen: set[int] = set()
    labels = []
    for turn in turns:
        labels.append("YES" if turn["topic"] in seen else "NO")
        seen.add(turn["topic"])
    return labels


def topic_documents(packet: dict[str, Any], topic: int, limit: int) -> str:
    """The first ``limit`` non-distractor documents of a topic, as the answer model's retrieved context."""
    docs = [doc for doc in packet["docs"] if doc["topic"] == topic and not doc["distractor"]][:limit]
    return "\n\n".join(f"[{doc['doc_id']}] {doc['title']}\n{doc['text']}" for doc in docs) or "(no documents found)"


def packet_rows(packet: dict[str, Any], answers: Sequence[str]) -> list[dict[str, Any]]:
    """One router row per turn after the first; ``answers[k]`` answers turn ``k``."""
    questions = [turn["user"] for turn in packet["turns"]]
    if len(answers) < len(questions) - 1:
        raise ValueError(f"{packet['id']}: {len(answers)} answers for {len(questions)} turns")
    rows = []
    for k, label in enumerate(turn_labels(packet["turns"])):
        if k == 0:
            continue
        turn = packet["turns"][k]
        rows.append(
            {
                "id": f"{packet['id']}#t{k + 1}",
                # Not read by training; kept so results can be broken down by decision type.
                "boundary": turn.get("boundary"),
                "hard_continuation": bool(turn.get("hard_continuation")),
                "messages": [
                    {"role": "system", "content": ROUTER_SYSTEM_PROMPT},
                    {"role": "user", "content": build_qa_text(questions[: k + 1], answers[:k])},
                    {"role": "assistant", "content": label},
                ],
            }
        )
    return rows


def decision_type(row: dict[str, Any]) -> str:
    """``switch:<boundary>`` for a NO row, ``cont:hard`` or ``cont:plain`` for a YES row."""
    if row["messages"][-1]["content"] == "NO":
        return f"switch:{row.get('boundary') or 'unknown'}"
    return "cont:hard" if row.get("hard_continuation") else "cont:plain"


def parse_label(text: str) -> str | None:
    match = re.search(r"\b(YES|NO)\b", text.upper())
    return match.group(1) if match else None


def score(golds: Sequence[str], completions: Sequence[str]) -> dict[str, float]:
    """Hard-label metrics with NO (a topic switch) as the positive class."""
    if len(golds) != len(completions):
        raise ValueError(f"{len(completions)} completions for {len(golds)} labels")
    preds = [parse_label(text) for text in completions]
    pairs = list(zip(golds, preds))
    tp = sum(gold == "NO" and pred == "NO" for gold, pred in pairs)
    fn = sum(gold == "NO" and pred != "NO" for gold, pred in pairs)
    fp = sum(gold == "YES" and pred == "NO" for gold, pred in pairs)
    n_yes = sum(gold == "YES" for gold in golds)
    recall = tp / (tp + fn) if tp + fn else 0.0
    precision = tp / (tp + fp) if tp + fp else 0.0
    return {
        "n": len(golds),
        "recall_no": recall,
        "precision_no": precision,
        "f1_no": 2 * precision * recall / (precision + recall) if precision + recall else 0.0,
        "false_alarm_rate": fp / n_yes if n_yes else 0.0,
        "accuracy": sum(gold == pred for gold, pred in pairs) / len(golds) if golds else 0.0,
        "always_yes_accuracy": n_yes / len(golds) if golds else 0.0,
        "unparsed_rate": sum(pred is None for pred in preds) / len(preds) if preds else 0.0,
    }
