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

"""Turn TACO packets into context router SFT rows, writing each assistant reply with Snowflake Cortex COMPLETE.

TACO packets carry the user turns but no replies. Each reply is generated from
the question, the previous ``answer_context`` turns, and the topic's documents,
so the router sees answers like a retrieval assistant's. Packets already in
``out`` are skipped, so rerunning the command retries only the ones that failed.
"""

from __future__ import annotations

import json
import logging
import threading
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import chz
from recipes.sft_quickstart.context_router.task import packet_rows
from recipes.sft_quickstart.context_router.task import topic_documents

logger = logging.getLogger(__name__)

ANSWER_SYSTEM = (
    "You are a helpful coding and analysis assistant with search access to the user's workspace. "
    "Answer the user's latest message concisely, grounded in the retrieved documents below.\n\n{docs}"
)
COMPLETE_SQL = "SELECT SNOWFLAKE.CORTEX.COMPLETE(%s, PARSE_JSON(%s), PARSE_JSON(%s))"


@chz.chz
class Config:
    # A directory of TACO packet .json files (for example the output of SessionBreak's `taco.generate`).
    packets: str
    out: str
    # Snowflake connection profile name (connections.toml) used for Cortex COMPLETE.
    connection: str | None = None
    answer_model: str = "claude-haiku-5-5"
    # Used only for a turn where answer_model returns an empty completion.
    fallback_model: str = "claude-haiku-4-5"
    # Reasoning models can spend the whole budget before answering, so keep it generous.
    answer_max_tokens: int = 4000
    answer_context: int = 2
    docs_per_turn: int = 3
    workers: int = 16


class CortexAnswerer:
    """Calls Cortex COMPLETE with one Snowflake connection per worker thread."""

    def __init__(self, connection: str | None):
        self._connection = connection
        self._local = threading.local()

    def _cursor(self):
        if not hasattr(self._local, "conn"):
            import snowflake.connector

            kwargs = {"connection_name": self._connection} if self._connection else {}
            self._local.conn = snowflake.connector.connect(**kwargs)
        return self._local.conn.cursor()

    def complete(self, model: str, messages: list[dict[str, str]], max_tokens: int) -> str:
        options = json.dumps({"max_tokens": max_tokens, "temperature": 0.7})
        with self._cursor() as cursor:
            (raw,) = cursor.execute(COMPLETE_SQL, (model, json.dumps(messages), options)).fetchone()
        response = json.loads(raw) if isinstance(raw, str) else raw
        return str(response["choices"][0].get("messages") or "").strip()


def answer_turns(
    packet: dict[str, Any],
    complete: Callable[[str, list[dict[str, str]], int], str],
    config: Config,
) -> list[str]:
    """Replies to every turn but the last, which is never answered before the router decides."""
    questions = [turn["user"] for turn in packet["turns"]]
    answers: list[str] = []
    for k in range(len(questions) - 1):
        docs = topic_documents(packet, packet["turns"][k]["topic"], config.docs_per_turn)
        messages = [{"role": "system", "content": ANSWER_SYSTEM.format(docs=docs)}]
        for i in range(max(0, k - config.answer_context), k):
            messages += [{"role": "user", "content": questions[i]}, {"role": "assistant", "content": answers[i]}]
        messages.append({"role": "user", "content": questions[k]})
        text = complete(config.answer_model, messages, config.answer_max_tokens)
        if not text:
            logger.info("%s turn %d: empty completion from %s, using %s", packet["id"], k + 1,
                        config.answer_model, config.fallback_model)
            text = complete(config.fallback_model, messages, config.answer_max_tokens)
        answers.append(text)
    return answers


def main(config: Config) -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    out = Path(config.out).expanduser()
    done = {json.loads(line)["id"].split("#")[0] for line in out.open()} if out.exists() else set()
    packets = [p for p in sorted(Path(config.packets).expanduser().glob("*.json")) if p.stem not in done]
    logger.info("%d packets already in %s, %d to convert", len(done), out, len(packets))
    answerer = CortexAnswerer(config.connection)

    def convert(path: Path) -> list[dict[str, Any]] | Exception:
        try:
            packet = json.loads(path.read_text())
            return packet_rows(packet, answer_turns(packet, answerer.complete, config))
        except Exception as exc:  # noqa: BLE001 - one bad packet must not stop the others; rerun to retry
            return exc

    out.parent.mkdir(parents=True, exist_ok=True)
    failed = 0
    with ThreadPoolExecutor(config.workers) as pool, out.open("a") as handle:
        for path, rows in zip(packets, pool.map(convert, packets)):
            if isinstance(rows, Exception):
                failed += 1
                logger.warning("%s failed: %s", path.stem, rows)
                continue
            handle.writelines(json.dumps(row) + "\n" for row in rows)
            handle.flush()
            logger.info("%s: %d rows", path.stem, len(rows))
    logger.info("done; %d packets failed (rerun the command to retry them)", failed)


if __name__ == "__main__":
    chz.nested_entrypoint(main)
