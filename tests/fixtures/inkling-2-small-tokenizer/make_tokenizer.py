# Copyright 2025 Snowflake Inc.
# SPDX-License-Identifier: Apache-2.0

"""Write this directory's reduced Inkling 2 Small tokenizer from the real one.

    PYTHONPATH=src:. python tests/fixtures/inkling-2-small-tokenizer/make_tokenizer.py REAL_TOKENIZER_DIR

``REAL_TOKENIZER_DIR`` holds thinkingmachines/Inkling-2-Small-MXFP8's ``tokenizer.json``. The reduced tokenizer keeps
the real special tokens and ids, the 256 byte tokens, and only the BPE tokens (with the merges that build them) that
the rows of tests/test_inkling_sft.py encode to, so it encodes those rows to the real ids. It writes
``tokenizer.json`` and ``expected_ids.json`` (the real tokenizer's ids for each test row) and checks both.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
# Thinking efforts the tests render rows with.
EFFORTS = ("none", "high")


def test_rows() -> dict[str, dict]:
    from tests import test_inkling_sft as rows

    return {"agent": rows._agent_row(), "qa": rows._qa_row()}


def rendered(tokenizer, row: dict, effort: str) -> str:
    return tokenizer.apply_chat_template(
        row["messages"], tools=row.get("tools"), tokenize=False, add_generation_prompt=False, reasoning_effort=effort
    )


def byte_tokens() -> set[str]:
    """The byte-level alphabet: GPT-2's printable stand-in for each of the 256 bytes."""
    printable = list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) + list(range(ord("®"), ord("ÿ") + 1))
    tokens = [chr(byte) for byte in printable]
    extra = 0
    for byte in range(256):
        if byte not in printable:
            tokens.append(chr(256 + extra))
            extra += 1
    return set(tokens)


def reduced_tokenizer_json(real: dict, keep: set[str]) -> dict:
    """``real`` with only the ``keep`` BPE tokens, their merge ancestors and the byte tokens."""
    model = real["model"]
    vocab = model["vocab"]
    merges = [tuple(merge) if isinstance(merge, list) else tuple(merge.split(" ", 1)) for merge in model["merges"]]
    made_by: dict[str, tuple[str, str]] = {}
    for left, right in merges:
        made_by.setdefault(left + right, (left, right))
    kept = {token for token in byte_tokens() if token in vocab}
    stack = list(keep)
    while stack:
        token = stack.pop()
        if token in kept:
            continue
        kept.add(token)
        stack.extend(made_by.get(token, ()))
    reduced = dict(real)
    reduced["model"] = {
        **model,
        # The added (special) tokens go in the vocabulary too, so they keep their real ids in a sparse vocabulary.
        "vocab": {
            **{token: index for token, index in vocab.items() if token in kept},
            **{token["content"]: token["id"] for token in real["added_tokens"]},
        },
        "merges": [[left, right] for left, right in merges if left in kept and right in kept and left + right in kept],
    }
    return reduced


def main(real_dir: str) -> None:
    from tokenizers import Tokenizer
    from transformers import AutoTokenizer

    real_dir = Path(real_dir)
    tokenizer = AutoTokenizer.from_pretrained(real_dir)
    real = json.loads((real_dir / "tokenizer.json").read_text())
    special = {token["id"] for token in real["added_tokens"]}
    expected: dict[str, list[int]] = {}
    keep: set[str] = set()
    for name, row in test_rows().items():
        for effort in EFFORTS:
            ids = tokenizer.encode(rendered(tokenizer, row, effort), add_special_tokens=False)
            expected[f"{name}/{effort}"] = ids
            keep.update(tokenizer.convert_ids_to_tokens([i for i in ids if i not in special]))
    reduced = reduced_tokenizer_json(real, keep)
    (HERE / "tokenizer.json").write_text(json.dumps(reduced, ensure_ascii=False, separators=(",", ":")) + "\n")
    (HERE / "expected_ids.json").write_text(json.dumps(expected, separators=(",", ":")) + "\n")
    small = Tokenizer.from_file(str(HERE / "tokenizer.json"))
    for name, row in test_rows().items():
        for effort in EFFORTS:
            ids = small.encode(rendered(tokenizer, row, effort), add_special_tokens=False).ids
            assert ids == expected[f"{name}/{effort}"], f"{name}/{effort}: the reduced tokenizer's ids differ"
    print(f"{len(reduced['model']['vocab'])} tokens, {len(reduced['model']['merges'])} merges")


if __name__ == "__main__":
    main(sys.argv[1])
