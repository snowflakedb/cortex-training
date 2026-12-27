# Copyright 2025 Snowflake Inc.
# SPDX-License-Identifier: Apache-2.0

"""A tiny tokenizer for Inkling 2 Small's vendored chat template, shared by the Inkling tests.

The template (tests/fixtures/chat_templates/inkling-2-small.jinja) is the one in the tokenizer files of
thinkingmachines/Inkling-2-Small-MXFP8. The tokenizer gives one id per ASCII character and puts the template's
special tokens at their real ids.
"""

from __future__ import annotations

from pathlib import Path

import pytest

INKLING_TEMPLATE = Path(__file__).resolve().parent / "fixtures" / "chat_templates" / "inkling-2-small.jinja"
INKLING_SPECIAL_TOKENS = {
    "<|endoftext|>": 199999,
    "<|message_user|>": 200000,
    "<|message_model|>": 200001,
    "<|message_system|>": 200002,
    "<|message_tool|>": 200003,
    "<|content_text|>": 200004,
    "<|content_image|>": 200005,
    "<|content_model_end_sampling|>": 200006,
    "<|content_thinking|>": 200008,
    "<|end_message|>": 200010,
    "<|content_xml|>": 200024,
    "<|content_invoke_tool_json|>": 200049,
    "<|unused_200054|>": 200054,
}


def vendored_inkling_tokenizer():
    """The tiny tokenizer with the vendored template; skips without ``tokenizers`` or ``transformers``."""
    tokenizers = pytest.importorskip("tokenizers")
    transformers = pytest.importorskip("transformers")
    vocab = {chr(i): i for i in range(128)} | {"[UNK]": 128} | INKLING_SPECIAL_TOKENS
    tiny = tokenizers.Tokenizer(tokenizers.models.WordLevel(vocab, unk_token="[UNK]"))
    tiny.pre_tokenizer = tokenizers.pre_tokenizers.Split(tokenizers.Regex(r"[\s\S]"), behavior="isolated")
    tiny.decoder = tokenizers.decoders.Fuse()
    tokenizer = transformers.PreTrainedTokenizerFast(
        tokenizer_object=tiny,
        eos_token="<|content_model_end_sampling|>",
        pad_token="<|endoftext|>",
        unk_token="[UNK]",
        additional_special_tokens=[token for token in INKLING_SPECIAL_TOKENS if token != "<|endoftext|>"],
    )
    tokenizer.chat_template = INKLING_TEMPLATE.read_text()
    return tokenizer
