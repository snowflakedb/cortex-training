"""Completions decoded with special tokens kept, and the thought split at ``</think>``."""

from __future__ import annotations

import contextlib
import json

import pytest

from recipes.inference.prompts import completion_text
from recipes.inference.prompts import split_reasoning

THINK_END, IM_END = 248069, 248046
SPECIAL = {THINK_END: "</think>", IM_END: "<|im_end|>"}


class StubTokenizer:
    """Special tokens are single ids that ``skip_special_tokens`` drops, as in Qwen's tokenizers."""

    def encode(self, text, add_special_tokens=False):
        ids, index = [], 0
        names = {name: token for token, name in SPECIAL.items()}
        while index < len(text):
            for name, token in names.items():
                if text.startswith(name, index):
                    ids.append(token)
                    index += len(name)
                    break
            else:
                ids.append(ord(text[index]))
                index += 1
        return ids

    def decode(self, ids, skip_special_tokens=False):
        return "".join(
            ("" if skip_special_tokens else SPECIAL[token]) if token in SPECIAL else chr(token) for token in ids
        )


def _result(tokenizer, generated):
    ids = tokenizer.encode(generated)
    return {"text": tokenizer.decode(ids, skip_special_tokens=True), "token_ids": ids, "finish_reason": "stop"}


def test_the_default_reads_text_which_has_no_end_of_thinking_marker():
    result = _result(StubTokenizer(), "Open the menu.</think>click(1, 2)<|im_end|>")

    assert completion_text(result) == "Open the menu.click(1, 2)"


def test_a_tokenizer_decodes_the_ids_with_special_tokens_and_drops_trailing_stops():
    tokenizer = StubTokenizer()
    result = _result(tokenizer, "Open the menu.</think>click(1, 2)<|im_end|>")

    assert completion_text(result, tokenizer) == "Open the menu.</think>click(1, 2)<|im_end|>"
    assert completion_text(result, tokenizer, stop_token_ids=[IM_END]) == "Open the menu.</think>click(1, 2)"


def test_a_result_without_ids_falls_back_to_text():
    assert completion_text({"text": "plain"}, StubTokenizer()) == "plain"
    assert completion_text("bare string", StubTokenizer()) == "bare string"


@pytest.mark.parametrize(
    ("text", "reasoning", "answer"),
    [
        ("Open the menu.</think>click(1, 2)", "Open the menu.", "click(1, 2)"),
        ("<think>\nplan</think>\n\nanswer", "\nplan", "\n\nanswer"),
        ("</think>noop()", "", "noop()"),
        ("thinking cut off by max_tokens", None, "thinking cut off by max_tokens"),
        ("a</think>b</think>c", "a", "b</think>c"),
    ],
)
def test_split_reasoning(text, reasoning, answer):
    assert split_reasoning(text) == (reasoning, answer)


def test_generate_records_reasoning_only_with_keep_special_tokens(tmp_path, monkeypatch):
    pytest.importorskip("chz")
    pytest.importorskip("tinker_cookbook")
    from recipes.inference import generate

    tokenizer = StubTokenizer()
    result = _result(tokenizer, "Think.</think>Answer.<|im_end|>")

    class Renderer:
        def get_stop_sequences(self):
            return [IM_END]

    monkeypatch.setattr(generate, "build_renderer", lambda *a, **k: (tokenizer, Renderer(), "stub"))
    monkeypatch.setattr(generate, "render_user_prompt", lambda renderer, prompt: [1, 2])
    monkeypatch.setattr(generate, "make_client", lambda *a, **k: object())
    monkeypatch.setattr(generate, "running_job", lambda *a, **k: contextlib.nullcontext("job-1"))
    monkeypatch.setattr(generate, "generate_results", lambda *a, **k: [result])

    def records(**settings):
        out = tmp_path / "out.jsonl"
        generate.main(generate.Config(job_id="job-1", out=str(out), **settings))
        return [json.loads(line) for line in out.read_text().splitlines()]

    (default,) = records()
    assert default["completion"] == "Think.Answer." and "reasoning" not in default
    (kept,) = records(keep_special_tokens=True)
    assert kept["completion"] == "Answer." and kept["reasoning"] == "Think."


def test_a_real_qwen4_tokenizer_keeps_the_marker_when_it_is_cached():
    transformers = pytest.importorskip("transformers")
    try:
        tokenizer = transformers.AutoTokenizer.from_pretrained(
            "Qwen/Qwen4-35B-A3B", local_files_only=True, trust_remote_code=True
        )
    except Exception:
        pytest.skip("Qwen4's tokenizer is not in the local Hugging Face cache")
    assert tokenizer.encode("</think>", add_special_tokens=False) == [THINK_END]
    result = _result(tokenizer, "Open the menu.</think>click(1, 2)<|im_end|>")
    assert "</think>" not in result["text"]
    text = completion_text(result, tokenizer, stop_token_ids=[IM_END])
    assert split_reasoning(text) == ("Open the menu.", "click(1, 2)")
