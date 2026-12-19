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

import pytest

from recipes.distillation import cross_tokenizer as xt
from recipes.distillation.episodes import Episode

STOP = 1000
_ENCODER = {byte: char for char, byte in xt._byte_decoder().items()}


class _ByteLevelStudent:
    """Byte-level tokens of two characters each, plus ``<|im_end|>``."""

    added_tokens_decoder = {STOP: "<|im_end|>"}

    def __init__(self):
        self.pieces: list[str] = []

    def get_vocab(self):
        return {"student": 0}

    def _id(self, piece: str) -> int:
        if piece not in self.pieces:
            self.pieces.append(piece)
        return self.pieces.index(piece)

    def encode(self, text, add_special_tokens=False):
        return [self._id(text[i : i + 2]) for i in range(0, len(text), 2)]

    def convert_ids_to_tokens(self, ids):
        return [
            "<|im_end|>" if i == STOP else "".join(_ENCODER[b] for b in self.pieces[i].encode()) for i in ids
        ]


class _Teacher:
    """Three-character tokens over its own chat format, with ``[call:name|key=value]`` tool calls."""

    def __init__(self, rewrite_history=False):
        self.rewrite_history = rewrite_history

    def get_vocab(self):
        return {"teacher": 0}

    def apply_chat_template(
        self, messages, tools=None, add_generation_prompt=True, enable_thinking=False, tokenize=False
    ):
        text = "<sys>tools</sys>"
        assistants = sum(m["role"] == "assistant" for m in messages)
        seen = 0
        for m in messages:
            if m["role"] == "user":
                text += f"<u>{m['content']}</u>"
            elif m["role"] == "assistant":
                seen += 1
                calls = "".join(
                    f"[call:{c['function']['name']}|"
                    + ",".join(f"{k}={v}" for k, v in c["function"]["arguments"].items())
                    + "]"
                    for c in m.get("tool_calls") or []
                )
                content = m["content"].upper() if self.rewrite_history and seen < assistants else m["content"]
                text += f"<a>{content}{calls}</a>"
            else:
                text += f"<t>{m['content']}</t>"
        return text + ("<a>" if add_generation_prompt else "")

    def __call__(self, text, add_special_tokens=False, return_offsets_mapping=False):
        spans = [(i, min(i + 3, len(text))) for i in range(0, len(text), 3)]
        return {"input_ids": list(range(len(spans))), "offset_mapping": spans}


TURNS = [
    "Look up.\n\n<tool_call>\n<function=find>\n<parameter=q>\nAda Lovelace\n</parameter>\n</function>\n</tool_call>",
    "It is Ada Lovelace.",
]


def _episode(student):
    prompt = student.encode("<prompt>")
    ids, spans = list(prompt), []
    for i, text in enumerate(TURNS):
        tokens = student.encode(text) + [STOP]
        spans.append((len(ids), len(tokens)))
        ids += tokens
        if i == 0:
            ids += student.encode("<result>")
    episode = Episode(problem="q", ids=[ids], spans=[spans])
    episode.tool_results = [["R"]]
    episode.logprobs = [-0.01 * (k + 1) for k in range(sum(n for _, n in spans))]
    return episode


def test_parse_turn_keeps_text_function_names_and_argument_values_as_atoms():
    turn = xt.parse_turn(TURNS[0])

    assert [atom for _, _, atom in turn.atoms] == ["Look up.", "find", "Ada Lovelace"]
    assert turn.message == {
        "role": "assistant",
        "content": "Look up.",
        "tool_calls": [{"type": "function", "function": {"name": "find", "arguments": {"q": "Ada Lovelace"}}}],
    }
    text = TURNS[0].encode()
    assert all(text[start:end].decode() == atom for start, end, atom in turn.atoms)


def test_parse_turn_refuses_calls_it_cannot_anchor():
    assert xt.parse_turn('<tool_call>\n{"name": "find", "arguments": {"q": "x"}}\n</tool_call>') is None


def test_token_bytes_and_byte_level_check():
    student = _ByteLevelStudent()
    ids = student.encode("Café 数学")
    assert b"".join(xt.token_bytes(student, ids)).decode() == "Café 数学"
    xt.check_byte_level(student, "Ada — Café")


def test_scores_move_onto_student_tokens_through_shared_text():
    student = _ByteLevelStudent()
    episode = _episode(student)
    teacher = xt.CrossTokenizerTeacher(_Teacher(), student, tools=[{"x": 1}], stop_ids=[STOP])

    rendered = teacher.render(episode, "q")

    assert rendered is not None
    completion = rendered.ids[rendered.prompt_len :]
    scores = [-0.5] * len(completion)
    out, anchored = teacher.agent_logprobs(episode, rendered, scores)

    student_lps = episode.logprobs
    moved = [k for k, (a, b) in enumerate(zip(out, student_lps)) if a != pytest.approx(b)]
    assert anchored == len(moved) > 0
    # Every end-of-turn token keeps a ratio of zero.
    (_, first_len), (_, second_len) = episode.spans[0]
    assert first_len - 1 not in moved and first_len + second_len - 1 not in moved
    # In the answer turn, the two-character student tokens and the three-character teacher tokens
    # share boundaries at bytes 2, 8 and 14 of the turn (the teacher's first token straddles its start):
    # bytes 2-8 are student tokens 1-3 and two teacher tokens, bytes 8-14 student tokens 4-6 and two more.
    answer = [k - first_len for k in moved if k >= first_len]
    assert answer == [1, 2, 3, 4, 5, 6]
    for tokens in ((1, 2, 3), (4, 5, 6)):
        indices = [first_len + i for i in tokens]
        student_sum = sum(student_lps[k] for k in indices)
        share = (2 * -0.5 - student_sum) / 3
        assert [out[k] - student_lps[k] for k in indices] == pytest.approx([share] * 3)


def test_a_template_that_rewrites_earlier_turns_is_not_anchored():
    student = _ByteLevelStudent()
    teacher = xt.CrossTokenizerTeacher(_Teacher(rewrite_history=True), student, tools=[], stop_ids=[STOP])

    assert teacher.render(_episode(student), "q") is None


def test_without_a_rendering_every_token_keeps_a_zero_ratio():
    student = _ByteLevelStudent()
    episode = _episode(student)
    teacher = xt.CrossTokenizerTeacher(_Teacher(), student, tools=[], stop_ids=[STOP])

    out, anchored = teacher.agent_logprobs(episode, None, None)

    assert (out, anchored) == (episode.logprobs, 0)
