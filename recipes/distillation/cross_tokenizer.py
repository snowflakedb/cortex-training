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

"""Teacher scoring for a teacher whose tokenizer differs from the student's.

Such a teacher cannot score the student's token ids, so each episode is rendered
again in the teacher's own chat format: the same user message and tool results,
and each agent turn as an assistant message carrying the turn's text and its tool
calls (name and arguments), which the teacher's template writes in its own
tool-call syntax. The teacher scores that conversation in one prefill.

Its log probabilities are mapped back onto the student's tokens through anchors:
byte positions that correspond in the two renderings of a turn. The turn's start
is one; so are the start and end of every atom both renderings contain verbatim
(the turn's text, each function name, each argument value), and, inside an atom,
every offset that is a token boundary in both tokenizations. Between two
consecutive anchors that are token boundaries on both sides lies a segment, whose
log probability is the sum over its tokens, under each model. A segment between
atoms is syntax (``<tool_call>`` against the teacher's own call markup), which
also carries the decision to call a tool.

Each student token in a segment gets a teacher log probability equal to its own
sampling log probability plus the segment's log ratio divided by the segment's
student token count, so the training server's teacher term, which takes the
teacher's log probability minus the student's, sees that per-token ratio. Student
tokens in no segment (the syntax after a turn's last atom, its end-of-turn token,
and tokens that straddle an anchor) get a ratio of zero.
"""

from __future__ import annotations

import dataclasses
import functools
from collections.abc import Sequence
from typing import Any

from recipes.distillation.episodes import INVALID_TOOL_CALL
from recipes.distillation.episodes import TOOL_CALL
from recipes.distillation.episodes import XML_CALL
from recipes.distillation.episodes import XML_PARAM
from recipes.distillation.episodes import Episode

# A template whose thinking-off generation prompt ends at ``<think>`` renders each agent turn from ``</think>``.
_THINK_CLOSE = "</think>"


@functools.cache
def _byte_decoder() -> dict[str, int]:
    """GPT-2's byte-level alphabet inverted: each stand-in character to the byte it stands for."""
    printable = [*range(ord("!"), ord("~") + 1), *range(ord("¡"), ord("¬") + 1), *range(ord("®"), ord("ÿ") + 1)]
    chars = list(printable)
    extra = 0
    for byte in range(256):
        if byte not in printable:
            printable.append(byte)
            chars.append(256 + extra)
            extra += 1
    return {chr(char): byte for byte, char in zip(printable, chars)}


def token_bytes(tokenizer: Any, ids: Sequence[int]) -> list[bytes]:
    """The bytes each token of a byte-level BPE tokenizer stands for; an added token is its own text."""
    added = tokenizer.added_tokens_decoder
    decoder = _byte_decoder()
    pieces = []
    for token_id, piece in zip(ids, tokenizer.convert_ids_to_tokens([int(t) for t in ids])):
        pieces.append(piece.encode() if int(token_id) in added else bytes(decoder[char] for char in piece))
    return pieces


def check_byte_level(tokenizer: Any, sample: str) -> None:
    """``token_bytes`` reproduces ``sample`` exactly, so student tokens map to exact byte spans."""
    ids = tokenizer.encode(sample, add_special_tokens=False)
    try:
        joined = b"".join(token_bytes(tokenizer, ids)).decode("utf-8")
    except (KeyError, UnicodeDecodeError) as exc:
        raise ValueError(f"cross-tokenizer distillation needs a byte-level BPE student tokenizer: {exc!r}") from exc
    if joined != sample:
        raise ValueError("cross-tokenizer distillation needs a byte-level BPE student tokenizer")


@dataclasses.dataclass
class AgentTurn:
    """One agent turn, as the teacher's template takes it and as anchored text."""

    message: dict
    # (start, end) byte offsets in the turn's text, and the text both renderings contain there, in order.
    atoms: list[tuple[int, int, str]]


def _byte_offset(text: str, index: int) -> int:
    return len(text[:index].encode())


def parse_turn(text: str) -> AgentTurn | None:
    """The turn's assistant message and atoms, or ``None`` when a tool call is not Qwen XML."""
    calls = list(TOOL_CALL.finditer(text))
    atoms: list[tuple[int, int, str]] = []
    pieces: list[str] = []
    tool_calls: list[dict] = []
    cursor = 0
    spans: list[tuple[int, int]] = []
    for match in calls:
        spans.append((cursor, match.start()))
        cursor = match.end()
    spans.append((cursor, len(text)))
    content_atoms = []
    for start, end in spans:
        piece = text[start:end]
        stripped = piece.strip()
        if stripped:
            begin = start + piece.index(stripped)
            pieces.append(stripped)
            content_atoms.append((begin, begin + len(stripped)))
    call_atoms = []
    for match in calls:
        inner_start = match.start(1)
        xml = XML_CALL.fullmatch(match.group(1))
        if xml is None or xml.group(1) == INVALID_TOOL_CALL:
            return None
        call_atoms.append((inner_start + xml.start(1), inner_start + xml.end(1)))
        arguments = {}
        body_start = inner_start + xml.start(2)
        for param in XML_PARAM.finditer(xml.group(2)):
            arguments[param.group(1)] = param.group(2)
            if param.group(2):
                call_atoms.append((body_start + param.start(2), body_start + param.end(2)))
        tool_calls.append({"type": "function", "function": {"name": xml.group(1), "arguments": arguments}})
    for start, end in sorted(content_atoms + call_atoms):
        atoms.append((_byte_offset(text, start), _byte_offset(text, end), text[start:end]))
    message: dict = {"role": "assistant", "content": "\n\n".join(pieces)}
    if tool_calls:
        message["tool_calls"] = tool_calls
    return AgentTurn(message, atoms)


@dataclasses.dataclass
class TeacherEpisode:
    """An episode rendered in the teacher's chat format, with each turn's anchors."""

    ids: list[int]
    prompt_len: int
    # Per agent turn: the student's token byte lengths (end-of-turn token excluded), the teacher's
    # (start, end, index) for each token inside the turn, and the (student, teacher) anchors, all
    # in bytes relative to the turn's start.
    turns: list[tuple[list[int], list[tuple[int, int, int]], list[tuple[int, int]]]]


class CrossTokenizerTeacher:
    """Renders episodes in the teacher's chat format and maps its scores onto student tokens."""

    def __init__(self, teacher_tokenizer: Any, student_tokenizer: Any, tools: list, stop_ids: Sequence[int]):
        self.tok = teacher_tokenizer
        self.student_tok = student_tokenizer
        self.tools = tools
        self.stop_ids = {int(t) for t in stop_ids}

    def render_text(self, messages: list[dict], add_generation_prompt: bool) -> str:
        return self.tok.apply_chat_template(
            messages,
            tools=self.tools,
            add_generation_prompt=add_generation_prompt,
            enable_thinking=False,
            tokenize=False,
        )

    def render(self, episode: Episode, user_message: str) -> TeacherEpisode | None:
        """The episode in the teacher's format, or ``None`` when it cannot be anchored."""
        messages: list[dict] = [{"role": "user", "content": user_message}]
        agent_ids = episode.ids[0]
        results = iter(episode.tool_results)
        # Per turn: the rendering up to the turn's generation prompt, the rendering through the
        # turn, the student's token byte lengths, and the parsed turn.
        pending: list[tuple[str, str, list[int], AgentTurn]] = []
        for start, length in episode.spans[0]:
            tokens = agent_ids[start : start + length]
            body = tokens[:-1] if tokens and int(tokens[-1]) in self.stop_ids else tokens
            pieces = token_bytes(self.student_tok, body)
            try:
                text = b"".join(pieces).decode("utf-8")
            except UnicodeDecodeError:
                return None
            turn = parse_turn(text)
            if turn is None:
                return None
            prefix = self.render_text(messages, add_generation_prompt=True)
            messages.append(turn.message)
            through = self.render_text(messages, add_generation_prompt=False)
            pending.append((prefix, through, [len(p) for p in pieces], turn))
            if TOOL_CALL.search(text):
                outputs = next(results, None)
                if outputs is not None:
                    messages.extend({"role": "tool", "content": output} for output in outputs)
        if not pending:
            return None
        full = self.render_text(messages, add_generation_prompt=False)
        # Anchoring needs each turn rendered in place: a template that rewrites earlier turns
        # once later ones follow would move them.
        if any(not through.startswith(prefix) or not full.startswith(through) for prefix, through, _, _ in pending):
            return None
        encoded = self.tok(full, add_special_tokens=False, return_offsets_mapping=True)
        ids = [int(t) for t in encoded["input_ids"]]
        char_bytes = [0]
        for char in full:
            char_bytes.append(char_bytes[-1] + len(char.encode()))
        offsets = [(char_bytes[a], char_bytes[b]) for a, b in encoded["offset_mapping"]]
        regions = [(self._turn_start(full, len(prefix)), len(through)) for prefix, through, _, _ in pending]
        first_region = char_bytes[regions[0][0]]
        prompt_len = next((i for i, (a, _) in enumerate(offsets) if a >= first_region), len(ids))
        if not 0 < prompt_len < len(ids):
            return None
        turns = []
        for (region_start, region_end), (_, _, student_lengths, turn) in zip(regions, pending):
            low, high = char_bytes[region_start], char_bytes[region_end]
            teacher_tokens = [
                (a - low, b - low, i) for i, (a, b) in enumerate(offsets) if a >= low and b <= high and b > a
            ]
            anchors = self._anchors(full, region_start, region_end, char_bytes, student_lengths, teacher_tokens, turn)
            turns.append((student_lengths, teacher_tokens, anchors))
        return TeacherEpisode(ids, prompt_len, turns)

    @staticmethod
    def _turn_start(full: str, start: int) -> int:
        """Where the turn's own text starts: past a ``</think>`` that closes a thinking-off generation prompt."""
        return start + len(_THINK_CLOSE) if full.startswith(_THINK_CLOSE, start) else start

    @staticmethod
    def _anchors(
        full: str,
        region_start: int,
        region_end: int,
        char_bytes: list[int],
        student_lengths: list[int],
        teacher_tokens: list[tuple[int, int, int]],
        turn: AgentTurn,
    ) -> list[tuple[int, int]]:
        """(student, teacher) byte offsets in the turn that correspond and are token boundaries on both sides."""
        student_bounds = {0}
        total = 0
        for length in student_lengths:
            total += length
            student_bounds.add(total)
        teacher_bounds = {0}
        for a, b, _ in teacher_tokens:
            teacher_bounds.update((a, b))
        low = char_bytes[region_start]
        anchors = [(0, 0)]
        cursor = region_start
        for s_start, s_end, atom in turn.atoms:
            found = full.find(atom, cursor, region_end)
            if found < 0:
                continue
            cursor = found + len(atom)
            t_start = char_bytes[found] - low
            anchors.extend(
                (s_start + offset, t_start + offset)
                for offset in range(s_end - s_start + 1)
                if s_start + offset in student_bounds and t_start + offset in teacher_bounds
            )
        kept: list[tuple[int, int]] = []
        for s, t in anchors:
            if s in student_bounds and t in teacher_bounds and (not kept or (s > kept[-1][0] and t > kept[-1][1])):
                kept.append((s, t))
        return kept

    def agent_logprobs(
        self, episode: Episode, rendered: TeacherEpisode | None, teacher_scores: Sequence[float] | None
    ) -> tuple[list[float], int]:
        """Per agent token, the teacher log probability to train on, and how many tokens were anchored.

        ``teacher_scores`` are the teacher's log probabilities of ``rendered.ids[prompt_len:]``.
        Without a rendering, every token gets its own sampling log probability (a ratio of zero).
        """
        student = [float(v) for v in episode.logprobs]
        out = list(student)
        if rendered is None or teacher_scores is None:
            return out, 0
        aligned = 0
        token_base = 0
        for (start, length), (student_lengths, teacher_tokens, anchors) in zip(episode.spans[0], rendered.turns):
            starts = [0]
            for n in student_lengths:
                starts.append(starts[-1] + n)
            by_start = {a: i for i, (a, _, _) in enumerate(teacher_tokens)}
            for (s0, t0), (s1, t1) in zip(anchors, anchors[1:]):
                student_idx = [i for i in range(len(student_lengths)) if starts[i] >= s0 and starts[i + 1] <= s1]
                if not student_idx or starts[student_idx[0]] != s0 or starts[student_idx[-1] + 1] != s1:
                    continue
                teacher_idx = []
                position = t0
                while position < t1 and position in by_start:
                    a, b, index = teacher_tokens[by_start[position]]
                    teacher_idx.append(index)
                    position = b
                if position != t1 or not teacher_idx:
                    continue
                if any(index < rendered.prompt_len for index in teacher_idx):
                    continue
                teacher_sum = sum(float(teacher_scores[index - rendered.prompt_len]) for index in teacher_idx)
                student_sum = sum(student[token_base + i] for i in student_idx)
                share = (teacher_sum - student_sum) / len(student_idx)
                for i in student_idx:
                    out[token_base + i] = student[token_base + i] + share
                aligned += len(student_idx)
            token_base += length
        return out, aligned
