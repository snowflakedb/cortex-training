"""Image and video multiple-choice questions for the shared GRPO runner.

The prompt, the reward and the defaults follow NVIDIA's Cosmos-Reason1 RL recipe
(its ``rl.toml``, with ``reward_function = ["single_choice", "format"]`` from
cosmos-rl's ``cosmos_rl/dispatcher/algo/reward.py``).

A question's prompt is a ``MediaPrompt`` on the runner's media path: a ``ModelInput``
of the user turn's text around one ``ImageChunk`` or ``VideoChunk``, in Cosmos3-Nano's
chat format (``recipes.utils.qwen_vl_media_prompt``; the runner's renderer is not used for it). The sampler
expands the item and returns the expanded ids, which the trained rollout starts from,
and the training batch carries the item's encoded bytes for the training job to
preprocess with the sampling job's media settings.
"""

from __future__ import annotations

import json
import logging
import re
from collections.abc import Mapping
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path
from typing import Any

from cortex_training.model_input import ModelInput
from recipes.utils import MediaPrompt
from recipes.utils import MediaRow
from recipes.utils import MediaTokens
from recipes.utils import load_media_tokens
from recipes.utils import qwen_vl_media_prompt

logger = logging.getLogger(__name__)

# Cosmos-Reason1's instruction lines, after the question and its options.
CHOICE_INSTRUCTION = "Answer with the option's letter from the given choices directly."
FORMAT_INSTRUCTION = (
    "Please answer the question in the following format: "
    "<think> your reasoning </think> <answer> your answer </answer>."
)

# cosmos-rl reward.py: format_reward_fn and single_choice_reward_fn.
FORMAT_PATTERN = re.compile(
    r"^<think>([^<]*(?:<(?!/?think>)[^<]*)*)<\/think>\n\n<answer>([\s\S]*?)<\/answer>$",
    re.DOTALL,
)
ANSWER_PATTERN = re.compile(r"<answer>(.*?)</answer>", re.DOTALL)


def question_text(question: str, options: Mapping[str, str]) -> str:
    """The user turn's text: the question, one ``(A) ...`` line per option, then Reason1's instructions."""
    lines = [question]
    lines.extend(f"({letter}) {text}" for letter, text in options.items())
    lines.append(CHOICE_INSTRUCTION)
    lines.append(FORMAT_INSTRUCTION)
    return "\n".join(lines)


def single_choice_reward(response: str, answer: str) -> float:
    """1 when the first ``<answer>`` (or the whole response) is the reference letter, ignoring case."""
    match = ANSWER_PATTERN.search(response)
    chosen = (match.group(1) if match else response).strip()
    return 1.0 if chosen.lower() == answer.strip().lower() else 0.0


def format_reward(response: str) -> float:
    """1 when the response is ``<think>...</think>`` then a blank line then ``<answer>...</answer>``."""
    return 1.0 if FORMAT_PATTERN.search(response) else 0.0


def reward(response: str, answer: str) -> tuple[float, dict[str, float]]:
    choice = single_choice_reward(response, answer)
    fmt = format_reward(response)
    return choice + fmt, {"single_choice": choice, "format": fmt}


def load_questions(path: str | Path) -> list[tuple[MediaRow, str]]:
    """``(row, answer letter)`` for each line of a question JSONL; media paths are relative to its folder."""
    path = Path(path)
    questions = []
    with path.open(encoding="utf-8") as lines:
        for number, line in enumerate(lines, start=1):
            if not line.strip():
                continue
            item = json.loads(line)
            options = item["options"]
            answer = str(item["answer"]).strip()
            if answer not in options:
                raise ValueError(f"{path}:{number}: answer {answer!r} is not one of the options {sorted(options)}")
            row = MediaRow(
                kind=item["media"],
                media=(path.parent / item["path"]).read_bytes(),
                question=question_text(item["question"], options),
                answer=answer,
            )
            questions.append((row, answer))
    if not questions:
        raise ValueError(f"{path} holds no questions")
    return questions


@dataclass
class Dataset:
    train: list[tuple[MediaRow, str]]
    test: list[tuple[MediaRow, str]] | None


class Evaluator:
    """Held-out multiple-choice accuracy (and format rate) from the job's sampler."""

    def __init__(self, questions, prompts: list[ModelInput], sampling_params: dict) -> None:
        self.questions = questions
        self.prompts = prompts
        self.sampling_params = sampling_params

    def __call__(self, client: Any, job_id: str) -> dict[str, float]:
        request_id = client.generate(job_id, prompts=self.prompts, sampling_params=self.sampling_params)
        results = client.poll_request(job_id, request_id)["results"]
        if len(results) != len(self.questions):
            raise RuntimeError(f"asked for {len(self.questions)} held-out answers, got {len(results)} results")
        scored = [reward(result.get("text") or "", answer)[1] for result, (_, answer) in zip(results, self.questions)]
        count = max(len(scored), 1)
        return {
            "test/accuracy": sum(item["single_choice"] for item in scored) / count,
            "test/format": sum(item["format"] for item in scored) / count,
        }


class MediaChoiceTask:
    name = "media multiple-choice"
    evaluation_name = "held-out multiple-choice accuracy"

    def __init__(self, model: str, train_data: str, eval_data: str | None = None, cache_dir: str | None = None) -> None:
        self.model = model
        self.train_data = train_data
        self.eval_data = eval_data
        self.cache_dir = cache_dir

    @cached_property
    def tokens(self) -> MediaTokens:
        return load_media_tokens(self.model, cache_dir=self.cache_dir)

    def load(self, *, seed: int) -> Dataset:
        del seed  # the files' order is kept
        return Dataset(
            train=load_questions(self.train_data),
            test=load_questions(self.eval_data) if self.eval_data else None,
        )

    def build_prompt(self, problem: MediaRow, renderer: Any) -> MediaPrompt:
        """A chunked user turn holding the image or video, ending where the assistant's turn starts."""
        del renderer  # the prompt is built in Cosmos3-Nano's chat format here
        return qwen_vl_media_prompt(problem, self.tokens)

    def score_response(
        self,
        response: str,
        answer: str,
        *,
        result: dict,
        max_tokens: int | None,
    ) -> tuple[float, dict[str, float]]:
        return reward(response, answer)

    def make_evaluator(self, test_problems, renderer: Any, *, sampling_params: dict, n_test: int | None):
        questions = list(test_problems if n_test is None else test_problems[:n_test])
        prompts = [self.build_prompt(row, renderer).model_input for row, _ in questions]
        return Evaluator(questions, prompts, sampling_params)
