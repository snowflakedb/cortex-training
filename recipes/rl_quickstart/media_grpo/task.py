# Copyright 2025 Snowflake Inc.
# SPDX-License-Identifier: Apache-2.0

"""Image and video multiple-choice questions for the shared GRPO runner.

The prompt, the reward and the defaults follow NVIDIA's Cosmos-Reason1 RL recipe
(its ``rl.toml``, with ``reward_function = ["single_choice", "format"]`` from
cosmos-rl's ``cosmos_rl/dispatcher/algo/reward.py``).
"""

from __future__ import annotations

import json
import logging
import re
from collections.abc import Mapping
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch

from recipes.cosmos3_lora.loop import USER_PREFIX
from recipes.cosmos3_lora.loop import USER_SUFFIX
from recipes.cosmos3_lora.loop import Tokens
from recipes.cosmos3_lora.media import MediaRow
from recipes.cosmos3_lora.media import chunked_prompt
from recipes.cosmos3_lora.media import media_processing
from recipes.cosmos3_lora.media import training_batch

logger = logging.getLogger(__name__)

# Cosmos-Reason1's instruction lines, after the question and its options.
CHOICE_INSTRUCTION = "Answer with the option's letter from the given choices directly."
FORMAT_INSTRUCTION = (
    "Please answer the question in the following format: "
    "<think> your reasoning </think> <answer> your answer </answer>."
)
STOP_TOKEN = "<|im_end|>"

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


def load_tokens(model: str) -> tuple[Any, Tokens, list[int]]:
    """The model's tokenizer, the prompt pieces, and the stop token ids (``<|im_end|>``)."""
    from huggingface_hub import hf_hub_download
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model)
    model_config = json.loads(Path(hf_hub_download(model, "config.json")).read_text())
    pad_token_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    tokens = Tokens(
        encode=lambda text: tokenizer.encode(text, add_special_tokens=False),
        placeholder_ids={"image": int(model_config["image_token_id"]), "video": int(model_config["video_token_id"])},
        pad_token_id=int(pad_token_id),
    )
    stop_ids = tokens.encode(STOP_TOKEN)
    if len(stop_ids) != 1:
        raise ValueError(f"{STOP_TOKEN} is not one token for {model}: {stop_ids}")
    return tokenizer, tokens, stop_ids


@dataclass
class Dataset:
    train: list[tuple[MediaRow, str]]
    test: list[tuple[MediaRow, str]] | None


class Evaluator:
    """Held-out multiple-choice accuracy (and format rate) from the job's sampler."""

    def __init__(self, questions, prompts: list[dict], sampling_params: dict) -> None:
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

    def __init__(self, train_data: str, eval_data: str | None = None) -> None:
        self.train_data = train_data
        self.eval_data = eval_data
        self.tokens: Tokens | None = None

    def job_overrides(self, *, lora: bool) -> tuple[Path, ...]:
        """None: the job is the catalog's Cosmos3-Nano files, without Math GRPO's rl/overrides*.json.

        A full-weight run (``lora=false``) therefore trains at the catalog's full-parameter RL rate.

        The Cosmos-Reason1 settings this task follows (8 rollouts a question, PPO clip 0.2, no KL
        term) are the entrypoint's defaults, not job settings.
        """
        del lora
        return ()

    def load(self, *, seed: int) -> Dataset:
        del seed  # the files' order is kept
        return Dataset(
            train=load_questions(self.train_data),
            test=load_questions(self.eval_data) if self.eval_data else None,
        )

    def build_tokenizer(self, model_name: str) -> tuple[Any, Tokens, list[int]]:
        tokenizer, self.tokens, stop_ids = load_tokens(model_name)
        return tokenizer, self.tokens, stop_ids

    def build_prompt(self, problem: MediaRow, renderer: Tokens) -> dict[str, Any]:
        """A chunked user turn holding the image or video, ending where the assistant's turn starts."""
        return chunked_prompt(
            renderer.encode(USER_PREFIX),
            problem.kind,
            problem.media,
            renderer.encode(USER_SUFFIX.format(question=problem.question)),
        )

    def score_response(
        self,
        response: str,
        answer: str,
        *,
        result: dict,
        max_tokens: int | None,
    ) -> tuple[float, dict[str, float]]:
        return reward(response, answer)

    def make_evaluator(self, test_problems, renderer: Tokens, *, sampling_params: dict, n_test: int | None):
        questions = list(test_problems if n_test is None else test_problems[:n_test])
        prompts = [self.build_prompt(row, renderer) for row, _ in questions]
        return Evaluator(questions, prompts, sampling_params)

    def keep_rollout(self, rollout: tuple[MediaRow, dict, list[int], float]) -> bool:
        """False for a rollout whose sampled tokens hold an image or video placeholder id.

        Such a row cannot be trained (its media would not match its placeholders), so it is
        dropped rather than stopping the run.
        """
        if self.tokens is None:
            raise RuntimeError("build_tokenizer must run before keep_rollout")
        placeholders = set(self.tokens.placeholder_ids.values())
        return not any(int(token) in placeholders for token in rollout[2])

    def collate_rollouts(
        self,
        rollouts: Sequence[tuple[MediaRow, dict, list[int], float]],
        *,
        job: Mapping[str, Any],
        pad_token_id: int,
        max_seq_len: int,
        temperature: float | None = None,
    ) -> tuple[dict[str, Any], dict[str, torch.Tensor], dict[str, Any]]:
        """The /fwd-bwd ``kwargs``, ``context`` and extra frame fields for ``rollouts``.

        Each row is the sampler's ``prompt_token_ids`` (its media expanded to
        placeholder tokens) then the sampled tokens, trained on the sampled tokens
        only, with the media bytes and the sampling sub-job's media settings.
        The runner has already dropped the rollouts ``keep_rollout`` refuses.
        """
        if self.tokens is None:
            raise RuntimeError("build_tokenizer must run before collate_rollouts")
        rows, prompts, samples, advantages = [], [], [], []
        for index, (row, result, sampled, advantage) in enumerate(rollouts):
            prompt = [int(token) for token in result.get("prompt_token_ids") or ()]
            if not prompt:
                raise RuntimeError(f"rollout {index} has no prompt_token_ids: the sampler did not take its media")
            rows.append(row)
            prompts.append(prompt)
            samples.append(sampled)
            advantages.append(float(advantage))
        longest = max(len(prompt) + len(sample) for prompt, sample in zip(prompts, samples))
        if longest > max_seq_len:
            raise ValueError(
                f"a rollout is {longest} tokens but max_seq_len is {max_seq_len}; "
                "lower max_tokens or raise the training max_seq_len"
            )
        kwargs, loss_mask = training_batch(rows, prompts, samples, self.tokens.placeholder_ids, pad_token_id)
        # The GRPO loss reads its targets from the context, as collate's rows do.
        kwargs.pop("labels", None)
        if temperature is not None:
            kwargs["temperature"] = torch.full(loss_mask.shape, float(temperature), dtype=torch.float32)
        context = {
            "input_ids": kwargs["input_ids"],
            "loss_mask": loss_mask,
            "advantages": loss_mask * torch.tensor(advantages, dtype=torch.float32)[:, None],
        }
        return kwargs, context, {"media_processing": media_processing(job)}
