# Copyright 2025 Snowflake Inc.
# SPDX-License-Identifier: Apache-2.0

"""Geometry3K diagram problems for the GRPO runner.

Each problem is one diagram (a PNG) and a question about it, from `hiyouga/geometry3k
<https://huggingface.co/datasets/hiyouga/geometry3k>`_ (2,101 train and 601 test problems). Most answers are
numbers, some are exact forms (``2 \\sqrt { 221 }``, ``12 \\pi``, ``\\frac { 5 } { 2 }``). The model is asked to put
its final answer in ``\\boxed{}``; the reward is 1 when that answer is numerically the reference (to the reference's
own rounding for a decimal, to one part in 10^4 for an exact form) and 0 otherwise.

A prompt goes to the sampler as text, image and text ``ModelInput`` chunks: the sampler decodes the PNG and expands
it into the model's image tokens, and returns the expanded ids, which the trained rollout starts from. By default
(``media_preprocessing="server"``) the training batch carries the PNG itself, and the training job processes it
with vLLM and the sampling job's media settings, as the sampler did. With ``media_preprocessing="client"`` the
client runs the model's Hugging Face processor; that path takes processors that return Qwen-VL's
``pixel_values`` / ``image_grid_thw`` layout.

Inkling 2 Small's prompt is its chat template at thinking effort level 0 (``reasoning_effort="none"``), which puts
the diagram in its own user message: the text before the image marker, the diagram (as PNG) as an image chunk of
one ``<|unused_200054|>`` per 40x40 tile, then the text after the pads.
Inkling takes server preprocessing only.
"""

from __future__ import annotations

import base64
import logging
import math
import re
from dataclasses import dataclass
from dataclasses import field
from functools import cached_property
from typing import Any
from typing import ClassVar

from cortex_training.model_input import EncodedTextChunk
from cortex_training.model_input import ImageChunk
from cortex_training.model_input import ModelInput
from recipes import inkling_chat
from recipes.utils import MEDIA_PREPROCESSING
from recipes.utils import MediaPrompt

logger = logging.getLogger(__name__)

DATASET = "hiyouga/geometry3k"
INSTRUCTION = "Solve the problem step by step. Put only the final answer, with no units, in \\boxed{}."


@dataclass(frozen=True)
class GeometryProblem:
    """One diagram, its question and the reference answer."""

    image: bytes
    image_format: str
    question: str
    answer: str


@dataclass
class GeometryProblems:
    train: list[tuple[GeometryProblem, str]]
    test: list[tuple[GeometryProblem, str]] | None


def _image_format(data: bytes) -> str:
    if data.startswith(b"\x89PNG"):
        return "png"
    if data.startswith(b"\xff\xd8"):
        return "jpeg"
    raise ValueError("a Geometry3K image is neither PNG nor JPEG")


def is_inkling(model: str) -> bool:
    return inkling_chat.is_inkling_2(model)


def _png(data: bytes) -> bytes:
    """``data`` as PNG bytes, the format Inkling's image chunks take."""
    if data.startswith(b"\x89PNG"):
        return data
    import io

    from PIL import Image

    out = io.BytesIO()
    Image.open(io.BytesIO(data)).save(out, format="PNG")
    return out.getvalue()


def _read_split(split: str) -> list[GeometryProblem]:
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download

    path = hf_hub_download(DATASET, f"data/{split}-00000-of-00001.parquet", repo_type="dataset")
    problems = []
    for row in pq.read_table(path, columns=["images", "problem", "answer"]).to_pylist():
        (image,) = row["images"]
        data = image["bytes"]
        question = row["problem"].replace("<image>", "").strip()
        answer = row["answer"].strip()
        # A few answers are ratios or statements ("2:3", "\angle 8 \cong \angle 2"), which the numeric reward
        # cannot score; they are left out.
        if answer_value(answer) is not None:
            problems.append(GeometryProblem(data, _image_format(data), question, answer))
    return problems


def load_geometry_problems(n_train: int, n_test: int) -> GeometryProblems:
    train = _read_split("train")[:n_train]
    test = _read_split("test")[:n_test]
    return GeometryProblems(
        train=[(problem, problem.answer) for problem in train],
        test=[(problem, problem.answer) for problem in test] or None,
    )


# ─── Answers ─────────────────────────────────────────────────────────────────


def boxed_answer(response: str) -> str | None:
    """The content of the response's last ``\\boxed{...}``, braces matched, or None."""
    start = response.rfind("\\boxed")
    if start < 0:
        return None
    brace = response.find("{", start)
    if brace < 0:
        return None
    depth = 0
    for index in range(brace, len(response)):
        if response[index] == "{":
            depth += 1
        elif response[index] == "}":
            depth -= 1
            if depth == 0:
                return response[brace + 1 : index]
    return None


def _brace_group(text: str, start: int) -> tuple[str, int]:
    """The ``{...}`` group at ``start`` (or the single character there) and the index after it."""
    if start < len(text) and text[start] == "{":
        depth = 0
        for index in range(start, len(text)):
            depth += {"{": 1, "}": -1}.get(text[index], 0)
            if depth == 0:
                return text[start + 1 : index], index + 1
    return text[start : start + 1], start + 1


def _latex_to_expression(text: str) -> str:
    """A Python arithmetic expression for a LaTeX number (``2 \\sqrt { 221 }``, ``\\frac{5}{2}``, ``12\\pi``)."""
    text = text.replace("$", "").replace("\\left", "").replace("\\right", "").replace("\\!", "").replace("\\,", "")
    text = re.sub(r"\^\s*\{?\s*\\circ\s*\}?|°|\\degree", "", text)
    text = re.sub(r"\\(?:text|mathrm)\s*\{[^}]*\}", "", text)
    text = re.sub(r"\s*\b(?:square\s+)?(?:units?|cm|mm|m|km|in|inches|ft|feet|yd|degrees?)\b(?:\s*\^?\s*[23])?\s*$", "", text)
    text = text.replace("\\dfrac", "\\frac").replace("\\tfrac", "\\frac").replace("\\cdot", "*").replace("\\times", "*")
    out, index = [], 0
    while index < len(text):
        if text.startswith("\\frac", index):
            numerator, index = _brace_group(text, _skip_space(text, index + 5))
            denominator, index = _brace_group(text, _skip_space(text, index))
            out.append(f"(({_latex_to_expression(numerator)})/({_latex_to_expression(denominator)}))")
        elif text.startswith("\\sqrt", index):
            radicand, index = _brace_group(text, _skip_space(text, index + 5))
            out.append(f"sqrt({_latex_to_expression(radicand)})")
        elif text.startswith("\\pi", index):
            out.append("pi")
            index += 3
        else:
            out.append(text[index])
            index += 1
    expression = "".join(out).replace("{", "(").replace("}", ")").replace(" ", "").replace(",", "")
    # Implicit products: 2sqrt(3), 12pi, 3(4), )(, pi2, )2.
    expression = re.sub(r"(?<=[0-9.)])(?=sqrt|pi|\()", "*", expression)
    expression = re.sub(r"(?<=pi)(?=[0-9(]|sqrt|pi)", "*", expression)
    return re.sub(r"(?<=\))(?=[0-9])", "*", expression)


def _skip_space(text: str, index: int) -> int:
    while index < len(text) and text[index] == " ":
        index += 1
    return index


_SAFE = {"sqrt": math.sqrt, "pi": math.pi, "__builtins__": {}}


def answer_value(text: str) -> float | None:
    """The number a LaTeX answer denotes, or None when it is not one."""
    expression = _latex_to_expression(text.strip())
    if not expression or not re.fullmatch(r"[0-9.+\-*/()a-z]+", expression):
        return None
    if set(re.findall(r"[a-z]+", expression)) - {"sqrt", "pi"}:
        return None
    try:
        value = float(eval(expression, _SAFE))  # noqa: S307 -- only digits, operators, sqrt and pi pass above
    except (ArithmeticError, SyntaxError, TypeError, ValueError):
        return None
    return value if math.isfinite(value) else None


def _tolerance(reference: str, value: float) -> float:
    plain = re.fullmatch(r"\s*-?\d+(?:\.(\d+))?\s*", reference)
    if plain:
        decimals = len(plain.group(1) or "")
        # A rounded reference takes any answer that rounds to it; an integer, only itself.
        return 0.5 * 10 ** (-decimals) + 1e-9 if decimals else 1e-6 * max(1.0, abs(value))
    return 1e-4 * max(1.0, abs(value))


def score_response(response: str, answer: str) -> tuple[float, dict[str, float]]:
    response = re.sub(r"<think>.*?</think>", " ", response, flags=re.DOTALL)
    given = boxed_answer(response)
    boxed = float(given is not None)
    reference = answer_value(answer)
    correct = 0.0
    if given is not None:
        value = answer_value(given)
        if value is not None and reference is not None:
            correct = float(abs(value - reference) <= _tolerance(answer, reference))
        elif given.replace(" ", "") == answer.replace(" ", ""):
            correct = 1.0
    return correct, {"correct": correct, "boxed": boxed}


# ─── Task ────────────────────────────────────────────────────────────────────


@dataclass
class GeometryAccuracyEvaluator:
    prompts: list[ModelInput]
    answers: list[str]
    tokenizer: Any
    sampling_params: dict = field(default_factory=dict)
    name: str = "test/env/all"

    def __call__(self, client: Any, job_id: str) -> dict[str, float]:
        if not self.prompts:
            return {}
        request_id = client.generate(job_id, prompts=self.prompts, sampling_params=self.sampling_params)
        results = client.poll_request(job_id, request_id)["results"]
        if len(results) != len(self.prompts):
            raise RuntimeError(f"asked for {len(self.prompts)} completions, got {len(results)}")
        scores = []
        for result, answer in zip(results, self.answers):
            text = result.get("text") or self.tokenizer.decode(result.get("token_ids") or [])
            scores.append(score_response(text, answer)[1])
        return {
            f"{self.name}/correct": sum(s["correct"] for s in scores) / len(scores),
            f"{self.name}/boxed": sum(s["boxed"] for s in scores) / len(scores),
            f"{self.name}/num_examples": float(len(scores)),
        }


@dataclass
class GeometryTask:
    model: str
    n_train: int = 2101
    n_test: int = 128
    # "server" sends the PNG for the training job to preprocess as the sampler did; "client" sends the
    # tensors this task makes with the model's Hugging Face processor (Qwen-VL layout only).
    media_preprocessing: str = "server"
    name: str = "Geometry3K"
    evaluation_name: str = "Geometry3K (test split)"
    # The prompts come from the model's processor or chat template, not from a tinker-cookbook renderer.
    builds_own_prompts: ClassVar[bool] = True
    evaluate_task: ClassVar[str] = "geometry3k"

    def __post_init__(self) -> None:
        if self.media_preprocessing not in MEDIA_PREPROCESSING:
            raise ValueError(
                f"media_preprocessing must be one of {list(MEDIA_PREPROCESSING)}, got {self.media_preprocessing!r}"
            )
        if is_inkling(self.model) and self.media_preprocessing != "server":
            raise ValueError(
                f"{self.model} takes media_preprocessing=server only: its Hugging Face processor has no "
                f"Qwen-VL pixel_values / image_grid_thw layout for client preprocessing"
            )

    @cached_property
    def tokenizer(self):
        if is_inkling(self.model):
            from transformers import AutoTokenizer

            return AutoTokenizer.from_pretrained(self.model)
        return self.processor.tokenizer

    @cached_property
    def processor(self):
        from transformers import AutoProcessor

        processor = AutoProcessor.from_pretrained(self.model, trust_remote_code=True)
        if getattr(processor, "image_token", None) is None:
            raise ValueError(f"{self.model}'s processor has no image token")
        return processor

    def load(self, *, seed: int) -> GeometryProblems:
        del seed
        logger.info("Loading %s: %d training and %d test problems", DATASET, self.n_train, self.n_test)
        return load_geometry_problems(self.n_train, self.n_test)

    def _chat_text(self, problem: GeometryProblem) -> str:
        content = [{"type": "image"}, {"type": "text", "text": f"{problem.question}\n\n{INSTRUCTION}"}]
        return self.processor.apply_chat_template(
            [{"role": "user", "content": content}], add_generation_prompt=True, tokenize=False, enable_thinking=False
        )

    def _inkling_model_input(self, problem: GeometryProblem) -> ModelInput:
        """Inkling's template text before the image marker, the diagram, then the text after its pads."""
        png = _png(problem.image)
        image_url = "data:image/png;base64," + base64.b64encode(png).decode()
        content = [
            {"type": "image", "image": image_url},
            {"type": "text", "text": f"{problem.question}\n\n{INSTRUCTION}"},
        ]
        text = self.tokenizer.apply_chat_template(
            [{"role": "user", "content": content}],
            add_generation_prompt=True,
            tokenize=False,
            reasoning_effort="none",
        )
        ids = list(self.tokenizer.encode(text, add_special_tokens=False))
        markers = [
            index
            for index in range(len(ids) - 1)
            if ids[index] == inkling_chat.IMAGE_MARKER_ID and ids[index + 1] == inkling_chat.IMAGE_PAD_ID
        ]
        if len(markers) != 1:
            raise ValueError(f"Inkling's template rendered {len(markers)} images for one diagram")
        (marker,) = markers
        after = marker + 2
        while after < len(ids) and ids[after] == inkling_chat.IMAGE_PAD_ID:
            after += 1
        return ModelInput(
            chunks=(
                EncodedTextChunk(tokens=tuple(ids[:marker])),
                # The chunk stands for the marker and its pads, as the sampler expands it.
                ImageChunk(data=png, format="png", expected_tokens=1 + inkling_chat.tiles(png)),
                EncodedTextChunk(tokens=tuple(ids[after:])),
            )
        )

    def model_input(self, problem: GeometryProblem) -> ModelInput:
        """Text up to the image marker, the diagram, then the rest; the sampler writes the image tokens."""
        if is_inkling(self.model):
            return self._inkling_model_input(problem)
        before, after = self._chat_text(problem).split(self.processor.image_token, 1)
        tokenizer = self.processor.tokenizer
        return ModelInput(
            chunks=(
                EncodedTextChunk(tokens=tuple(tokenizer.encode(before, add_special_tokens=False))),
                ImageChunk(data=problem.image, format=problem.image_format),
                EncodedTextChunk(tokens=tuple(tokenizer.encode(after, add_special_tokens=False))),
            )
        )

    def build_prompt(self, problem: GeometryProblem, renderer) -> MediaPrompt:
        import io

        from PIL import Image

        del renderer
        if is_inkling(self.model):
            return MediaPrompt(model_input=self.model_input(problem), kind="image", token_id=inkling_chat.IMAGE_PAD_ID)
        token_id = int(self.processor.image_token_id)
        if self.media_preprocessing == "server":
            return MediaPrompt(model_input=self.model_input(problem), kind="image", token_id=token_id)
        image = Image.open(io.BytesIO(problem.image)).convert("RGB")
        encoded = self.processor(text=[self._chat_text(problem)], images=[image], return_tensors="pt")
        if "image_grid_thw" not in encoded:
            raise ValueError(
                f"client preprocessing takes processors with Qwen-VL's pixel_values / image_grid_thw layout; "
                f"{self.model}'s returned {sorted(encoded)}; use media_preprocessing=server"
            )
        media = {"pixel_values": encoded["pixel_values"], "image_grid_thw": encoded["image_grid_thw"]}
        return MediaPrompt(model_input=self.model_input(problem), kind="image", token_id=token_id, media=media)

    def score_response(
        self,
        response: str,
        answer: str,
        *,
        result: dict,
        max_tokens: int | None,
    ) -> tuple[float, dict[str, float]]:
        del max_tokens
        if not response:
            response = self.tokenizer.decode(result.get("token_ids") or [])
        return score_response(response, answer)

    def make_evaluator(
        self,
        test_problems: list[tuple[GeometryProblem, str]],
        renderer,
        *,
        sampling_params: dict,
        n_test: int | None,
    ) -> GeometryAccuracyEvaluator:
        del renderer
        if n_test is not None:
            test_problems = test_problems[:n_test]
        return GeometryAccuracyEvaluator(
            prompts=[self.model_input(problem) for problem, _ in test_problems],
            answers=[answer for _, answer in test_problems],
            tokenizer=self.tokenizer,
            sampling_params=sampling_params,
        )
