# Copyright 2025 Snowflake Inc.
# SPDX-License-Identifier: Apache-2.0

"""Synthetic video question answering for the GRPO runner.

Each clip is a 32-frame MP4 of one to three squares of one colour moving across a grey field in one
direction. Its question asks which way they move, what colour they are, or how many there are, and the
answer is one word, so a reward is an exact match and needs no grader.

A prompt goes to the sampler as text, video and text ``ModelInput`` chunks: the sampler decodes the MP4,
picks its frames and expands them into the model's video tokens, and returns the expanded ids, which the
trained rollout starts from. By default (``media_preprocessing="server"``) the training batch carries the
MP4 itself, and the training job decodes and processes it with vLLM and the sampling job's media settings,
as the sampler did. With ``media_preprocessing="client"`` the client prepares the clip instead: decoded with
PyAV at the frame indices vLLM's video loader picks (32, evenly spaced), run through the model's Hugging
Face processor, and laid out as the training batch takes it. That layout is Nemotron-H Omni's (Nemotron 3.5
Super VL): frames paired into tubelets, each cut into row-major ``(2C, 16, 16)`` patches, with
``video_grid_thw`` rows of ``[tubelets, H/16, W/16]``, and the video's embeddings in its image-token
positions.
"""

from __future__ import annotations

import io
import logging
import os
import random
import re
import tempfile
from dataclasses import dataclass
from dataclasses import field
from functools import cached_property
from typing import Any

from cortex_training.client import MEDIA_INPUT_ENV
from cortex_training.client.model_input import EncodedTextChunk
from cortex_training.client.model_input import ModelInput
from cortex_training.client.model_input import VideoChunk
from recipes.utils import MEDIA_PREPROCESSING
from recipes.utils import MediaPrompt

logger = logging.getLogger(__name__)

# vLLM's generic video loader samples this many frames, evenly spaced, from any clip.
SAMPLER_FRAMES = 32
FPS = 8
SIZE = 256
SQUARE = 40
TRAVEL = 120
LANES = (16, 108, 200)
BACKGROUND = (128, 128, 128)
COLORS = {
    "red": (220, 30, 30),
    "green": (30, 170, 40),
    "blue": (30, 60, 220),
    "yellow": (230, 200, 20),
}
DIRECTIONS = {"left": (-1, 0), "right": (1, 0), "up": (0, -1), "down": (0, 1)}
COUNT_WORDS = {"one": "1", "two": "2", "three": "3"}
KINDS = ("direction", "color", "count")


@dataclass(frozen=True)
class VideoProblem:
    """One clip, one question about it and its one-word answer."""

    kind: str
    question: str
    answer: str
    mp4: bytes


@dataclass
class VideoProblems:
    train: list[tuple[VideoProblem, str]]
    test: list[tuple[VideoProblem, str]] | None


def render_clip(color: str, count: int, direction: str, rng: random.Random) -> bytes:
    """An MP4 (H.264, moov first) of ``count`` squares of ``color`` moving ``TRAVEL`` pixels toward ``direction``."""
    import av
    import numpy as np

    dx, dy = DIRECTIONS[direction]
    step = dx or dy
    # Where a square may start along the motion so the whole move stays in frame.
    low, high = (TRAVEL, SIZE - SQUARE) if step < 0 else (0, SIZE - SQUARE - TRAVEL)
    # Each square gets its own lane across the motion, so squares never overlap and the count is unambiguous.
    lanes = rng.sample(LANES, count)
    starts = [(rng.randint(low, high), lane) if dx else (lane, rng.randint(low, high)) for lane in lanes]
    fd, path = tempfile.mkstemp(suffix=".mp4")
    os.close(fd)
    try:
        out = av.open(path, "w", options={"movflags": "+faststart"})
        stream = out.add_stream("libx264", rate=FPS)
        stream.width = stream.height = SIZE
        stream.pix_fmt = "yuv420p"
        for i in range(SAMPLER_FRAMES):
            frame = np.full((SIZE, SIZE, 3), BACKGROUND, np.uint8)
            shift = round(i * TRAVEL / (SAMPLER_FRAMES - 1))
            for x, y in starts:
                x, y = x + dx * shift, y + dy * shift
                frame[y : y + SQUARE, x : x + SQUARE] = COLORS[color]
            for packet in stream.encode(av.VideoFrame.from_ndarray(frame, format="rgb24")):
                out.mux(packet)
        for packet in stream.encode():
            out.mux(packet)
        out.close()
        with open(path, "rb") as clip:
            return clip.read()
    finally:
        os.unlink(path)


def make_problem(rng: random.Random) -> VideoProblem:
    color, direction = rng.choice(sorted(COLORS)), rng.choice(sorted(DIRECTIONS))
    count, kind = rng.randint(1, 3), rng.choice(KINDS)
    them = "the square" if count == 1 else "the squares"
    if kind == "direction":
        question = f"Which way does {them} move: left, right, up or down? Answer with one word."
        answer = direction
    elif kind == "color":
        question = f"What color {'is' if count == 1 else 'are'} {them}? Answer with one word."
        answer = color
    else:
        question = "How many squares are there? Answer with one number."
        answer = str(count)
    return VideoProblem(kind=kind, question=question, answer=answer, mp4=render_clip(color, count, direction, rng))


def load_video_problems(n_train: int, n_test: int, seed: int) -> VideoProblems:
    train_rng, test_rng = random.Random(seed), random.Random(seed + 1)
    train = [make_problem(train_rng) for _ in range(n_train)]
    test = [make_problem(test_rng) for _ in range(n_test)]
    return VideoProblems(
        train=[(problem, problem.answer) for problem in train],
        test=[(problem, problem.answer) for problem in test] or None,
    )


def sampled_frames(mp4: bytes):
    """The clip's frames at the indices vLLM's video loader picks: ``SAMPLER_FRAMES`` evenly spaced."""
    import av
    import numpy as np

    with av.open(io.BytesIO(mp4)) as container:
        frames = np.stack([frame.to_ndarray(format="rgb24") for frame in container.decode(video=0)])
    return frames[np.linspace(0, len(frames) - 1, SAMPLER_FRAMES, dtype=int)]


def given_answer(response: str) -> str:
    """The response's first word, lower-cased, with a spelled-out count turned into its digit."""
    response = re.sub(r"<think>.*?</think>", " ", response, flags=re.DOTALL)
    match = re.search(r"[A-Za-z0-9]+", response)
    word = match.group(0).lower() if match else ""
    return COUNT_WORDS.get(word, word)


def score_response(response: str, answer: str) -> tuple[float, dict[str, float]]:
    correct = float(given_answer(response) == answer)
    return correct, {"correct": correct}


@dataclass
class VideoAccuracyEvaluator:
    prompts: list[ModelInput]
    answers: list[str]
    kinds: list[str]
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
        per_kind: dict[str, list[float]] = {}
        for result, answer, kind in zip(results, self.answers, self.kinds):
            text = result.get("text") or self.tokenizer.decode(result.get("token_ids") or [])
            per_kind.setdefault(kind, []).append(score_response(text, answer)[0])
        everything = [value for values in per_kind.values() for value in values]
        metrics = {f"{self.name}/correct": sum(everything) / len(everything)}
        metrics.update({f"{self.name}/correct_{kind}": sum(v) / len(v) for kind, v in sorted(per_kind.items())})
        metrics[f"{self.name}/num_examples"] = float(len(everything))
        return metrics


@dataclass
class VideoQATask:
    model: str
    n_train: int = 512
    n_test: int = 64
    # "server" sends the MP4 for the training job to preprocess as the sampler did; "client" sends the
    # tensors this task makes with the model's Hugging Face processor.
    media_preprocessing: str = "server"
    name: str = "synthetic video QA"
    evaluation_name: str = "synthetic video QA (held out)"

    def __post_init__(self) -> None:
        if os.environ.get(MEDIA_INPUT_ENV, "").strip().lower() not in {"1", "true", "yes", "on"}:
            raise RuntimeError(
                f"video prompts are an internal-only client capability; set {MEDIA_INPUT_ENV}=1 to run this example"
            )
        if self.media_preprocessing not in MEDIA_PREPROCESSING:
            raise ValueError(
                f"media_preprocessing must be one of {list(MEDIA_PREPROCESSING)}, got {self.media_preprocessing!r}"
            )

    @cached_property
    def processor(self):
        from transformers import AutoProcessor

        processor = AutoProcessor.from_pretrained(self.model)
        if getattr(processor, "video_token", None) is None:
            raise ValueError(f"{self.model}'s processor has no video token")
        return processor

    def load(self, *, seed: int) -> VideoProblems:
        logger.info("Rendering %d training and %d held-out clips", self.n_train, self.n_test)
        return load_video_problems(self.n_train, self.n_test, seed)

    def _chat_text(self, problem: VideoProblem) -> str:
        messages = [{"role": "user", "content": [{"type": "video"}, {"type": "text", "text": problem.question}]}]
        return self.processor.apply_chat_template(
            messages, add_generation_prompt=True, tokenize=False, enable_thinking=False
        )

    def model_input(self, problem: VideoProblem) -> ModelInput:
        """Text up to the video marker, the clip, then the rest; the sampler writes the video tokens."""
        before, after = self._chat_text(problem).split(self.processor.video_token, 1)
        tokenizer = self.processor.tokenizer
        return ModelInput(
            chunks=(
                EncodedTextChunk(tokens=tuple(tokenizer.encode(before, add_special_tokens=False))),
                VideoChunk(data=problem.mp4, format="mp4"),
                EncodedTextChunk(tokens=tuple(tokenizer.encode(after, add_special_tokens=False))),
            )
        )

    def build_prompt(self, problem: VideoProblem, renderer) -> MediaPrompt:
        import torch

        del renderer
        token_id = int(self.processor.image_token_id)
        if self.media_preprocessing == "server":
            return MediaPrompt(model_input=self.model_input(problem), kind="video", token_id=token_id)
        encoded = self.processor(text=[self._chat_text(problem)], videos=[sampled_frames(problem.mp4)], return_tensors="pt")
        values = encoded["pixel_values_videos"]
        if values.ndim != 5:
            raise ValueError(
                "this example lays out Nemotron-H Omni video tubelets; the processor returned "
                f"pixel_values_videos of shape {tuple(values.shape)}"
            )
        tubelets = values[0]
        t, channels, height, width = tubelets.shape
        patch = self.processor.video_processor.patch_size
        h, w = height // patch, width // patch
        rows = tubelets.reshape(t, channels, h, patch, w, patch).permute(0, 2, 4, 1, 3, 5)
        media = {
            # The vision tower runs in bf16; casting here halves the request without changing what it computes.
            "pixel_values_videos": rows.reshape(t * h * w, channels * patch * patch).to(torch.bfloat16),
            "video_grid_thw": torch.tensor([[t, h, w]]),
        }
        return MediaPrompt(model_input=self.model_input(problem), kind="video", token_id=token_id, media=media)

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
            response = self.processor.tokenizer.decode(result.get("token_ids") or [])
        return score_response(response, answer)

    def make_evaluator(
        self,
        test_problems: list[tuple[VideoProblem, str]],
        renderer,
        *,
        sampling_params: dict,
        n_test: int | None,
    ) -> VideoAccuracyEvaluator:
        del renderer
        if n_test is not None:
            test_problems = test_problems[:n_test]
        return VideoAccuracyEvaluator(
            prompts=[self.model_input(problem) for problem, _ in test_problems],
            answers=[answer for _, answer in test_problems],
            kinds=[problem.kind for problem, _ in test_problems],
            tokenizer=self.processor.tokenizer,
            sampling_params=sampling_params,
        )
