# Copyright 2025 Snowflake Inc.
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for chunked concurrent /generate requests (by prompt count and media count)."""

from __future__ import annotations

from contextlib import nullcontext
from types import SimpleNamespace

import pytest

from cortex_training.model_input import EncodedTextChunk
from cortex_training.model_input import ImageChunk
from cortex_training.model_input import ModelInput
from recipes.rl_quickstart import runner
from recipes.utils import MediaPrompt
from recipes.utils import generate_results


def _image_prompt(*tags: bytes) -> ModelInput:
    chunks: list = [EncodedTextChunk(tokens=[1, 2])]
    for tag in tags:
        chunks.append(ImageChunk(data=tag, format="png"))
    chunks.append(EncodedTextChunk(tokens=[3]))
    return ModelInput(chunks=chunks)


def _rl_body(*, dp_gpus: int = 1, sp_size: int = 1, max_seq_len: int = 64) -> dict:
    return {
        "sub_job_configs": [
            {
                "job_type": "training",
                "model_name": "Qwen/Qwen3-8B",
                "seed": 42,
                "training_config": {
                    "n_gpus": dp_gpus,
                    "sp_size": sp_size,
                    "max_seq_len": max_seq_len,
                    "optimizer": {"lr": 1e-5},
                },
            },
            {
                "job_type": "sampling",
                "model_name": "Qwen/Qwen3-8B",
                "seed": 42,
                "inference_config": {"max_seq_len": max_seq_len},
            },
        ]
    }


def test_single_call_under_cap():
    calls: list[tuple[list, object]] = []

    class _Client:
        def generate(self, job_id, *, prompts, sampling_params):
            calls.append((list(prompts), sampling_params))
            return "req-0"

        def poll_request(self, job_id, request_id):
            return {"results": [{"text": f"r{i}"} for i in range(len(calls[-1][0]))]}

    prompts = [_image_prompt(b"a"), _image_prompt(b"b")]
    out = generate_results(_Client(), "job-1", prompts, {"max_tokens": 8}, max_media_items_per_request=2)
    assert len(calls) == 1
    assert [r["text"] for r in out] == ["r0", "r1"]


def test_submits_all_chunks_concurrently_before_polling_and_slices_per_prompt_params():
    events: list[str] = []
    submitted: dict[str, list[dict]] = {}

    class _Client:
        def generate(self, job_id, *, prompts, sampling_params):
            req_id = f"req-{len(submitted)}"
            events.append(f"generate:{req_id}:{len(prompts)}")
            submitted[req_id] = list(sampling_params)
            return req_id

        def poll_request(self, job_id, request_id):
            events.append(f"poll:{request_id}")
            return {"results": [{"sample_id": p["sample_id"]} for p in submitted[request_id]]}

    prompts = [_image_prompt(bytes([i])) for i in range(5)]
    params = [{"max_tokens": 8, "sample_id": f"s-{i}"} for i in range(5)]
    out = generate_results(_Client(), "job-1", prompts, params, max_media_items_per_request=2)

    assert events == [
        "generate:req-0:2",
        "generate:req-1:2",
        "generate:req-2:1",
        "poll:req-0",
        "poll:req-1",
        "poll:req-2",
    ]
    assert [r["sample_id"] for r in out] == [f"s-{i}" for i in range(5)]


def test_splits_by_prompt_count_and_leaves_single_prompt_media_limit_to_server():
    sizes: list[int] = []

    class _Client:
        def generate(self, job_id, *, prompts, sampling_params):
            req_id = f"req-{len(sizes)}"
            sizes.append(len(prompts))
            return req_id

        def poll_request(self, job_id, request_id):
            idx = int(request_id.split("-")[1])
            return {"results": [{"ok": True} for _ in range(sizes[idx])]}

    # Split text prompts by max_prompts_per_request.
    out = generate_results(_Client(), "job-1", [[1], [2], [3], [4], [5]], {"max_tokens": 4}, max_prompts_per_request=2)
    assert sizes == [2, 2, 1]
    assert len(out) == 5

    # A single prompt with more media items than max_media_items_per_request goes in its own chunk
    # so the server's per-prompt validation reports the exact limit.
    sizes.clear()
    out = generate_results(
        _Client(),
        "job-1",
        [_image_prompt(b"a", b"b", b"c"), _image_prompt(b"d")],
        {"max_tokens": 4},
        max_media_items_per_request=2,
    )
    assert sizes == [1, 1]
    assert len(out) == 2


def test_validates_arguments():
    with pytest.raises(ValueError, match="max_prompts_per_request"):
        generate_results(SimpleNamespace(), "job-1", [[1, 2]], {}, max_prompts_per_request=0)
    with pytest.raises(ValueError, match="max_media_items_per_request"):
        generate_results(SimpleNamespace(), "job-1", [[1, 2]], {}, max_media_items_per_request=0)
    with pytest.raises(ValueError, match="must match prompts"):
        generate_results(SimpleNamespace(), "job-1", [[1, 2], [3, 4]], [{}])


def test_runner_chunks_large_media_generate_batch_concurrently(monkeypatch):
    pytest.importorskip("chz")
    from recipes.rl_quickstart.math_grpo import train as math_train

    body = _rl_body(dp_gpus=1, sp_size=1)
    events: list[str] = []
    chunk_sizes: dict[str, int] = {}
    chunk_starts: dict[str, int] = {}
    chunk_params: list[dict] = []
    client_options: list[dict] = []
    training_contexts: list[dict] = []
    img_prompt = MediaPrompt(model_input=_image_prompt(b"img"), kind="image", token_id=99)

    class _Client:
        def generate(self, job_id, *, prompts, sampling_params):
            req_id = f"req-{len(chunk_sizes)}"
            chunk_starts[req_id] = sum(chunk_sizes.values())
            chunk_sizes[req_id] = len(prompts)
            chunk_params.append(dict(sampling_params))
            events.append(f"generate:{len(prompts)}")
            return req_id

        def poll_request(self, job_id, request_id):
            events.append(f"poll:{request_id}")
            n = chunk_sizes[request_id]
            start = chunk_starts[request_id]
            return {
                "results": [
                    {
                        "text": "good" if (start + i) % 2 == 0 else "bad",
                        "token_ids": [20],
                        "prompt_token_ids": [1, 99, 3],
                        "logprobs": [-(start + i + 1) / 1000],
                    }
                    for i in range(n)
                ]
            }

    class _Task:
        name = evaluation_name = "big-media"

        def load(self, *, seed):
            return SimpleNamespace(train=[(f"p{i}", "good") for i in range(150)], test=None)

        def build_prompt(self, problem, renderer):
            return img_prompt

        def score_response(self, response, answer, *, result, max_tokens):
            return (1.0 if response == answer else 0.0), {}

    renderer = SimpleNamespace(get_stop_sequences=lambda: ["<|im_end|>"])
    tokenizer = SimpleNamespace(pad_token_id=0, eos_token_id=0)
    ml_logger = SimpleNamespace(log_metrics=lambda *args, **kwargs: None, close=lambda: None)

    monkeypatch.setattr(runner, "job_body", lambda config: body)
    monkeypatch.setattr(runner, "write_job_record", lambda config, body: None)
    monkeypatch.setattr(runner, "build_renderer", lambda model, renderer_name=None: (tokenizer, renderer, "fake"))
    monkeypatch.setattr(runner, "make_client", lambda *args, **kwargs: client_options.append(kwargs) or _Client())
    monkeypatch.setattr(runner, "running_job", lambda client, body, job_id=None: nullcontext("job-1"))
    monkeypatch.setattr(runner, "setup_logging", lambda *args, **kwargs: nullcontext(ml_logger))
    monkeypatch.setattr(
        runner,
        "forward_backward_step",
        lambda *args, **kwargs: training_contexts.append(kwargs["context"]) or ({"avg_loss": 0.0}, {}),
    )
    monkeypatch.setattr(runner, "sync_weights", lambda *args, **kwargs: None)
    monkeypatch.setattr(runner, "save_example_checkpoints", lambda *args, **kwargs: {})
    monkeypatch.setattr(runner, "log_saved_checkpoints", lambda **kwargs: None)

    config = math_train.Config(
        problems_per_batch=150, group_size=2, max_steps=1, eval_every=0, poll_timeout=90.0, use_sampler_logprobs=True
    )
    runner.train(config, _Task())

    assert client_options == [{"poll_timeout": 90.0}]
    assert events == ["generate:256", "generate:44", "poll:req-0", "poll:req-1"]
    assert all(params["logprobs"] == 0 and params["return_sampled_logprobs_only"] for params in chunk_params)
    shifted = training_contexts[0]["old_log_probs_shifted"]
    assert shifted.shape == (300, 4)
    for index in (0, 255, 256, 299):
        assert shifted[index].tolist() == pytest.approx([0.0, 0.0, -(index + 1) / 1000, 0.0])
