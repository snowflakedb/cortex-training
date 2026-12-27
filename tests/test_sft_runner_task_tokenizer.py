# Copyright 2025 Snowflake Inc.
# SPDX-License-Identifier: Apache-2.0

"""The SFT runner's tokenizer hook: a task with ``tokenizer()`` renders its own rows; one without gets ``build_renderer``."""

from __future__ import annotations

from contextlib import contextmanager
from contextlib import nullcontext
from types import SimpleNamespace

import pytest

datasets = pytest.importorskip("datasets")

from recipes.sft_quickstart import runner  # noqa: E402
from recipes.utils import TrainSequence  # noqa: E402


class _Config(SimpleNamespace):
    """A runner config; a class of its own so the runner finds no example overrides.json for it."""


def _config() -> _Config:
    return _Config(
        config="unused",
        connection=None,
        job_id=None,
        model="Qwen/Qwen3.5-4B",
        context="standard",
        hardware="h200",
        lora=False,
        job_config=None,
        lr=1e-5,
        train_batch_size=2,
        max_seq_len=64,
        pad_to_max_length=False,
        max_steps=1,
        debug_image_tag=None,
        enable_thinking=False,
        renderer_name=None,
    )


def _train(monkeypatch, task, *, build_renderer):
    renderers = []
    steps = []

    @contextmanager
    def running_job(client, body, job_id=None):
        yield "job"

    def forward_backward_step(client, job_id, kwargs, **step):
        steps.append(kwargs)
        return {"avg_loss": 1.0, "metrics": {}}, {"global_steps": 1}

    def fake_build_renderer(*args, **kwargs):
        renderers.append((args, kwargs))
        return build_renderer()

    monkeypatch.setattr(runner, "build_renderer", fake_build_renderer)
    monkeypatch.setattr(runner, "make_client", lambda *args, **kwargs: object())
    monkeypatch.setattr(runner, "running_job", running_job)
    monkeypatch.setattr(
        runner,
        "setup_logging",
        lambda *args, **kwargs: nullcontext(SimpleNamespace(log_metrics=lambda metrics, step: None, close=lambda: None)),
    )
    monkeypatch.setattr(runner, "forward_backward_step", forward_backward_step)
    monkeypatch.setattr(runner, "save_example_checkpoints", lambda client, job_id: {"weights-only": {}})
    monkeypatch.setattr(runner, "log_saved_checkpoints", lambda **kwargs: None)
    runner.train(_config(), task)
    return renderers, steps


def _task(seen_renderers, **hooks):
    def build_sequence(row, renderer, max_seq_len):
        seen_renderers.append(renderer)
        length = 3 if row["index"] == 0 else 5
        return TrainSequence(input_ids=[1] * length, loss_mask=[1.0] * (length - 1) + [0.0])

    return SimpleNamespace(
        name="fake",
        load_dataset=lambda n_train: datasets.Dataset.from_dict({"index": list(range(n_train))}),
        build_sequence=build_sequence,
        sample_prompt=lambda: None,
        **hooks,
    )


def _no_renderer():
    pytest.fail("build_renderer was called for a task with its own tokenizer")


@pytest.mark.parametrize(
    ("pad_token_id", "eos_token_id", "pad"),
    [(199999, 200006, 199999), (None, 200006, 200006), (0, 7, 0)],
)
def test_a_task_tokenizer_replaces_the_renderer_and_pads_with_its_pad_then_eos(
    monkeypatch, pad_token_id, eos_token_id, pad
):
    seen = []
    tokenizer = SimpleNamespace(pad_token_id=pad_token_id, eos_token_id=eos_token_id)
    task = _task(seen, tokenizer=lambda: tokenizer)
    renderers, steps = _train(monkeypatch, task, build_renderer=_no_renderer)
    assert renderers == []
    assert seen == [None, None]
    (kwargs,) = steps
    assert kwargs["input_ids"][0].tolist() == [1, 1, 1, pad, pad]


def test_a_task_tokenizer_without_a_pad_or_an_eos_is_refused_before_any_job(monkeypatch):
    tokenizer = SimpleNamespace(pad_token_id=None, eos_token_id=None)
    task = _task([], tokenizer=lambda: tokenizer)
    with pytest.raises(ValueError, match="fake's tokenizer has neither a pad nor an eos token id"):
        _train(monkeypatch, task, build_renderer=_no_renderer)


def test_a_task_without_a_tokenizer_builds_the_models_renderer_as_before(monkeypatch):
    seen = []
    renderer = object()
    tokenizer = SimpleNamespace(pad_token_id=None, eos_token_id=8)
    renderers, steps = _train(monkeypatch, _task(seen), build_renderer=lambda: (tokenizer, renderer, "fake"))
    assert renderers == [(("Qwen/Qwen3.5-4B",), {"renderer_name": None, "enable_thinking": False})]
    assert seen == [renderer, renderer]
    (kwargs,) = steps
    assert kwargs["input_ids"][0].tolist() == [1, 1, 1, 8, 8]


def test_a_task_without_a_tokenizer_keeps_the_old_falsy_pad_rule(monkeypatch):
    # The renderer path keeps `pad_token_id or eos_token_id`, byte for byte.
    seen = []
    tokenizer = SimpleNamespace(pad_token_id=0, eos_token_id=8)
    _, steps = _train(monkeypatch, _task(seen), build_renderer=lambda: (tokenizer, object(), "fake"))
    assert steps[0]["input_ids"][0].tolist() == [1, 1, 1, 8, 8]
