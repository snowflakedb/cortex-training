# Copyright 2025 Snowflake Inc.
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for sampler log-prob extraction, shifted_tensor alignment, and RL runner wiring."""

from __future__ import annotations

from contextlib import nullcontext
from types import SimpleNamespace

import pytest
import torch

from recipes.rl_quickstart import runner
from recipes.utils import collate
from recipes.utils import sampled_token_logprobs
from recipes.utils import sequence_from_rollout
from recipes.utils import shifted_rollout_logprobs
from recipes.utils import shifted_tensor


def _rl_body(*, dp_gpus: int = 3, sp_size: int = 1, max_seq_len: int = 64) -> dict:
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


def test_sampled_token_logprobs_accepts_flat_and_dict_formats():
    assert sampled_token_logprobs({"token_ids": [5, 6], "logprobs": [-0.5, -1.25]}) == [-0.5, -1.25]
    dict_int = {"token_ids": [5, 6], "logprobs": [{5: {"logprob": -0.2}}, {6: {"logprob": -0.8}}]}
    assert sampled_token_logprobs(dict_int) == [-0.2, -0.8]
    dict_str = {"token_ids": [5, 6], "logprobs": [{"5": {"logprob": -0.3}}, {"6": {"logprob": -0.9}}]}
    assert sampled_token_logprobs(dict_str) == [-0.3, -0.9]


def test_sampled_token_logprobs_rejects_malformed_and_invalid_values():
    with pytest.raises(ValueError, match="no 'logprobs'"):
        sampled_token_logprobs({"token_ids": [5]})
    with pytest.raises(ValueError, match="sequence"):
        sampled_token_logprobs({"token_ids": [5], "logprobs": "bad"})
    with pytest.raises(ValueError, match="1 logprob positions for 2"):
        sampled_token_logprobs({"token_ids": [5, 6], "logprobs": [-0.1]})
    with pytest.raises(ValueError, match="token 6 is missing"):
        sampled_token_logprobs({"token_ids": [5, 6], "logprobs": [{5: {"logprob": -0.1}}, {9: {"logprob": -0.2}}]})
    with pytest.raises(ValueError, match="finite and non-positive"):
        sampled_token_logprobs({"token_ids": [5], "logprobs": [0.1]})
    with pytest.raises(ValueError, match="finite and non-positive"):
        sampled_token_logprobs({"token_ids": [5], "logprobs": [float("nan")]})


def test_shifted_rollout_logprobs_and_shifted_tensor_alignment():
    seq_a = sequence_from_rollout([10, 11, 12], [20, 21], advantage=0.5)
    seq_b = sequence_from_rollout([10, 11], [22], advantage=-0.5)
    _, context = collate([seq_a, seq_b], pad_token_id=0, max_seq_len=8)
    rows = [
        shifted_rollout_logprobs(3, [-0.4, -0.8]),
        shifted_rollout_logprobs(2, [-1.5]),
    ]
    shifted = shifted_tensor(rows, context["loss_mask"])
    assert shifted.dtype == torch.float32
    assert shifted.shape == context["loss_mask"].shape
    assert shifted.tolist() == [
        pytest.approx([0.0, 0.0, -0.4, -0.8, 0.0]),
        pytest.approx([0.0, -1.5, 0.0, 0.0, 0.0]),
    ]


def test_runner_wires_sampler_logprobs_and_zeros_padding_rows(monkeypatch):
    pytest.importorskip("chz")
    from recipes.rl_quickstart.math_grpo import train as math_train

    body = _rl_body(dp_gpus=3, sp_size=1)
    logged_metrics: list[tuple[int, dict]] = []
    generate_calls: list[dict] = []
    step_calls: list[dict] = []
    client_options: list[dict] = []

    class _Client:
        def generate(self, job_id, *, prompts, sampling_params):
            generate_calls.append({"prompts": list(prompts), "sampling_params": dict(sampling_params)})
            return "req-1"

        def poll_request(self, job_id, request_id):
            return {
                "results": [
                    {"text": "good", "token_ids": [20, 21], "logprobs": [-0.2, -0.4]},
                    {"text": "bad", "token_ids": [22], "logprobs": [-0.9]},
                    {"text": "tie", "token_ids": [23, 24], "logprobs": [-0.5, -0.6]},
                    {"text": "tie", "token_ids": [25], "logprobs": [-0.7]},
                ]
            }

    class _Task:
        name = evaluation_name = "synthetic"

        def load(self, *, seed):
            return SimpleNamespace(train=[("p0", "good"), ("p1", "good")], test=None)

        def build_prompt(self, problem, renderer):
            return [10, 11]

        def score_response(self, response, answer, *, result, max_tokens):
            return (1.0 if response == answer else 0.0), {}

    renderer = SimpleNamespace(get_stop_sequences=lambda: ["<|im_end|>"])
    tokenizer = SimpleNamespace(pad_token_id=0, eos_token_id=0)
    ml_logger = SimpleNamespace(
        log_metrics=lambda metrics, step: logged_metrics.append((step, dict(metrics))),
        close=lambda: None,
    )

    monkeypatch.setattr(runner, "job_body", lambda config: body)
    monkeypatch.setattr(runner, "write_job_record", lambda config, body: None)
    monkeypatch.setattr(runner, "build_renderer", lambda model, renderer_name=None: (tokenizer, renderer, "fake"))
    monkeypatch.setattr(runner, "make_client", lambda *args, **kwargs: client_options.append(kwargs) or _Client())
    monkeypatch.setattr(runner, "running_job", lambda client, body, job_id=None: nullcontext("job-1"))
    monkeypatch.setattr(runner, "setup_logging", lambda *args, **kwargs: nullcontext(ml_logger))
    monkeypatch.setattr(
        runner,
        "forward_backward_step",
        lambda client, job_id, kwargs, **rest: (
            step_calls.append({"kwargs": kwargs, **rest})
            or ({"avg_loss": 0.1, "metrics": {"trainable_logprob_abs_delta_mean_all": 0.01}}, {})
        ),
    )
    monkeypatch.setattr(runner, "sync_weights", lambda *args, **kwargs: None)
    monkeypatch.setattr(runner, "save_example_checkpoints", lambda *args, **kwargs: {})
    monkeypatch.setattr(runner, "log_saved_checkpoints", lambda **kwargs: None)

    config = math_train.Config(
        problems_per_batch=2,
        group_size=2,
        max_steps=1,
        eval_every=0,
        use_sampler_logprobs=True,
        poll_timeout=90.0,
    )
    runner.train(config, _Task())

    assert client_options == [{"poll_timeout": 90.0}]
    assert generate_calls[0]["sampling_params"]["logprobs"] == 0
    assert generate_calls[0]["sampling_params"]["return_sampled_logprobs_only"] is True
    ctx = step_calls[0]["context"]
    assert ctx["old_log_probs_shifted"].shape == ctx["loss_mask"].shape == (3, 4)
    # Row 2 is a DP padding row with an all-zero loss_mask and all-zero old_log_probs_shifted.
    assert ctx["old_log_probs_shifted"].tolist() == [
        pytest.approx([0.0, -0.2, -0.4, 0.0]),
        pytest.approx([0.0, -0.9, 0.0, 0.0]),
        pytest.approx([0.0, 0.0, 0.0, 0.0]),
    ]
    assert ctx["loss_mask"][2].tolist() == [0.0, 0.0, 0.0, 0.0]
    assert logged_metrics[0][1]["trainable_logprob_abs_delta_mean_all"] == pytest.approx(0.01)


# ─── logprobs_mode on the sampling sub-job ────────────────────────────────────


def _math_config(**settings):
    pytest.importorskip("chz")
    from recipes.rl_quickstart.math_grpo import train as math_train

    return math_train.Config(config="unused", **settings)


def _sampling_vllm_config(body: dict) -> dict | None:
    (sampling,) = [sub for sub in body["sub_job_configs"] if sub["job_type"] == "sampling"]
    return sampling["inference_config"].get("vllm_config")


def _job_file(tmp_path, body: dict) -> str:
    import json

    path = tmp_path / "job.json"
    path.write_text(json.dumps(body), encoding="utf-8")
    return str(path)


def _without_vllm_config(body: dict) -> dict:
    for sub in body["sub_job_configs"]:
        if sub["job_type"] == "sampling":
            sub["inference_config"].pop("vllm_config", None)
    return body


def test_job_body_with_sampler_logprobs_away_from_temperature_one_sets_processed_logprobs_mode():
    off = runner.job_body(_math_config(temperature=1.3))
    on = runner.job_body(_math_config(temperature=1.3, use_sampler_logprobs=True))
    assert _sampling_vllm_config(on)["extra_engine_kwargs"] == {"logprobs_mode": "processed_logprobs"}
    # Nothing else in the body changes.
    vllm_config = dict(_sampling_vllm_config(on))
    del vllm_config["extra_engine_kwargs"]
    assert vllm_config == (_sampling_vllm_config(off) or {})
    assert _without_vllm_config(on) == _without_vllm_config(off)


@pytest.mark.parametrize("top_p", [1.0, 0.9])
def test_job_body_at_temperature_one_is_unchanged_with_sampler_logprobs(top_p):
    # Raw logprobs match the trainer's full-vocabulary recompute at 1.0, whatever top_p is.
    off = runner.job_body(_math_config(temperature=1.0, top_p=top_p))
    assert runner.job_body(_math_config(temperature=1.0, top_p=top_p, use_sampler_logprobs=True)) == off


def test_job_body_without_sampler_logprobs_is_the_built_job(monkeypatch):
    import copy

    built = _rl_body()
    monkeypatch.setattr(runner, "build_job", lambda *args, **kwargs: copy.deepcopy(built))
    # Off: the body build_job made, untouched, even at a temperature other than 1 and top_p below 1.
    assert runner.job_body(_math_config(temperature=1.3, top_p=0.9)) == built
    assert runner.job_body(_math_config(temperature=1.0, use_sampler_logprobs=True)) == built
    body = runner.job_body(_math_config(temperature=0.7, use_sampler_logprobs=True))
    assert _sampling_vllm_config(body) == {"extra_engine_kwargs": {"logprobs_mode": "processed_logprobs"}}
    assert [sub for sub in body["sub_job_configs"] if sub["job_type"] == "training"] == built["sub_job_configs"][:1]


def test_job_file_with_processed_logprobs_mode_keeps_it(tmp_path):
    body = runner.job_body(_math_config())
    (sampling,) = [sub for sub in body["sub_job_configs"] if sub["job_type"] == "sampling"]
    vllm_config = sampling["inference_config"].setdefault("vllm_config", {})
    vllm_config["extra_engine_kwargs"] = {"logprobs_mode": "processed_logprobs", "seed": 0}
    job_config = _job_file(tmp_path, body)
    loaded = runner.job_body(_math_config(job_config=job_config, temperature=1.3, use_sampler_logprobs=True))
    assert loaded == body


def test_job_file_with_top_level_processed_logprobs_mode_is_kept_without_a_second_key(tmp_path):
    body = runner.job_body(_math_config())
    (sampling,) = [sub for sub in body["sub_job_configs"] if sub["job_type"] == "sampling"]
    sampling["inference_config"].setdefault("vllm_config", {})["logprobs_mode"] = "processed_logprobs"
    loaded = runner.job_body(
        _math_config(job_config=_job_file(tmp_path, body), temperature=1.3, use_sampler_logprobs=True)
    )
    assert loaded == body
    assert "extra_engine_kwargs" not in _sampling_vllm_config(loaded)


@pytest.mark.parametrize(
    ("vllm_config", "where"),
    [
        ({"extra_engine_kwargs": {"logprobs_mode": "raw_logprobs"}}, "vllm_config.extra_engine_kwargs.logprobs_mode"),
        ({"extra_engine_kwargs": {"logprobs_mode": "processed_logits"}}, "vllm_config.extra_engine_kwargs.logprobs_mode"),
        ({"logprobs_mode": "raw_logprobs"}, "vllm_config.logprobs_mode"),
    ],
)
def test_job_file_with_another_logprobs_mode_is_refused(tmp_path, vllm_config, where):
    body = runner.job_body(_math_config())
    (sampling,) = [sub for sub in body["sub_job_configs"] if sub["job_type"] == "sampling"]
    sampling["inference_config"]["vllm_config"] = {**(sampling["inference_config"].get("vllm_config") or {}), **vllm_config}
    job_config = _job_file(tmp_path, body)
    with pytest.raises(ValueError, match=f"{where}=.*needs 'processed_logprobs'") as refused:
        runner.job_body(_math_config(job_config=job_config, temperature=1.3, use_sampler_logprobs=True))
    mode = next(iter((vllm_config.get("extra_engine_kwargs") or vllm_config).values()))
    reason = "returns logits, not logprobs" if mode.endswith("_logits") else "returns logprobs before the temperature"
    assert f"{mode!r} {reason}" in str(refused.value)
    # Without sampler logprobs, or at temperature 1.0, the file is used as is.
    assert runner.job_body(_math_config(job_config=job_config, temperature=1.3)) == body
    assert runner.job_body(_math_config(job_config=job_config, use_sampler_logprobs=True)) == body


def test_top_p_below_one_with_sampler_logprobs_away_from_temperature_one_is_refused():
    with pytest.raises(ValueError, match="top_p=0.9 with use_sampler_logprobs=True at temperature=1.3 is not supported"):
        runner.job_body(_math_config(temperature=1.3, top_p=0.9, use_sampler_logprobs=True))
    runner.job_body(_math_config(temperature=1.3, top_p=1.0, use_sampler_logprobs=True))
    # eval_temperature does not decide it: eval samples train nothing.
    runner.job_body(_math_config(temperature=1.0, top_p=0.9, eval_temperature=0.6, use_sampler_logprobs=True))
