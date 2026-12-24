# Copyright 2025 Snowflake Inc.
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for the RL runner's mismatch metrics, client-side corrections, and resume."""

from __future__ import annotations

import json
import logging
import math
from contextlib import nullcontext
from types import SimpleNamespace

import pytest
import torch

from recipes.rl_quickstart import mismatch
from recipes.rl_quickstart import runner

NAMES = (
    "k3_kl",
    "is_ratio_std",
    "clip_frac",
    "logprob_diff_p99",
    "logprob_diff_p999",
    "kl_sample_train_v1",
    "kl_sample_train_v2",
    "max_abs_diff",
)


def _rows(prompt_len: int, response_len: int, sampler: float, trainer: float, width: int):
    mask = [0.0] * (prompt_len - 1) + [1.0] * response_len + [0.0]
    mask += [0.0] * (width - len(mask))
    mu = [sampler if m else 0.0 for m in mask]
    pi = [trainer if m else 0.0 for m in mask]
    return mask, mu, pi


def _batch(rows):
    width = max(len(row[0]) for row in rows)
    masks, mus, pis = [], [], []
    for mask, mu, pi in rows:
        pad = width - len(mask)
        masks.append(mask + [0.0] * pad)
        mus.append(mu + [0.0] * pad)
        pis.append(pi + [0.0] * pad)
    return torch.tensor(mus), torch.tensor(pis), torch.tensor(masks)


def test_metrics_text_row_shorter_than_one_bucket():
    mu, pi, mask = _batch([_rows(3, 10, -1.0, -0.9, 0)])
    out = mismatch.mismatch_metrics(mu, pi, mask, [0])
    for name in NAMES:
        assert f"mismatch/{name}" in out
        assert out[f"mismatch/depth_0_50/{name}"] == pytest.approx(out[f"mismatch/{name}"])
        assert out[f"mismatch/first300/{name}"] == pytest.approx(out[f"mismatch/{name}"])
        assert out[f"mismatch/images_0/{name}"] == pytest.approx(out[f"mismatch/{name}"])
    assert not any(key.startswith("mismatch/depth_50_100/") for key in out)
    d = 0.1
    assert out["mismatch/kl_sample_train_v1"] == pytest.approx(-d, rel=1e-4)
    assert out["mismatch/kl_sample_train_v2"] == pytest.approx(0.5 * d * d, rel=1e-3)
    assert out["mismatch/k3_kl"] == pytest.approx(math.exp(d) - 1 - d, rel=1e-3)
    assert out["mismatch/max_abs_diff"] == pytest.approx(d, rel=1e-4)
    assert out["mismatch/is_ratio_std"] == pytest.approx(0.0, abs=1e-6)
    assert out["mismatch/clip_frac"] == 0.0


def test_metrics_long_row_buckets_first300_and_images():
    long_mask, long_mu, long_pi = _rows(2, 320, -1.0, -1.0, 0)
    # Make the last 20 tokens (depths 300 to 319) disagree strongly.
    for i in range(len(long_mask) - 21, len(long_mask) - 1):
        long_pi[i] = -2.0
    image_row = _rows(4, 5, -1.0, -0.5, 0)
    mu, pi, mask = _batch([(long_mask, long_mu, long_pi), image_row])
    out = mismatch.mismatch_metrics(mu, pi, mask, [0, 1])
    assert out["mismatch/depth_300_350/max_abs_diff"] == pytest.approx(1.0)
    assert out["mismatch/depth_300_350/clip_frac"] == 1.0
    assert out["mismatch/depth_250_300/max_abs_diff"] == 0.0
    assert out["mismatch/first300/max_abs_diff"] == pytest.approx(0.5)
    assert out["mismatch/images_1/max_abs_diff"] == pytest.approx(0.5)
    assert out["mismatch/images_0/max_abs_diff"] == pytest.approx(1.0)
    assert out["mismatch/max_abs_diff"] == pytest.approx(1.0)
    assert {key.split("/")[1] for key in out if key.startswith("mismatch/depth_")} == {
        f"depth_{s}_{s + 50}" for s in range(0, 350, 50)
    }


def test_tis_scales_advantages_and_reports_capped_fraction():
    rows = [_rows(2, 2, -1.0, -1.0 + math.log(1.5), 0), _rows(2, 2, -2.0, -2.0 + math.log(3.0), 0)]
    mu, pi, mask = _batch(rows)
    advantages = mask * 0.5
    out, stats = mismatch.apply_tis(advantages, mu, pi, mask, cap=2.0)
    assert out[0][mask[0] > 0].tolist() == pytest.approx([0.75, 0.75])
    assert out[1][mask[1] > 0].tolist() == pytest.approx([1.0, 1.0])
    assert stats["correction/frac_capped"] == 0.5
    _, stats = mismatch.apply_tis(advantages, mu, pi, mask, cap=10.0)
    assert stats["correction/frac_capped"] == 0.0


def test_geo_mask_keeps_all_or_masks_all():
    mu, pi, mask = _batch([_rows(2, 3, -1.0, -1.001, 0), _rows(2, 3, -1.0, -0.999, 0)])
    kept, stats = mismatch.apply_geo_mask(mask, mu, pi, 0.99, 1.01, rows=2)
    assert torch.equal(kept, mask)
    assert stats["correction/frac_masked"] == 0.0
    mu, pi, mask = _batch([_rows(2, 3, -1.0, -1.5, 0), _rows(2, 3, -1.0, -0.5, 0)])
    dropped, stats = mismatch.apply_geo_mask(mask, mu, pi, 0.99, 1.01, rows=2)
    assert not bool(dropped.any())
    assert stats["correction/frac_masked"] == 1.0


def _body() -> dict:
    return {
        "sub_job_configs": [
            {
                "job_type": "training",
                "model_name": "Qwen/Qwen3-8B",
                "seed": 42,
                "training_config": {"n_gpus": 1, "sp_size": 1, "max_seq_len": 64, "optimizer": {"lr": 1e-5}},
            },
            {"job_type": "sampling", "model_name": "Qwen/Qwen3-8B", "seed": 42, "inference_config": {"max_seq_len": 64}},
        ]
    }


def _config(tmp_path, **overrides):
    values = dict(
        config=None,
        connection=None,
        job_id=None,
        model="Qwen/Qwen3-8B",
        context="standard",
        hardware="h200",
        lora=True,
        job_config=None,
        lr=None,
        train_batch_size=None,
        max_seq_len=None,
        problems_per_batch=1,
        group_size=2,
        max_tokens=8,
        temperature=1.0,
        top_p=1.0,
        max_steps=4,
        eps_clip=0.2,
        loss_agg_mode="token-mean",
        entropy_coeff=0.0,
        remove_constant_reward_groups=True,
        debug_image_tag=None,
        eval_every=0,
        save_every=0,
        n_test=None,
        eval_temperature=None,
        eval_max_tokens=None,
        use_sampler_logprobs=True,
        poll_timeout=None,
        idle_timeout_seconds=None,
        weight_sync_format=None,
        weight_sync_bucket_size=None,
        renderer_name=None,
        log_path=str(tmp_path),
        mismatch_metrics=True,
        correction="none",
        tis_cap=2.0,
        geo_mask_low=0.99,
        geo_mask_high=1.01,
        resume=False,
        resumable_every=0,
    )
    values.update(overrides)
    return SimpleNamespace(**values)


class _Task:
    name = evaluation_name = "synthetic"

    def load(self, *, seed):
        return SimpleNamespace(train=[(i, "good") for i in range(4)], test=None)

    def build_prompt(self, problem, renderer):
        return [10 + problem, 11]

    def score_response(self, response, answer, *, result, max_tokens):
        return (1.0 if response == answer else 0.0), {}


class _Client:
    """A fake job: generate, forward, save, load, and list_checkpoints."""

    def __init__(self, *, with_logprobs=True, trainer_shift=0.05, fail_at_generate=None, fail_at_save=None):
        self.with_logprobs = with_logprobs
        self.trainer_shift = trainer_shift
        self.fail_at_generate = fail_at_generate
        self.fail_at_save = fail_at_save
        self.events: list[str] = []
        self.forward_metadata: list[dict] = []
        self.generates: list[tuple] = []
        self.sampling_params: list[dict] = []
        self.forwards: list[dict] = []
        self.checkpoints: list[dict] = []
        self.loads: list[str] = []
        self._requests: dict[str, dict] = {}

    def generate(self, job_id, *, prompts, sampling_params):
        if self.fail_at_generate is not None and len(self.generates) == self.fail_at_generate:
            raise RuntimeError("interrupted")
        self.events.append("generate")
        self.generates.append(tuple(tuple(prompt) for prompt in prompts))
        self.sampling_params.append(dict(sampling_params) if isinstance(sampling_params, dict) else list(sampling_params))
        results = []
        for index in range(len(prompts)):
            result = {"text": "good" if index % 2 == 0 else "bad", "token_ids": [20, 21, 22][: 2 + index % 2]}
            if self.with_logprobs:
                result["logprobs"] = [-1.0] * len(result["token_ids"])
            results.append(result)
        request_id = f"gen-{len(self.generates)}"
        self._requests[request_id] = {"results": results}
        return request_id

    def forward(self, job_id, payload, *, sub_job_type=None, sub_job_id=None):
        if sub_job_type != "training" and sub_job_id is None:
            # The service refuses an unrouted /operation on a job with several sub-jobs.
            raise AssertionError("forward must name its sub-job (sub_job_type='training')")
        from cortex_training import wire

        frame = wire.loads(payload)
        labels = frame["kwargs"]["labels"]
        self.forwards.append(frame)
        self.forward_metadata.append(wire.read_metadata(payload))
        logprobs = torch.where(labels != -100, torch.full(labels.shape, -1.0 + self.trainer_shift), torch.zeros(labels.shape))
        self._requests["fwd"] = {"logprobs": logprobs}
        return {"request_id": "fwd"}

    def save(self, job_id, checkpoint_type=None):
        checkpoint_id = f"cp_{len(self.checkpoints)}"
        if self.fail_at_save is not None and len(self.checkpoints) == self.fail_at_save:
            raise RuntimeError("interrupted during save")
        self.checkpoints.append(
            {"checkpoint_id": checkpoint_id, "checkpoint_type": checkpoint_type, "created_at": f"t{len(self.checkpoints):03d}"}
        )
        self._requests[f"save-{checkpoint_id}"] = {"stage_path": f"stage/checkpoints/{checkpoint_id}/global_step1/"}
        return f"save-{checkpoint_id}"

    def list_checkpoints(self, job_id):
        return list(self.checkpoints)

    def load(self, job_id, checkpoint_id, source_job_id=None, *, target_sub_job_id=None):
        self.events.append("load")
        self.loads.append(checkpoint_id)
        self._requests["load"] = {}
        return "load"

    def poll_request(self, job_id, request_id):
        return self._requests.get(request_id, {})


def _patch(monkeypatch, client, logged, fwd_bwd_calls):
    renderer = SimpleNamespace(get_stop_sequences=lambda: ["<|im_end|>"])
    tokenizer = SimpleNamespace(pad_token_id=0, eos_token_id=0)
    ml_logger = SimpleNamespace(log_metrics=lambda metrics, step: logged.append((step, dict(metrics))))
    monkeypatch.setattr(runner, "job_body", lambda config: _body())
    monkeypatch.setattr(runner, "write_job_record", lambda config, body: None)
    monkeypatch.setattr(runner, "build_renderer", lambda model, renderer_name=None: (tokenizer, renderer, "fake"))
    monkeypatch.setattr(runner, "make_client", lambda config, connection, **overrides: client)
    monkeypatch.setattr(runner, "running_job", lambda client, body, job_id=None: nullcontext(job_id or "job-1"))
    monkeypatch.setattr(runner, "setup_logging", lambda *args, **kwargs: nullcontext(ml_logger))
    monkeypatch.setattr(
        runner,
        "forward_backward_step",
        lambda client, job_id, kwargs, **step: fwd_bwd_calls.append(step) or ({"avg_loss": 0.1}, {}),
    )
    monkeypatch.setattr(runner, "sync_weights", lambda *args, **kwargs: None)
    monkeypatch.setattr(runner, "save_example_checkpoints", lambda client, job_id: {"weights-only": {}})
    monkeypatch.setattr(runner, "log_saved_checkpoints", lambda **kwargs: None)
    monkeypatch.setattr(runner, "generate_results", _generate_results)


def _generate_results(client, job_id, prompts, sampling_params):
    request_id = client.generate(job_id, prompts=prompts, sampling_params=sampling_params)
    return client.poll_request(job_id, request_id)["results"]


def test_runner_requests_sampler_logprobs_and_logs_mismatch(monkeypatch, tmp_path):
    client, logged, calls = _Client(), [], []
    _patch(monkeypatch, client, logged, calls)
    runner.train(_config(tmp_path, max_steps=1), _Task())
    assert client.sampling_params[0]["logprobs"] == 0
    assert len(client.forwards) == 1
    metrics = logged[0][1]
    for name in NAMES:
        assert f"mismatch/{name}" in metrics
        assert f"mismatch/depth_0_50/{name}" in metrics
        assert f"mismatch/first300/{name}" in metrics
        assert f"mismatch/images_0/{name}" in metrics
    assert metrics["mismatch/max_abs_diff"] == pytest.approx(0.05, rel=1e-4)
    assert calls[0]["context"]["old_log_probs_shifted"].shape == calls[0]["context"]["loss_mask"].shape


def test_runner_tis_and_geo_mask(monkeypatch, tmp_path):
    client, logged, calls = _Client(trainer_shift=math.log(3.0)), [], []
    _patch(monkeypatch, client, logged, calls)
    runner.train(_config(tmp_path, max_steps=1, correction="tis"), _Task())
    assert logged[0][1]["correction/frac_capped"] == 1.0
    context = calls[0]["context"]
    selected = context["loss_mask"] > 0
    raw = torch.tensor([0.5, -0.5]).unsqueeze(1).expand_as(selected)
    assert context["advantages"][selected].tolist() == pytest.approx((raw * 2.0)[selected].tolist())
    # The correction already accounts for the sampler, so the server's ratio is against the trainer's pi_old.
    expected_old = torch.where(selected, torch.full(selected.shape, -1.0 + math.log(3.0)), torch.zeros(selected.shape))
    assert torch.allclose(context["old_log_probs_shifted"], expected_old)

    client, logged, calls = _Client(trainer_shift=0.5), [], []
    _patch(monkeypatch, client, logged, calls)
    runner.train(_config(tmp_path, max_steps=1, correction="geo_mask"), _Task())
    assert logged[0][1]["correction/frac_masked"] == 1.0
    assert calls == []

    client, logged, calls = _Client(trainer_shift=0.001), [], []
    _patch(monkeypatch, client, logged, calls)
    runner.train(_config(tmp_path, max_steps=1, correction="geo_mask"), _Task())
    assert logged[0][1]["correction/frac_masked"] == 0.0
    assert len(calls) == 1
    context = calls[0]["context"]
    selected = context["loss_mask"] > 0
    assert torch.allclose(context["old_log_probs_shifted"][selected], torch.full((int(selected.sum()),), -0.999))


def test_sampler_logprobs_off_skips_metrics_and_refuses_correction(monkeypatch, tmp_path, caplog):
    client, logged, calls = _Client(with_logprobs=False), [], []
    _patch(monkeypatch, client, logged, calls)
    with caplog.at_level(logging.WARNING, logger=runner.__name__):
        runner.train(_config(tmp_path, max_steps=1, use_sampler_logprobs=False), _Task())
    assert "logprobs" not in client.sampling_params[0]
    assert client.forwards == []
    assert not any(key.startswith("mismatch/") for key in logged[0][1])
    assert any("use_sampler_logprobs=False" in record.message for record in caplog.records)
    with pytest.raises(ValueError, match="correction=tis needs use_sampler_logprobs=True"):
        runner.train(_config(tmp_path, use_sampler_logprobs=False, correction="tis"), _Task())
    with pytest.raises(ValueError, match="correction must be one of"):
        runner.train(_config(tmp_path, correction="bogus"), _Task())


def test_resume_without_checkpoint_refuses(monkeypatch, tmp_path):
    client = _Client()
    _patch(monkeypatch, client, [], [])
    with pytest.raises(runner.NoResumableCheckpointError, match="no resumable checkpoint"):
        runner.train(_config(tmp_path, job_id="job-1", resume=True), _Task())
    with pytest.raises(ValueError, match="resume=True needs job_id"):
        runner.train(_config(tmp_path, resume=True), _Task())


@pytest.mark.parametrize("crash_at", [1, 3])
def test_resume_matches_uninterrupted_run(monkeypatch, tmp_path, crash_at):
    reference, ref_logged = _Client(), []
    _patch(monkeypatch, reference, ref_logged, [])
    runner.train(_config(tmp_path / "ref", max_steps=4), _Task())

    first = _Client(fail_at_generate=crash_at)
    _patch(monkeypatch, first, [], [])
    with pytest.raises(RuntimeError, match="interrupted"):
        runner.train(_config(tmp_path / "run", max_steps=4, resumable_every=1, job_id="job-1"), _Task())
    assert [cp["checkpoint_type"] for cp in first.checkpoints] == ["resumable"] * crash_at

    resumed, logged = _Client(), []
    resumed.checkpoints = list(first.checkpoints)
    _patch(monkeypatch, resumed, logged, [])
    runner.train(_config(tmp_path / "run", max_steps=4, resumable_every=1, job_id="job-1", resume=True), _Task())
    assert resumed.loads == [f"cp_{crash_at - 1}"]
    # The checkpoint is loaded before the first generate of the resumed run.
    assert resumed.events[0] == "load"
    assert resumed.generates == reference.generates[crash_at:]
    assert [step for step, _ in logged] == list(range(crash_at, 4))


def test_runner_splits_mismatch_by_image_count(monkeypatch, tmp_path):
    from cortex_training.model_input import EncodedTextChunk
    from cortex_training.model_input import ImageChunk
    from cortex_training.model_input import ModelInput
    from recipes.utils import MediaPrompt

    placeholder = 18
    image_prompt = MediaPrompt(
        model_input=ModelInput(
            chunks=(EncodedTextChunk(tokens=(1,)), ImageChunk(data=b"\x89PNG\r\n\x1a\nfake", format="png"))
        ),
        kind="image",
        token_id=placeholder,
    )

    class _ImageTask(_Task):
        def load(self, *, seed):
            return SimpleNamespace(train=[(0, "good"), (1, "good")], test=None)

        def build_prompt(self, problem, renderer):
            return image_prompt if problem == 1 else [10, 11]

    class _ImageClient(_Client):
        def generate(self, job_id, *, prompts, sampling_params):
            request_id = super().generate(job_id, prompts=[[0]] * len(prompts), sampling_params=sampling_params)
            for prompt, result in zip(prompts, self._requests[request_id]["results"]):
                if isinstance(prompt, ModelInput):
                    result["prompt_token_ids"] = [1, placeholder, placeholder]
            return request_id

        def forward(self, job_id, payload, *, sub_job_type=None, sub_job_id=None):
            if sub_job_type != "training" and sub_job_id is None:
                # The service refuses an unrouted /operation on a job with several sub-jobs.
                raise AssertionError("forward must name its sub-job (sub_job_type='training')")
            from cortex_training import wire

            frame = wire.loads(payload)
            labels = frame["kwargs"]["labels"]
            image_rows = {int(row) for row in frame["kwargs"]["image_row_ids"].tolist()}
            shift = torch.tensor([0.2 if row in image_rows else 0.05 for row in range(labels.shape[0])]).unsqueeze(1)
            self._requests["fwd"] = {"logprobs": torch.where(labels != -100, -1.0 + shift, torch.zeros(labels.shape))}
            return {"request_id": "fwd"}

        def sampling_media_processing(self, job_id):
            return {}

    client, logged, calls = _ImageClient(), [], []
    _patch(monkeypatch, client, logged, calls)
    runner.train(_config(tmp_path, max_steps=1, problems_per_batch=2), _ImageTask())
    metrics = logged[0][1]
    assert metrics["mismatch/images_0/max_abs_diff"] == pytest.approx(0.05, rel=1e-4)
    assert metrics["mismatch/images_1/max_abs_diff"] == pytest.approx(0.2, rel=1e-4)
    assert metrics["mismatch/max_abs_diff"] == pytest.approx(0.2, rel=1e-4)
    assert len(calls) == 1


class _NoLogprobsForwardClient(_Client):
    def __init__(self, forward_result, **kwargs):
        super().__init__(**kwargs)
        self.forward_result = forward_result

    def forward(self, job_id, payload, *, sub_job_type=None, sub_job_id=None):
        if sub_job_type != "training" and sub_job_id is None:
            # The service refuses an unrouted /operation on a job with several sub-jobs.
            raise AssertionError("forward must name its sub-job (sub_job_type='training')")
        self.forwards.append(payload)
        self._requests["fwd"] = dict(self.forward_result)
        return {"request_id": "fwd"}


class _PartialLogprobsClient(_Client):
    """Rollout ``drop`` of every generate comes back without ``logprobs`` (all of them for ``drop=None``)."""

    def __init__(self, drop=1, **kwargs):
        super().__init__(**kwargs)
        self.drop = drop

    def generate(self, job_id, *, prompts, sampling_params):
        request_id = super().generate(job_id, prompts=prompts, sampling_params=sampling_params)
        for index, result in enumerate(self._requests[request_id]["results"]):
            if self.drop is None or index == self.drop:
                result.pop("logprobs", None)
        return request_id


def test_forward_without_logprobs_warns_once_when_only_metrics_were_asked(monkeypatch, tmp_path, caplog):
    client, logged, calls = _NoLogprobsForwardClient({}), [], []
    _patch(monkeypatch, client, logged, calls)
    with caplog.at_level(logging.WARNING, logger=runner.__name__):
        runner.train(_config(tmp_path, max_steps=2), _Task())
    warnings = [record for record in caplog.records if "returned no usable logprobs" in record.message]
    assert len(warnings) == 1
    assert len(calls) == 2
    for _, metrics in logged:
        assert not any(key.startswith(("mismatch/", "correction/")) for key in metrics)
    # The step still trains on the sampler logprobs.
    context = calls[0]["context"]
    selected = context["loss_mask"] > 0
    assert torch.allclose(context["old_log_probs_shifted"][selected], torch.full((int(selected.sum()),), -1.0))


@pytest.mark.parametrize("correction", ["tis", "geo_mask"])
@pytest.mark.parametrize("forward_result", [{}, {"logprobs": [[-1.0, -1.0]]}], ids=["missing", "wrong_shape"])
def test_correction_refuses_a_forward_without_usable_logprobs(monkeypatch, tmp_path, correction, forward_result):
    client, logged, calls = _NoLogprobsForwardClient(forward_result), [], []
    _patch(monkeypatch, client, logged, calls)
    with pytest.raises(RuntimeError, match=f"correction={correction} needs the trainer's log-probabilities"):
        runner.train(_config(tmp_path, max_steps=2, correction=correction), _Task())
    assert calls == []


@pytest.mark.parametrize("correction", ["none", "tis", "geo_mask"])
def test_rollout_without_sampler_logprobs_raises_as_on_main(monkeypatch, tmp_path, correction):
    # use_sampler_logprobs=True without metrics is main's only mode; with a correction the ratio needs them too.
    client, calls = _PartialLogprobsClient(), []
    _patch(monkeypatch, client, [], calls)
    with pytest.raises(ValueError, match="generate result has no 'logprobs'"):
        runner.train(_config(tmp_path, max_steps=1, mismatch_metrics=False, correction=correction), _Task())
    assert calls == []


def test_metrics_only_rollout_without_sampler_logprobs_keeps_the_others(monkeypatch, tmp_path, caplog):
    client, logged, calls = _PartialLogprobsClient(drop=1), [], []
    _patch(monkeypatch, client, logged, calls)
    with caplog.at_level(logging.WARNING, logger=runner.__name__):
        runner.train(_config(tmp_path, max_steps=1), _Task())
    assert any("1 of 2 rollouts came back without sampler logprobs" in r.message for r in caplog.records)
    assert client.forwards == []
    assert not any(key.startswith("mismatch/") for key in logged[0][1])
    context = calls[0]["context"]
    # Row 0 keeps its sampler logprobs; row 1 (no logprobs) is not trained on.
    assert "old_log_probs_shifted" in context
    assert bool((context["loss_mask"][0] > 0).any())
    assert not bool((context["loss_mask"][1] > 0).any())
    assert not bool((context["advantages"][1] != 0).any())
    selected = context["loss_mask"] > 0
    assert torch.allclose(context["old_log_probs_shifted"][selected], torch.full((int(selected.sum()),), -1.0))


def test_metrics_only_raises_when_no_rollout_has_sampler_logprobs(monkeypatch, tmp_path):
    client, calls = _PartialLogprobsClient(drop=None), []
    _patch(monkeypatch, client, [], calls)
    with pytest.raises(RuntimeError, match="no rollout came back with sampler logprobs"):
        runner.train(_config(tmp_path, max_steps=1), _Task())
    assert calls == []


def test_geo_mask_warning_only_with_geo_mask(monkeypatch, tmp_path, caplog):
    client, calls = _Client(), []
    _patch(monkeypatch, client, [], calls)
    original_collate = runner.collate

    def collate_without_targets(*args, **kwargs):
        kwargs_out, context = original_collate(*args, **kwargs)
        context["loss_mask"] = torch.zeros_like(context["loss_mask"])
        return kwargs_out, context

    monkeypatch.setattr(runner, "collate", collate_without_targets)
    with caplog.at_level(logging.WARNING, logger=runner.__name__):
        runner.train(_config(tmp_path, max_steps=1, use_sampler_logprobs=False, mismatch_metrics=False), _Task())
    assert not any("geo_mask masked every sequence" in r.message for r in caplog.records)
    assert len(calls) == 1


def test_quantile_matches_torch_quantile():
    values = torch.randn(1001, generator=torch.Generator().manual_seed(0)).abs()
    for q in (0.0, 0.5, 0.99, 0.999, 1.0):
        assert mismatch._quantile(values, q) == pytest.approx(float(torch.quantile(values.double(), q)))


def test_save_every_writes_weights_only_snapshots_as_before(monkeypatch, tmp_path):
    client, weights_only = _Client(), []
    _patch(monkeypatch, client, [], [])
    monkeypatch.setattr(
        runner, "save_example_checkpoints", lambda client, job_id: weights_only.append(job_id) or {"weights-only": {}}
    )
    runner.train(_config(tmp_path, max_steps=4, save_every=2), _Task())
    assert client.checkpoints == []
    # One periodic weights-only snapshot at step 2 and the final save.
    assert len(weights_only) == 2
    assert not list(tmp_path.glob("resume-*.json"))


def test_resumable_every_saves_resumable_checkpoints_only(monkeypatch, tmp_path):
    client, weights_only = _Client(), []
    _patch(monkeypatch, client, [], [])
    monkeypatch.setattr(
        runner, "save_example_checkpoints", lambda client, job_id: weights_only.append(job_id) or {"weights-only": {}}
    )
    runner.train(_config(tmp_path, max_steps=4, resumable_every=2), _Task())
    assert [cp["checkpoint_type"] for cp in client.checkpoints] == ["resumable"]
    assert len(weights_only) == 1
    with pytest.raises(ValueError, match="resumable_every must be a non-negative integer"):
        runner.train(_config(tmp_path, resumable_every=-1), _Task())


def test_defaults_add_no_requests(monkeypatch, tmp_path):
    """With every new option at its default, the run sends what it sent before: no forward, no logprobs."""
    client, logged, calls = _Client(with_logprobs=False), [], []
    _patch(monkeypatch, client, logged, calls)
    config = _config(tmp_path, max_steps=4, save_every=2)
    for name in ("use_sampler_logprobs", "mismatch_metrics", "correction", "resume", "resumable_every"):
        delattr(config, name)
    runner.train(config, _Task())
    assert all("logprobs" not in params for params in client.sampling_params)
    assert client.forwards == [] and client.checkpoints == [] and client.loads == []
    assert all("old_log_probs_shifted" not in call["context"] for call in calls)
    assert not any(key.startswith(("mismatch/", "correction/")) for _, metrics in logged for key in metrics)
    assert not list(tmp_path.glob("resume-*.json"))


def _router_replay_run(monkeypatch, client, logged, calls, discarded, *, enabled=True):
    body = _body()
    if enabled:
        body["sub_job_configs"][0]["training_config"]["router_replay"] = {"enabled": True}
    _patch(monkeypatch, client, logged, calls)
    monkeypatch.setattr(runner, "job_body", lambda config: body)
    monkeypatch.setattr(runner, "bootstrap_router_replay", lambda client, job_id, max_cache_bytes=None: {})
    monkeypatch.setattr(runner, "discard_router_replay", lambda client, job_id, ids: discarded.append(list(ids)))
    monkeypatch.setattr(runner, "router_replay_stop_params", lambda stops, tokenizer=None: {})


def test_metrics_only_forward_with_router_replay_sends_no_replay_fields(monkeypatch, tmp_path):
    """The training forward can't replay routing, so the mismatch forward must not make the sampler wait for it."""
    client, logged, calls, discarded = _Client(), [], [], []
    _router_replay_run(monkeypatch, client, logged, calls, discarded)
    runner.train(_config(tmp_path, max_steps=1, correction="none"), _Task())
    assert len(client.forwards) == 1 and len(calls) == 1
    frame, metadata = client.forwards[0], client.forward_metadata[0]
    assert not any(key.startswith("rr_") for key in frame)
    assert "router_replay" not in metadata
    # The trained pass replays the sampler's routing as before, with its entries left for it.
    assert calls[0]["rr_sample_ids"] == ["rl-0-0", "rl-0-1"]
    assert calls[0]["router_replay_sampling_job_id"] == "job-1:sampling:0"
    assert calls[0].get("rr_discard", True) is True
    assert discarded == []
    metrics = logged[0][1]
    assert metrics["mismatch/trainer_routing"] == 1.0
    assert "mismatch/k3_kl" in metrics


@pytest.mark.parametrize("correction", ["tis", "geo_mask"])
def test_correction_with_router_replay_refuses_at_startup(monkeypatch, tmp_path, correction):
    client, logged, calls, discarded = _Client(), [], [], []
    _router_replay_run(monkeypatch, client, logged, calls, discarded)
    made: list[str] = []
    monkeypatch.setattr(runner, "make_client", lambda config, connection, **overrides: made.append("client") or client)
    with pytest.raises(ValueError, match=f"correction={correction} is not supported with router replay"):
        runner.train(_config(tmp_path, max_steps=1, correction=correction), _Task())
    assert made == [] and client.generates == [] and client.forwards == [] and calls == []


@pytest.mark.parametrize("correction", ["none", "tis", "geo_mask"])
def test_without_router_replay_the_forwards_carry_no_replay_fields(monkeypatch, tmp_path, correction):
    client, logged, calls, discarded = _Client(), [], [], []
    _router_replay_run(monkeypatch, client, logged, calls, discarded, enabled=False)
    # A band wide enough that geo_mask keeps the rows, so the trained pass runs.
    config = _config(tmp_path, max_steps=1, correction=correction, geo_mask_low=0.5, geo_mask_high=2.0)
    runner.train(config, _Task())
    assert len(client.forwards) == 1 and len(calls) == 1
    frame, metadata = client.forwards[0], client.forward_metadata[0]
    assert not any(key.startswith("rr_") for key in frame)
    assert "router_replay" not in metadata
    assert calls[0]["rr_sample_ids"] is None
    assert discarded == []
    assert "mismatch/trainer_routing" not in logged[0][1]


def test_resume_after_a_crash_during_save(monkeypatch, tmp_path):
    reference = _Client()
    _patch(monkeypatch, reference, [], [])
    runner.train(_config(tmp_path / "ref", max_steps=4), _Task())

    # The second resumable save (after step 2) fails before the checkpoint exists.
    first = _Client(fail_at_save=1)
    _patch(monkeypatch, first, [], [])
    with pytest.raises(RuntimeError, match="interrupted during save"):
        runner.train(_config(tmp_path / "run", max_steps=4, resumable_every=1, job_id="job-1"), _Task())
    assert [cp["checkpoint_id"] for cp in first.checkpoints] == ["cp_0"]

    resumed, logged = _Client(), []
    resumed.checkpoints = list(first.checkpoints)
    _patch(monkeypatch, resumed, logged, [])
    runner.train(_config(tmp_path / "run", max_steps=4, resumable_every=1, job_id="job-1", resume=True), _Task())
    assert resumed.loads == ["cp_0"]
    assert resumed.events[0] == "load"
    assert resumed.generates == reference.generates[1:]
    assert [step for step, _ in logged] == [1, 2, 3]


def test_resume_after_save_finished_but_its_result_was_lost(monkeypatch, tmp_path):
    """A new job's step count is exact, so the cursor written before the save finds the checkpoint."""

    class _LostResultClient(_Client):
        def __init__(self, **kwargs):
            super().__init__(**kwargs)
            self.steps = 0

        def save(self, job_id, checkpoint_type=None):
            request_id = super().save(job_id, checkpoint_type=checkpoint_type)
            self.checkpoints[-1]["global_steps"] = self.steps
            if len(self.checkpoints) == 2:
                raise RuntimeError("connection lost after save")
            return request_id

    first, steps = _LostResultClient(), []
    _patch(monkeypatch, first, [], steps)
    monkeypatch.setattr(
        runner,
        "forward_backward_step",
        lambda client, job_id, kwargs, **step: setattr(client, "steps", client.steps + 1) or ({"avg_loss": 0.1}, {}),
    )
    with pytest.raises(RuntimeError, match="connection lost"):
        runner.train(_config(tmp_path, max_steps=4, resumable_every=1), _Task())

    resumed, logged = _Client(), []
    resumed.checkpoints = list(first.checkpoints)
    _patch(monkeypatch, resumed, logged, [])
    runner.train(_config(tmp_path, max_steps=4, resumable_every=1, job_id="job-1", resume=True), _Task())
    assert resumed.loads == ["cp_1"]
    assert [step for step, _ in logged] == [2, 3]


def test_attached_job_with_prior_steps_keys_cursors_by_the_jobs_step_count(monkeypatch, tmp_path):
    client = _Client()
    _patch(monkeypatch, client, [], [])
    reported = iter(range(11, 20))
    monkeypatch.setattr(
        runner,
        "forward_backward_step",
        lambda client, job_id, kwargs, **step: ({"avg_loss": 0.1}, {"metrics": {"global_steps": next(reported)}}),
    )
    runner.train(_config(tmp_path, max_steps=3, resumable_every=1, job_id="job-1"), _Task())
    cursors = json.loads((tmp_path / "resume-job-1.json").read_text())
    assert sorted(cursors["global_steps"]) == ["11", "12"]
    assert [entry["next_step"] for entry in cursors["checkpoints"].values()] == [1, 2]

    # An attached job whose step count was never reported records cursors by checkpoint id only.
    client = _Client()
    _patch(monkeypatch, client, [], [])
    runner.train(_config(tmp_path / "unknown", max_steps=3, resumable_every=1, job_id="job-1"), _Task())
    cursors = json.loads((tmp_path / "unknown" / "resume-job-1.json").read_text())
    assert cursors["global_steps"] == {} and len(cursors["checkpoints"]) == 2


@pytest.mark.parametrize("change", [{"problems_per_batch": 2}, {"seed": 7}])
def test_resume_refuses_another_batch_size_or_seed(monkeypatch, tmp_path, change):
    first = _Client(fail_at_generate=2)
    _patch(monkeypatch, first, [], [])
    with pytest.raises(RuntimeError, match="interrupted"):
        runner.train(_config(tmp_path, max_steps=4, resumable_every=1, job_id="job-1"), _Task())

    resumed = _Client()
    resumed.checkpoints = list(first.checkpoints)
    _patch(monkeypatch, resumed, [], [])
    if "seed" in change:
        body = _body()
        body["sub_job_configs"][0]["seed"] = change["seed"]
        monkeypatch.setattr(runner, "job_body", lambda config: body)
    overrides = {key: value for key, value in change.items() if key != "seed"}
    with pytest.raises(runner.ResumeMismatchError, match="different data position"):
        runner.train(_config(tmp_path, max_steps=4, resumable_every=1, job_id="job-1", resume=True, **overrides), _Task())
    assert resumed.loads == [] and resumed.generates == []
