"""Vision parity probe: metric formulas, batching under the caps, and a freeze/re-score round trip.

Fake clients only: nothing here touches the network or submits a job.
"""

from __future__ import annotations

import json
import math

import numpy as np
import pytest
import torch

from cortex_training import wire
from recipes.vision_parity_probe import probe

PNG = b"\x89PNG\r\n\x1a\n" + b"\x00" * 16
IMAGE_TOKEN = 9


# ─── Metric formulas ─────────────────────────────────────────────────────────


def test_metrics_are_zero_when_trainer_equals_sampler():
    metrics = probe.token_metrics(np.zeros(40))

    assert metrics["tokens"] == 40
    assert metrics["k3_kl"] == 0.0
    assert metrics["ratio_std"] == 0.0
    assert metrics["clip_fraction"] == 0.0
    assert metrics["abs_d_p99"] == 0.0
    assert metrics["abs_d_p999"] == 0.0


def test_k3_and_ratio_std_on_a_hand_made_pair():
    d = np.array([math.log(2.0), 0.0])
    metrics = probe.token_metrics(d)

    # exp(d) - 1 - d: (2 - 1 - ln 2) and 0, averaged.
    assert metrics["k3_kl"] == pytest.approx((1.0 - math.log(2.0)) / 2.0)
    # ratios 2 and 1: population std 0.5.
    assert metrics["ratio_std"] == pytest.approx(0.5)


def test_known_clip_fraction():
    # ratios: 1.0, 0.79 (out), 0.8 (in, edge), 1.2 (in, edge), 1.25 (out)
    d = np.log(np.array([1.0, 0.79, 0.8, 1.2, 1.25]))

    assert probe.token_metrics(d)["clip_fraction"] == pytest.approx(2 / 5)


def test_abs_d_percentiles():
    d = -np.arange(1000, dtype=np.float64) / 1000.0

    metrics = probe.token_metrics(d)

    assert metrics["abs_d_p99"] == pytest.approx(np.percentile(np.abs(d), 99))
    assert metrics["abs_d_p999"] == pytest.approx(np.percentile(np.abs(d), 99.9))


def test_empty_set_has_no_metrics():
    metrics = probe.token_metrics(np.zeros(0))

    assert metrics["tokens"] == 0
    assert metrics["k3_kl"] is None


def test_bucket_edges():
    assert probe.bucket_of(0) == (0, 50)
    assert probe.bucket_of(49) == (0, 50)
    assert probe.bucket_of(50) == (50, 100)
    assert probe.bucket_of(99) == (50, 100)
    assert probe.bucket_of(100) == (100, 150)


def _frozen_and_arm(rows):
    """rows: (prompt_id, image_count, d list) with sampler logprobs -1."""
    frozen, arm = [], []
    for prompt_id, images, d in rows:
        sampler = [-1.0] * len(d)
        frozen.append(
            {
                "id": prompt_id,
                "images": [f"img{i}.png" for i in range(images)],
                "sampler_logprobs": sampler,
            }
        )
        arm.append({"id": prompt_id, "trainer_logprobs": [s + x for s, x in zip(sampler, d)]})
    return frozen, arm


def test_bucket_tokens_land_by_position():
    # 120 tokens: positions 0..49 have d=0, 50..99 have d=log 2, 100..119 have d=0.
    d = [0.0] * 50 + [math.log(2.0)] * 50 + [0.0] * 20
    frozen, arm = _frozen_and_arm([("a", 0, d)])

    report = probe.report_arm(frozen, arm, n_boot=10)
    buckets = report["all"]["buckets"]

    assert list(buckets) == ["0-50", "50-100", "100-150"]
    assert buckets["0-50"]["tokens"] == 50 and buckets["0-50"]["k3_kl"] == 0.0
    assert buckets["50-100"]["tokens"] == 50
    assert buckets["50-100"]["k3_kl"] == pytest.approx(1.0 - math.log(2.0))
    assert buckets["50-100"]["clip_fraction"] == 1.0
    assert buckets["100-150"]["tokens"] == 20


def test_first_300_window_excludes_later_tokens():
    d = [0.0] * 300 + [math.log(2.0)] * 100
    frozen, arm = _frozen_and_arm([("a", 0, d), ("b", 0, [0.0] * 10)])

    report = probe.report_arm(frozen, arm, n_boot=10)

    window = report["all"]["first_300"]
    assert window["tokens"] == 310
    assert window["clip_fraction"] == 0.0
    assert report["all"]["all"]["tokens"] == 410
    assert report["all"]["all"]["clip_fraction"] == pytest.approx(100 / 410)


def test_bootstrap_is_seeded_and_stable():
    rng = np.random.default_rng(3)
    per_prompt = [rng.normal(0, 0.1, size=rng.integers(5, 40)) for _ in range(12)]

    first = probe.cluster_bootstrap(per_prompt, n_boot=200, seed=7)
    again = probe.cluster_bootstrap(per_prompt, n_boot=200, seed=7)
    other = probe.cluster_bootstrap(per_prompt, n_boot=200, seed=8)

    assert first == again
    assert first != other
    pooled = probe.token_metrics(np.concatenate(per_prompt))
    for name in probe.METRICS:
        low, high = first[name]
        assert low <= high
        assert low <= pooled[name] <= high


def test_bootstrap_resamples_prompts_not_tokens():
    # Two prompts: one all d=0 (100 tokens), one all d=log 2 (1 token). A token-level resample
    # would mix within each draw; a prompt-level resample draws whole prompts, so every
    # draw's clip fraction is 0, 1, or a mix of the two prompts' exact token counts.
    per_prompt = [np.zeros(100), np.full(1, math.log(2.0))]
    allowed = {k / (k + 100 * (2 - k)) if k < 2 else 1.0 for k in range(3)}  # draws {0,0}, {0,1}, {1,1}

    rng = np.random.default_rng(5)
    draws = []
    for _ in range(50):
        picks = rng.integers(0, 2, size=2)
        draws.append(probe.token_metrics(np.concatenate([per_prompt[i] for i in picks]))["clip_fraction"])
    assert set(np.round(draws, 12)) <= set(np.round(list(allowed), 12))

    interval = probe.cluster_bootstrap(per_prompt, n_boot=500, seed=0)["clip_fraction"]
    assert interval[0] == 0.0
    assert interval[1] == 1.0


def test_splits_by_images_and_count():
    frozen, arm = _frozen_and_arm(
        [("t1", 0, [0.0] * 5), ("i1", 1, [0.1] * 5), ("i2", 2, [0.2] * 5), ("i2b", 2, [0.2] * 5)]
    )

    report = probe.report_arm(frozen, arm, n_boot=10)

    assert set(report) == {"all", "images", "text", "images=0", "images=1", "images=2"}
    assert report["text"]["all"]["prompts"] == 1
    assert report["images"]["all"]["prompts"] == 3
    assert report["images=2"]["all"]["tokens"] == 10
    assert report["text"]["all"]["k3_kl"] == 0.0


def test_mismatched_token_counts_are_refused():
    frozen, arm = _frozen_and_arm([("a", 0, [0.0] * 5)])
    arm[0]["trainer_logprobs"] = arm[0]["trainer_logprobs"][:4]

    with pytest.raises(ValueError, match="4 trainer logprobs for 5"):
        probe.report_arm(frozen, arm)


# ─── Batching under the caps ─────────────────────────────────────────────────


def test_forward_batches_respect_rows_tokens_and_images():
    tokens = [100] * 10
    images = [0, 300, 300, 300, 300, 0, 0, 0, 0, 0]

    slices = probe.plan_forward_batches(tokens, images, max_rows=4, max_tokens=1000, max_images=1024)

    assert slices[0][0] == 0 and slices[-1][1] == 10
    for start, end in slices:
        assert end - start <= 4
        assert sum(images[start:end]) <= 1024
        assert (end - start) * max(tokens[start:end]) <= 1000
    assert [b for a, b in zip(slices, slices[1:]) if a[1] != b[0]] == []


def test_forward_batch_refuses_a_row_over_the_image_cap():
    with pytest.raises(ValueError, match="1025 images"):
        probe.plan_forward_batches([10], [1025])


def test_generate_requests_respect_image_and_byte_caps():
    counts = [64] * 10
    sizes = [100] * 10

    slices = probe.plan_generate_requests(counts, sizes, max_prompts=32)

    assert all(sum(counts[a:b]) <= probe.MAX_GENERATE_IMAGES_PER_REQUEST for a, b in slices)
    assert slices == [(0, 4), (4, 8), (8, 10)]
    byte_slices = probe.plan_generate_requests([1] * 3, [300 * 1024 * 1024] * 3)
    assert byte_slices == [(0, 1), (1, 2), (2, 3)]


def test_prompt_over_the_per_prompt_image_cap_is_refused():
    prompt = probe.ProbePrompt("p", [{"role": "user", "content": "hi"}], images=["x.png"] * 65)

    with pytest.raises(ValueError, match="65 images"):
        probe.check_prompt_caps(prompt)


# ─── Fake service and round trip ─────────────────────────────────────────────


class FakeClient:
    """Sampler and trainer stand-ins. The trainer's logprob of token t is the sampler's plus 0.01 * t."""

    def __init__(self):
        self.generate_calls = []
        self.forward_frames = []
        self._results = {}

    @staticmethod
    def sampler_logprob(token: int) -> float:
        return -0.5 - 0.01 * token

    def generate(self, job_id, prompts, sampling_params):
        request_id = f"gen-{len(self.generate_calls)}"
        self.generate_calls.append((job_id, prompts, sampling_params))
        results = []
        for index, prompt in enumerate(prompts):
            completion = [20 + (index + k) % 7 for k in range(5 + index)]
            result = {
                "token_ids": completion,
                "logprobs": [self.sampler_logprob(t) for t in completion],
                "finish_reason": "stop",
            }
            if hasattr(prompt, "chunks"):
                expanded = []
                for chunk in prompt.chunks:
                    expanded.extend(list(chunk.tokens) if hasattr(chunk, "tokens") else [IMAGE_TOKEN] * 3)
                result["prompt_token_ids"] = expanded
            results.append(result)
        self._results[request_id] = {"results": results}
        return request_id

    def sampling_media_processing(self, job_id):
        return {"mm_processor_kwargs": {"max_pixels": 1024}}

    def forward(self, job_id, payload, *, sub_job_type=None, sub_job_id=None):
        if sub_job_type != "training" and sub_job_id is None:
            # The service refuses an unrouted /operation on a job with several sub-jobs.
            raise AssertionError("forward must name its sub-job (sub_job_type='training')")
        frame = wire.loads(payload)
        self.forward_frames.append(frame)
        labels = frame["kwargs"]["labels"]
        logprobs = torch.where(
            labels == -100,
            torch.zeros_like(labels, dtype=torch.float32),
            (-0.5 - 0.01 * labels.float()) + 0.01 * labels.float(),
        )
        request_id = f"fwd-{len(self.forward_frames)}"
        self._results[request_id] = {"logprobs": logprobs}
        return {"request_id": request_id}

    def poll_request(self, job_id, request_id):
        return self._results[request_id]


def fake_render(prompt, images):
    from cortex_training.model_input import EncodedTextChunk
    from cortex_training.model_input import ImageChunk
    from cortex_training.model_input import ModelInput

    text = [1, 2, 3, len(prompt.prompt_id)]
    if not images:
        return text
    chunks = [EncodedTextChunk(tokens=(1, 2))]
    for data in images:
        chunks.append(ImageChunk(data=data, format="png"))
    chunks.append(EncodedTextChunk(tokens=(3, 4)))
    return ModelInput(chunks=tuple(chunks))


@pytest.fixture
def prompts_file(tmp_path):
    for name in ("a.png", "b.png"):
        (tmp_path / name).write_bytes(PNG)
    rows = [
        {"id": "text-1", "messages": [{"role": "user", "content": "Describe a square."}]},
        {"id": "img-1", "messages": [{"role": "user", "content": "What is shown?"}], "images": ["a.png"]},
        {"id": "img-2", "messages": [{"role": "user", "content": "Compare."}], "images": ["a.png", "b.png"]},
        {"id": "text-2", "messages": [{"role": "user", "content": "Count to three."}]},
    ]
    path = tmp_path / "prompts.jsonl"
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    return path


def test_freeze_then_rescore_round_trip(prompts_file, tmp_path):
    client = FakeClient()
    frozen_path = tmp_path / "frozen.jsonl"
    prompts = probe.load_prompts(prompts_file)

    rows = probe.freeze(
        client,
        "sampling-job",
        prompts,
        fake_render,
        frozen_path,
        {"max_tokens": 16, "temperature": 1.0},
        image_token_id=IMAGE_TOKEN,
        max_prompts_per_request=3,
    )

    assert len(client.generate_calls) == 2
    params = client.generate_calls[0][2]
    assert params["logprobs"] == 0 and params["return_sampled_logprobs_only"] is True
    frozen = probe.read_frozen(frozen_path)
    assert [row["id"] for row in frozen] == ["text-1", "img-1", "img-2", "text-2"]
    assert frozen[0]["prompt_token_ids"] == [1, 2, 3, 6]
    assert frozen[2]["prompt_token_ids"].count(IMAGE_TOKEN) == 6
    assert frozen[2]["sampler"]["media_processing"] == {"mm_processor_kwargs": {"max_pixels": 1024}}
    assert rows == frozen

    out = probe.rescore(client, "training-job", frozen_path, "base", max_rows=2)

    assert out == tmp_path / "frozen.base.jsonl"
    assert len(client.forward_frames) == 2
    image_frames = [frame for frame in client.forward_frames if "image_bytes" in frame["kwargs"]]
    assert image_frames, "the image rows carry their encoded bytes"
    for frame in image_frames:
        assert frame["media_processing"] == {"mm_processor_kwargs": {"max_pixels": 1024}}
        assert "mm_token_type_ids" in frame["kwargs"]
    arm = probe.read_jsonl(out)
    for frozen_row, arm_row in zip(frozen, arm):
        assert arm_row["id"] == frozen_row["id"]
        assert arm_row["trainer_logprobs"] == pytest.approx(
            [FakeClient.sampler_logprob(t) + 0.01 * t for t in frozen_row["token_ids"]]
        )

    report = probe.report(frozen_path, ["base"], n_boot=20)
    assert report["base"]["text"]["all"]["prompts"] == 2
    assert report["base"]["images"]["all"]["prompts"] == 2
    assert report["base"]["all"]["all"]["k3_kl"] > 0.0
    assert "| base | images | all |" in probe.markdown_table(report)


def test_rescore_labels_align_with_sampled_tokens(prompts_file, tmp_path):
    client = FakeClient()
    frozen_path = tmp_path / "frozen.jsonl"
    probe.freeze(client, "s", probe.load_prompts(prompts_file), fake_render, frozen_path, {}, image_token_id=IMAGE_TOKEN)
    frozen = probe.read_frozen(frozen_path)

    kwargs, mask, prompt_lens = probe.forward_batch(frozen[:1], pad_token_id=0)

    row = frozen[0]
    labels = kwargs["labels"][0].tolist()
    start = len(row["prompt_token_ids"]) - 1
    assert labels[:start] == [-100] * start
    assert labels[start : start + len(row["token_ids"])] == row["token_ids"]
    assert mask.sum().item() == len(row["token_ids"])
    assert prompt_lens == [len(row["prompt_token_ids"])]


def test_rescore_refuses_a_changed_image(prompts_file, tmp_path):
    client = FakeClient()
    frozen_path = tmp_path / "frozen.jsonl"
    probe.freeze(client, "s", probe.load_prompts(prompts_file), fake_render, frozen_path, {}, image_token_id=IMAGE_TOKEN)
    (tmp_path / "a.png").write_bytes(PNG + b"changed")

    with pytest.raises(ValueError, match="changed since it was frozen"):
        probe.rescore(client, "t", frozen_path, "base")


class RefusingClient:
    def __getattr__(self, name):
        raise AssertionError(f"dry run called client.{name}")


def test_dry_run_sends_nothing(prompts_file, tmp_path, capsys, monkeypatch):
    out = tmp_path / "frozen.jsonl"
    monkeypatch.setattr(probe, "make_client", lambda *args, **kwargs: RefusingClient())

    probe.main(probe.Config(mode="freeze", job_id="s", prompts=str(prompts_file), frozen=str(out), dry_run=True))
    printed = capsys.readouterr().out
    assert "4 prompts (2 with images, 2 text-only), 3 images, 1 generate requests" in printed
    assert not out.exists()

    probe.freeze(FakeClient(), "s", probe.load_prompts(prompts_file), fake_render, out, {}, image_token_id=IMAGE_TOKEN)
    probe.main(
        probe.Config(mode="rescore", job_id="t", frozen=str(out), arm="base", max_rows_per_forward=1, dry_run=True)
    )
    printed = capsys.readouterr().out
    assert "4 forward batches" in printed
    assert not probe.arm_path(out, "base").exists()


def test_main_runs_freeze_rescore_report(prompts_file, tmp_path, capsys, monkeypatch):
    client = FakeClient()
    monkeypatch.setattr(probe, "make_client", lambda *args, **kwargs: client)
    frozen = tmp_path / "frozen.jsonl"
    fake_render.image_token_id = IMAGE_TOKEN

    probe.main(probe.Config(mode="freeze", job_id="s", prompts=str(prompts_file), frozen=str(frozen)), render=fake_render)
    before = frozen.read_bytes()
    for arm in ("base", "rung_b"):
        probe.main(probe.Config(mode="rescore", job_id="t", frozen=str(frozen), arm=arm, pad_token_id=0))
    assert frozen.read_bytes() == before
    assert (tmp_path / "frozen.base.jsonl").is_file() and (tmp_path / "frozen.rung_b.jsonl").is_file()
    assert {row["id"] for row in probe.read_jsonl(tmp_path / "frozen.base.jsonl")} == {
        "text-1", "img-1", "img-2", "text-2"
    }

    out = tmp_path / "report.json"
    probe.main(probe.Config(mode="report", frozen=str(frozen), out=str(out), n_bootstrap=20, seed=1))

    written = json.loads(out.read_text())
    assert set(written["arms"]) == {"base", "rung_b"}
    groups = written["arms"]["base"]["groups"]
    assert {"all", "depth_0_50", "first300", "images", "text", "images_0", "images_1", "images_2"} <= set(groups)
    for group in groups.values():
        for metric in ("k3_kl", "ratio_std", "clip_frac", "abs_d_p99", "abs_d_p999"):
            assert set(group[metric]) == {"value", "lo", "hi"}
            assert group[metric]["lo"] <= group[metric]["hi"]
    assert "| arm | split | window |" in capsys.readouterr().out


def test_arm_labels_are_checked(tmp_path):
    with pytest.raises(ValueError, match="arm label"):
        probe.arm_path(tmp_path / "f.jsonl", "../x")


def test_freeze_refuses_image_prompts_without_an_image_token(prompts_file, tmp_path):
    client = FakeClient()

    with pytest.raises(ValueError, match="image placeholder token"):
        probe.freeze(client, "s", probe.load_prompts(prompts_file), fake_render, tmp_path / "f.jsonl", {})
    assert client.generate_calls == []


def _write_minimal(tmp_path):
    """Frozen and arm files with only the contract's fields, written by hand."""
    (tmp_path / "pic.png").write_bytes(PNG)
    frozen = tmp_path / "frozen.jsonl"
    rows = [
        {"id": 1, "messages": [], "images": [], "prompt_token_ids": [1, 2], "token_ids": [5, 6, 7],
         "sampler_logprobs": [-1.0, -1.0, -1.0]},
        {"id": "b", "messages": [], "images": ["pic.png"], "prompt_token_ids": [1, IMAGE_TOKEN, IMAGE_TOKEN, 2],
         "token_ids": [5, 6], "sampler_logprobs": [-1.0, -2.0]},
    ]
    probe.write_jsonl(frozen, rows)
    probe.write_jsonl(
        tmp_path / "frozen.base.jsonl",
        [{"id": 1, "arm": "base", "trainer_logprobs": [-1.0, -1.0, -1.0]},
         {"id": "b", "arm": "base", "trainer_logprobs": [-1.0, -2.0]}],
    )
    return frozen


def test_report_reads_hand_written_minimal_files(tmp_path):
    frozen = _write_minimal(tmp_path)
    out = tmp_path / "r.json"

    result = probe.main(probe.Config(mode="report", frozen=str(frozen), out=str(out), n_bootstrap=10, seed=0))

    groups = json.loads(out.read_text())["arms"]["base"]["groups"]
    assert groups == result["arms"]["base"]["groups"]
    assert groups["all"]["k3_kl"] == {"value": 0.0, "lo": 0.0, "hi": 0.0}
    assert {"text", "images", "images_0", "images_1", "first300", "depth_0_50"} <= set(groups)


def test_rescore_of_hand_written_frozen_file(tmp_path, monkeypatch, capsys):
    frozen = _write_minimal(tmp_path)
    (tmp_path / "frozen.base.jsonl").unlink()
    monkeypatch.setattr(probe, "make_client", lambda *args, **kwargs: RefusingClient())

    probe.main(probe.Config(mode="rescore", job_id="t", frozen=str(frozen), dry_run=True))
    assert "2 rollouts" in capsys.readouterr().out
    assert not (tmp_path / "frozen.base.jsonl").exists()

    client = FakeClient()
    out = probe.rescore(client, "t", frozen, "base", image_token_id=IMAGE_TOKEN)
    arm = probe.read_jsonl(out)
    assert [row["id"] for row in arm] == ["1", "b"]
    assert [len(row["trainer_logprobs"]) for row in arm] == [3, 2]
    (frame,) = client.forward_frames
    assert frame["kwargs"]["image_row_ids"].tolist() == [1]


def test_rescore_refuses_images_without_a_placeholder_id(tmp_path):
    frozen = _write_minimal(tmp_path)

    with pytest.raises(ValueError, match="no image placeholder token id"):
        probe.rescore(FakeClient(), "t", frozen, "x")
