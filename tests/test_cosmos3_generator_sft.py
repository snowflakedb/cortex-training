"""The Cosmos3-Nano generation SFT example on CPU: its catalog jobs, its rows, and a run on the shared SFT runner."""

from __future__ import annotations

import json
import sys
import math
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")

from cortex_training import wire  # noqa: E402
from cortex_training._job_config import catalog_file_name, make_config  # noqa: E402
from recipes import robovqa, utils  # noqa: E402

runner = pytest.importorskip("recipes.sft_quickstart.runner")
generator_task = pytest.importorskip("recipes.sft_quickstart.cosmos3_generator.task")

VIDEO = b"\x00\x00\x00\x18ftypisom-video"
IMAGE = b"\x89PNG\r\n\x1a\n-image"
TOWER = ["moe_gen", "time_embedder", "vae2llm", "llm2vae"]
LORA_TARGETS = [
    "q_proj_moe_gen",
    "k_proj_moe_gen",
    "v_proj_moe_gen",
    "o_proj_moe_gen",
    "mlp_moe_gen.gate_proj",
    "mlp_moe_gen.up_proj",
    "mlp_moe_gen.down_proj",
]
CATALOG = Path(__file__).resolve().parents[1] / "model-catalog" / "models" / "cosmos3-nano" / "standard"


def _tokens() -> utils.MediaTokens:
    return utils.MediaTokens(
        encode=lambda text: [ord(c) % 1000 + 1 for c in text],
        placeholder_ids={"image": 151655, "video": 151656},
        pad_token_id=0,
    )


def _pair(index: int) -> robovqa.QAPair:
    return robovqa.QAPair(question=f"Was step {index} done?", options={"A": "yes", "B": "no"}, answer="B", clip=f"{index}")


def _task(monkeypatch, num_rows=16, n_pairs=16, seed=0) -> generator_task.Cosmos3GenerationTask:
    monkeypatch.setattr(robovqa, "download", lambda cache_dir: (Path("qa.json"), Path("clips")))
    monkeypatch.setattr(robovqa, "qa_pairs", lambda path: [_pair(i) for i in range(n_pairs)])
    monkeypatch.setattr(robovqa, "encoded_item", lambda clips, pair, kind: VIDEO if kind == "video" else IMAGE)
    # A 40-frame, 4 fps clip: 10 latent frames, room for every conditioning draw.
    monkeypatch.setattr(generator_task, "video_info", lambda media: (40, 4.0))
    task = generator_task.Cosmos3GenerationTask("nvidia/Cosmos3-Nano", num_rows=num_rows, cache_dir="unused", seed=seed)
    task.__dict__["tokens"] = _tokens()
    return task


def _framed(caption):
    return _tokens().encode(f"<|im_start|>user\n{caption}<|im_end|>\n<|im_start|>assistant\n")


DROPPED = _framed("")


def _examples(task, steps, batch_size=8):
    """Every row use of a run of ``steps`` steps, as the runner makes them."""
    rows = task.load_dataset(n_train=steps * batch_size)
    return [
        task.generation_example(rows[step * batch_size + position], step=step, position=position)
        for step in range(steps)
        for position in range(batch_size)
    ]


def _training(body):
    (sub,) = body["sub_job_configs"]
    assert sub["job_type"] == "training"
    return sub["training_config"]


# ─── The catalog's generator files ───────────────────────────────────────────


def test_the_catalog_names_and_finds_the_generator_files():
    assert catalog_file_name("h200", "training", True, "generator") == "h200-training-generator-lora.json"
    assert catalog_file_name("h200", "training", False) == "h200-training-full.json"
    full = make_config("nvidia/Cosmos3-Nano", "standard", hardware="h200", lora=False, variant="generator")
    assert full == json.loads((CATALOG / "h200-training-generator-full.json").read_text())
    # The reasoner's files are picked as before.
    reasoner = make_config("nvidia/Cosmos3-Nano", "standard", hardware="h200", lora=True)
    assert reasoner == json.loads((CATALOG / "h200-training-lora.json").read_text())


def test_a_variant_is_refused_with_explicit_files(tmp_path):
    path = tmp_path / "t.json"
    path.write_text((CATALOG / "h200-training-generator-full.json").read_text())
    with pytest.raises(ValueError, match="not both"):
        make_config(training_config=str(path), variant="generator")


def test_the_full_job_is_nvidias_vision_sft_nano_on_the_generation_tower():
    training = _training(utils.build_job("training", model="nvidia/Cosmos3-Nano", context="standard", variant="generator"))
    assert training["model_provider"] == "cosmos3_generator"
    assert training["cosmos3_generator"] == {"trainable_keys": TOWER}
    assert "peft_config" not in training
    assert training["optimizer"] == {
        "name": "AdamW", "lr": 1e-4, "weight_decay": 0.0, "betas": [0.9, 0.95], "eps": 1e-6
    }
    assert training["gradient_clipping"] == 0.1


def test_the_lora_job_is_nvidias_video_lora_example():
    body = utils.build_job("training", model="nvidia/Cosmos3-Nano", context="standard", lora=True, variant="generator")
    training = _training(body)
    assert training["model_provider"] == "cosmos3_generator"
    assert "cosmos3_generator" not in training
    peft = training["peft_config"]
    assert (peft["peft_type"], peft["r"], peft["lora_alpha"], peft["lora_dropout"]) == ("Lora", 32, 64, 0.0)
    assert peft["target_modules"] == LORA_TARGETS
    assert training["optimizer"] == {
        "name": "AdamW", "lr": 5e-4, "weight_decay": 0.0, "betas": [0.9, 0.95], "eps": 1e-6
    }
    assert training["gradient_clipping"] == 0.1


# ─── Rows ────────────────────────────────────────────────────────────────────


def test_rows_alternate_kinds_and_carry_their_captions(monkeypatch):
    task = _task(monkeypatch)
    examples = _examples(task, steps=2)
    assert [e.kind for e in examples] == ["video", "image"] * 8
    assert all(e.num_cond_frames == 0 and e.fps is None for e in examples if e.kind == "image")
    assert all(e.fps == 4.0 for e in examples if e.kind == "video")
    kept = [(i, e) for i, e in enumerate(examples) if e.caption_ids != DROPPED]
    assert kept and all(e.caption_ids == _framed(f"Was step {i % 16} done? no") for i, e in kept)


def test_every_caption_is_framed_and_a_dropped_one_is_the_framed_empty_caption(monkeypatch):
    task = _task(monkeypatch)
    examples = _examples(task, steps=150)
    # The chat template's user turn and generation prompt, no system turn; never zero caption tokens.
    assert all(e.caption_ids for e in examples)
    prefix, suffix = _tokens().encode("<|im_start|>user\n"), _tokens().encode("<|im_end|>\n<|im_start|>assistant\n")
    assert all(e.caption_ids[: len(prefix)] == prefix and e.caption_ids[-len(suffix) :] == suffix for e in examples)
    assert DROPPED == _tokens().encode("<|im_start|>user\n<|im_end|>\n<|im_start|>assistant\n")
    assert sum(e.caption_ids == DROPPED for e in examples) > 0
    # A caption is capped at NVIDIA's 2048 tokens inside its framing.
    long = utils.framed_generation_caption(_tokens().encode, "x" * 3000)
    assert long == _tokens().encode("<|im_start|>user\n") + [ord("x") + 1] * 2048 + _tokens().encode(
        "<|im_end|>\n<|im_start|>assistant\n"
    )


def test_a_video_row_carries_the_rate_its_frames_are_taken_at(monkeypatch):
    task = _task(monkeypatch)
    monkeypatch.setattr(generator_task, "video_info", lambda media: (240, 60.0))
    videos = [e for e in _examples(task, steps=2) if e.kind == "video"]
    assert {e.fps for e in videos} == {30.0}
    assert generator_task.sampled_fps(24.0) == 24.0 and generator_task.sampled_fps(120.0) == 30.0


def _fake_av_without_a_frame_rate(monkeypatch) -> SimpleNamespace:
    """Replace PyAV with one whose containers hold one 10-frame video stream with no frame rate; returns the stream."""
    stream = SimpleNamespace(average_rate=None, guessed_rate=None, frames=10)

    class Container:
        def __init__(self, *args):
            self.streams = SimpleNamespace(video=[stream])

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

    monkeypatch.setitem(sys.modules, "av", SimpleNamespace(open=Container))
    return stream


def test_a_video_file_with_no_frame_rate_is_refused(monkeypatch):
    stream = _fake_av_without_a_frame_rate(monkeypatch)
    with pytest.raises(ValueError, match="frame rate"):
        generator_task.video_info(VIDEO)
    stream.average_rate = 24
    assert generator_task.video_info(VIDEO) == (10, 24.0)


def test_each_use_of_a_video_row_draws_nvidias_conditioning_mix(monkeypatch):
    # The default run: 16 rows, 150 steps of 8, so each video row is used 75 times.
    task = _task(monkeypatch)
    examples = _examples(task, steps=150)
    videos = [e.num_cond_frames for e in examples if e.kind == "video"]
    assert len(videos) == 600
    for value, weight in generator_task.CONDITIONING_WEIGHTS.items():
        assert abs(videos.count(value) / len(videos) - weight) < 0.05
    # A row's draw changes from one use to the next: no row is stuck at one value.
    per_row = {}
    for i, e in enumerate(examples):
        if e.kind == "video":
            per_row.setdefault(i % 16, set()).add(e.num_cond_frames)
    assert all(len(values) > 1 for values in per_row.values())
    assert all(e.num_cond_frames == 0 for e in examples if e.kind == "image")


def test_the_draws_repeat_with_the_seed_and_change_with_another(monkeypatch):
    def draws(seed):
        return [(e.num_cond_frames, e.caption_ids == DROPPED) for e in _examples(_task(monkeypatch, seed=seed), steps=20)]

    assert draws(0) == draws(0)
    assert draws(0) != draws(1)


def test_captions_are_dropped_at_nvidias_rate(monkeypatch):
    examples = _examples(_task(monkeypatch), steps=150)
    dropped = sum(e.caption_ids == DROPPED for e in examples)
    assert abs(dropped / len(examples) - generator_task.CAPTION_DROPOUT_RATE) < 0.03
    assert {e.kind for e in examples if e.caption_ids == DROPPED} == {"video", "image"}


def test_a_draw_a_short_clip_cannot_hold_is_lowered_to_what_it_holds(monkeypatch):
    assert [generator_task.latent_frames(n, 24.0) for n in (1, 4, 5, 8, 9)] == [1, 1, 2, 2, 3]
    # Above 30 frames per second, a clip is taken at 30: 120 frames at 60 fps are 60 frames, 15 latent frames.
    assert generator_task.latent_frames(120, 60.0) == 15
    assert [generator_task.held_cond_frames(2, latent) for latent in (1, 2, 3)] == [0, 1, 2]
    assert generator_task.held_cond_frames(1, 1) == 0
    # A run on 5-frame clips (2 latent frames) still trains every step, with at most 1 conditioning frame; a 1-frame
    # clip trains text-to-video only.
    for frames, most in ((5, 1), (1, 0)):
        task = _task(monkeypatch)
        monkeypatch.setattr(generator_task, "video_info", lambda media, frames=frames: (frames, 24.0))
        videos = [e.num_cond_frames for e in _examples(task, steps=150) if e.kind == "video"]
        assert max(videos) == most and min(videos) == 0


def test_data_rows_are_read_from_a_jsonl_file(tmp_path, monkeypatch):
    (tmp_path / "a.mp4").write_bytes(VIDEO)
    (tmp_path / "b.png").write_bytes(IMAGE)
    path = tmp_path / "rows.jsonl"
    path.write_text('{"video": "a.mp4", "caption": "a robot"}\n\n{"image": "b.png", "caption": "a cup"}\n')
    rows = generator_task.read_rows(str(path))
    assert rows == [("video", tmp_path / "a.mp4", "a robot"), ("image", tmp_path / "b.png", "a cup")]
    task = generator_task.Cosmos3GenerationTask("m", num_rows=None, cache_dir="unused", train_data=str(path))
    task.__dict__["tokens"] = _tokens()
    monkeypatch.setattr(generator_task, "video_info", lambda media: (40, 4.0))
    assert len(task.load_dataset(n_train=5)) == 5
    examples = [task.generation_example({"index": i}, step=0, position=i) for i in range(2)]
    assert [(e.kind, e.media) for e in examples] == [("video", VIDEO), ("image", IMAGE)]
    path.write_text('{"video": "a.mp4", "image": "b.png", "caption": "x"}\n')
    with pytest.raises(ValueError, match="one of video or image"):
        generator_task.read_rows(str(path))
    path.write_text('{"video": "a.mp4", "caption": " "}\n')
    with pytest.raises(ValueError, match="non-empty caption"):
        generator_task.read_rows(str(path))


def test_the_task_refuses_an_unknown_resolution_and_too_few_rows(monkeypatch):
    with pytest.raises(ValueError, match="resolution"):
        generator_task.Cosmos3GenerationTask("m", num_rows=1, cache_dir="x", resolution="1080")
    with pytest.raises(ValueError, match="fewer than"):
        _task(monkeypatch, num_rows=8, n_pairs=4).rows


def test_a_generation_example_refuses_conditioning_or_a_frame_rate_on_an_image():
    with pytest.raises(ValueError, match="0 for an image"):
        runner.GenerationExample(caption_ids=[1], kind="image", media=IMAGE, num_cond_frames=1)
    with pytest.raises(ValueError, match="fps"):
        runner.GenerationExample(caption_ids=[1], kind="image", media=IMAGE, fps=24.0)
    with pytest.raises(ValueError, match="fps"):
        runner.GenerationExample(caption_ids=[1], kind="video", media=VIDEO, fps=0.0)
    # A dropped caption is sent in its framing: zero caption tokens are refused.
    with pytest.raises(ValueError, match="caption tokens"):
        runner.GenerationExample(caption_ids=[], kind="video", media=VIDEO)
    with pytest.raises(ValueError, match="kind"):
        runner.GenerationExample(caption_ids=[1], kind="audio", media=VIDEO)


GENERATION_LEAVES = {
    "input_ids", "attention_mask", "target_video_bytes", "target_video_row", "target_image_bytes", "target_image_row",
    "num_cond_frames", "is_image", "fps",
}


def test_a_generation_batch_has_its_own_target_leaves():
    examples = [
        runner.GenerationExample(caption_ids=[5, 6, 7], kind="video", media=VIDEO, num_cond_frames=1, fps=24.0),
        runner.GenerationExample(caption_ids=[8], kind="image", media=IMAGE),
        runner.GenerationExample(caption_ids=[9, 10], kind="video", media=VIDEO, num_cond_frames=2, fps=30.0),
    ]
    kwargs = runner.generation_batch_inputs(examples, pad_token_id=0)
    assert set(kwargs) == GENERATION_LEAVES
    assert kwargs["input_ids"].tolist() == [[5, 6, 7], [8, 0, 0], [9, 10, 0]]
    assert kwargs["attention_mask"].tolist() == [[1, 1, 1], [1, 0, 0], [1, 1, 0]]
    assert [bytes(t.numpy()) for t in kwargs["target_video_bytes"]] == [VIDEO, VIDEO]
    assert kwargs["target_video_row"].tolist() == [0, 2]
    assert [bytes(t.numpy()) for t in kwargs["target_image_bytes"]] == [IMAGE]
    assert kwargs["target_image_row"].tolist() == [1]
    assert kwargs["num_cond_frames"].tolist() == [1, 0, 2]
    assert kwargs["is_image"].tolist() == [False, True, False]
    assert kwargs["fps"].tolist() == [24.0, 0.0, 30.0]
    # Never the reasoner's media inputs.
    assert not {"video_bytes", "image_bytes", "mm_token_type_ids"} & set(kwargs)


# ─── A run on the shared SFT runner ──────────────────────────────────────────


class FakeClient:
    def __init__(self):
        self.frames, self.rates, self._results = [], [], {}

    def _request(self, result):
        self._results[f"r{len(self._results)}"] = result
        return f"r{len(self._results) - 1}"

    def generate(self, *args, **kwargs):
        raise AssertionError("a generation run samples nothing")

    def forward_backward(self, job_id, payload):
        self.frames.append(wire.loads(payload))
        return self._request({"avg_loss": 1.0 / len(self.frames), "metrics": {}})

    def step(self, job_id, learning_rate=None):
        self.rates.append(learning_rate)
        return self._request({"global_steps": len(self.rates)})

    def poll_request(self, job_id, request_id):
        return self._results[request_id]


def _run(tmp_path, monkeypatch, **settings):
    pytest.importorskip("chz")
    train = pytest.importorskip("recipes.sft_quickstart.cosmos3_generator.train")
    _task(monkeypatch)  # the RoboVQA rows and clip lengths

    def make_task(model, **kwargs):
        task = generator_task.Cosmos3GenerationTask(model, **kwargs)
        task.__dict__["tokens"] = _tokens()
        return task

    monkeypatch.setattr(train, "Cosmos3GenerationTask", make_task)
    client, bodies, logged, saved_logs = FakeClient(), [], [], []

    @contextmanager
    def running_job(client, body, job_id=None):
        bodies.append(body)
        yield "JOB"

    def build_renderer(*args, **kwargs):
        raise AssertionError("a generation run uses no renderer")

    monkeypatch.setattr(runner, "build_renderer", build_renderer)
    monkeypatch.setattr(utils, "make_client", lambda *args, **kwargs: client)
    monkeypatch.setattr(utils, "running_job", running_job)
    monkeypatch.setattr(
        runner,
        "setup_logging",
        lambda *args, **kwargs: SimpleNamespace(log_metrics=lambda metrics, step: logged.append(metrics), close=lambda: None),
    )
    monkeypatch.setattr(utils, "save_example_checkpoints", lambda client, job_id: {"weights-only": {"checkpoint_id": "cp"}})
    monkeypatch.setattr(utils, "log_saved_checkpoints", lambda **kwargs: saved_logs.append(kwargs))
    monkeypatch.delenv(utils.DEBUG_OPTIONS_ENV, raising=False)
    result = train.main(train.Config(config="unused", log_path=str(tmp_path), **settings))
    (body,) = bodies
    return client, body, logged, saved_logs, result


def _nvidia_lambda(n, *, warm_up_steps=50, cycle_length, f_start=0.0, f_max=1.0, f_min=0.0):
    """cosmos-framework's LambdaWarmUpCosineScheduler for one cycle."""
    if n < warm_up_steps:
        return (f_max - f_start) / warm_up_steps * n + f_start
    t = min((n - warm_up_steps) / (cycle_length - warm_up_steps), 1.0)
    return f_min + 0.5 * (f_max - f_min) * (1 + math.cos(t * math.pi))


def test_a_lora_run_trains_150_flow_matching_steps_on_nvidias_schedule(tmp_path, monkeypatch):
    client, body, logged, saved_logs, result = _run(tmp_path, monkeypatch)

    assert body == utils.build_job("training", model="nvidia/Cosmos3-Nano", context="standard", lora=True, variant="generator")
    assert client.rates == pytest.approx([5e-4 * _nvidia_lambda(n, cycle_length=200) for n in range(150)], rel=1e-12)
    assert client.rates[0] == 0.0 and client.rates[50] == pytest.approx(5e-4)
    assert len(client.frames) == 150
    for frame in client.frames:
        kwargs = frame["kwargs"]
        assert kwargs["input_ids"].shape[0] == 8
        assert set(kwargs) == GENERATION_LEAVES
        assert len(kwargs["target_video_bytes"]) == 4 and len(kwargs["target_image_bytes"]) == 4
        assert kwargs["num_cond_frames"].shape == (8,) and kwargs["is_image"].dtype == torch.bool
        assert frame["processing"] == {
            "loss_fn": "flow_matching",
            "config": {"resolution": "256", "loss_scale": 1.0, "image_loss_scale": 1.0, "normalize_by_active": False},
        }
        assert "media_processing" not in frame
    assert [m["train_loss"] for m in logged] == pytest.approx([1.0 / n for n in range(1, 151)])
    assert saved_logs == [{"connection_args": saved_logs[0]["connection_args"], "job_id": "JOB", "saved": {"weights-only": {"checkpoint_id": "cp"}}}]
    assert result == {"job_id": "JOB", "checkpoint_id": "cp"}


def test_a_full_run_trains_500_steps_of_16_on_vision_sft_nanos_schedule(tmp_path, monkeypatch):
    client, body, _, _, _ = _run(tmp_path, monkeypatch, lora=False)

    assert body == utils.build_job("training", model="nvidia/Cosmos3-Nano", context="standard", variant="generator")
    assert _training(body)["cosmos3_generator"] == {"trainable_keys": TOWER}
    assert client.rates == pytest.approx([1e-4 * _nvidia_lambda(n, cycle_length=1000) for n in range(500)], rel=1e-12)
    assert all(frame["kwargs"]["input_ids"].shape[0] == 16 for frame in client.frames)


def test_set_values_override_the_runs_rate_steps_and_resolution(tmp_path, monkeypatch):
    client, _, _, _, _ = _run(
        tmp_path, monkeypatch, lr=1e-5, max_steps=4, lr_schedule="constant", warmup_ratio=0.0, resolution="480"
    )
    assert client.rates == [1e-5] * 4
    assert {frame["processing"]["config"]["resolution"] for frame in client.frames} == {"480"}


def test_past_its_cycle_the_rate_stays_at_the_cycles_end_value(tmp_path, monkeypatch):
    # The LoRA defaults' cycle is 200 steps; NVIDIA's scheduler holds f_min (0) after it.
    client, _, _, _, _ = _run(tmp_path, monkeypatch, max_steps=300)
    assert client.rates == pytest.approx([5e-4 * _nvidia_lambda(n, cycle_length=200) for n in range(300)], abs=1e-15)
    assert client.rates[200:] == [pytest.approx(0.0, abs=1e-15)] * 100


def test_the_readme_points_to_the_shared_prerequisites():
    root = Path(__file__).resolve().parents[1]
    readme = (root / "recipes" / "sft_quickstart" / "cosmos3_generator" / "README.md").read_text()
    assert "](../../README.md#prerequisites)" in readme
    assert "tinker-cookbook" not in readme


def _write_video(path: Path, frames: int) -> None:
    """A real ``frames``-frame, 24 fps, 32x32 MP4."""
    av = pytest.importorskip("av")
    np = pytest.importorskip("numpy")
    with av.open(str(path), "w") as container:
        stream = container.add_stream("mpeg4", rate=24)
        stream.codec_context.width = stream.codec_context.height = 32
        stream.codec_context.pix_fmt = "yuv420p"
        for _ in range(frames):
            frame = av.VideoFrame.from_ndarray(np.zeros((32, 32, 3), dtype=np.uint8), format="rgb24")
            for packet in stream.encode(frame):
                container.mux(packet)
        for packet in stream.encode():
            container.mux(packet)


def test_video_info_reads_a_files_frame_count_from_its_header(tmp_path):
    _write_video(tmp_path / "clip.mp4", 5)
    assert generator_task.video_info(tmp_path / "clip.mp4") == (5, 24.0)
    assert generator_task.video_info((tmp_path / "clip.mp4").read_bytes()) == (5, 24.0)


def _main_until_submit(tmp_path, monkeypatch, rows_text, *, lora=True):
    """Run ``main`` on a rows file with the tokenizer, make_client and running_job faked. Returns what each saw:
    ``{"tokenizer": n, "clients": n, "bodies": [...]}``; running_job stops the run by raising ``Submitted``."""
    pytest.importorskip("chz")
    train = pytest.importorskip("recipes.sft_quickstart.cosmos3_generator.train")
    rows = tmp_path / "rows.jsonl"
    rows.write_text(rows_text)
    seen = {"tokenizer": 0, "clients": 0, "bodies": []}

    def load_media_tokens(model):
        seen["tokenizer"] += 1
        return _tokens()

    class Submitted(Exception):
        pass

    @contextmanager
    def running_job(client, body, job_id=None):
        seen["bodies"].append(body)
        raise Submitted
        yield  # pragma: no cover

    def make_client(*args, **kwargs):
        seen["clients"] += 1
        return object()

    monkeypatch.setattr(generator_task, "load_media_tokens", load_media_tokens)
    monkeypatch.setattr(utils, "make_client", make_client)
    monkeypatch.setattr(utils, "running_job", running_job)
    try:
        train.main(train.Config(train_data=str(rows), lora=lora, config="unused", log_path=str(tmp_path)))
    except Submitted:
        seen["submitted"] = True
    return seen


def test_main_checks_the_rows_and_loads_the_tokenizer_before_it_submits_the_job(tmp_path, monkeypatch):
    """Config(train_data=..., lora=...) then main, with build_job and make_client from recipes.utils: the tokenizer
    is loaded and every row checked before the client is made and the job submitted."""
    _write_video(tmp_path / "clip.mp4", 9)
    (tmp_path / "still.png").write_bytes(IMAGE)
    for lora in (False, True):
        seen = _main_until_submit(
            tmp_path,
            monkeypatch,
            '{"video": "clip.mp4", "caption": "a robot"}\n{"image": "still.png", "caption": "a cup"}\n',
            lora=lora,
        )
        assert seen["submitted"] and seen["tokenizer"] == 1 and seen["clients"] == 1
        assert seen["bodies"] == [
            utils.build_job("training", model="nvidia/Cosmos3-Nano", context="standard", lora=lora, variant="generator")
        ]


@pytest.mark.parametrize(
    ("rows_text", "match"),
    [
        ('{"video": "missing.mp4", "caption": "a robot"}\n', r"rows.jsonl:1: no such video file: .*missing.mp4"),
        ('{"image": "still.png", "caption": "a cup"}\n["still.png", "a cup"]\n', r"rows.jsonl:2: a row is a JSON object, got list"),
        ('{"image": "still.png", "caption": "a cup"}\n{"image": \n', r"rows.jsonl:2: not valid JSON"),
        ('{"image": "big.png", "caption": "a cup"}\n', r"rows.jsonl:1: .*big.png: the file is 65 bytes, over the server's 64-byte"),
        ('{"video": "long.mp4", "caption": "a robot"}\n', r"row 0 \(.*long.mp4\): the video has 254 frames, over the server's 253-frame limit"),
        ('{"video": "norate.mp4", "caption": "a robot"}\n', r"row 0 \(.*norate.mp4\): a video row needs a frame rate in its file"),
    ],
    ids=["missing-file", "not-an-object", "not-json", "oversized-file", "over-253-frames", "no-frame-rate"],
)
def test_a_row_the_server_would_refuse_stops_the_run_before_the_job_exists(tmp_path, monkeypatch, rows_text, match):
    (tmp_path / "still.png").write_bytes(IMAGE)
    (tmp_path / "big.png").write_bytes(b"\x89PNG\r\n\x1a\n" + b"\x00" * 57)
    if "long.mp4" in rows_text:
        _write_video(tmp_path / "long.mp4", 254)
    if "big.png" in rows_text:
        # The 256 MiB limit, lowered so the test file can cross it.
        monkeypatch.setattr(generator_task, "MAX_ITEM_BYTES", 64)
    if "norate.mp4" in rows_text:
        # A video whose container header gives no frame rate: PyAV, faked, opens it with no rate.
        _write_video(tmp_path / "norate.mp4", 5)
        _fake_av_without_a_frame_rate(monkeypatch)
    with pytest.raises(ValueError, match=match):
        _main_until_submit(tmp_path, monkeypatch, rows_text)


def test_the_media_limits_are_the_servers():
    assert generator_task.MAX_ITEM_BYTES == 268435456 and generator_task.MAX_VIDEO_FRAMES == 253
    readme = (Path(__file__).resolve().parents[1] / "recipes/sft_quickstart/cosmos3_generator/README.md").read_text()
    assert "256 MiB (268435456 bytes)" in readme and "at most 253 frames" in readme


def test_a_default_robovqa_item_over_the_size_limit_is_refused(monkeypatch):
    task = _task(monkeypatch)
    monkeypatch.setattr(generator_task, "MAX_ITEM_BYTES", len(VIDEO) - 1)
    with pytest.raises(ValueError, match=r"row 0: the file is \d+ bytes, over the server's"):
        task.load_dataset(n_train=8)
