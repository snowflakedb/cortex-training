"""The Cosmos3-Nano SFT example on CPU: RoboVQA rows, the hand-built prompts, and a run on the shared SFT runner."""

from __future__ import annotations

import io
import json
import math
import sys
import types
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")
datasets = pytest.importorskip("datasets")

from cortex_training import wire  # noqa: E402
from cortex_training.client.core import _pack_token_prompts  # noqa: E402
from cortex_training.model_input import EncodedTextChunk, ModelInput  # noqa: E402
from recipes import robovqa, utils  # noqa: E402
from recipes.sft_quickstart.cosmos3 import task as cosmos3_task  # noqa: E402

PLACEHOLDERS = {"image": 151655, "video": 151656}
VIDEO = b"\x00\x00\x00\x18ftypisom-video"
IMAGE = b"\x89PNG\r\n\x1a\n-image"


def _tokens() -> utils.MediaTokens:
    return utils.MediaTokens(encode=lambda text: [ord(c) for c in text], placeholder_ids=PLACEHOLDERS, pad_token_id=7)


# ─── Shared prompt helpers (recipes.utils) ───────────────────────────────────


def test_chunked_media_prompt_carries_the_media_bytes_on_the_wire():
    prompt = utils.chunked_media_prompt([1, 2], "video", VIDEO, [3])
    assert isinstance(prompt, ModelInput)
    decoded = wire.loads(wire.dumps({"prompts": _pack_token_prompts([prompt])}))["prompts"][0]
    assert [chunk["type"] for chunk in decoded["chunks"]] == ["encoded_text", "video", "encoded_text"]
    assert decoded["chunks"][1]["format"] == "mp4"
    assert bytes(decoded["chunks"][1]["data"].numpy()) == VIDEO
    assert utils.chunked_media_prompt([], "image", IMAGE, []).chunks[0].format == "png"


def test_media_row_refuses_an_unknown_kind():
    with pytest.raises(ValueError, match="kind must be one of"):
        utils.MediaRow("audio", b"", "q", "a")


def test_a_qwen_vl_prompt_is_the_user_turn_around_its_item():
    prompt = utils.qwen_vl_media_prompt(utils.MediaRow("image", IMAGE, "Done?", "yes"), _tokens())

    before, item, after = prompt.model_input.chunks
    assert isinstance(before, EncodedTextChunk) and before.tokens == tuple(map(ord, "<|im_start|>user\n<|vision_start|>"))
    assert item.data == IMAGE
    assert after.tokens == tuple(map(ord, "<|vision_end|>Done?<|im_end|>\n<|im_start|>assistant\n"))
    assert (prompt.kind, prompt.token_id, prompt.media) == ("image", PLACEHOLDERS["image"], None)


def test_load_media_tokens_reads_the_placeholder_ids_from_the_model_config(tmp_path, monkeypatch):
    transformers = pytest.importorskip("transformers")
    huggingface_hub = pytest.importorskip("huggingface_hub")
    config_json = tmp_path / "config.json"
    config_json.write_text(json.dumps({"image_token_id": 11, "video_token_id": 12}))

    class Tokenizer:
        pad_token_id = None
        eos_token_id = 5

        def encode(self, text, add_special_tokens=True):
            assert add_special_tokens is False
            return [len(text)]

    monkeypatch.setattr(transformers.AutoTokenizer, "from_pretrained", lambda model, **kwargs: Tokenizer())
    monkeypatch.setattr(huggingface_hub, "hf_hub_download", lambda model, name, **kwargs: str(config_json))
    tokens = utils.load_media_tokens("nvidia/Cosmos3-Nano")

    assert (dict(tokens.placeholder_ids), tokens.pad_token_id, tokens.encode("abc")) == ({"image": 11, "video": 12}, 5, [3])


# ─── RoboVQA rows (recipes.robovqa) ──────────────────────────────────────────


def _pair(clip="clips/1.mp4", question="Was it done?", choices=None, answer="B"):
    return {"video": clip, "qa_pairs": {"question": question, "index2ans": choices or {"A": "yes", "B": "no"}, "answer": answer}}


def test_qa_pairs_read_the_pinned_revisions_multiple_choice_pairs(tmp_path):
    path = tmp_path / "qa.json"
    path.write_text(json.dumps([_pair(), _pair("clips/2.mp4", " Can it? ", {"A": "no", "B": "yes"}, "A")]))

    assert robovqa.qa_pairs(path) == [
        robovqa.QAPair("Was it done?", {"A": "yes", "B": "no"}, "B", "clips/1.mp4"),
        robovqa.QAPair("Can it?", {"A": "no", "B": "yes"}, "A", "clips/2.mp4"),
    ]


@pytest.mark.parametrize(
    "content",
    [
        {"c1": _pair()},
        [{"video": "a.mp4", "question": "Q1", "answer": "A1"}],
        [{"id": "b", "qa_pairs": _pair()["qa_pairs"]}],
        [{"video": "a.mp4", "qa_pairs": [_pair()["qa_pairs"]]}],
        [{"video": "a.mp4", "qa_pairs": {"question": "Q", "answer": "A"}}],
        [_pair(answer="C")],
        [_pair(answer=1)],
        [_pair(question=" ")],
        ["clips/1.mp4"],
    ],
    ids=["dict", "flat", "no-video", "pair-list", "no-options", "answer-not-an-option", "answer-not-a-letter",
         "blank-question", "not-an-object"],
)
def test_qa_pairs_refuse_any_other_shape(tmp_path, content):
    path = tmp_path / "qa.json"
    path.write_text(json.dumps(content))

    with pytest.raises(ValueError, match="not the"):
        robovqa.qa_pairs(path)


def test_find_clip_and_items_alternate_video_and_image(tmp_path, monkeypatch):
    (tmp_path / "clips").mkdir()
    for name in ("a", "b"):
        (tmp_path / "clips" / f"{name}.mp4").write_bytes(name.encode())
    assert robovqa.find_clip(tmp_path, "clips/b.mp4") == tmp_path / "clips" / "b.mp4"
    assert robovqa.find_clip(tmp_path, "a") == tmp_path / "clips" / "a.mp4"
    with pytest.raises(FileNotFoundError):
        robovqa.find_clip(tmp_path, "missing")

    monkeypatch.setattr(robovqa, "transcode_clip", lambda path: b"mp4:" + open(path, "rb").read())
    monkeypatch.setattr(robovqa, "still_frame", lambda clip: b"png:" + clip)
    pair = robovqa.QAPair("Q", {"A": "x"}, "A", "a")
    assert [robovqa.row_kind(i) for i in range(3)] == ["video", "image", "video"]
    assert robovqa.encoded_item(tmp_path, pair, "video") == b"mp4:a"
    assert robovqa.encoded_item(tmp_path, pair, "image") == b"png:mp4:a"


def test_transcode_gives_a_4_fps_h264_high_yuv420p_mp4_and_a_png_still(tmp_path):
    av = pytest.importorskip("av")
    import numpy as np

    source = tmp_path / "in.mp4"
    with av.open(str(source), "w") as out:
        stream = out.add_stream("mpeg4", rate=10)
        stream.width, stream.height, stream.pix_fmt = 64, 48, "yuv420p"
        for index in range(20):
            frame = av.VideoFrame.from_ndarray(np.full((48, 64, 3), index * 10, np.uint8), format="rgb24")
            frame.pts = index
            out.mux(stream.encode(frame))
        out.mux(stream.encode(None))

    clip = robovqa.transcode_clip(str(source))
    assert clip[4:12] == b"ftypisom"
    assert clip.find(b"moov") < clip.find(b"mdat")
    with av.open(io.BytesIO(clip)) as decoded:
        video = decoded.streams.video[0]
        assert video.codec_context.name == "h264"
        assert video.codec_context.profile == "High"
        assert video.codec_context.pix_fmt == "yuv420p"
        assert video.average_rate == 4
        assert video.frames == 8
    assert robovqa.still_frame(clip).startswith(b"\x89PNG\r\n\x1a\n")


def test_download_reads_the_robovqa_training_files_and_extracts_the_clips(tmp_path, monkeypatch):
    import tarfile

    archive = tmp_path / "clips.tar.gz"
    (tmp_path / "src").mkdir()
    (tmp_path / "src" / "a.mp4").write_bytes(b"clip")
    with tarfile.open(archive, "w:gz") as tar:
        tar.add(tmp_path / "src" / "a.mp4", arcname="clips/a.mp4")
    snapshot = tmp_path / "snapshots" / "0123abcd" / "robovqa"
    snapshot.mkdir(parents=True)
    (snapshot / "robovqa_rl_qa_pairs.json").write_text("[]")
    calls = []

    def hf_hub_download(repo_id, filename, repo_type=None, revision=None, cache_dir=None):
        calls.append((repo_id, filename, repo_type, revision, cache_dir))
        return str(snapshot / "robovqa_rl_qa_pairs.json") if filename.endswith(".json") else str(archive)

    monkeypatch.setitem(sys.modules, "huggingface_hub", types.SimpleNamespace(hf_hub_download=hf_hub_download))
    qa_path, clips_dir = robovqa.download(str(tmp_path / "cache"))

    assert calls == [
        (robovqa.HF_DATASET, "robovqa/robovqa_rl_qa_pairs.json", "dataset", robovqa.HF_REVISION, str(tmp_path / "cache")),
        (robovqa.HF_DATASET, "robovqa/clips.tar.gz", "dataset", robovqa.HF_REVISION, str(tmp_path / "cache")),
    ]
    assert clips_dir.name == "robovqa-clips-0123abcd"
    assert robovqa.find_clip(clips_dir, "a").read_bytes() == b"clip"


@pytest.mark.parametrize("filters", [True, False])
def test_extract_archive_takes_files_and_refuses_members_outside_the_target(tmp_path, monkeypatch, filters):
    import tarfile

    # Below Python 3.11.4 tarfile has no extraction filters; the fallback checks every member itself.
    monkeypatch.setattr(robovqa, "TAR_HAS_FILTERS", filters and hasattr(tarfile, "data_filter"))
    (tmp_path / "a.mp4").write_bytes(b"clip")
    good, bad = tmp_path / "good.tar", tmp_path / "bad.tar"
    with tarfile.open(good, "w") as tar:
        tar.add(tmp_path / "a.mp4", arcname="clips/a.mp4")
    with tarfile.open(bad, "w") as tar:
        tar.add(tmp_path / "a.mp4", arcname="../escaped.mp4")

    robovqa.extract_archive(good, tmp_path / "out")
    assert (tmp_path / "out" / "clips" / "a.mp4").read_bytes() == b"clip"
    with pytest.raises((ValueError, tarfile.TarError)):
        robovqa.extract_archive(bad, tmp_path / "out2")
    assert not (tmp_path / "escaped.mp4").exists()


# ─── The task ─────────────────────────────────────────────────────────────────


def _task(monkeypatch, num_rows=8, num_eval_rows=0, n_pairs=9) -> cosmos3_task.Cosmos3MediaTask:
    pairs = [robovqa.QAPair(f"Q{i}", {"A": "yes", "B": "no"}, "B", f"c{i}") for i in range(n_pairs)]
    monkeypatch.setattr(robovqa, "download", lambda cache_dir: ("qa", "clips"))
    monkeypatch.setattr(robovqa, "qa_pairs", lambda path: pairs)
    monkeypatch.setattr(robovqa, "encoded_item", lambda clips, pair, kind: (VIDEO if kind == "video" else IMAGE) + pair.clip.encode())
    task = cosmos3_task.Cosmos3MediaTask("nvidia/Cosmos3-Nano", num_rows=num_rows, num_eval_rows=num_eval_rows, cache_dir="x")
    task.tokens = _tokens()
    return task


def test_rows_list_the_options_answer_with_letter_and_option_and_alternate_kinds(monkeypatch):
    task = _task(monkeypatch, num_rows=3, num_eval_rows=1)

    assert [row.kind for row in task.rows] == ["video", "image", "video", "image"]
    assert task.rows[1] == utils.MediaRow("image", IMAGE + b"c1", "Q1\nA. yes\nB. no", "B. no")
    assert task.load_dataset(n_train=7)["index"] == [0, 1, 2, 0, 1, 2, 0]
    assert task.load_eval_dataset()["index"] == [3]
    prompt, answer = task.media_example({"index": 1})
    assert prompt == utils.qwen_vl_media_prompt(task.rows[1], _tokens())
    assert answer == [ord(c) for c in "B. no<|im_end|>\n"]
    assert _task(monkeypatch).load_eval_dataset() is None


def test_a_split_too_short_for_the_rows_is_refused(monkeypatch):
    with pytest.raises(ValueError, match="fewer than 10"):
        _task(monkeypatch, num_rows=8, num_eval_rows=2).rows


# ─── A run on the shared SFT runner ──────────────────────────────────────────


def _expanded(prompt) -> list[int]:
    ids: list[int] = []
    for chunk in prompt.chunks:
        ids.extend(chunk.tokens if isinstance(chunk, EncodedTextChunk) else [PLACEHOLDERS[chunk.type]] * 3)
    return ids


class FakeClient:
    def __init__(self):
        self.generates, self.frames, self.rates, self._results = [], [], [], {}

    def _request(self, result):
        self._results[f"r{len(self._results)}"] = result
        return f"r{len(self._results) - 1}"

    def generate(self, job_id, prompts, sampling_params=None, **kwargs):
        self.generates.append((prompts, sampling_params))
        return self._request({"results": [{"prompt_token_ids": _expanded(p)} for p in prompts]})

    def forward_backward(self, job_id, payload):
        self.frames.append(wire.loads(payload))
        return self._request({"avg_loss": 2.0 / len(self.frames), "metrics": {}})

    def step(self, job_id, learning_rate=None):
        self.rates.append(learning_rate)
        return self._request({"global_steps": len(self.rates)})

    def poll_request(self, job_id, request_id):
        return self._results[request_id]


def _run(tmp_path, monkeypatch, **settings):
    pytest.importorskip("chz")
    runner = pytest.importorskip("recipes.sft_quickstart.runner")
    train = pytest.importorskip("recipes.sft_quickstart.cosmos3.train")
    task = _task(monkeypatch)
    monkeypatch.setattr(train, "Cosmos3MediaTask", lambda model, **kwargs: task)
    client, bodies, logged, renderers = FakeClient(), [], [], []

    @contextmanager
    def running_job(client, body, job_id=None):
        bodies.append(body)
        yield "JOB"

    def build_renderer(model, renderer_name=None, enable_thinking=False):
        renderers.append(renderer_name)
        return SimpleNamespace(pad_token_id=7), None, "qwen3"

    monkeypatch.setattr(runner, "build_renderer", build_renderer)
    monkeypatch.setattr(runner, "make_client", lambda *args, **kwargs: client)
    monkeypatch.setattr(runner, "running_job", running_job)
    monkeypatch.setattr(
        runner,
        "setup_logging",
        lambda *args, **kwargs: SimpleNamespace(log_metrics=lambda metrics, step: logged.append(metrics), close=lambda: None),
    )
    monkeypatch.setattr(runner, "save_example_checkpoints", lambda client, job_id: {"weights-only": {"checkpoint_id": "cp"}})
    monkeypatch.setattr(runner, "log_saved_checkpoints", lambda **kwargs: None)
    monkeypatch.delenv(utils.DEBUG_OPTIONS_ENV, raising=False)
    train.main(train.Config(config="unused", log_path=str(tmp_path), **settings))
    (body,) = bodies
    return client, body, logged, renderers


def train_module():
    return pytest.importorskip("recipes.sft_quickstart.cosmos3.train")


def _training_config(body):
    return next(sub for sub in body["sub_job_configs"] if sub["job_type"] == "training")["training_config"]


def test_a_lora_run_trains_8_steps_of_8_media_rows_at_the_catalog_rate(tmp_path, monkeypatch):
    client, body, logged, renderers = _run(tmp_path, monkeypatch)

    # The catalog's LoRA training and inference files, as the B2 recipe built them: no override layer.
    assert body == utils.build_job("rl", model="nvidia/Cosmos3-Nano", context="standard", lora=True)
    assert [sub["job_type"] for sub in body["sub_job_configs"]] == ["training", "sampling"]
    assert _training_config(body)["peft_config"]
    assert renderers == ["qwen3"]
    rate = _training_config(body)["optimizer"]["lr"]
    assert client.rates == [rate] * 8
    assert len(client.generates) == len(client.frames) == 8
    for step, frame in enumerate(client.frames):
        kwargs = frame["kwargs"]
        assert kwargs["input_ids"].shape[0] == 8
        assert len(kwargs["video_bytes"]) == 4 and len(kwargs["image_bytes"]) == 4
        assert frame["media_processing"] == {}
        assert frame["processing"]["loss_fn"] == "causal_cross_entropy"
    assert [metrics["train_nll"] for metrics in logged] == [2.0 / n for n in range(1, 9)]


def test_a_debug_image_tag_goes_on_the_job_and_changes_nothing_else(tmp_path, monkeypatch):
    _, plain, _, _ = _run(tmp_path / "plain", monkeypatch)
    _, tagged, _, _ = _run(tmp_path / "tagged", monkeypatch, debug_image_tag="dev-tag")

    assert tagged["debug"] == {"job": {"image_tag": "dev-tag"}}
    assert {key: value for key, value in tagged.items() if key != "debug"} == plain


def _nvidia_lambda(n, *, warm_up_steps=5, cycle_length=50, f_start=0.05, f_max=1.0, f_min=0.1):
    """cosmos-framework's LambdaWarmUpCosineScheduler for one cycle, with videophy2_sft_nano.toml's settings."""
    if n < warm_up_steps:
        return (f_max - f_start) / warm_up_steps * n + f_start
    t = min((n - warm_up_steps) / (cycle_length - warm_up_steps), 1.0)
    return f_min + 0.5 * (f_max - f_min) * (1 + math.cos(t * math.pi))


FULL_MULTIPLIERS = [_nvidia_lambda(n) for n in range(50)]


def test_a_full_run_builds_the_catalogs_full_parameter_job_with_nvidias_optimizer(tmp_path, monkeypatch):
    client, body, _, _ = _run(tmp_path, monkeypatch, lora=False)

    # The catalog's full-parameter files and the example's overrides-full.json: no adapter, NVIDIA's full-SFT optimizer.
    full_optimizer = Path(train_module().__file__).parent / "overrides-full.json"
    assert body == utils.build_job(
        "rl", model="nvidia/Cosmos3-Nano", context="standard", lora=False, overrides=[full_optimizer]
    )
    assert _training_config(body)["optimizer"]["betas"] == [0.9, 0.95]
    assert _training_config(body)["optimizer"]["weight_decay"] == 0.1
    assert all("peft_config" not in sub.get("training_config", {}) for sub in body["sub_job_configs"])
    assert _training_config(body)["optimizer"]["lr"] == 1e-6
    assert _training_config(body)["gradient_clipping"] == 1.0
    assert len(client.generates) == len(client.frames) == 50
    for frame in client.frames:
        assert len(frame["kwargs"]["video_bytes"]) == 4 and len(frame["kwargs"]["image_bytes"]) == 4


def test_a_full_runs_50_rates_are_nvidias_warmup_cosine_lambda(tmp_path, monkeypatch):
    client, _, logged, _ = _run(tmp_path, monkeypatch, lora=False)

    assert client.rates == pytest.approx([1e-6 * m for m in FULL_MULTIPLIERS], rel=1e-12)
    assert client.rates[0] == pytest.approx(0.05e-6) and client.rates[5] == pytest.approx(1e-6)
    assert all(later < earlier for earlier, later in zip(client.rates[5:], client.rates[6:]))
    assert client.rates[-1] > 0.1e-6 and _nvidia_lambda(50) == pytest.approx(0.1)
    assert len(logged) == 50


def test_set_values_override_the_full_runs_rate_steps_and_schedule(tmp_path, monkeypatch):
    client, _, _, _ = _run(tmp_path / "lr", monkeypatch, lora=False, lr=1e-5)
    assert client.rates == pytest.approx([1e-5 * m for m in FULL_MULTIPLIERS], rel=1e-12)

    constant = {"lr": 1e-5, "max_steps": 8, "lr_schedule": "constant", "warmup_ratio": 0.0}
    client, _, _, _ = _run(tmp_path / "constant", monkeypatch, lora=False, **constant)
    assert client.rates == [1e-5] * 8

    warmup = {"max_steps": 10, "warmup_ratio": 0.2, "warmup_start_ratio": 0.5, "min_lr_ratio": 0.0}
    client, _, _, _ = _run(tmp_path / "warmup", monkeypatch, lora=False, **warmup)
    cosine = [0.5 * (1 + math.cos(math.pi * k / 8)) for k in range(8)]
    assert client.rates == pytest.approx([1e-6 * m for m in (0.5, 0.75, *cosine)], rel=1e-12)


# ─── The README's install commands ───────────────────────────────────────────


def test_the_readmes_install_commands_point_to_the_shared_prerequisites():
    """The README sends readers to recipes/README.md's Prerequisites and installs only this example's packages."""
    root = Path(__file__).resolve().parents[1]
    assert "\n## Prerequisites\n" in (root / "recipes" / "README.md").read_text()
    readme = (root / "recipes" / "sft_quickstart" / "cosmos3" / "README.md").read_text()
    assert "](../../README.md#prerequisites)" in readme
    assert "tinker-cookbook" not in readme
