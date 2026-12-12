"""The Cosmos3-Nano LoRA recipe on CPU: its rows, prompts, and training batches, and that media leaves the client."""

from __future__ import annotations

import io
import json
from pathlib import Path

import pytest
import torch

from cortex_training import wire
from recipes.cosmos3_lora import data, loop, media
from recipes.utils import _forward_backward_payload

PLACEHOLDERS = {"image": 151655, "video": 151656}
VIDEO = b"\x00\x00\x00\x18ftypisom-video"
IMAGE = b"\x89PNG\r\n\x1a\n-image"


def _tokens() -> loop.Tokens:
    return loop.Tokens(encode=lambda text: [ord(c) for c in text], placeholder_ids=PLACEHOLDERS, pad_token_id=0)


def _expanded(prompt: dict) -> list[int]:
    """The sampler's expansion of a chunked prompt: three placeholder tokens per item."""
    ids: list[int] = []
    for chunk in prompt["chunks"]:
        if chunk["type"] == "encoded_text":
            ids.extend(chunk["tokens"])
        else:
            ids.extend([PLACEHOLDERS[chunk["type"]]] * 3)
    return ids


class FakeClient:
    """Records each frame it is sent, decoded; generate expands media, fwd-bwd returns a falling loss."""

    def __init__(self):
        self.generated: list[bytes] = []
        self.trained: list[dict] = []
        self.steps = 0
        self._prompts: list = []

    def generate(self, job_id, prompts, sampling_params=None, sub_job_id=None):
        # What the client puts on the wire for these prompts.
        self.generated.append(wire.dumps({"prompts": prompts, "sampling_params": sampling_params}))
        self._prompts, self.sub_job_id = prompts, sub_job_id
        return "generate"

    def forward_backward(self, job_id, payload):
        self.trained.append(wire.loads(payload))
        return "fwd-bwd"

    def step(self, job_id, learning_rate=None):
        self.steps += 1
        return "step"

    def poll_request(self, job_id, request_id):
        if request_id == "generate":
            return {"results": [{"prompt_token_ids": _expanded(p), "text": "answer"} for p in self._prompts]}
        if request_id == "fwd-bwd":
            return {"avg_loss": 2.0 / len(self.trained)}
        return {"global_steps": self.steps}


ROWS = [media.MediaRow("video", VIDEO, "What next?", "pick"), media.MediaRow("image", IMAGE, "Done?", "yes")]
JOB = {
    "sub_job_configs": [
        {"job_type": "training", "training_config": {"train_batch_size": 2}},
        {
            "job_type": "sampling",
            "inference_config": {
                "vllm_config": {
                    "mm_processor_kwargs": {"fps": 4},
                    "extra_engine_kwargs": {"media_io_kwargs": {"video": {"num_frames": 8}}},
                }
            },
        },
    ]
}


def test_chunked_prompt_carries_the_media_bytes_on_the_wire():
    prompt = media.chunked_prompt([1, 2], "video", VIDEO, [3])
    decoded = wire.loads(wire.dumps({"prompts": [prompt]}))["prompts"][0]
    kinds = [chunk["type"] for chunk in decoded["chunks"]]
    assert kinds == ["encoded_text", "video", "encoded_text"]
    assert decoded["chunks"][1]["format"] == "mp4"
    assert bytes(decoded["chunks"][1]["data"].numpy()) == VIDEO
    assert media.chunked_prompt([], "image", IMAGE, [])["chunks"][0]["format"] == "png"


def test_media_row_refuses_an_unknown_kind():
    with pytest.raises(ValueError, match="kind must be one of"):
        media.MediaRow("audio", b"", "q", "a")


def test_media_processing_is_copied_from_the_sampling_sub_job():
    assert media.media_processing(JOB) == {
        "mm_processor_kwargs": {"fps": 4},
        "media_io_kwargs": {"video": {"num_frames": 8}},
    }
    assert media.media_processing({"sub_job_configs": [{"job_type": "sampling"}]}) == {}
    with pytest.raises(ValueError, match="no sampling sub-job"):
        media.media_processing({"sub_job_configs": [{"job_type": "training"}]})


def test_training_batch_types_the_placeholders_and_trains_only_the_answer():
    video_prompt = [1, PLACEHOLDERS["video"], PLACEHOLDERS["video"], 2]
    image_prompt = [1, PLACEHOLDERS["image"], 2]
    kwargs, loss_mask = media.training_batch(ROWS, [video_prompt, image_prompt], [[5, 6], [9]], PLACEHOLDERS, 0)

    assert kwargs["input_ids"].tolist() == [video_prompt + [5, 6], image_prompt + [9, 0, 0]]
    assert kwargs["attention_mask"].tolist() == [[1] * 6, [1, 1, 1, 1, 0, 0]]
    assert kwargs["mm_token_type_ids"].tolist() == [[0, 2, 2, 0, 0, 0], [0, 1, 0, 0, 0, 0]]
    assert kwargs["labels"].tolist() == [[-100, -100, -100, 5, 6, -100], [-100, -100, 9, -100, -100, -100]]
    assert loss_mask.tolist() == [[0, 0, 0, 1, 1, 0], [0, 0, 1, 0, 0, 0]]
    assert [bytes(item.numpy()) for item in kwargs["video_bytes"]] == [VIDEO]
    assert [bytes(item.numpy()) for item in kwargs["image_bytes"]] == [IMAGE]
    assert kwargs["video_row_ids"].tolist() == [0]
    assert kwargs["image_row_ids"].tolist() == [1]
    assert "pixel_values" not in kwargs and "pixel_values_videos" not in kwargs


def test_training_batch_refuses_a_prompt_without_its_placeholder():
    with pytest.raises(ValueError, match="holds no video placeholder"):
        media.training_batch(ROWS[:1], [[1, 2]], [[5]], PLACEHOLDERS, 0)


def test_forward_backward_frame_carries_media_processing():
    frame = wire.loads(_forward_backward_payload({"input_ids": torch.ones(1, 2)}, media_processing={"a": 1}))
    assert frame["media_processing"] == {"a": 1}
    assert "media_processing" not in wire.loads(_forward_backward_payload({"input_ids": torch.ones(1, 2)}))


def test_train_steps_send_image_and_video_rows_with_the_samplers_tokens():
    client = FakeClient()
    losses = loop.train_steps(client, "JOB", JOB, ROWS, _tokens(), batch_size=2, steps=3)

    assert losses == [2.0, 1.0, 2.0 / 3]
    assert client.steps == 3
    assert client.sub_job_id == "JOB:sampling:0"
    # The prompts sent for expansion carry each row's encoded media.
    sent = wire.loads(client.generated[0])
    assert sent["sampling_params"]["max_tokens"] == 1
    assert [bytes(p["chunks"][1]["data"].numpy()) for p in sent["prompts"]] == [VIDEO, IMAGE]
    for frame in client.trained:
        kwargs = frame["kwargs"]
        assert frame["media_processing"] == media.media_processing(JOB)
        assert frame["processing"]["loss_fn"] == "causal_cross_entropy"
        assert [bytes(item.numpy()) for item in kwargs["video_bytes"]] == [VIDEO]
        assert [bytes(item.numpy()) for item in kwargs["image_bytes"]] == [IMAGE]
        # Each row is the sampler's expansion of its prompt, then the answer.
        for row, (kind, ids) in enumerate(zip(["video", "image"], kwargs["input_ids"].tolist())):
            expanded = _expanded(loop.media_prompt(ROWS[row], _tokens()))
            assert ids[: len(expanded)] == expanded
            assert (kwargs["mm_token_type_ids"][row] == media.TOKEN_TYPES[kind]).sum() == 3
        assert torch.equal(frame["context"]["input_ids"], kwargs["input_ids"])


def test_expand_prompts_refuses_a_result_without_prompt_token_ids():
    class NoExpansion(FakeClient):
        def poll_request(self, job_id, request_id):
            return {"results": [{"text": "x"} for _ in self._prompts]}

    with pytest.raises(RuntimeError, match="no prompt_token_ids"):
        loop.expand_prompts(NoExpansion(), "JOB", ROWS, _tokens())


def _pair(clip="clips/1.mp4", question="Was it done?", choices=None, answer="B"):
    return {"video": clip, "qa_pairs": {"question": question, "index2ans": choices or {"A": "yes", "B": "no"}, "answer": answer}}


def test_qa_pairs_read_the_pinned_revisions_multiple_choice_pairs(tmp_path):
    path = tmp_path / "qa.json"
    path.write_text(json.dumps([_pair(), _pair("clips/2.mp4", "Can it?", {"A": "no", "B": "yes"}, "A")]))

    assert data.qa_pairs(path) == [
        {"question": "Was it done?\nA. yes\nB. no", "answer": "B. no", "clip": "clips/1.mp4"},
        {"question": "Can it?\nA. no\nB. yes", "answer": "A. no", "clip": "clips/2.mp4"},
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
        data.qa_pairs(path)


def test_find_clip_and_rows_alternate_video_and_image(tmp_path, monkeypatch):
    (tmp_path / "clips").mkdir()
    for name in ("a", "b", "c"):
        (tmp_path / "clips" / f"{name}.mp4").write_bytes(name.encode())
    assert data.find_clip(tmp_path, "clips/b.mp4") == tmp_path / "clips" / "b.mp4"
    assert data.find_clip(tmp_path, "c") == tmp_path / "clips" / "c.mp4"
    with pytest.raises(FileNotFoundError):
        data.find_clip(tmp_path, "missing")

    monkeypatch.setattr(data, "transcode_clip", lambda path: b"mp4:" + open(path, "rb").read())
    monkeypatch.setattr(data, "still_frame", lambda clip: b"png:" + clip)
    pairs = [{"question": f"Q{n}", "answer": f"A{n}", "clip": n} for n in ("a", "b", "c")]
    rows = list(data.media_rows(pairs, tmp_path, limit=3))
    assert [(row.kind, row.media) for row in rows] == [("video", b"mp4:a"), ("image", b"png:mp4:b"), ("video", b"mp4:c")]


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

    clip = media.transcode_clip(str(source))
    assert clip[4:12] == b"ftypisom"
    assert clip.find(b"moov") < clip.find(b"mdat")
    with av.open(io.BytesIO(clip)) as decoded:
        video = decoded.streams.video[0]
        assert video.codec_context.name == "h264"
        assert video.codec_context.profile == "High"
        assert video.codec_context.pix_fmt == "yuv420p"
        assert video.average_rate == 4
        assert video.frames == 8
    assert media.still_frame(clip).startswith(b"\x89PNG\r\n\x1a\n")


def test_download_reads_the_robovqa_training_files_and_extracts_the_clips(tmp_path, monkeypatch):
    import sys
    import tarfile
    import types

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
        calls.append((repo_id, filename, repo_type, revision))
        return str(snapshot / "robovqa_rl_qa_pairs.json") if filename.endswith(".json") else str(archive)

    monkeypatch.setitem(sys.modules, "huggingface_hub", types.SimpleNamespace(hf_hub_download=hf_hub_download))
    qa_path, clips_dir = data.download(str(tmp_path / "cache"))

    assert calls == [
        (data.HF_DATASET, "robovqa/robovqa_rl_qa_pairs.json", "dataset", data.HF_REVISION),
        (data.HF_DATASET, "robovqa/clips.tar.gz", "dataset", data.HF_REVISION),
    ]
    assert clips_dir.name == "robovqa-clips-0123abcd"
    assert data.find_clip(clips_dir, "a").read_bytes() == b"clip"


def _run_train(tmp_path, monkeypatch, **settings):
    """Run the recipe's main on the fake client; returns the client and the summary."""
    pytest.importorskip("chz")
    import recipes.utils as utils
    from recipes.cosmos3_lora import train

    rows = [media.MediaRow("video" if i % 2 == 0 else "image", b"item%d" % i, f"Q{i}", f"A{i}") for i in range(9)]
    monkeypatch.setattr(train.data, "download", lambda cache_dir: (None, None))
    monkeypatch.setattr(train.data, "qa_pairs", lambda path: [])
    monkeypatch.setattr(train.data, "media_rows", lambda pairs, clips_dir, limit: iter(rows[:limit]))
    monkeypatch.setattr(train, "load_tokens", _tokens)
    monkeypatch.setattr(utils, "_wait_until_running", lambda client, job_id: None)

    class Client(FakeClient):
        def __init__(self):
            super().__init__()
            self.created, self.cancelled, self.synced = [], [], []
            self.generate_calls = []
            # Every service call in order: (call, job_id).
            self.events = []

        def generate(self, job_id, prompts, sampling_params=None, sub_job_id=None):
            self.generate_calls.append((job_id, sub_job_id))
            self.events.append(("generate", sub_job_id))
            return super().generate(job_id, prompts, sampling_params, sub_job_id)

        def forward_backward(self, job_id, payload):
            self.events.append(("forward_backward", job_id))
            return super().forward_backward(job_id, payload)

        def step(self, job_id, learning_rate=None):
            self.events.append(("step", job_id))
            return super().step(job_id, learning_rate)

        def create_job_from_body(self, body):
            self.created.append(body)
            return {"job_id": f"JOB{len(self.created)}"}

        def cancel_job(self, job_id):
            self.cancelled.append(job_id)

        def save(self, job_id, checkpoint_type=None):
            self.events.append(("save", job_id))
            return "save"

        def weight_sync(self, job_id, **kwargs):
            self.synced.append(kwargs)
            self.events.append(("weight_sync", job_id))
            return "sync"

        def poll_request(self, job_id, request_id):
            if request_id == "save":
                return {"stage_path": "s3://bucket/checkpoints/cp_1/global_step8/"}
            if request_id == "sync":
                return {}
            return super().poll_request(job_id, request_id)

    client = Client()
    monkeypatch.setattr(train, "make_client", lambda config, connection: client)
    # build_job sets the debug-options env var for a debug image tag; restore it after the test.
    monkeypatch.delenv(utils.DEBUG_OPTIONS_ENV, raising=False)
    summary = train.main(train.Config(config="unused", log_path=str(tmp_path), **settings))
    return client, summary


def test_train_builds_the_catalog_jobs_trains_on_media_and_samples_from_the_checkpoint(tmp_path, monkeypatch):
    client, summary = _run_train(tmp_path, monkeypatch)

    training_job, inference_job = client.created
    assert [sub["job_type"] for sub in training_job["sub_job_configs"]] == ["training", "sampling"]
    assert [sub["job_type"] for sub in inference_job["sub_job_configs"]] == ["sampling"]
    catalog_file = Path(__file__).parents[1] / "model-catalog/models/cosmos3-nano/standard/h200-training-lora.json"
    catalog = json.loads(catalog_file.read_text())["sub_job_configs"][0]
    for body in (training_job, inference_job):
        for sub in body["sub_job_configs"]:
            assert sub["model_name"] == catalog["model_name"]
            config = sub.get("training_config") or sub.get("inference_config")
            assert config["peft_config"] == catalog["training_config"]["peft_config"]
    assert inference_job["sub_job_configs"][0]["source_checkpoint_info"] == {
        "checkpoint_id": "cp_1",
        "source_job_id": "JOB1",
    }
    assert client.cancelled == ["JOB1", "JOB2"]
    # The adapter, not the full model, is synced from the training to the sampling sub-job.
    assert client.synced == [
        {
            "source_sub_job_id": "JOB1:training:0",
            "target_sub_job_ids": ["JOB1:sampling:0"],
            "weight_format": "lora",
            "bucket_size": None,
        }
    ]
    # The inference-LoRA job starts from the saved checkpoint and is sampled on its own sampling sub-job.
    assert client.generate_calls[-1] == ("JOB2", "JOB2:sampling:0")
    assert all(call == ("JOB1", "JOB1:sampling:0") for call in client.generate_calls[:-1])
    # 8 steps over the 8 training rows, both kinds in every step, as encoded bytes.
    assert len(client.trained) == 8
    for frame in client.trained:
        assert len(frame["kwargs"]["video_bytes"]) == 4 and len(frame["kwargs"]["image_bytes"]) == 4
    assert summary["train_nll"] == sorted(summary["train_nll"], reverse=True)
    assert summary["checkpoint_id"] == "cp_1"
    assert json.loads((tmp_path / "summary.json").read_text())["inference_job_id"] == "JOB2"
    assert len((tmp_path / "metrics.jsonl").read_text().splitlines()) == 8


def test_train_puts_the_debug_image_tag_on_every_job_it_creates(tmp_path, monkeypatch):
    plain, _ = _run_train(tmp_path / "plain", monkeypatch)
    tagged, _ = _run_train(tmp_path / "tagged", monkeypatch, debug_image_tag="dev-tag")

    assert len(plain.created) == len(tagged.created) == 2
    assert all("debug" not in body for body in plain.created)
    for body in tagged.created:
        assert body["debug"] == {"job": {"image_tag": "dev-tag"}}
    # The tag adds the debug block and changes nothing else in any body.
    assert [{k: v for k, v in body.items() if k != "debug"} for body in tagged.created] == plain.created


def _catalog(name: str) -> dict:
    return json.loads((Path(__file__).parents[1] / "model-catalog/models/cosmos3-nano/standard" / name).read_text())


def _sub_job(body: dict, job_type: str) -> dict:
    (sub,) = [sub for sub in body["sub_job_configs"] if sub["job_type"] == job_type]
    return sub


def _has_key(value, key: str) -> bool:
    if isinstance(value, dict):
        return key in value or any(_has_key(item, key) for item in value.values())
    if isinstance(value, list):
        return any(_has_key(item, key) for item in value)
    return False


def test_full_run_builds_the_full_catalog_jobs_syncs_every_weight_and_serves_the_checkpoint(tmp_path, monkeypatch):
    client, summary = _run_train(tmp_path, monkeypatch, lora=False)

    training_job, inference_job = client.created
    # No job carries an adapter: the training and sampling sub-jobs are the catalog's full-parameter files.
    assert not any(_has_key(body, "peft_config") for body in client.created)
    training, inference = _catalog("h200-training-full.json"), _catalog("h200-inference-full.json")
    # The SFT rate (overrides-full.json), not the catalog file's RL rate; nothing else changes.
    assert training["sub_job_configs"][0]["training_config"]["optimizer"]["lr"] == 1e-06
    assert _sub_job(training_job, "training")["training_config"]["optimizer"]["lr"] == 2e-05
    training["sub_job_configs"][0]["training_config"]["optimizer"]["lr"] = 2e-05
    assert training_job == {
        "hardware": training["hardware"],
        "sub_job_configs": training["sub_job_configs"] + inference["sub_job_configs"],
    }
    served = dict(inference["sub_job_configs"][0])
    served["source_checkpoint_info"] = {"checkpoint_id": "cp_1", "source_job_id": "JOB1"}
    assert inference_job == {"hardware": inference["hardware"], "sub_job_configs": [served]}

    # 8 steps over the 8 training rows, image and video in every step, with the recipe's media loss.
    assert len(client.trained) == 8
    for frame in client.trained:
        assert frame["processing"] == loop.SFT_PROCESSING
        assert len(frame["kwargs"]["video_bytes"]) == 4 and len(frame["kwargs"]["image_bytes"]) == 4
        assert frame["media_processing"] == media.media_processing(training_job)

    # Every weight, not an adapter, is synced from the training to the sampling sub-job, after the last step and
    # the save, and the synced sampler then answers the held-back row.
    assert client.synced == [
        {
            "source_sub_job_id": "JOB1:training:0",
            "target_sub_job_ids": ["JOB1:sampling:0"],
            "weight_format": None,
            "bucket_size": None,
        }
    ]
    calls = [call for call, _ in client.events]
    sync = calls.index("weight_sync")
    assert sync > max(index for index, call in enumerate(calls) if call == "step")
    assert calls.index("save") < sync
    assert client.events[sync + 1 :] == [("generate", "JOB1:sampling:0"), ("generate", "JOB2:sampling:0")]
    assert client.cancelled == ["JOB1", "JOB2"]

    assert summary["checkpoint_id"] == "cp_1" and summary["inference_job_id"] == "JOB2"
    assert summary["synced_weights_answer"] == summary["checkpoint_answer"] == "answer"
    assert "synced_adapter_answer" not in summary
    assert summary["train_nll"] == sorted(summary["train_nll"], reverse=True)


def test_the_default_run_is_the_lora_run(tmp_path, monkeypatch):
    default, default_summary = _run_train(tmp_path / "default", monkeypatch)
    lora, lora_summary = _run_train(tmp_path / "lora", monkeypatch, lora=True)

    assert default.created == lora.created
    assert default.events == lora.events
    assert default.synced == lora.synced
    assert [sync["weight_format"] for sync in default.synced] == ["lora"]
    assert all(_has_key(body, "peft_config") for body in default.created)
    assert set(default_summary) == set(lora_summary)
    assert "synced_adapter_answer" in default_summary and "synced_weights_answer" not in default_summary


def test_full_run_lr_overrides_the_sft_rate(tmp_path, monkeypatch):
    client, _ = _run_train(tmp_path, monkeypatch, lora=False, lr=5e-6)

    assert _sub_job(client.created[0], "training")["training_config"]["optimizer"]["lr"] == 5e-06
