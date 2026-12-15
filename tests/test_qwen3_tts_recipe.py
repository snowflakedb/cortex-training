"""The Qwen3-TTS custom-voice recipe: its data, its job and its training loop, offline."""

from __future__ import annotations

from contextlib import contextmanager
from types import SimpleNamespace

import pytest
import torch
from cortex_training import wire

from recipes.qwen3_tts import speak
from recipes.qwen3_tts import task
from recipes.qwen3_tts import train
from recipes.utils import _forward_backward_payload


def _utterance(frames: int, text: str = "hello there") -> task.Utterance:
    return task.Utterance(text, [151644, 77091, 198, 1, 2, 3], torch.randint(0, 2048, (frames, task.NUM_CODE_GROUPS)))


def _data(n: int = 20) -> task.SpeechData:
    return task.SpeechData(
        train=[_utterance(4 + i % 3, f"line {i}") for i in range(n)],
        heldout=["a held-out line"],
        ref_mel=torch.randn(30, task.MEL_BINS),
        ref_text="the reference",
    )


# ─── Data ───────────────────────────────────────────────────────────────────


def test_a_batch_carries_each_utterance_and_the_shared_reference():
    data = _data(3)

    kwargs = task.speech_batch(data.train, data.ref_mel)
    frame = wire.loads(_forward_backward_payload(kwargs, processing={"loss_fn": task.LOSS_FN}))
    frame = frame[0] if isinstance(frame, tuple) else frame

    assert frame["processing"] == {"loss_fn": "qwen3_tts_sft"}
    sent = frame["kwargs"]
    assert [ids.tolist() for ids in sent["text_ids"]] == [u.text_ids for u in data.train]
    assert all(torch.equal(codes, u.audio_codes) for codes, u in zip(sent["audio_codes"], data.train))
    assert sent["ref_mel"].dtype == torch.float32 and torch.equal(sent["ref_mel"], data.ref_mel)


def test_prepared_data_round_trips(tmp_path):
    data = _data(5)
    data.save(tmp_path / "data.pt")

    loaded = task.SpeechData.load(tmp_path / "data.pt")

    assert [(u.text, u.text_ids) for u in loaded.train] == [(u.text, u.text_ids) for u in data.train]
    assert all(torch.equal(a.audio_codes, b.audio_codes) for a, b in zip(loaded.train, data.train))
    assert (loaded.heldout, loaded.ref_text) == (data.heldout, data.ref_text)
    assert torch.equal(loaded.ref_mel, data.ref_mel)
    assert loaded.train[0].seconds == pytest.approx(4 / 12.5)


def test_codes_and_reference_must_have_their_shapes():
    with pytest.raises(ValueError, match=r"audio_codes must be \[frames, 16\]"):
        task.Utterance("x", [1, 2, 3, 4], torch.zeros(5, 8, dtype=torch.long))
    with pytest.raises(ValueError, match=r"ref_mel must be \[frames, 128\]"):
        task.SpeechData(train=[], heldout=[], ref_mel=torch.zeros(10, 80), ref_text="")


def test_a_transcript_is_tokenized_as_qwen3_tts_reads_it():
    seen = []

    def tokenizer(text):
        seen.append(text)
        return {"input_ids": list(range(12))}

    assert task.transcript_ids(tokenizer, "Hi.") == list(range(7))
    assert seen == ["<|im_start|>assistant\nHi.<|im_end|>\n<|im_start|>assistant\n"]


def test_each_pass_trains_on_every_row_at_most_once():
    batches = task.epoch_batches(10, 4, seed=0)
    first_pass = [next(batches), next(batches)]

    assert all(len(batch) == 4 for batch in first_pass)
    assert len(set(first_pass[0]) | set(first_pass[1])) == 8
    with pytest.raises(ValueError, match="fewer than train_batch_size=4"):
        next(task.epoch_batches(3, 4, seed=0))


# ─── The job ────────────────────────────────────────────────────────────────


def test_the_job_fine_tunes_qwen3_tts_as_the_lj_speech_voice():
    body = train.job_body(train.Config(data_path="unused"))

    (sub,) = body["sub_job_configs"]
    training = sub["training_config"]
    assert sub["model_name"] == "Qwen/Qwen3-TTS-12Hz-0.6B-Base"
    assert training["model_provider"] == "qwen3_tts"
    assert training["qwen3_tts"] == {"speaker_name": "lj_speech"}
    assert (training["n_gpus"], training["train_batch_size"], training["optimizer"]["lr"]) == (1, 8, 2e-05)


def test_the_cli_command_names_the_connection_the_run_used():
    assert train.cli_connection_flags(train.Config(data_path="d", config="conn.json")) == "--config conn.json "
    assert train.cli_connection_flags(train.Config(data_path="d", connection="dev")) == "--connection dev "
    assert train.cli_connection_flags(train.Config(data_path="d")) == ""


def test_training_sends_speech_batches_and_saves_the_voice(monkeypatch, tmp_path):
    _data(20).save(tmp_path / "data.pt")
    sent, logged, saves = [], [], []

    @contextmanager
    def running_job(client, body, job_id=None):
        yield "job-1"

    def forward_backward(client, job_id, kwargs, processing=None, **_):
        sent.append((kwargs, processing))
        metrics = {"qwen3_tts_talker_loss": 0.7, "qwen3_tts_sub_talker_loss": 5.0}
        return {"avg_loss": 0.7 + 0.3 * 5.0, "metrics": metrics}

    def save_checkpoint(client, job_id, checkpoint_type=None):
        saves.append(checkpoint_type)
        return {"checkpoint_id": f"cp_{len(saves)}"}

    monkeypatch.setattr(train, "make_client", lambda *args: object())
    monkeypatch.setattr(train, "running_job", running_job)
    monkeypatch.setattr(train, "forward_backward", forward_backward)
    monkeypatch.setattr(train, "optimizer_step", lambda client, job_id: {"metrics": {"grad_norm": 1.0}})
    monkeypatch.setattr(train, "save_checkpoint", save_checkpoint)
    monkeypatch.setattr(
        train,
        "setup_logging",
        lambda *args, **kwargs: SimpleNamespace(log_metrics=lambda metrics, step: logged.append(metrics), close=lambda: None),
    )

    result = train.train(train.Config(data_path=str(tmp_path / "data.pt"), train_batch_size=4, max_steps=3, save_every=2))

    assert len(sent) == 3
    assert all(processing == {"loss_fn": "qwen3_tts_sft"} for _, processing in sent)
    assert all(len(kwargs["text_ids"]) == len(kwargs["audio_codes"]) == 4 for kwargs, _ in sent)
    assert [m["talker_loss"] for m in logged] == [0.7] * 3 and logged[0]["code_predictor_loss"] == 5.0
    assert logged[0]["optim/grad_norm"] == 1.0
    assert saves == ["weights-only", "weights-only"]
    assert result == {"job_id": "job-1", "checkpoint": {"checkpoint_id": "cp_2"}, "speaker": "lj_speech"}


# ─── Speaking ───────────────────────────────────────────────────────────────


def test_speak_finds_the_checkpoint_in_what_download_checkpoint_wrote(tmp_path):
    step = tmp_path / "global_step374"
    step.mkdir()
    (step / "config.json").write_text("{}")

    assert speak.checkpoint_dir(str(tmp_path)) == step
    assert speak.checkpoint_dir(str(step)) == step
    (tmp_path / "global_step100").mkdir()
    (tmp_path / "global_step100" / "config.json").write_text("{}")
    with pytest.raises(ValueError, match="holds 2 checkpoint directories"):
        speak.checkpoint_dir(str(tmp_path))


def test_the_word_error_rate_counts_word_edits_over_the_reference():
    assert speak.word_error_rate("The quick brown fox.", "the quick brown fox") == 0
    assert speak.word_error_rate("the quick brown fox", "the quick brown box") == 0.25
    assert speak.word_error_rate("the quick brown fox", "quick brown fox jumps") == 0.5
    assert speak.word_error_rate("", "anything") == 1.0
