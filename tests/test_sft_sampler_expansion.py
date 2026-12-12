"""The SFT runner's optional media_example() hook, and that tasks without it train as before."""

from __future__ import annotations

import importlib
from contextlib import contextmanager
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")
datasets = pytest.importorskip("datasets")

from cortex_training import wire  # noqa: E402
from cortex_training.client.core import _pack_token_prompts  # noqa: E402
from cortex_training.model_input import EncodedTextChunk  # noqa: E402
from recipes import utils  # noqa: E402
from recipes.sft_quickstart import runner  # noqa: E402

PAD = 99
PLACEHOLDERS = {"image": 151655, "video": 151656}
EXPANDED = {"image": 3, "video": 4}
PNG = b"\x89PNG\r\n\x1a\n-image"
MP4 = b"\x00\x00\x00\x18ftypisom-video"
SAMPLER_SETTINGS = {"mm_processor_kwargs": {"fps": 4}}


def _tokens() -> utils.MediaTokens:
    return utils.MediaTokens(encode=lambda text: [ord(c) % 500 + 1 for c in text], placeholder_ids=PLACEHOLDERS, pad_token_id=PAD)


def _expanded(prompt) -> list[int]:
    ids: list[int] = []
    for chunk in prompt.chunks:
        if isinstance(chunk, EncodedTextChunk):
            ids.extend(chunk.tokens)
        else:
            ids.extend([PLACEHOLDERS[chunk.type]] * EXPANDED[chunk.type])
    return ids


class FakeClient:
    """Answers generate (expanding media as the sampler does), fwd-bwd, step and the media-settings read."""

    def __init__(self):
        self.generates: list[tuple[list, dict, bytes]] = []
        self.frames: list[dict] = []
        self.forwards: list[dict] = []
        self.learning_rates: list[float | None] = []
        self._results: dict[str, dict] = {}

    def _request(self, result) -> str:
        request_id = f"r{len(self._results)}"
        self._results[request_id] = result
        return request_id

    def generate(self, job_id, prompts, sampling_params=None, **kwargs):
        frame = wire.dumps({"prompts": _pack_token_prompts(prompts)})
        self.generates.append((prompts, sampling_params, frame))
        return self._request({"results": [{"prompt_token_ids": _expanded(p), "text": "x"} for p in prompts]})

    def sampling_media_processing(self, job_id, sub_job_id=None):
        return dict(SAMPLER_SETTINGS)

    def forward_backward(self, job_id, payload):
        self.frames.append(wire.loads(payload))
        return self._request({"avg_loss": 1.0, "metrics": {}})

    def forward(self, job_id, payload):
        frame = wire.loads(payload)
        self.forwards.append(frame)
        width = frame["kwargs"]["input_ids"].shape
        return {"request_id": self._request({"logprobs": torch.full(width, -1.0)})}

    def step(self, job_id, learning_rate=None):
        self.learning_rates.append(learning_rate)
        return self._request({"global_steps": len(self.learning_rates)})

    def poll_request(self, job_id, request_id):
        return self._results[request_id]


def _config(**settings):
    values = dict(
        config="unused",
        connection=None,
        job_id=None,
        model="nvidia/Cosmos3-Nano",
        context="standard",
        hardware="h200",
        lora=True,
        job_config=None,
        lr=None,
        train_batch_size=4,
        max_seq_len=None,
        pad_to_max_length=False,
        max_steps=2,
        debug_image_tag=None,
        enable_thinking=False,
        renderer_name=None,
    )
    values.update(settings)
    return SimpleNamespace(**values)


ROWS = [
    utils.MediaRow("video", MP4, "What next?", "pick"),
    utils.MediaRow("image", PNG, "Done?", "yes"),
]


class ExpandingTask:
    """Rows whose image or video the job's sampler expands."""

    name = "expanding"

    def __init__(self, n_eval=0):
        self.n_eval = n_eval

    def load_dataset(self, *, n_train):
        return datasets.Dataset.from_dict({"index": [i % len(ROWS) for i in range(n_train)]})

    def load_eval_dataset(self):
        return datasets.Dataset.from_dict({"index": [i % len(ROWS) for i in range(self.n_eval)]}) if self.n_eval else None

    def media_example(self, row):
        item = ROWS[row["index"]]
        return utils.qwen_vl_media_prompt(item, _tokens()), _tokens().encode(item.answer + utils.QWEN_VL_TURN_END)

    def sample_prompt(self):
        return None


class RowMediaTask:
    """A task without the hook: client-tokenized rows, one with encoded image bytes (as CaPtain sends)."""

    name = "row media"

    def load_dataset(self, *, n_train):
        return datasets.Dataset.from_dict({"index": list(range(n_train))})

    def build_sequence(self, row, renderer, *, max_seq_len):
        if row["index"] % 2:
            return utils.TrainSequence(input_ids=[1, 2, 3], loss_mask=[0.0, 1.0, 0.0])
        media = utils.RowMedia(kind="image", token_id=PLACEHOLDERS["image"], items=(PNG,))
        return utils.TrainSequence(input_ids=[1, PLACEHOLDERS["image"], 7, 2], loss_mask=[0.0, 0.0, 1.0, 0.0], media=media)

    def sample_prompt(self):
        return None


def _train(monkeypatch, task, **settings):
    client = FakeClient()
    bodies = []

    @contextmanager
    def running_job(client, body, job_id=None):
        bodies.append(body)
        yield job_id or "JOB"

    monkeypatch.setattr(runner, "build_renderer", lambda *args, **kwargs: (SimpleNamespace(pad_token_id=PAD), None, "x"))
    monkeypatch.setattr(runner, "make_client", lambda *args, **kwargs: client)
    monkeypatch.setattr(runner, "running_job", running_job)
    monkeypatch.setattr(
        runner, "setup_logging", lambda *args, **kwargs: SimpleNamespace(log_metrics=lambda **kwargs: None, close=lambda: None)
    )
    monkeypatch.setattr(runner, "save_example_checkpoints", lambda client, job_id: {"weights-only": {}})
    monkeypatch.setattr(runner, "log_saved_checkpoints", lambda **kwargs: None)
    runner.train(_config(**settings), task)
    (body,) = bodies
    return client, body


# ─── The hook ─────────────────────────────────────────────────────────────────


def test_an_expanding_task_trains_on_the_samplers_expansion_with_its_media_settings(monkeypatch):
    client, body = _train(monkeypatch, ExpandingTask())

    assert [sub["job_type"] for sub in body["sub_job_configs"]] == ["training", "sampling"]
    assert body == utils.build_job("rl", model="nvidia/Cosmos3-Nano", context="standard", lora=True, train_batch_size=4)
    # One expansion generate a step, of one greedy token, carrying each row's encoded item.
    assert len(client.generates) == 2
    for prompts, params, frame in client.generates:
        assert params == {"max_tokens": 1, "temperature": 0.0}
        sent = wire.loads(frame)["prompts"]
        assert [bytes(p["chunks"][1]["data"].numpy()) for p in sent] == [MP4, PNG, MP4, PNG]
    assert len(client.frames) == 2
    for frame in client.frames:
        kwargs, context = frame["kwargs"], frame["context"]
        assert frame["processing"]["loss_fn"] == "causal_cross_entropy"
        # The job's sampling sub-job sets no media settings in the catalog.
        assert frame["media_processing"] == {}
        assert [bytes(item.numpy()) for item in kwargs["video_bytes"]] == [MP4, MP4]
        assert [bytes(item.numpy()) for item in kwargs["image_bytes"]] == [PNG, PNG]
        assert kwargs["video_row_ids"].tolist() == [0, 2] and kwargs["image_row_ids"].tolist() == [1, 3]
        assert "advantages" not in context and "labels" not in kwargs
        for row in range(4):
            item = ROWS[row % 2]
            prompt, answer = ExpandingTask().media_example({"index": row % 2})
            expanded = _expanded(prompt.model_input)
            ids = kwargs["input_ids"][row].tolist()
            assert ids[: len(expanded) + len(answer)] == expanded + answer
            mask = context["loss_mask"][row].tolist()
            # Only the answer's tokens are predicted: positions len(expanded) - 1 .. len(expanded) + len(answer) - 2.
            assert mask[: len(expanded) + len(answer)] == [0.0] * (len(expanded) - 1) + [1.0] * len(answer) + [0.0]
            token_type = utils.MEDIA_BATCH_KEYS[item.kind][3]
            assert int((kwargs["mm_token_type_ids"][row] == token_type).sum()) == EXPANDED[item.kind]


def test_an_attached_job_sends_its_own_sampler_settings(monkeypatch):
    client, _ = _train(monkeypatch, ExpandingTask(), job_id="LIVE")

    assert all(frame["media_processing"] == SAMPLER_SETTINGS for frame in client.frames)


def test_the_built_jobs_sampler_settings_go_with_each_frame(monkeypatch):
    settings = {"mm_processor_kwargs": {"fps": 2}}
    monkeypatch.setattr(runner, "media_processing_from_job", lambda body: dict(settings))
    client, _ = _train(monkeypatch, ExpandingTask())

    assert all(frame["media_processing"] == settings for frame in client.frames)


def test_held_out_rows_are_expanded_once_and_scored_with_the_sampler_settings(monkeypatch):
    client, _ = _train(monkeypatch, ExpandingTask(n_eval=4), eval_every=1, job_id="LIVE")

    # One expansion for the held-out rows, then one a step.
    assert len(client.generates) == 3
    assert len(client.forwards) == 3  # steps 0 and 1, then the final evaluation
    for frame in client.forwards:
        assert frame["media_processing"] == SAMPLER_SETTINGS
        assert [bytes(item.numpy()) for item in frame["kwargs"]["video_bytes"]] == [MP4, MP4]


def test_expand_media_prompts_refuses_a_result_without_prompt_token_ids_or_a_short_count():
    prompt = utils.qwen_vl_media_prompt(ROWS[0], _tokens())

    class NoIds(FakeClient):
        def generate(self, job_id, prompts, sampling_params=None, **kwargs):
            return self._request({"results": [{"text": "x"} for _ in prompts]})

    class Short(FakeClient):
        def generate(self, job_id, prompts, sampling_params=None, **kwargs):
            return self._request({"results": []})

    with pytest.raises(RuntimeError, match="no prompt_token_ids"):
        utils.expand_media_prompts(NoIds(), "JOB", [prompt])
    with pytest.raises(RuntimeError, match="sent 1 media prompts, got 0 results"):
        utils.expand_media_prompts(Short(), "JOB", [prompt])
    assert utils.expand_media_prompts(Short(), "JOB", []) == []


def test_batch_media_processing_without_sampler_settings_is_unchanged():
    encoded = {"image_bytes": [torch.zeros(1)]}

    assert runner.batch_media_processing({}) is None
    assert runner.batch_media_processing(encoded) == {}
    assert runner.batch_media_processing({}, SAMPLER_SETTINGS) is None
    assert runner.batch_media_processing(encoded, SAMPLER_SETTINGS) == SAMPLER_SETTINGS


# ─── Tasks without the hook ───────────────────────────────────────────────────


def test_a_task_without_the_hook_builds_a_training_job_and_never_generates(monkeypatch):
    client, body = _train(monkeypatch, RowMediaTask(), model="Qwen/Qwen3.5-4B", lora=False)

    assert [sub["job_type"] for sub in body["sub_job_configs"]] == ["training"]
    assert body == runner.job_body(_config(model="Qwen/Qwen3.5-4B", lora=False))
    assert client.generates == []
    for frame in client.frames:
        # Encoded media goes with vLLM's defaults ({}), as before: a training-only job has no sampler to copy.
        assert frame["media_processing"] == {}
        assert [bytes(item.numpy()) for item in frame["kwargs"]["image_bytes"]] == [PNG, PNG]
        assert set(frame["kwargs"]) == {
            "input_ids", "attention_mask", "position_ids", "use_cache", "image_bytes", "image_row_ids", "mm_token_type_ids"
        }


@pytest.mark.parametrize(
    ("entrypoint", "task_module", "task_name"),
    [
        ("recipes.sft_quickstart.conversational.train", "recipes.sft_quickstart.conversational.task", "ConversationalTask"),
        ("recipes.sft_quickstart.custom_loss.train", "recipes.sft_quickstart.conversational.task", "ConversationalTask"),
        ("recipes.sft_quickstart.dare.train", "recipes.sft_quickstart.dare.task", "DareTask"),
        ("recipes.sft_quickstart.captain.train", "recipes.sft_quickstart.captain.task", "CaptainTask"),
    ],
)
def test_the_other_sft_examples_keep_their_training_only_job(entrypoint, task_module, task_name):
    for dependency in ("chz", "tinker_cookbook"):
        pytest.importorskip(dependency)
    entry = importlib.import_module(entrypoint)
    task_type = getattr(importlib.import_module(task_module), task_name)
    config = entry.Config(config="unused")

    assert not runner.uses_sampler_expansion(task_type)
    assert runner.job_body(config, task_type) == runner.job_body(config)
    assert [sub["job_type"] for sub in runner.job_body(config)["sub_job_configs"]] == ["training"]
