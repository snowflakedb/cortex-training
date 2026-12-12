"""The image and video GRPO task of the RL quickstart: reward, media rows, and one step against a fake service."""

from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

from cortex_training import wire  # noqa: E402
from cortex_training.client.core import _pack_token_prompts  # noqa: E402
from cortex_training.model_input import EncodedTextChunk, ImageChunk, VideoChunk  # noqa: E402
from recipes.utils import MediaRow, MediaTokens  # noqa: E402
from recipes.rl_quickstart.media_grpo import task as media_task  # noqa: E402
from recipes.utils import MediaPrompt  # noqa: E402

IMAGE_ID, VIDEO_ID, IM_END = 151655, 151656, 151645
SPECIALS = {
    "<|im_start|>": 151644,
    "<|im_end|>": IM_END,
    "<|vision_start|>": 151652,
    "<|vision_end|>": 151653,
}
# How many placeholders the fake sampler expands each media item to.
EXPANDED = {"image": 3, "video": 4}
PNG = b"\x89PNG\r\n\x1a\nfake-image"
MP4 = b"\x00\x00\x00\x18ftypmp42fake-video"


def encode(text: str) -> list[int]:
    ids: list[int] = []
    for piece in re.split(r"(<\|[a-z_]+\|>)", text):
        if piece in SPECIALS:
            ids.append(SPECIALS[piece])
        else:
            ids.extend(10 + ord(char) % 1000 for char in piece)
    return ids


# ─── Reward (cosmos-rl reward.py: single_choice + format) ─────────────────────


@pytest.mark.parametrize(
    ("response", "expected"),
    [
        ("<think>look</think>\n\n<answer>B</answer>", 2.0),
        ("<think>look</think>\n\n<answer> b </answer>", 2.0),
        ("<think>look</think>\n\n<answer>A</answer>", 1.0),
        ("<think>look</think>\n<answer>B</answer>", 1.0),
        ("<think>look</think>\n\n<answer>B</answer> and more", 1.0),
        ("<think>a <think> b</think>\n\n<answer>B</answer>", 1.0),
        ("<think>a < b</think>\n\n<answer>A</answer> <answer>B</answer>", 1.0),
        ("B", 1.0),
        ("  b\n", 1.0),
        ("The answer is B", 0.0),
        ("<answer>C</answer>", 0.0),
        ("", 0.0),
    ],
)
def test_reward_sums_single_choice_and_format(response, expected):
    total, parts = media_task.reward(response, "B")

    assert total == expected
    assert total == parts["single_choice"] + parts["format"]


def test_question_text_lists_the_options_and_reason1_instructions():
    text = media_task.question_text("What next?", {"A": "stop", "B": "go"})

    assert text == (
        "What next?\n(A) stop\n(B) go\n"
        "Answer with the option's letter from the given choices directly.\n"
        "Please answer the question in the following format: <think> your reasoning </think> "
        "<answer> your answer </answer>."
    )


def test_load_questions_reads_media_bytes_relative_to_the_file(tmp_path):
    data = tmp_path / "data"
    (data / "media").mkdir(parents=True)
    (data / "media" / "a.png").write_bytes(PNG)
    rows = [{"media": "image", "path": "media/a.png", "question": "Q", "options": {"A": "x", "B": "y"}, "answer": "B"}]
    (data / "train.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))

    ((row, answer),) = media_task.load_questions(data / "train.jsonl")

    assert (row.kind, row.media, answer) == ("image", PNG, "B")
    assert row.question.startswith("Q\n(A) x\n(B) y\n")


def test_prepare_data_writes_robovqa_questions_that_load_questions_reads(tmp_path, monkeypatch):
    pytest.importorskip("chz")
    from recipes import robovqa
    from recipes.rl_quickstart.media_grpo import prepare_data

    pairs = [robovqa.QAPair(f"Q{i}", {"A": "yes", "B": "no"}, "AB"[i % 2], f"c{i}") for i in range(4)]
    monkeypatch.setattr(robovqa, "download", lambda cache_dir: ("qa", "clips"))
    monkeypatch.setattr(robovqa, "qa_pairs", lambda path: pairs)
    monkeypatch.setattr(robovqa, "encoded_item", lambda clips, pair, kind: (MP4 if kind == "video" else PNG) + pair.clip.encode())
    files = prepare_data.main(prepare_data.Config(out_dir=str(tmp_path / "data"), num_train=3, num_test=1))

    train = media_task.load_questions(files["train"])
    (test,) = media_task.load_questions(files["test"])
    assert [(row.kind, row.media, answer) for row, answer in train] == [
        ("video", MP4 + b"c0", "A"),
        ("image", PNG + b"c1", "B"),
        ("video", MP4 + b"c2", "A"),
    ]
    assert (test[0].kind, test[0].media, test[1]) == ("image", PNG + b"c3", "B")
    assert train[1][0].question == media_task.question_text("Q1", {"A": "yes", "B": "no"})
    with pytest.raises(FileExistsError, match="already exist"):
        prepare_data.main(prepare_data.Config(out_dir=str(tmp_path / "data"), num_train=3, num_test=1))
    with pytest.raises(ValueError, match="fewer than 5"):
        prepare_data.main(prepare_data.Config(out_dir=str(tmp_path / "other"), num_train=4, num_test=1))


def test_the_readmes_install_commands_point_to_the_shared_prerequisites():
    """The media GRPO section sends readers to recipes/README.md's Prerequisites and installs only its own packages."""
    root = Path(__file__).resolve().parents[1]
    assert "\n## Prerequisites\n" in (root / "recipes" / "README.md").read_text()
    readme = (root / "recipes" / "rl_quickstart" / "README.md").read_text()
    section = readme.split("## Image and video questions (Cosmos3-Nano)", 1)[1].split("\n## ", 1)[0]
    assert "](../README.md#prerequisites)" in section
    assert "tinker-cookbook" not in section


# ─── Prompts ──────────────────────────────────────────────────────────────────


def _task() -> media_task.MediaChoiceTask:
    task = media_task.MediaChoiceTask("nvidia/Cosmos3-Nano", "unused")
    placeholders = {"image": IMAGE_ID, "video": VIDEO_ID}
    task.__dict__["tokens"] = MediaTokens(encode=encode, placeholder_ids=placeholders, pad_token_id=0)
    return task


@pytest.mark.parametrize(("kind", "data", "chunk_type", "token_id"), [("image", PNG, ImageChunk, IMAGE_ID),
                                                                       ("video", MP4, VideoChunk, VIDEO_ID)])
def test_a_prompt_is_the_user_turn_around_its_image_or_video(kind, data, chunk_type, token_id):
    row = MediaRow(kind=kind, media=data, question="Which?", answer="A")

    prompt = _task().build_prompt(row, renderer=None)

    assert isinstance(prompt, MediaPrompt)
    before, item, after = prompt.model_input.chunks
    assert before.tokens == tuple(encode("<|im_start|>user\n<|vision_start|>"))
    assert isinstance(item, chunk_type) and item.data == data
    assert after.tokens == tuple(encode("<|vision_end|>Which?<|im_end|>\n<|im_start|>assistant\n"))
    assert (prompt.kind, prompt.token_id, prompt.media) == (kind, token_id, None)


# ─── The entrypoint against a fake service ────────────────────────────────────


class _FakeTokenizer:
    pad_token_id = None
    eos_token_id = IM_END

    def encode(self, text: str, add_special_tokens: bool = True) -> list[int]:
        return encode(text)


# Completions cycling through rewards 2, 1 and 0 for answer "A".
COMPLETIONS = [
    "<think>yes</think>\n\n<answer>A</answer>",
    "<think>no</think>\n\n<answer>B</answer>",
    "B",
]


class _FakeService:
    """Answers job, /generate, /fwd-bwd, /step, weight sync and save like the service."""

    def __init__(self):
        self.events: list[str] = []
        self.bodies: list[dict] = []
        self.generates: list[tuple[list, dict]] = []
        self.frames: list[dict] = []
        self.syncs: list[dict] = []
        self.expanded: list[list[int]] = []
        self._results: dict[str, dict] = {}

    def create_job_from_body(self, body: dict) -> dict:
        self.bodies.append(body)
        return {"job_id": "job-1"}

    def wait_for_job(self, job_id: str) -> None:
        pass

    def cancel_job(self, job_id: str) -> None:
        self.events.append("cancel")

    def _request(self, result: dict) -> str:
        request_id = f"request-{len(self._results)}"
        self._results[request_id] = result
        return request_id

    def generate(self, job_id: str, prompts, sampling_params=None, **kwargs) -> str:
        self.events.append("generate")
        self.generates.append((prompts, sampling_params))
        results = []
        for index, prompt in enumerate(prompts):
            expanded: list[int] = []
            for chunk in prompt.chunks:
                if isinstance(chunk, EncodedTextChunk):
                    expanded.extend(chunk.tokens)
                else:
                    placeholder = IMAGE_ID if chunk.type == "image" else VIDEO_ID
                    expanded.extend([placeholder] * EXPANDED[chunk.type])
            text = COMPLETIONS[index % len(COMPLETIONS)]
            self.expanded.append(expanded)
            results.append(
                {
                    "text": text,
                    "token_ids": encode(text) + [IM_END],
                    "prompt_token_ids": expanded,
                    "prompt_len": len(expanded),
                    "finish_reason": "stop",
                }
            )
        return self._request({"results": results})

    def forward_backward(self, job_id: str, payload: bytes) -> str:
        self.events.append("fwd-bwd")
        self.frames.append(wire.loads(payload))
        return self._request({"avg_loss": 0.25, "metrics": {}})

    def step(self, job_id: str, learning_rate=None) -> str:
        self.events.append("step")
        return self._request({"global_steps": 1})

    def weight_sync(self, job_id: str, **kwargs) -> str:
        self.events.append("sync")
        self.syncs.append(kwargs)
        return self._request({})

    def poll_request(self, job_id: str, request_id: str) -> dict:
        return self._results[request_id]


class _FakeRenderer:
    def get_stop_sequences(self) -> list[int]:
        return [IM_END]


def _assert_catalog_rl_job(body: dict, *, lora: bool) -> None:
    """``body`` is the catalog's Cosmos3-Nano RL job: media_grpo's override files undo rl/overrides.json, and a full
    job trains at Cosmos-Reason1's full-RL rate, 1e-6 (media_grpo/overrides-full.json)."""
    utils = pytest.importorskip("recipes.utils")
    rate = [] if lora else [{"sub_job_configs": [{"job_type": "training", "training_config": {"optimizer": {"lr": 1e-6}}}]}]
    expected = utils.make_config("nvidia/Cosmos3-Nano", "standard", lora=lora, rl=True, rollout_batch_size=16, overrides=rate)
    assert body == expected
    training = next(sub for sub in body["sub_job_configs"] if sub["job_type"] == "training")["training_config"]
    assert training["optimizer"]["betas"] == [0.9, 0.999]
    assert "mb_spec" not in training
    assert "reduce_scatter" not in training["ds_config"]["zero_optimization"]


def _assert_each_file_is_sent_once_per_rollout(prompts: list) -> None:
    """The generate frame carries each question's file once per rollout: 8 copies of the clip and of the still."""
    frame = wire.dumps({"prompts": _pack_token_prompts(prompts)})
    sent = [
        bytes(chunk["data"].numpy())
        for prompt in wire.loads(frame)["prompts"]
        for chunk in prompt["chunks"]
        if chunk["type"] in ("image", "video")
    ]
    assert sent == [PNG] * 8 + [MP4] * 8
    assert sum(len(item) for item in sent if item == MP4) == 8 * len(MP4)
    assert len(frame) > 8 * (len(PNG) + len(MP4))


def _run_entrypoint(tmp_path, monkeypatch, service, **overrides) -> tuple[list[dict], list]:
    """One media GRPO step through the entrypoint against *service*; returns the logged metrics and renderer names."""
    pytest.importorskip("chz")
    transformers = pytest.importorskip("transformers")
    huggingface_hub = pytest.importorskip("huggingface_hub")
    runner = pytest.importorskip("recipes.rl_quickstart.runner")
    entry = pytest.importorskip("recipes.rl_quickstart.media_grpo.train")

    data = tmp_path / "data"
    data.mkdir()
    (data / "a.png").write_bytes(PNG)
    (data / "b.mp4").write_bytes(MP4)
    rows = [
        {"media": "image", "path": "a.png", "question": "Which?", "options": {"A": "x", "B": "y"}, "answer": "A"},
        {"media": "video", "path": "b.mp4", "question": "What?", "options": {"A": "u", "B": "v"}, "answer": "A"},
    ]
    (data / "train.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))
    config_json = tmp_path / "config.json"
    config_json.write_text(json.dumps({"image_token_id": IMAGE_ID, "video_token_id": VIDEO_ID}))

    logged: list[dict] = []
    ml_logger = type(
        "Logger", (), {"log_metrics": lambda self, metrics, step=0: logged.append(metrics), "close": lambda self: None}
    )()
    monkeypatch.setattr(runner, "CONFIGS_DIR", tmp_path / "configs")
    monkeypatch.setattr(runner, "make_client", lambda *args, **kwargs: service)
    monkeypatch.setattr(runner, "setup_logging", lambda *args, **kwargs: ml_logger)
    renderers = []
    monkeypatch.setattr(
        runner,
        "build_renderer",
        lambda model, renderer_name=None: renderers.append(renderer_name) or (_FakeTokenizer(), _FakeRenderer(), "x"),
    )
    caches = []
    monkeypatch.setattr(
        transformers.AutoTokenizer,
        "from_pretrained",
        lambda model, **kwargs: caches.append(("tokenizer", kwargs.get("cache_dir"))) or _FakeTokenizer(),
    )
    monkeypatch.setattr(
        huggingface_hub,
        "hf_hub_download",
        lambda model, name, **kwargs: caches.append((name, kwargs.get("cache_dir"))) or str(config_json),
    )
    monkeypatch.setattr(runner, "save_example_checkpoints", lambda client, job_id: {"weights-only": {}})
    monkeypatch.setattr(runner, "log_saved_checkpoints", lambda **kwargs: None)

    config = entry.Config(
        config="unused",
        train_data=str(data / "train.jsonl"),
        problems_per_batch=2,
        max_steps=1,
        max_tokens=64,
        eval_every=0,
        log_path=str(tmp_path / "logs"),
        **overrides,
    )
    assert (config.model, config.group_size, config.eps_clip) == ("nvidia/Cosmos3-Nano", 8, 0.2)
    entry.main(config)
    # The task's tokenizer and model config come from cache_dir= when it is set.
    assert caches == [("tokenizer", config.cache_dir), ("config.json", config.cache_dir)]
    return logged, renderers


def test_entrypoint_runs_a_lora_grpo_step_on_an_image_and_a_video_question(tmp_path, monkeypatch):
    service = _FakeService()
    logged, renderers = _run_entrypoint(tmp_path, monkeypatch, service, cache_dir=str(tmp_path / "hf"))

    (body,) = service.bodies
    assert {sub.get("model_name") for sub in body["sub_job_configs"]} == {"nvidia/Cosmos3-Nano"}
    _assert_catalog_rl_job(body, lora=True)
    assert training_lr(body) == 1e-4
    assert renderers == ["qwen3"]
    assert service.events == ["generate", "fwd-bwd", "step", "sync", "cancel"]
    ((prompts, sampling),) = service.generates
    assert len(prompts) == 16
    assert [prompt.chunks[1].type for prompt in prompts] == ["image"] * 8 + ["video"] * 8
    _assert_each_file_is_sent_once_per_rollout(prompts)
    assert sampling["stop_token_ids"] == [IM_END]
    (frame,) = service.frames
    assert frame["processing"]["loss_fn"] == "grpo"
    assert frame["processing"]["config"]["eps_clip"] == 0.2
    # The training job preprocesses the encoded items with the sampling sub-job's settings (the catalog sets none).
    assert frame["media_processing"] == {}
    kwargs, context = frame["kwargs"], frame["context"]
    assert kwargs["input_ids"].shape[0] == 16
    assert [bytes(item.numpy()) for item in kwargs["image_bytes"]] == [PNG] * 8
    assert [bytes(item.numpy()) for item in kwargs["video_bytes"]] == [MP4] * 8
    assert "pixel_values" not in kwargs and "pixel_values_videos" not in kwargs
    # Each row starts with the sampler's expansion of its prompt.
    expanded_image = service.expanded[0]
    assert kwargs["input_ids"][0][: len(expanded_image)].tolist() == expanded_image
    assert kwargs["image_row_ids"].tolist() == list(range(8))
    assert kwargs["video_row_ids"].tolist() == list(range(8, 16))
    # Every rollout's advantage is its reward minus its group's mean.
    rewards = [media_task.reward(COMPLETIONS[i % 3], "A")[0] for i in range(16)]
    for row in range(16):
        group = rewards[(row // 8) * 8 : (row // 8 + 1) * 8]
        expected = rewards[row] - sum(group) / 8
        trained = context["advantages"][row][context["loss_mask"][row] > 0]
        assert torch.allclose(trained, torch.full_like(trained, expected))
    (sync,) = service.syncs
    assert sync["weight_format"] == "lora"
    assert logged and logged[0]["rollouts/trained"] == 16
    assert logged[0]["rollouts/dropped"] == 0


class _PlaceholderService(_FakeService):
    """Samples the video placeholder token in the first video rollout, as a model can."""

    def generate(self, job_id: str, prompts, sampling_params=None, **kwargs) -> str:
        request_id = super().generate(job_id, prompts, sampling_params, **kwargs)
        results = self._results[request_id]["results"]
        results[8]["token_ids"] = [VIDEO_ID] + results[8]["token_ids"]
        return request_id


def test_full_run_trains_every_weight_and_drops_a_rollout_that_sampled_a_placeholder(tmp_path, monkeypatch):
    service = _PlaceholderService()
    logged, _ = _run_entrypoint(tmp_path, monkeypatch, service, lora=False)

    (body,) = service.bodies
    _assert_catalog_rl_job(body, lora=False)
    # Cosmos-Reason1's full-RL 1e-6 (media_grpo/overrides-full.json).
    assert training_lr(body) == 1e-6
    assert service.events == ["generate", "fwd-bwd", "step", "sync", "cancel"]
    (frame,) = service.frames
    kwargs = frame["kwargs"]
    assert kwargs["input_ids"].shape[0] == 15
    assert [bytes(item.numpy()) for item in kwargs["video_bytes"]] == [MP4] * 7
    assert kwargs["video_row_ids"].tolist() == list(range(8, 15))
    assert not (kwargs["input_ids"][8:] == VIDEO_ID).sum(dim=1).ne(EXPANDED["video"]).any()
    (sync,) = service.syncs
    assert sync["weight_format"] != "lora"
    assert (logged[0]["rollouts/trained"], logged[0]["rollouts/dropped"]) == (15, 1)


class _CrossKindPlaceholderService(_FakeService):
    """Samples the image placeholder token in the first video rollout: another kind's placeholder."""

    def generate(self, job_id: str, prompts, sampling_params=None, **kwargs) -> str:
        request_id = super().generate(job_id, prompts, sampling_params, **kwargs)
        results = self._results[request_id]["results"]
        results[8]["token_ids"] = [IMAGE_ID] + results[8]["token_ids"]
        return request_id


def test_a_video_rollout_that_sampled_the_image_placeholder_is_dropped_and_counted(tmp_path, monkeypatch):
    service = _CrossKindPlaceholderService()
    logged, _ = _run_entrypoint(tmp_path, monkeypatch, service)

    (frame,) = service.frames
    kwargs = frame["kwargs"]
    assert kwargs["input_ids"].shape[0] == 15
    assert [bytes(item.numpy()) for item in kwargs["image_bytes"]] == [PNG] * 8
    assert [bytes(item.numpy()) for item in kwargs["video_bytes"]] == [MP4] * 7
    assert not (kwargs["input_ids"][8:] == IMAGE_ID).any()
    assert (logged[0]["rollouts/trained"], logged[0]["rollouts/dropped"]) == (15, 1)


def test_evaluator_refuses_a_result_count_that_does_not_match_the_questions():
    row = MediaRow(kind="image", media=PNG, question="q", answer="A")

    class Client:
        def generate(self, job_id, prompts, sampling_params=None):
            return "request-1"

        def poll_request(self, job_id, request_id):
            return {"results": [{"text": "<think>x</think>\n\n<answer>A</answer>"}]}

    evaluator = media_task.Evaluator([(row, "A"), (row, "A")], [None, None], {})

    with pytest.raises(RuntimeError, match="asked for 2 held-out answers, got 1 results"):
        evaluator(Client(), "job-1")


def training_lr(body: dict) -> float:
    return next(sub for sub in body["sub_job_configs"] if sub["job_type"] == "training")["training_config"]["optimizer"]["lr"]


def test_an_example_overrides_full_file_applies_to_full_runs_only(tmp_path):
    """The runner's per-example hook reads overrides-full.json beside the entry point for lora=false only."""
    runner = pytest.importorskip("recipes.rl_quickstart.runner")
    entry = pytest.importorskip("recipes.rl_quickstart.media_grpo.train")
    folder = Path(entry.__file__).resolve().parent
    names = lambda lora: [path.name for path in runner._example_overrides(entry.Config(train_data="x", lora=lora))]
    assert names(True) == ["overrides.json"]
    assert names(False) == ["overrides.json", "overrides-full.json"]
    assert all((folder / name).is_file() for name in names(False))
    geometry = pytest.importorskip("recipes.rl_quickstart.geometry_grpo.train")
    assert [path.name for path in runner._example_overrides(geometry.Config(lora=False))] == ["overrides.json"]
