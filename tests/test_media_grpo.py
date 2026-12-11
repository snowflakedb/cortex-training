"""The image and video GRPO task of the RL quickstart: reward, media rows, and one step against a fake service."""

from __future__ import annotations

import json
import re
import sys
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")

from cortex_training import wire  # noqa: E402
from recipes.cosmos3_lora.media import MediaRow  # noqa: E402
from recipes.rl_quickstart.media_grpo import task as media_task  # noqa: E402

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


# ─── Media rows ───────────────────────────────────────────────────────────────


def _task_with_tokens() -> media_task.MediaChoiceTask:
    task = media_task.MediaChoiceTask("unused")
    placeholders = {"image": IMAGE_ID, "video": VIDEO_ID}
    task.tokens = media_task.Tokens(encode=encode, placeholder_ids=placeholders, pad_token_id=0)
    return task


JOB = {
    "sub_job_configs": [
        {"job_type": "training", "training_config": {}},
        {"job_type": "sampling", "inference_config": {"vllm_config": {"mm_processor_kwargs": {"fps": 2}}}},
    ]
}


def test_collate_rollouts_trains_on_the_sampled_tokens_after_the_samplers_prompt():
    task = _task_with_tokens()
    image = MediaRow(kind="image", media=PNG, question="q", answer="A")
    video = MediaRow(kind="video", media=MP4, question="q", answer="B")
    image_prompt = [1, 2, IMAGE_ID, IMAGE_ID, 3]
    video_prompt = [1, VIDEO_ID, VIDEO_ID, VIDEO_ID, 4, 5]
    rollouts = [
        (image, {"prompt_token_ids": image_prompt}, [7, 8, IM_END], 0.5),
        (video, {"prompt_token_ids": video_prompt}, [9, IM_END], -0.5),
    ]

    kwargs, context, extra = task.collate_rollouts(rollouts, job=JOB, pad_token_id=0, max_seq_len=16, temperature=1.0)

    assert kwargs["input_ids"].tolist() == [image_prompt + [7, 8, IM_END], video_prompt + [9, IM_END]]
    assert kwargs["attention_mask"].tolist() == [[1] * 8, [1] * 8]
    # Prediction-aligned: position j weights token j + 1, so the mask covers the sampled tokens only.
    mask = context["loss_mask"]
    assert mask[0].tolist() == [0, 0, 0, 0, 1, 1, 1, 0]
    assert mask[1].tolist() == [0, 0, 0, 0, 0, 1, 1, 0]
    assert context["advantages"].tolist() == [[0.5 * w for w in mask[0].tolist()], [-0.5 * w for w in mask[1].tolist()]]
    assert kwargs["mm_token_type_ids"].tolist() == [[0, 0, 1, 1, 0, 0, 0, 0], [0, 2, 2, 2, 0, 0, 0, 0]]
    assert [bytes(t.numpy()) for t in kwargs["image_bytes"]] == [PNG]
    assert [bytes(t.numpy()) for t in kwargs["video_bytes"]] == [MP4]
    assert kwargs["image_row_ids"].tolist() == [0]
    assert kwargs["video_row_ids"].tolist() == [1]
    assert "labels" not in kwargs
    assert extra == {"media_processing": {"mm_processor_kwargs": {"fps": 2}}}


def test_collate_rollouts_refuses_a_result_without_prompt_token_ids():
    task = _task_with_tokens()
    row = MediaRow(kind="image", media=PNG, question="q", answer="A")

    with pytest.raises(RuntimeError, match="no prompt_token_ids"):
        task.collate_rollouts([(row, {}, [7], 1.0)], job=JOB, pad_token_id=0, max_seq_len=16)


# ─── Metrics logging without tinker_cookbook ──────────────────────────────────


def _without_tinker_cookbook(monkeypatch):
    # A None entry makes ``import tinker_cookbook...`` raise ModuleNotFoundError, as when it is not installed.
    for name in ("tinker_cookbook", "tinker_cookbook.utils", "tinker_cookbook.utils.ml_log"):
        monkeypatch.setitem(sys.modules, name, None)


def test_without_tinker_cookbook_metrics_go_to_jsonl_when_no_wandb_project_is_set(tmp_path, monkeypatch):
    import recipes.logging as recipe_logging

    _without_tinker_cookbook(monkeypatch)
    config = SimpleNamespace(log_path=str(tmp_path), wandb_project=None, wandb_name=None, sf_tracking=False)

    ml_logger = recipe_logging.setup_logging(config)
    ml_logger.log_metrics({"loss": 1.5}, step=3)
    ml_logger.close()

    assert isinstance(ml_logger, recipe_logging.JsonlLogger)
    assert [json.loads(line) for line in (tmp_path / "metrics.jsonl").read_text().splitlines()] == [
        {"step": 3, "loss": 1.5}
    ]


def test_a_wandb_project_without_tinker_cookbook_raises(tmp_path, monkeypatch):
    import recipes.logging as recipe_logging

    _without_tinker_cookbook(monkeypatch)
    config = SimpleNamespace(log_path=str(tmp_path), wandb_project="media-grpo", wandb_name=None, sf_tracking=False)

    with pytest.raises(ModuleNotFoundError, match="wandb_project='media-grpo'.*not installed; install it"):
        recipe_logging.setup_logging(config)
    assert not (tmp_path / "metrics.jsonl").exists()


def test_a_tinker_cookbook_that_fails_to_import_is_not_hidden(tmp_path, monkeypatch):
    import builtins

    import recipes.logging as recipe_logging

    real_import = builtins.__import__

    def import_with_a_missing_dependency(name, *args, **kwargs):
        # tinker_cookbook is installed, but a module it imports is not.
        if name.startswith("tinker_cookbook"):
            raise ModuleNotFoundError("No module named 'wandb'", name="wandb")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", import_with_a_missing_dependency)
    config = SimpleNamespace(log_path=str(tmp_path), wandb_project=None, wandb_name=None, sf_tracking=False)

    with pytest.raises(ModuleNotFoundError, match="'wandb'"):
        recipe_logging.setup_logging(config)
    assert not (tmp_path / "metrics.jsonl").exists()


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

    def __init__(self, sampled_suffix: dict[int, list[int]] | None = None):
        # Extra sampled tokens for the rollout at that index of a /generate call.
        self.sampled_suffix = sampled_suffix or {}
        self.events: list[str] = []
        self.bodies: list[dict] = []
        self.generates: list[tuple[list, dict]] = []
        self.frames: list[dict] = []
        self.syncs: list[dict] = []
        self.step_learning_rates: list = []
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
            for chunk in prompt["chunks"]:
                if chunk["type"] == "encoded_text":
                    expanded.extend(chunk["tokens"])
                else:
                    placeholder = IMAGE_ID if chunk["type"] == "image" else VIDEO_ID
                    expanded.extend([placeholder] * EXPANDED[chunk["type"]])
            text = COMPLETIONS[index % len(COMPLETIONS)]
            results.append(
                {
                    "text": text,
                    "token_ids": encode(text) + self.sampled_suffix.get(index, []) + [IM_END],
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
        self.step_learning_rates.append(learning_rate)
        return self._request({"global_steps": 1})

    def weight_sync(self, job_id: str, **kwargs) -> str:
        self.events.append("sync")
        self.syncs.append(kwargs)
        return self._request({})

    def poll_request(self, job_id: str, request_id: str) -> dict:
        return self._results[request_id]


def _leaves(value, path=()):
    if isinstance(value, dict):
        for key, item in value.items():
            if not key.startswith("_"):
                yield from _leaves(item, (*path, key))
    else:
        yield path, value


def _at(value, path):
    for key in path:
        if not isinstance(value, dict) or key not in value:
            return None
        value = value[key]
    return value


def _assert_catalog_job_without_math_grpo_overrides(body: dict, *, lora: bool) -> None:
    """``body`` is the catalog's Cosmos3-Nano RL job, and holds none of Math GRPO's override values."""
    utils = pytest.importorskip("recipes.utils")
    runner = pytest.importorskip("recipes.rl_quickstart.runner")

    assert body == utils.make_config("nvidia/Cosmos3-Nano", "standard", lora=lora, rl=True, rollout_batch_size=16)
    training = next(sub for sub in body["sub_job_configs"] if sub["job_type"] == "training")
    for overrides in runner.default_job_overrides(lora):
        (sub,) = json.loads(overrides.read_text())["sub_job_configs"]
        for path, value in _leaves(sub["training_config"]):
            assert _at(training["training_config"], path) != value, (overrides.name, path)


def _assert_each_file_is_sent_once_per_rollout(prompts: list) -> None:
    """The generate frame carries each question's file once per rollout: 8 copies of the clip and of the still."""
    frame = wire.dumps({"prompts": prompts})
    sent = [
        bytes(chunk["data"].numpy())
        for prompt in wire.loads(frame)["prompts"]
        for chunk in prompt["chunks"]
        if chunk["type"] in ("image", "video")
    ]
    assert sent == [PNG] * 8 + [MP4] * 8
    assert sum(len(item) for item in sent if item == MP4) == 8 * len(MP4)
    assert len(frame) > 8 * (len(PNG) + len(MP4))


def _run_entrypoint(tmp_path, monkeypatch, service: _FakeService, **options) -> list[dict]:
    """Run the entrypoint for one step on an image and a video question against ``service``; the logged metrics."""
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
    monkeypatch.setattr(transformers.AutoTokenizer, "from_pretrained", lambda model, **kwargs: _FakeTokenizer())
    monkeypatch.setattr(huggingface_hub, "hf_hub_download", lambda model, name, **kwargs: str(config_json))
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
        **options,
    )
    assert (config.model, config.group_size, config.eps_clip) == ("nvidia/Cosmos3-Nano", 8, 0.2)
    assert config.lora == options.get("lora", True)
    entry.main(config)
    return logged


def test_entrypoint_runs_a_lora_grpo_step_on_an_image_and_a_video_question(tmp_path, monkeypatch):
    service = _FakeService()
    logged = _run_entrypoint(tmp_path, monkeypatch, service)

    (body,) = service.bodies
    assert {sub.get("model_name") for sub in body["sub_job_configs"]} == {"nvidia/Cosmos3-Nano"}
    _assert_catalog_job_without_math_grpo_overrides(body, lora=True)
    assert service.events == ["generate", "fwd-bwd", "step", "sync", "cancel"]
    ((prompts, sampling),) = service.generates
    assert len(prompts) == 16
    assert [prompt["chunks"][1]["type"] for prompt in prompts] == ["image"] * 8 + ["video"] * 8
    _assert_each_file_is_sent_once_per_rollout(prompts)
    assert sampling["stop_token_ids"] == [IM_END]
    (frame,) = service.frames
    assert frame["processing"]["loss_fn"] == "grpo"
    assert frame["processing"]["config"]["eps_clip"] == 0.2
    kwargs, context = frame["kwargs"], frame["context"]
    assert kwargs["input_ids"].shape[0] == 16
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


def test_entrypoint_lora_false_trains_every_weight_and_syncs_full_weights(tmp_path, monkeypatch):
    """lora=false builds one adapter-free job from the catalog's full files and syncs every weight each step."""
    service = _FakeService()
    logged = _run_entrypoint(tmp_path, monkeypatch, service, lora=False)

    (body,) = service.bodies
    subs = {sub["job_type"]: sub for sub in body["sub_job_configs"]}
    assert set(subs) == {"training", "sampling"}
    assert {sub["model_name"] for sub in subs.values()} == {"nvidia/Cosmos3-Nano"}
    assert "peft_config" not in subs["training"]["training_config"]
    assert "peft_config" not in subs["sampling"]["inference_config"]
    # The catalog's full-parameter RL rate (h200-training-full.json), not Math GRPO's overrides-full.json rate.
    _assert_catalog_job_without_math_grpo_overrides(body, lora=False)
    assert subs["training"]["training_config"]["optimizer"]["lr"] == 1e-06
    assert service.step_learning_rates == [1e-06]
    assert logged[0]["optim/lr"] == 1e-06
    assert service.events == ["generate", "fwd-bwd", "step", "sync", "cancel"]
    (frame,) = service.frames
    assert frame["processing"]["loss_fn"] == "grpo"
    assert frame["kwargs"]["input_ids"].shape[0] == 16
    (sync,) = service.syncs
    assert sync["weight_format"] != "lora"
    assert sync["source_sub_job_id"] == "job-1:training:0"
    assert sync["target_sub_job_ids"] == ["job-1:sampling:0"]
    assert logged[0]["rollouts/trained"] == 16


def test_entrypoint_drops_rollouts_that_sampled_a_placeholder_token(tmp_path, monkeypatch):
    """A sampled image or video placeholder id (the row's own kind or the other) drops that rollout, not the run."""
    service = _FakeService(sampled_suffix={0: [IMAGE_ID], 1: [VIDEO_ID], 9: [VIDEO_ID], 10: [IMAGE_ID]})
    logged = _run_entrypoint(tmp_path, monkeypatch, service)

    assert service.events == ["generate", "fwd-bwd", "step", "sync", "cancel"]
    (frame,) = service.frames
    kwargs = frame["kwargs"]
    assert kwargs["input_ids"].shape[0] == 12
    assert frame["processing"]["config"]["global_batch_size"] == 12
    assert kwargs["image_row_ids"].tolist() == list(range(6))
    assert kwargs["video_row_ids"].tolist() == list(range(6, 12))
    assert not bool(((kwargs["mm_token_type_ids"] > 0) & (frame["context"]["loss_mask"] > 0)).any())
    assert logged[0]["rollouts/trained"] == 12
    assert logged[0]["rollouts/dropped"] == 4


def test_evaluator_refuses_a_result_count_that_does_not_match_the_questions():
    row = MediaRow(kind="image", media=PNG, question="q", answer="A")

    class Client:
        def generate(self, job_id, prompts, sampling_params=None):
            return "request-1"

        def poll_request(self, job_id, request_id):
            return {"results": [{"text": "<think>x</think>\n\n<answer>A</answer>"}]}

    evaluator = media_task.Evaluator([(row, "A"), (row, "A")], [{}, {}], {})

    with pytest.raises(RuntimeError, match="asked for 2 held-out answers, got 1 results"):
        evaluator(Client(), "job-1")
