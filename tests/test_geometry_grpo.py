import json
from types import SimpleNamespace

import pytest

pytest.importorskip("chz")
pytest.importorskip("tinker_cookbook")

from recipes.rl_quickstart.geometry_grpo import task as geometry  # noqa: E402
from recipes.rl_quickstart.geometry_grpo import train as geometry_train  # noqa: E402


@pytest.mark.parametrize(
    ("text", "value"),
    [
        ("48", 48.0),
        ("7.85", 7.85),
        ("2 \\sqrt { 221 }", 2 * 221**0.5),
        ("12 \\pi", 12 * 3.141592653589793),
        ("\\frac { 5 } { 2 }", 2.5),
        ("\\frac{3\\sqrt{2}}{2}", 3 * 2**0.5 / 2),
        ("4\\sqrt3", 4 * 3**0.5),
        ("60^\\circ", 60.0),
        ("48 cm", 48.0),
        ("12 square units", 12.0),
        ("2:3", None),
        ("x+1", None),
        ("\\angle 8 \\cong \\angle 2", None),
    ],
)
def test_answers_are_read_as_numbers(text, value):
    got = geometry.answer_value(text)
    assert got == pytest.approx(value) if value is not None else got is None


@pytest.mark.parametrize(
    ("response", "answer", "correct", "boxed"),
    [
        ("so \\boxed{48}", "48", 1.0, 1.0),
        ("\\boxed{48.0}", "48", 1.0, 1.0),
        ("\\boxed{47}", "48", 0.0, 1.0),
        ("\\boxed{7.854}", "7.85", 1.0, 1.0),
        ("\\boxed{7.86}", "7.85", 0.0, 1.0),
        ("\\boxed{\\frac{5\\pi}{2}}", "7.85", 1.0, 1.0),
        ("\\boxed{29.73}", "2 \\sqrt { 221 }", 1.0, 1.0),
        ("\\boxed{2\\sqrt{221}}", "2 \\sqrt { 221 }", 1.0, 1.0),
        ("<think>\\boxed{1}</think> \\boxed{60^\\circ}", "60", 1.0, 1.0),
        ("the answer is 48", "48", 0.0, 0.0),
        ("\\boxed{48 cm}", "48", 1.0, 1.0),
    ],
)
def test_the_reward_scores_the_last_boxed_answer(response, answer, correct, boxed):
    assert geometry.score_response(response, answer) == (correct, {"correct": correct, "boxed": boxed})


@pytest.fixture
def catalog_job(monkeypatch):
    from recipes.rl_quickstart import runner

    monkeypatch.setenv("CORTEX_TRAINING_ENABLE_DEBUG_OPTIONS", "0")
    return lambda **settings: runner.job_body(geometry_train.Config(**settings))


def _training(body: dict) -> dict:
    return next(sub for sub in body["sub_job_configs"] if sub["job_type"] == "training")["training_config"]


@pytest.mark.parametrize("model", geometry_train.EXAMPLE_MODELS)
@pytest.mark.parametrize("lora", [True, False])
def test_a_catalog_job_packs_32768_tokens_per_micro_batch(catalog_job, model, lora):
    body = catalog_job(model=model, lora=lora)
    sub_jobs = {sub["job_type"]: sub for sub in body["sub_job_configs"]}

    assert {sub["model_name"] for sub in sub_jobs.values()} == {model}
    assert ("peft_config" in sub_jobs["training"]["training_config"]) == lora
    assert _training(body)["mb_spec"]["max_tokens_per_mb"] == 32768


def test_the_catalog_sets_the_layout(catalog_job):
    dense = _training(catalog_job(model=geometry_train.QWEN3_8_27B, lora=False))
    moe = _training(catalog_job(model=geometry_train.QWEN3_6_35B_A3B, lora=False))

    assert (dense["n_gpus"], dense["sp_size"]) == (16, 8)
    assert (moe["n_gpus"], moe["ep_size"], moe["sp_size"]) == (8, 8, 4)


def test_a_b300_job_takes_the_catalog_s_b300_files(catalog_job):
    body = catalog_job(model=geometry_train.QWEN3_8_27B, lora=True, hardware="b300")

    assert body["hardware"] == "B300"
    assert _training(body)["attn_implementation"] == "flash_attention_4"
    assert _training(body)["mb_spec"]["max_tokens_per_mb"] == 32768


def test_a_job_config_skips_the_examples_overrides(catalog_job, tmp_path):
    lora = catalog_job(model=geometry_train.QWEN3_6_35B_A3B, lora=True)
    _training(lora)["mb_spec"]["max_tokens_per_mb"] = 10240
    path = tmp_path / "job.json"
    path.write_text(json.dumps({key: value for key, value in lora.items() if key != "debug"}))

    assert _training(catalog_job(job_config=str(path)))["mb_spec"]["max_tokens_per_mb"] == 10240


RENDERER = geometry_train.EXAMPLE_RENDERER


@pytest.mark.parametrize(
    ("overrides", "renderer_name"),
    [
        ({}, RENDERER),
        ({"renderer_name": "qwen3_5"}, "qwen3_5"),
        ({"model": geometry_train.QWEN3_8_27B, "lora": False}, RENDERER),
        ({"model": geometry_train.QWEN4_35B_A3B, "lora": False}, "qwen4_disable_thinking"),
        ({"model": "Qwen/Qwen3-VL-8B-Instruct"}, None),
    ],
)
def test_a_model_whose_default_renderer_thinks_takes_one_without_thinking(monkeypatch, overrides, renderer_name):
    seen = []
    monkeypatch.setattr(geometry_train, "GeometryTask", lambda **kwargs: SimpleNamespace(**kwargs))
    monkeypatch.setattr(geometry_train, "train", lambda config, task: seen.append((config, task)))

    geometry_train.main(geometry_train.Config(**overrides))

    [(config, task)] = seen
    assert (config.job_config, config.renderer_name) == (None, renderer_name)
    assert task.model == config.model


@pytest.mark.parametrize(
    ("overrides", "image_tag"),
    [
        ({}, geometry_train.EXAMPLE_IMAGE_TAG),
        ({"model": geometry_train.QWEN3_8_27B, "lora": False}, geometry_train.EXAMPLE_IMAGE_TAG),
        ({"debug_image_tag": "release_other"}, "release_other"),
        ({"model": geometry_train.QWEN4_35B_A3B, "lora": False}, None),
        ({"model": geometry_train.QWEN4_35B_A3B, "lora": False, "debug_image_tag": "release_other"}, "release_other"),
    ],
)
def test_only_the_example_models_default_to_the_examples_release_image(monkeypatch, overrides, image_tag):
    from recipes.rl_quickstart import runner

    monkeypatch.setenv("CORTEX_TRAINING_ENABLE_DEBUG_OPTIONS", "0")
    seen = []
    monkeypatch.setattr(geometry_train, "GeometryTask", lambda **kwargs: SimpleNamespace(**kwargs))
    monkeypatch.setattr(geometry_train, "train", lambda config, task: seen.append(config))

    geometry_train.main(geometry_train.Config(**overrides))

    [config] = seen
    assert runner.job_body(config).get("debug") == ({"job": {"image_tag": image_tag}} if image_tag else None)
    assert geometry_train.EXAMPLE_IMAGE_TAG.startswith("release_")


class _Tokenizer:
    def encode(self, text, add_special_tokens=False):
        return [ord(character) for character in text]


def _task():
    task = geometry.GeometryTask(model="m")
    processor = SimpleNamespace(
        image_token="<IMG>",
        image_token_id=7,
        tokenizer=_Tokenizer(),
        apply_chat_template=lambda messages, **kwargs: "<s>user\n<IMG>"
        + messages[0]["content"][1]["text"]
        + "</s>\n<s>assistant\n",
    )
    task.__dict__["processor"] = processor
    return task


def test_a_prompt_is_the_text_around_the_diagram_and_trains_on_its_bytes():
    task = _task()
    problem = geometry.GeometryProblem(b"\x89PNGdiagram", "png", "Find x.", "48")

    prompt = task.build_prompt(problem, renderer=None)

    before, image, after = prompt.model_input.chunks
    assert "".join(map(chr, before.tokens)) == "<s>user\n"
    assert (image.data, image.format) == (b"\x89PNGdiagram", "png")
    assert "".join(map(chr, after.tokens)).startswith("Find x.\n\n" + geometry.INSTRUCTION)
    assert (prompt.kind, prompt.token_id, prompt.media) == ("image", 7, None)
