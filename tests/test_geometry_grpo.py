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


@pytest.mark.parametrize(("model", "lora"), sorted(geometry_train.EXAMPLE_JOBS))
def test_each_example_job_is_its_models_and_modes_and_fits_an_image_in_a_window(model, lora):
    body = json.loads(open(geometry_train.EXAMPLE_JOBS[(model, lora)]).read())
    sub_jobs = {sub["job_type"]: sub for sub in body["sub_job_configs"]}
    training = sub_jobs["training"]["training_config"]
    sampling = sub_jobs["sampling"]["inference_config"]

    assert {sub["model_name"] for sub in sub_jobs.values()} == {model}
    assert ("peft_config" in training, "peft_config" in sampling) == (lora, lora)
    assert sampling["max_seq_len"] <= training["max_seq_len"]
    assert "vision.modality" not in (training.get("model_options") or {})
    if training.get("sp_size", 1) > 1:
        assert training["mb_spec"]["max_tokens_per_mb"] >= 32768


LORA_JOB = geometry_train.EXAMPLE_JOBS[(geometry_train.QWEN3_6_35B_A3B, True)]
RENDERER = geometry_train.EXAMPLE_RENDERER


@pytest.mark.parametrize(
    ("overrides", "job_config", "renderer_name"),
    [
        ({}, LORA_JOB, RENDERER),
        ({"job_config": "mine.json"}, "mine.json", RENDERER),
        ({"renderer_name": "qwen3_5"}, LORA_JOB, "qwen3_5"),
        ({"job_id": "job-1"}, None, RENDERER),
        (
            {"model": geometry_train.QWEN3_8_27B, "lora": False},
            geometry_train.EXAMPLE_JOBS[(geometry_train.QWEN3_8_27B, False)],
            RENDERER,
        ),
        ({"model": "Qwen/Qwen3-VL-8B-Instruct"}, None, None),
    ],
)
def test_example_models_take_the_examples_job_and_renderer(monkeypatch, overrides, job_config, renderer_name):
    seen = []
    monkeypatch.setattr(geometry_train, "GeometryTask", lambda **kwargs: SimpleNamespace(**kwargs))
    monkeypatch.setattr(geometry_train, "train", lambda config, task: seen.append((config, task)))

    geometry_train.main(geometry_train.Config(**overrides))

    [(config, task)] = seen
    assert (config.job_config, config.renderer_name) == (job_config, renderer_name)
    assert task.model == config.model


def test_a_default_run_takes_the_examples_release_image(monkeypatch):
    from recipes.rl_quickstart import runner

    monkeypatch.setenv("CORTEX_TRAINING_ENABLE_DEBUG_OPTIONS", "0")
    body = runner.job_body(geometry_train.Config(job_config=LORA_JOB))

    assert body["debug"] == {"job": {"image_tag": geometry_train.EXAMPLE_IMAGE_TAG}}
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
