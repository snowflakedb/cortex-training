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


def test_the_flash_next_job_trains_without_sequence_parallelism_in_one_window():
    body = json.loads(open(geometry_train.FLASH_NEXT_JOB).read())
    sub_jobs = {sub["job_type"]: sub for sub in body["sub_job_configs"]}
    training = sub_jobs["training"]["training_config"]
    sampling = sub_jobs["sampling"]["inference_config"]

    assert {sub["model_name"] for sub in sub_jobs.values()} == {geometry_train.FLASH_NEXT}
    assert training["sp_size"] == 1
    assert training["ds_config"]["train_batch_size"] == training["n_gpus"]
    assert sampling["max_seq_len"] == training["max_seq_len"]
    assert training["peft_config"] == sampling["peft_config"]


def test_the_flash_next_sampler_loads_without_vllm_s_shard_check():
    body = json.loads(open(geometry_train.FLASH_NEXT_JOB).read())
    [sampling] = [sub for sub in body["sub_job_configs"] if sub["job_type"] == "sampling"]
    engine = sampling["inference_config"]["vllm_config"]["extra_engine_kwargs"]

    assert engine["model_loader_extra_config"] == {"enable_weights_track": False}


@pytest.mark.parametrize(
    ("overrides", "job_config", "renderer_name"),
    [
        ({}, geometry_train.FLASH_NEXT_JOB, geometry_train.FLASH_NEXT_RENDERER),
        ({"job_config": "mine.json"}, "mine.json", geometry_train.FLASH_NEXT_RENDERER),
        ({"renderer_name": "qwen3_5"}, geometry_train.FLASH_NEXT_JOB, "qwen3_5"),
        ({"job_id": "job-1"}, None, geometry_train.FLASH_NEXT_RENDERER),
        ({"model": "Qwen/Qwen3-VL-8B-Instruct"}, None, None),
    ],
)
def test_flash_next_runs_take_the_examples_job_and_renderer(monkeypatch, overrides, job_config, renderer_name):
    seen = []
    monkeypatch.setattr(geometry_train, "GeometryTask", lambda **kwargs: SimpleNamespace(**kwargs))
    monkeypatch.setattr(geometry_train, "train", lambda config, task: seen.append((config, task)))

    geometry_train.main(geometry_train.Config(**overrides))

    [(config, task)] = seen
    assert (config.job_config, config.renderer_name) == (job_config, renderer_name)
    assert task.model == config.model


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
