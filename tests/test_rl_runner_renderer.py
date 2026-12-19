from types import SimpleNamespace

import pytest

pytest.importorskip("chz")
pytest.importorskip("tinker_cookbook")

from recipes.rl_quickstart import runner  # noqa: E402


def test_a_model_with_a_renderer_takes_its_tokenizer_and_stops(monkeypatch):
    tokenizer = SimpleNamespace(eos_token_id=200006)
    renderer = SimpleNamespace(get_stop_sequences=lambda: [200006])
    monkeypatch.setattr(runner, "build_renderer", lambda model, renderer_name=None: (tokenizer, renderer, "tml_v0"))
    monkeypatch.setattr(runner, "load_tokenizer", lambda model: pytest.fail("loaded the model's tokenizer"))

    assert runner.tokenizer_and_stops("m", None, builds_own_prompts=True) == (tokenizer, renderer, "tml_v0", [200006])


INKLING = "thinkingmachines/Inkling-2-Small-MXFP8"


def _no_renderer(model, renderer_name=None):
    raise ValueError(f"tinker_cookbook has no recommended renderer for {model!r}")


def test_a_task_that_builds_its_own_prompts_stops_on_the_models_eos_without_a_renderer(monkeypatch):
    tokenizer = SimpleNamespace(eos_token_id=200006)
    monkeypatch.setattr(runner, "build_renderer", _no_renderer)
    monkeypatch.setattr(runner, "load_tokenizer", lambda model: tokenizer)

    assert runner.tokenizer_and_stops(INKLING, None, builds_own_prompts=True) == (tokenizer, None, None, [200006])


@pytest.mark.parametrize("model", ["Qwen/Qwen3-VL-8B-Instruct", "m"])
def test_a_model_other_than_inkling_2_keeps_its_error_without_a_renderer(monkeypatch, model):
    monkeypatch.setattr(runner, "build_renderer", _no_renderer)
    monkeypatch.setattr(runner, "load_tokenizer", lambda model: pytest.fail("loaded the model's tokenizer"))

    with pytest.raises(ValueError, match="no recommended renderer"):
        runner.tokenizer_and_stops(model, None, builds_own_prompts=True)


def test_a_task_that_needs_the_renderer_keeps_its_error_without_one(monkeypatch):
    monkeypatch.setattr(runner, "build_renderer", _no_renderer)
    monkeypatch.setattr(runner, "load_tokenizer", lambda model: pytest.fail("loaded the model's tokenizer"))

    with pytest.raises(ValueError, match="no recommended renderer"):
        runner.tokenizer_and_stops("m", None)


def test_only_geometry3k_says_it_builds_its_own_prompts():
    from recipes.rl_quickstart.geometry_grpo.task import GeometryTask
    from recipes.rl_quickstart.math_grpo.task import MathTask

    assert GeometryTask.builds_own_prompts is True
    assert getattr(MathTask, "builds_own_prompts", False) is False


def test_a_named_renderer_that_fails_is_not_replaced(monkeypatch):
    monkeypatch.setattr(runner, "build_renderer", _no_renderer)

    with pytest.raises(ValueError, match="no recommended renderer"):
        runner.tokenizer_and_stops(INKLING, "tml_v0", builds_own_prompts=True)


def test_the_pad_id_is_the_tokenizers_pad_then_eos_then_the_stop_token():
    assert runner.pad_token_id_for(SimpleNamespace(pad_token_id=5, eos_token_id=6), [7]) == 5
    assert runner.pad_token_id_for(SimpleNamespace(pad_token_id=None, eos_token_id=6), [7]) == 6
    # tinker-cookbook's tml_v0 tokenizer adapter: no pad_token_id, eos_token_id possibly None.
    assert runner.pad_token_id_for(SimpleNamespace(eos_token_id=200006), [200006]) == 200006
    assert runner.pad_token_id_for(SimpleNamespace(eos_token_id=None), ["</s>", 200006]) == 200006


def test_a_pad_or_eos_id_of_zero_is_kept():
    assert runner.pad_token_id_for(SimpleNamespace(pad_token_id=0, eos_token_id=6), [7]) == 0
    assert runner.pad_token_id_for(SimpleNamespace(pad_token_id=None, eos_token_id=0), [7]) == 0
