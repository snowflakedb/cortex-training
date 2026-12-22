import json
import os
from pathlib import Path
from types import SimpleNamespace

import pytest

pytest.importorskip("chz")
pytest.importorskip("tinker_cookbook")

from recipes import inkling_chat  # noqa: E402
from recipes.rl_quickstart.geometry_grpo import task as geometry  # noqa: E402
from recipes.rl_quickstart.geometry_grpo import train as geometry_train  # noqa: E402
from tests.inkling_tokenizer import INKLING_TEMPLATE  # noqa: E402
from tests.inkling_tokenizer import vendored_inkling_tokenizer  # noqa: E402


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


# A stand-in for an image with Inkling 2 image support: the example names none.
INKLING_IMAGE_TAG = "release_inkling"


@pytest.mark.parametrize("tag", ["default", None, ""])
@pytest.mark.parametrize("lora", [True, False])
def test_an_inkling_run_without_an_image_tag_is_refused_before_any_job(monkeypatch, lora, tag):
    monkeypatch.setattr(geometry_train, "GeometryTask", lambda **kwargs: pytest.fail("built the task"))
    monkeypatch.setattr(geometry_train, "train", lambda config, task: pytest.fail("created a job"))
    # The example's Qwen tag (the default), or no tag at all: neither names an image with Inkling 2 support.
    settings = {} if tag == "default" else {"debug_image_tag": tag}

    with pytest.raises(ValueError, match="debug_image_tag="):
        geometry_train.main(geometry_train.Config(model=geometry_train.INKLING_2_SMALL, lora=lora, **settings))


def test_an_inkling_run_with_an_image_tag_goes_ahead(monkeypatch):
    seen = []
    monkeypatch.setattr(geometry_train, "GeometryTask", lambda **kwargs: SimpleNamespace(**kwargs))
    monkeypatch.setattr(geometry_train, "train", lambda config, task: seen.append(config))

    geometry_train.main(
        geometry_train.Config(model=geometry_train.INKLING_2_SMALL, debug_image_tag=INKLING_IMAGE_TAG)
    )

    [config] = seen
    assert config.debug_image_tag == INKLING_IMAGE_TAG


@pytest.mark.parametrize("model", geometry_train.EXAMPLE_MODELS)
def test_a_qwen_run_keeps_the_examples_image_tag(monkeypatch, model):
    seen = []
    monkeypatch.setattr(geometry_train, "GeometryTask", lambda **kwargs: SimpleNamespace(**kwargs))
    monkeypatch.setattr(geometry_train, "train", lambda config, task: seen.append(config))

    geometry_train.main(geometry_train.Config(model=model))

    [config] = seen
    assert config.debug_image_tag == geometry_train.EXAMPLE_IMAGE_TAG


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


# Inkling 2 Small's chat template, vendored from thinkingmachines/Inkling-2-Small-MXFP8 (the checkpoint's tokenizer
# files), defines the prompt layout. The layout tests put it on the tiny tokenizer in tests/inkling_tokenizer.py.
# INKLING_TOKENIZER_PATH, set to a local copy of the checkpoint's tokenizer files, also runs the prompt-layout test
# on the real tokenizer; that variant skips when it is not set.
INKLING_TOKENIZER_ENV = "INKLING_TOKENIZER_PATH"


def _png(width, height):
    import io

    from PIL import Image

    out = io.BytesIO()
    Image.new("RGB", (width, height), "white").save(out, format="PNG")
    return out.getvalue()


def _real_inkling_tokenizer():
    path = os.environ.get(INKLING_TOKENIZER_ENV)
    if not path:
        pytest.skip(f"{INKLING_TOKENIZER_ENV} is not set to the Inkling 2 Small tokenizer's directory")
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(path)
    # The vendored template is the checkpoint's, byte for byte.
    assert (Path(path) / "chat_template.jinja").read_bytes() == INKLING_TEMPLATE.read_bytes()
    return tokenizer


@pytest.fixture(params=["vendored", "real"])
def inkling_tokenizer(request):
    return vendored_inkling_tokenizer() if request.param == "vendored" else _real_inkling_tokenizer()


def _inkling_task(tokenizer):
    task = geometry.GeometryTask(model=geometry_train.INKLING_2_SMALL)
    task.__dict__["tokenizer"] = tokenizer
    return task


def test_the_vendored_inkling_tokenizer_has_the_ids_the_task_reads():
    tokenizer = vendored_inkling_tokenizer()

    ids = tokenizer.convert_tokens_to_ids(["<|content_image|>", "<|unused_200054|>", "<|content_model_end_sampling|>"])
    assert ids == [200005, 200054, 200006]
    assert ids == [inkling_chat.IMAGE_MARKER_ID, inkling_chat.IMAGE_PAD_ID, inkling_chat.EOS_ID]
    assert tokenizer.eos_token_id == 200006
    text = "<|message_user|><|content_text|>Find x.<|end_message|>"
    assert tokenizer.encode(text, add_special_tokens=False) == [200000, 200004, *map(ord, "Find x."), 200010]
    assert tokenizer.decode(tokenizer.encode(text, add_special_tokens=False)) == text


def test_an_inkling_prompt_is_its_template_with_the_diagram_as_one_image_chunk(inkling_tokenizer):
    png = _png(100, 81)  # ceil(81/40) * ceil(100/40) = 3 * 3 tiles, after the marker
    problem = geometry.GeometryProblem(png, "png", "Find x.", "48")

    prompt = _inkling_task(inkling_tokenizer).build_prompt(problem, renderer=None)

    before, image, after = prompt.model_input.chunks
    assert (image.data, image.format, image.expected_tokens) == (png, "png", 10)
    assert (prompt.kind, prompt.token_id, prompt.media) == ("image", 200054, None)
    decode = inkling_tokenizer.decode
    assert decode(list(before.tokens)) == (
        "<|message_system|><|content_text|>Thinking effort level: 0<|end_message|><|message_user|>"
    )
    assert decode(list(after.tokens)) == (
        f"<|end_message|><|message_user|><|content_text|>Find x.\n\n{geometry.INSTRUCTION}<|end_message|>"
    )
    # The chunks are the template's ids with the marker and the tile pads taken out.
    content = [
        {"type": "image", "image": "data:image/png;base64,"},
        {"type": "text", "text": f"Find x.\n\n{geometry.INSTRUCTION}"},
    ]
    text = inkling_tokenizer.apply_chat_template(
        [{"role": "user", "content": content}], add_generation_prompt=True, tokenize=False, reasoning_effort="none"
    )
    ids = inkling_tokenizer.encode(text, add_special_tokens=False)
    assert list(before.tokens) + [200005, 200054] + list(after.tokens) == ids


def test_an_inkling_diagram_in_jpeg_goes_as_png():
    import io

    from PIL import Image

    out = io.BytesIO()
    Image.new("RGB", (40, 41), "white").save(out, format="JPEG")
    problem = geometry.GeometryProblem(out.getvalue(), "jpeg", "Find x.", "48")

    (_, image, _) = _inkling_task(vendored_inkling_tokenizer()).build_prompt(problem, renderer=None).model_input.chunks

    assert (image.format, image.data[:4], image.expected_tokens) == ("png", b"\x89PNG", 3)


def test_an_inkling_prompts_length_is_its_expanded_id_count(inkling_tokenizer):
    png = _png(100, 81)
    problem = geometry.GeometryProblem(png, "png", "Find x.", "48")

    model_input = _inkling_task(inkling_tokenizer).build_prompt(problem, renderer=None).model_input

    before, _, after = model_input.chunks
    # The sampler's ids: the text before, the marker, one pad per tile, then the text after.
    expanded = [*before.tokens, inkling_chat.IMAGE_MARKER_ID, *[inkling_chat.IMAGE_PAD_ID] * 9, *after.tokens]
    assert model_input.length == len(expanded)


def test_inkling_refuses_client_preprocessing():
    with pytest.raises(ValueError, match="media_preprocessing=server only"):
        geometry.GeometryTask(model=geometry_train.INKLING_2_SMALL, media_preprocessing="client")


def test_inkling_takes_no_qwen_renderer_default(monkeypatch):
    seen = []
    monkeypatch.setattr(geometry_train, "GeometryTask", lambda **kwargs: SimpleNamespace(**kwargs))
    monkeypatch.setattr(geometry_train, "train", lambda config, task: seen.append((config, task)))

    geometry_train.main(
        geometry_train.Config(model=geometry_train.INKLING_2_SMALL, debug_image_tag=INKLING_IMAGE_TAG)
    )

    [(config, task)] = seen
    assert (config.renderer_name, task.model) == (None, geometry_train.INKLING_2_SMALL)
    assert task.media_preprocessing == "server"


def test_an_inkling_catalog_job_is_lora_on_h200(catalog_job):
    body = catalog_job(model=geometry_train.INKLING_2_SMALL, lora=True)

    assert {sub["model_name"] for sub in body["sub_job_configs"]} == {geometry_train.INKLING_2_SMALL}
    assert body["hardware"] == "H200"
    assert "peft_config" in _training(body)


@pytest.mark.parametrize("context", ["standard", "long"])
def test_an_inkling_lora_job_keeps_its_lora_layout(catalog_job, context):
    training = _training(catalog_job(model=geometry_train.INKLING_2_SMALL, lora=True, context=context))
    ds = training["ds_config"]

    assert (training["n_gpus"], training["ep_size"], training["sp_size"], training["train_batch_size"]) == (32, 32, 8, 4)
    assert training["optimizer"]["lr"] == 0.0001
    assert ds["zero_optimization"]["stage"] == 2 and "offload_optimizer" not in ds["zero_optimization"]
    assert ds["bf16"] == {"enabled": True}
    assert ds["data_types"] == {"grad_accum_dtype": "fp32"}
    assert training["model_options"]["checkpointing"]["offload"] == (context == "long")
    assert training["peft_config"]["target_modules"] == ["wq_du", "wv_dv"]
    assert not training["peft_config"].get("target_parameters")


@pytest.mark.parametrize(("context", "sp_size", "batch", "offload"), [("standard", 8, 4, False), ("long", 16, 2, True)])
def test_an_inkling_full_weight_job_takes_the_catalog_s_full_layout(catalog_job, context, sp_size, batch, offload):
    body = catalog_job(model=geometry_train.INKLING_2_SMALL, lora=False, context=context)
    training = _training(body)
    sampling = next(sub for sub in body["sub_job_configs"] if sub["job_type"] == "sampling")["inference_config"]
    ds = training["ds_config"]

    assert "peft_config" not in training and "peft_config" not in sampling
    assert (training["n_gpus"], training["ep_size"], training["sp_size"]) == (32, 32, sp_size)
    assert (training["train_batch_size"], ds["train_batch_size"], ds["train_micro_batch_size_per_gpu"]) == (
        batch,
        batch,
        1,
    )
    assert training["attn_implementation"] == "flex_attention"
    assert training["model_options"]["moe"]["comm_backend"] == "uccl"
    assert training["model_options"]["lm_head"] == {"token_chunk_size": 2048}
    assert training["model_options"]["checkpointing"]["offload"] is offload
    assert ds["zero_optimization"]["offload_optimizer"]["device"] == "cpu"
    assert ds["bf16"] == {"enabled": True, "bf16_master_weights_and_grads": True, "bf16_optimizer_states": True}
    assert ds["data_types"] == {"grad_accum_dtype": "bf16"}
    # rl_quickstart/overrides-full.json's GRPO rate.
    assert training["optimizer"]["lr"] == 3e-6
    engine = sampling["vllm_config"]["extra_engine_kwargs"]
    assert engine["tokenizer_mode"] == "inkling" and engine["enable_prefix_caching"] is False


def _main_config(monkeypatch, **settings):
    seen = []
    monkeypatch.setattr(geometry_train, "GeometryTask", lambda **kwargs: SimpleNamespace(**kwargs))
    monkeypatch.setattr(geometry_train, "train", lambda config, task: seen.append(config))
    if settings["model"] == geometry_train.INKLING_2_SMALL:
        settings.setdefault("debug_image_tag", INKLING_IMAGE_TAG)
    geometry_train.main(geometry_train.Config(**settings))
    [config] = seen
    return config


@pytest.mark.parametrize("weight_sync_format", [None, "hf"])
def test_an_inkling_full_weight_run_syncs_hf(monkeypatch, weight_sync_format):
    config = _main_config(
        monkeypatch, model=geometry_train.INKLING_2_SMALL, lora=False, weight_sync_format=weight_sync_format
    )

    assert config.weight_sync_format == "hf"


def test_an_inkling_full_weight_run_refuses_a_vllm_sync_before_any_job(monkeypatch):
    monkeypatch.setattr(geometry_train, "train", lambda config, task: pytest.fail("a job was started"))

    with pytest.raises(ValueError, match="weight_sync_format=vllm is refused"):
        geometry_train.main(
            geometry_train.Config(
                model=geometry_train.INKLING_2_SMALL,
                lora=False,
                weight_sync_format="vllm",
                debug_image_tag=INKLING_IMAGE_TAG,
            )
        )


@pytest.mark.parametrize(
    ("model", "lora", "weight_sync_format"),
    [
        (geometry_train.INKLING_2_SMALL, True, None),
        (geometry_train.INKLING_2_SMALL, True, "vllm"),
        (geometry_train.QWEN3_6_35B_A3B, False, None),
        (geometry_train.QWEN3_6_35B_A3B, False, "vllm"),
        (geometry_train.QWEN3_8_27B, False, None),
    ],
)
def test_other_runs_keep_their_weight_sync_format(monkeypatch, model, lora, weight_sync_format):
    config = _main_config(monkeypatch, model=model, lora=lora, weight_sync_format=weight_sync_format)

    assert config.weight_sync_format == weight_sync_format


def test_evaluate_geometry3k_takes_the_examples_inkling_prompts_without_a_renderer(monkeypatch):
    """recipes.inference.evaluate's geometry3k task scores the example's own prompts: for Inkling 2, with no
    non-thinking renderer in tinker-cookbook, its template's prompts with sampling stopping on its eos."""
    from recipes.inference import evaluate
    from recipes.rl_quickstart import runner

    tokenizer = vendored_inkling_tokenizer()
    problem = geometry.GeometryProblem(_png(100, 81), "png", "Find x.", "48")

    def no_renderer(model, renderer_name=None):
        raise ValueError("tinker_cookbook has no disable-thinking renderer")

    monkeypatch.setattr(runner, "build_renderer", no_renderer)
    monkeypatch.setattr(runner, "load_tokenizer", lambda model: tokenizer)
    monkeypatch.setattr(geometry.GeometryTask, "tokenizer", tokenizer)
    monkeypatch.setattr(geometry.GeometryTask, "load", lambda self, *, seed: SimpleNamespace(train=[], test=[(problem, "48")]))

    evaluator = evaluate._geometry3k_evaluator(
        geometry_train.INKLING_2_SMALL, renderer_name=None, max_examples=1, max_tokens=8, temperature=0.0, top_p=1.0
    )

    assert evaluator.prompts == [_inkling_task(tokenizer).model_input(problem)]
    assert evaluator.answers == ["48"]
    assert evaluator.sampling_params == {
        "max_tokens": 8, "temperature": 0.0, "top_p": 1.0, "stop_token_ids": [int(tokenizer.eos_token_id)]
    }  # fmt: skip
