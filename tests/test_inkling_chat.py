"""Tests for ``recipes.inkling_chat``, the Inkling 2 chat codec the recipes share: its ids and tiles (the parts
Geometry3K uses) and the template's ids for rows whose images are files (what the Inkling SFT task uses). The ids are
checked on the tiny tokenizer in tests/inkling_tokenizer.py, which carries Inkling 2 Small's vendored chat template
(tests/fixtures/chat_templates/inkling-2-small.jinja)."""

from __future__ import annotations

import io
import math

import pytest

pytest.importorskip("PIL")
from PIL import Image  # noqa: E402

from recipes import inkling_chat as ic  # noqa: E402
from tests.inkling_tokenizer import vendored_inkling_tokenizer  # noqa: E402

PAD = "<|unused_200054|>"
SIZES = [(1, 1), (39, 41), (40, 40), (41, 39), (80, 81), (640, 480)]


@pytest.fixture(scope="module")
def tok():
    return vendored_inkling_tokenizer()


def _png(width: int, height: int, colour=(10, 20, 30)) -> bytes:
    buffer = io.BytesIO()
    Image.new("RGB", (width, height), colour).save(buffer, format="PNG")
    return buffer.getvalue()


def test_ids(tok):
    assert (ic.IMAGE_MARKER_ID, ic.IMAGE_PAD_ID, ic.MESSAGE_MODEL_ID, ic.EOS_ID, ic.TILE) == (
        200005,
        200054,
        200001,
        200006,
        40,
    )
    assert tok.convert_tokens_to_ids(
        ["<|content_image|>", PAD, "<|message_model|>", "<|content_model_end_sampling|>"]
    ) == [
        ic.IMAGE_MARKER_ID,
        ic.IMAGE_PAD_ID,
        ic.MESSAGE_MODEL_ID,
        ic.EOS_ID,
    ]


@pytest.mark.parametrize("width,height", SIZES)
def test_tiles(width, height):
    assert ic.tiles(_png(width, height)) == math.ceil(height / 40) * math.ceil(width / 40)


@pytest.mark.parametrize("width,height", SIZES)
def test_tile_count_is_the_png_tile_count(width, height):
    expected = math.ceil(height / 40) * math.ceil(width / 40)
    assert ic.tile_count(width, height) == expected == ic.tiles(_png(width, height))


@pytest.mark.parametrize(
    "part,is_image",
    [
        ({"type": "image", "image": "a.png"}, True),
        ({"type": "input_image", "image_url": "a.png"}, True),
        ({"type": "image_url", "image_url": {"url": "a.png"}}, True),
        ({"type": "text", "text": "a.png"}, False),
        ("a.png", False),
    ],
)
def test_is_image_part(part, is_image):
    assert ic.is_image_part(part) is is_image


def _file_image_messages() -> list[dict]:
    return [
        {"role": "user", "content": [{"type": "image", "image": "a.png"}, {"type": "text", "text": "Look."}]},
        {
            "role": "assistant",
            "content": "Calling.",
            "tool_calls": [{"id": "c", "type": "function", "function": {"name": "f", "arguments": '{"x": 1}'}}],
        },
        {"role": "tool", "tool_call_id": "c", "content": [{"type": "image", "image": "b.png"}]},
        {"role": "assistant", "content": "Done."},
    ]


def test_training_ids_with_tiles_gives_each_image_its_pads_in_order(tok):
    messages = _file_image_messages()
    ids = ic.training_ids_with_tiles(messages, tok, [6, 2])

    text = tok.apply_chat_template(ic._canonical(messages), tokenize=False, reasoning_effort="none")
    first, second, rest = text.split("<|content_image|>" + PAD)
    rebuilt = first + "<|content_image|>" + PAD * 6 + second + "<|content_image|>" + PAD * 2 + rest
    assert ids == tok.encode(rebuilt, add_special_tokens=False)
    markers = [i for i, token in enumerate(ids) if token == ic.IMAGE_MARKER_ID]
    assert [ids[i + 1 : i + 1 + n] for i, n in zip(markers, [6, 2])] == [[ic.IMAGE_PAD_ID] * 6, [ic.IMAGE_PAD_ID] * 2]
    assert ids.count(ic.IMAGE_PAD_ID) == 8


def test_training_ids_with_tiles_takes_tool_arguments_as_a_string_or_an_object(tok):
    as_string = _file_image_messages()
    as_object = _file_image_messages()
    as_object[1]["tool_calls"][0]["function"]["arguments"] = {"x": 1}
    assert ic.training_ids_with_tiles(as_string, tok, [1, 1]) == ic.training_ids_with_tiles(as_object, tok, [1, 1])
    assert as_string[1]["tool_calls"][0]["function"]["arguments"] == '{"x": 1}'  # the caller's messages are kept
    as_string[1]["tool_calls"][0]["function"]["arguments"] = "{x"
    with pytest.raises(ValueError, match="tool call arguments are not JSON"):
        ic.training_ids_with_tiles(as_string, tok, [1, 1])


def test_training_ids_with_tiles_without_images_or_messages(tok):
    messages = [{"role": "user", "content": "Q?"}, {"role": "assistant", "content": "A."}]
    text = tok.apply_chat_template(messages, tokenize=False, reasoning_effort="high")
    assert ic.training_ids_with_tiles(messages, tok, [], reasoning_effort="high") == tok.encode(
        text, add_special_tokens=False
    )
    assert ic.training_ids_with_tiles([], tok, []) == []


@pytest.mark.parametrize("image_tiles", [[1], [1, 1, 1]])
def test_training_ids_with_tiles_refuses_a_tile_list_of_another_length(tok, image_tiles):
    with pytest.raises(ValueError, match="the template rendered"):
        ic.training_ids_with_tiles(_file_image_messages(), tok, image_tiles)


def test_training_ids_with_tiles_refuses_an_image_in_a_system_or_assistant_message(tok):
    messages = _file_image_messages()
    messages[3]["content"] = [{"type": "image", "image": "c.png"}]
    with pytest.raises(ValueError, match="message 3: an image in an assistant message is not supported"):
        ic.training_ids_with_tiles(messages, tok, [1, 1, 1])
    system = [{"role": "system", "content": [{"type": "image", "image": "s.png"}]}] + _file_image_messages()
    with pytest.raises(ValueError, match="message 0: an image in a system message is not supported"):
        ic.training_ids_with_tiles(system, tok, [1, 1, 1])


@pytest.mark.parametrize(
    ("model", "expected"),
    [
        ("thinkingmachines/Inkling-2-Small-MXFP8", True),
        ("/models/inkling2-small", True),
        ("org/inkling_2_small_finetune", True),
        ("org/Inkling-1-Base", False),
        ("Qwen/Qwen3.6-35B-A3B", False),
    ],
)
def test_one_inkling_2_name_check_for_hub_ids_and_directories(model, expected):
    from recipes.inkling_chat import is_inkling_2
    from recipes.inkling_image_tag import check_inkling_image_tag
    from recipes.rl_quickstart import runner
    from recipes.rl_quickstart.geometry_grpo.task import is_inkling

    assert is_inkling_2(model) is expected
    # The Geometry3K prompts, the RL runner's renderer fallback and the image-tag refusal all take the same names.
    assert is_inkling(model) is expected and runner._is_inkling_2(model) is expected
    if expected:
        with pytest.raises(ValueError, match="Inkling 2 image support"):
            check_inkling_image_tag(model, None)
    else:
        check_inkling_image_tag(model, None)
