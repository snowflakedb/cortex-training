# Copyright 2025 Snowflake Inc.
# SPDX-License-Identifier: Apache-2.0

"""Chat SFT rows with images on Inkling 2 Small: ids, image pads and media, the loss mask, the job, and refused rows.

The rows are synthetic, written here. Rows render with Inkling 2 Small's vendored chat template (tests/fixtures/chat_templates/inkling-2-small.jinja, the
one the other Inkling tests use) and a reduced copy of its tokenizer in tests/fixtures/inkling-2-small-tokenizer (from
thinkingmachines/Inkling-2-Small-MXFP8): the real special tokens and ids, and only the vocabulary these rows use, so
they encode to the real ids. Its make_tokenizer.py writes it from the real tokenizer, with the real
tokenizer's ids for these rows in expected_ids.json; set INKLING_TOKENIZER_PATH to the real tokenizer's directory to
check them against it here too.
"""

from __future__ import annotations

import json
import logging
import math
import os
from pathlib import Path

import pytest

for _module in ("chz", "datasets", "jinja2", "PIL", "transformers"):
    pytest.importorskip(_module)
import torch  # noqa: E402

from recipes import inkling_chat  # noqa: E402
from recipes.inkling_image_tag import QWEN_IMAGE_TAG  # noqa: E402
from recipes.sft_quickstart.inkling_sft import task as inkling_task  # noqa: E402
from recipes.sft_quickstart.inkling_sft import train as inkling_train  # noqa: E402
from recipes.sft_quickstart.inkling_sft.task import InklingSFTTask  # noqa: E402
from recipes.sft_quickstart.inkling_sft.task import RowRefused  # noqa: E402
from recipes.sft_quickstart.runner import collate_sequences  # noqa: E402
from recipes.sft_quickstart.runner import job_body  # noqa: E402
from tests.inkling_tokenizer import INKLING_TEMPLATE  # noqa: E402

# A stand-in for an image with Inkling 2 image support: the example names none.
INKLING_IMAGE_TAG = "release_inkling"

FIXTURES = Path(__file__).resolve().parent / "fixtures"
TOKENIZER = FIXTURES / "inkling-2-small-tokenizer"
MODEL, END, PAD, MARKER = 200001, 200006, 200054, 200005
INKLING_TOKENIZER_ENV = "INKLING_TOKENIZER_PATH"
TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "python",
            "description": "Run a cell.",
            "parameters": {"type": "object", "properties": {"input": {"type": "string"}}},
        },
    }
]


@pytest.fixture(scope="module")
def tokenizer():
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(TOKENIZER)
    # The fixture has no template of its own: it takes the vendored one the other Inkling tests use.
    assert tokenizer.chat_template is None
    tokenizer.chat_template = INKLING_TEMPLATE.read_text()
    return tokenizer


def _image(root: Path, name: str, size: tuple[int, int], fmt: str) -> bytes:
    from PIL import Image

    path = root / "images" / name
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", size, (10, 120, 200)).save(path, format=fmt)
    return path.read_bytes()


def _agent_row(**meta) -> dict:
    return {
        "id": "agent#0",
        "images": ["images/head.png", "images/wrist.jpg"],
        "tools": TOOLS,
        "messages": [
            {"role": "system", "content": "You control a robot."},
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": "images/head.png"},
                    {"type": "text", "text": "Read TASK.md."},
                ],
            },
            {
                "role": "assistant",
                "content": "Looking.",
                "reasoning_content": "The cup is left.",
                "tool_calls": [
                    {"id": "call_1", "type": "function", "function": {"name": "python", "arguments": {"input": "look()"}}}
                ],
            },
            {
                "role": "tool",
                "tool_call_id": "call_1",
                "content": [{"type": "image", "image": "images/wrist.jpg"}, {"type": "text", "text": "Cell 1 done"}],
            },
            {"role": "assistant", "content": "Done."},
        ],
        "meta": meta,
    }


def _qa_row(row_id="qa#0", **meta) -> dict:
    return {
        "id": row_id,
        "messages": [
            {"role": "user", "content": "Q1?"},
            {"role": "assistant", "content": "A1."},
            {"role": "user", "content": "Q2?"},
            {"role": "assistant", "content": "A2."},
        ],
        "meta": meta,
    }


def _task(tmp_path, tokenizer, rows, **settings) -> InklingSFTTask:
    data = tmp_path / "rows.jsonl"
    data.write_text("".join(json.dumps(row) + "\n" for row in rows))
    task = InklingSFTTask(data=str(data), image_root=str(tmp_path), tokenizer_path=str(TOKENIZER), **settings)
    task._tokenizer = tokenizer
    return task


@pytest.fixture
def images(tmp_path):
    # head.png is 100 wide, 50 high: 2 x 3 tiles; wrist.jpg is 81 wide, 40 high: 1 x 3 tiles.
    return [_image(tmp_path, "head.png", (100, 50), "PNG"), _image(tmp_path, "wrist.jpg", (81, 40), "JPEG")]


def _expected_ids(tokenizer, row, tiles, reasoning_effort="none") -> list[int]:
    text = tokenizer.apply_chat_template(
        row["messages"], tools=row.get("tools"), tokenize=False, reasoning_effort=reasoning_effort
    )
    ids = tokenizer.encode(text, add_special_tokens=False)
    out, seen = [], 0
    for position, token in enumerate(ids):
        if token == PAD and ids[position - 1] == MARKER:
            out.extend([PAD] * tiles[seen])
            seen += 1
        else:
            out.append(token)
    assert seen == len(tiles)
    return out


def _spans(ids):
    starts = [i for i, token in enumerate(ids) if token == MODEL and (i == 0 or ids[i - 1] in (END, 200010))]
    spans, position = [], 0
    for start in starts:
        if start < position:
            continue
        end = ids.index(END, start) + 1
        spans.append((start, end))
        position = end
    return spans


def _template_ids(tokenizer, row, reasoning_effort) -> list[int]:
    text = tokenizer.apply_chat_template(
        row["messages"], tools=row.get("tools"), tokenize=False, reasoning_effort=reasoning_effort
    )
    return tokenizer.encode(text, add_special_tokens=False)


class TestTokenizerFixture:
    def test_it_is_small(self):
        assert sum(path.stat().st_size for path in TOKENIZER.iterdir() if path.is_file()) < 100_000

    def test_special_tokens_have_inkling_2s_ids(self, tokenizer):
        assert tokenizer.pad_token_id == 199999
        assert tokenizer.eos_token_id == END == inkling_chat.EOS_ID
        assert tokenizer.convert_tokens_to_ids(
            ["<|message_model|>", "<|content_image|>", "<|unused_200054|>", "<|message_user|>", "<|end_message|>"]
        ) == [MODEL, MARKER, PAD, 200000, 200010]
        assert (MODEL, MARKER, PAD) == (inkling_chat.MESSAGE_MODEL_ID, inkling_chat.IMAGE_MARKER_ID, inkling_chat.IMAGE_PAD_ID)

    @pytest.mark.parametrize("effort", ["none", "high"])
    @pytest.mark.parametrize("name", ["agent", "qa"])
    def test_test_rows_encode_to_the_real_tokenizers_ids(self, tokenizer, name, effort):
        expected = json.loads((TOKENIZER / "expected_ids.json").read_text())[f"{name}/{effort}"]
        row = _agent_row() if name == "agent" else _qa_row()
        assert _template_ids(tokenizer, row, effort) == expected

    @pytest.mark.parametrize("effort", ["none", "high"])
    @pytest.mark.parametrize("name", ["agent", "qa"])
    def test_expected_ids_are_the_real_tokenizers(self, name, effort):
        path = os.environ.get(INKLING_TOKENIZER_ENV)
        if not path:
            pytest.skip(f"{INKLING_TOKENIZER_ENV} is not set to the Inkling 2 Small tokenizer's directory")
        from transformers import AutoTokenizer

        real = AutoTokenizer.from_pretrained(path)
        expected = json.loads((TOKENIZER / "expected_ids.json").read_text())[f"{name}/{effort}"]
        row = _agent_row() if name == "agent" else _qa_row()
        assert _template_ids(real, row, effort) == expected


class TestRows:
    def test_ids_are_the_template_with_one_pad_per_tile_png_and_jpeg(self, tmp_path, tokenizer, images):
        row = _agent_row()
        sequence = _task(tmp_path, tokenizer, [row]).encode(0, max_seq_len=65536)
        assert sequence.input_ids == _expected_ids(tokenizer, row, [6, 3])
        # The real tokenizer's ids, with the two images' pads expanded.
        real = json.loads((TOKENIZER / "expected_ids.json").read_text())["agent/none"]
        marker = [i for i, token in enumerate(real) if token == MARKER]
        assert len(marker) == 2 and all(real[i + 1] == PAD for i in marker)
        expanded = real[: marker[0] + 1] + [PAD] * 6 + real[marker[0] + 2 : marker[1] + 1] + [PAD] * 3 + real[marker[1] + 2 :]
        assert sequence.input_ids == expanded
        runs = inkling_task.image_runs(sequence.input_ids)
        assert [end - start for start, end in runs] == [
            math.ceil(50 / 40) * math.ceil(100 / 40),
            math.ceil(40 / 40) * math.ceil(81 / 40),
        ]
        assert all(sequence.input_ids[start - 1] == MARKER for start, _ in runs)
        assert sequence.input_ids.count(PAD) == 9

    def test_images_travel_as_their_file_bytes_in_order(self, tmp_path, tokenizer, images):
        sequence = _task(tmp_path, tokenizer, [_agent_row()]).encode(0, max_seq_len=65536)
        assert sequence.media.kind == "image" and sequence.media.token_id == PAD
        assert sequence.media.items == tuple(images)
        assert sequence.media.preprocessing == "server"

    def test_token_types_are_one_exactly_on_the_pads_and_padding_is_unsupervised(self, tmp_path, tokenizer, images):
        task = _task(tmp_path, tokenizer, [_agent_row(), _qa_row()])
        sequences = [task.encode(0, max_seq_len=65536), task.encode(1, max_seq_len=65536)]
        kwargs, context = collate_sequences(sequences, pad_token_id=tokenizer.pad_token_id, max_seq_len=65536)
        ids = kwargs["input_ids"]
        assert torch.equal(kwargs["mm_token_type_ids"], (ids == PAD).long())
        assert int(kwargs["mm_token_type_ids"].sum()) == 9
        assert kwargs["image_row_ids"].tolist() == [0, 0]
        assert [bytes(item.numpy().tobytes()) for item in kwargs["image_bytes"]] == images
        short = len(sequences[1].input_ids)
        assert ids[1, short:].eq(tokenizer.pad_token_id).all()
        assert context["loss_mask"][1, short - 1 :].eq(0).all()

    def test_one_thinking_effort_for_every_row(self, tmp_path, tokenizer, images):
        rows = [_agent_row(), _qa_row()]
        task = _task(tmp_path, tokenizer, rows, reasoning_effort="high")
        assert task.encode(1, max_seq_len=65536).input_ids == _expected_ids(tokenizer, rows[1], [], "high")
        assert task.encode(0, max_seq_len=65536).input_ids == _expected_ids(tokenizer, rows[0], [6, 3], "high")
        assert task.encode(1, max_seq_len=65536).input_ids != _qa_task_ids(tmp_path, tokenizer, rows[1])

    def test_image_paths_fall_back_to_the_parts(self, tmp_path, tokenizer, images):
        row = _agent_row()
        del row["images"]
        assert _task(tmp_path, tokenizer, [row]).encode(0, max_seq_len=65536).media.items == tuple(images)

    def test_a_text_row_has_no_media(self, tmp_path, tokenizer):
        assert _task(tmp_path, tokenizer, [_qa_row()]).encode(0, max_seq_len=65536).media is None

    def test_an_image_that_is_not_an_rgb_png_or_jpeg_travels_as_an_rgb_png(self, tmp_path, tokenizer, images):
        import io

        from PIL import Image

        # head.png again, as an RGBA PNG: the same size and tiles, its pixels sent as an RGB PNG.
        Image.new("RGBA", (100, 50), (10, 120, 200, 255)).save(tmp_path / "images" / "head.png", format="PNG")
        sequence = _task(tmp_path, tokenizer, [_agent_row()]).encode(0, max_seq_len=65536)
        head, wrist = sequence.media.items
        assert wrist == images[1]
        with Image.open(io.BytesIO(head)) as image:
            assert (image.format, image.mode, image.size) == ("PNG", "RGB", (100, 50))
        assert [end - start for start, end in inkling_task.image_runs(sequence.input_ids)] == [6, 3]


def _qa_task_ids(tmp_path, tokenizer, row):
    return _expected_ids(tokenizer, row, [])


def _weights(sequence) -> list[float]:
    """The per-token weights the loss mask shifts: weights[i + 1] = loss_mask[i]."""
    return [0.0] + sequence.loss_mask[:-1]


class TestLossMask:
    def _encode(self, tmp_path, tokenizer, row, **settings):
        sequence = _task(tmp_path, tokenizer, [row], **settings).encode(0, max_seq_len=65536)
        return sequence, _spans(sequence.input_ids)

    def test_every_turn_from_its_role_token_through_its_end_shifted(self, tmp_path, tokenizer, images):
        sequence, spans = self._encode(tmp_path, tokenizer, _agent_row())
        assert len(spans) == 2
        expected = [0.0] * len(sequence.input_ids)
        for start, end in spans:
            expected[start:end] = [1.0] * (end - start)
            assert sequence.input_ids[start] == MODEL and sequence.input_ids[end - 1] == END
        assert sequence.loss_mask == expected[1:] + [0.0]
        assert sequence.loss_mask[-1] == 0.0

    def test_supervise_turns_picks_exactly_those_turns(self, tmp_path, tokenizer):
        sequence, spans = self._encode(tmp_path, tokenizer, _qa_row(supervise_turns=[0]))
        weights = _weights(sequence)
        assert set(weights[spans[0][0] : spans[0][1]]) == {1.0}
        assert set(weights[spans[1][0] : spans[1][1]]) == {0.0}

    def test_loss_weight_weights_the_supervised_tokens(self, tmp_path, tokenizer):
        sequence, spans = self._encode(tmp_path, tokenizer, _qa_row(loss_weight=0.25))
        weights = _weights(sequence)
        assert {weights[i] for start, end in spans for i in range(start, end)} == {0.25}
        assert sum(weights) == pytest.approx(0.25 * sum(end - start for start, end in spans))

    def test_a_row_without_a_loss_weight_weighs_one(self, tmp_path, tokenizer, images):
        for row in (_qa_row(), _agent_row()):
            sequence, spans = self._encode(tmp_path, tokenizer, row)
            assert {_weights(sequence)[i] for start, end in spans for i in range(start, end)} == {1.0}

    def test_supervise_turns_and_loss_weight_together(self, tmp_path, tokenizer):
        sequence, spans = self._encode(tmp_path, tokenizer, _qa_row(supervise_turns=[1], loss_weight=2.0))
        weights = _weights(sequence)
        assert set(weights[spans[0][0] : spans[0][1]]) == {0.0}
        assert set(weights[spans[1][0] : spans[1][1]]) == {2.0}

    def test_bad_supervise_turns_are_refused(self, tmp_path, tokenizer):
        with pytest.raises(RowRefused, match=r"^qa#0: supervise_turns \[2\] vs 2"):
            self._encode(tmp_path, tokenizer, _qa_row(supervise_turns=[2]))

    def test_the_task_trains_on_the_runners_default_loss(self, tmp_path, tokenizer):
        # No step_loss(): the runner trains every step on CausalCrossEntropy, each step's token-weighted mean.
        assert not hasattr(_task(tmp_path, tokenizer, [_qa_row()]), "step_loss")


class TestRefusals:
    def test_an_image_in_an_assistant_message_is_refused_by_name(self, tmp_path, tokenizer, images):
        row = _agent_row()
        row["messages"][2]["content"] = [{"type": "image", "image": "images/head.png"}]
        row["images"] = ["images/head.png", "images/head.png", "images/wrist.jpg"]
        task = _task(tmp_path, tokenizer, [row])
        with pytest.raises(RowRefused, match=r"^agent#0: .*assistant"):
            task.encode(0, max_seq_len=65536)

    def test_a_row_longer_than_the_context_is_refused(self, tmp_path, tokenizer, images):
        task = _task(tmp_path, tokenizer, [_agent_row()])
        n = len(task.encode(0, max_seq_len=65536).input_ids)
        task.encode(0, max_seq_len=n)
        with pytest.raises(RowRefused, match=rf"^agent#0: encodes to {n} tokens.*max_seq_len={n - 1}"):
            task.encode(0, max_seq_len=n - 1)

    def test_a_step_whose_image_crosses_a_window_is_not_refused(self, tmp_path, tokenizer, images):
        # The job lets Inkling 2 images cross sequence-parallel windows: at every sp_size and budget, however the
        # windows cut the images, preflight refuses no step.
        ids = _task(tmp_path, tokenizer, [_agent_row()]).encode(0, max_seq_len=65536).input_ids
        runs = inkling_task.image_runs(ids)
        cutting = next(sp for sp in range(2, len(ids)) if any(
            start // -(-len(ids) // sp) != (end - 1) // -(-len(ids) // sp) for start, end in runs
        ))
        for sp in (cutting, 2, 8):
            for budget in (1, inkling_task.DEFAULT_MAX_TOKENS_PER_MB):
                task = _task(tmp_path, tokenizer, [_agent_row(), _qa_row()], sp_size=sp, max_tokens_per_mb=budget)
                task.preflight(n_train=4, max_seq_len=65536, train_batch_size=2)

    def test_preflight_refuses_fewer_rows_a_step_than_data_parallel_shards(self, tmp_path, tokenizer):
        task = _task(tmp_path, tokenizer, [_qa_row()], sp_size=8, dp_size=4)
        with pytest.raises(ValueError, match=r"train_batch_size=2 is less than .* n_gpus // sp_size = 4: the job"):
            task.preflight(n_train=8, max_seq_len=65536, train_batch_size=2)
        task.preflight(n_train=8, max_seq_len=65536, train_batch_size=4)

    def test_a_row_without_images_passes_preflight(self, tmp_path, tokenizer):
        _task(tmp_path, tokenizer, [_qa_row()], sp_size=8, max_tokens_per_mb=1).preflight(n_train=1, max_seq_len=65536)

    @pytest.mark.parametrize("setting", ["max_tokens_per_mb", "dp_size", "sp_size"])
    def test_sizes_must_be_positive(self, tmp_path, tokenizer, setting):
        with pytest.raises(ValueError, match=f"{setting} must be at least 1"):
            _task(tmp_path, tokenizer, [_qa_row()], **{setting: 0})

    def test_images_must_be_the_parts_own_paths_in_order(self, tmp_path, tokenizer, images):
        swapped = _agent_row()
        swapped["images"] = ["images/wrist.jpg", "images/head.png"]
        with pytest.raises(
            RowRefused, match=r"^agent#0: images\[0\] is 'images/wrist.jpg' but image part 0 is 'images/head.png'$"
        ):
            _task(tmp_path, tokenizer, [swapped]).encode(0, max_seq_len=65536)

    def test_preflight_names_every_refused_row(self, tmp_path, tokenizer, images):
        bad = _agent_row()
        bad["messages"][4]["content"] = [{"type": "image", "image": "images/head.png"}]
        bad["images"] = ["images/head.png", "images/wrist.jpg", "images/head.png"]
        unnamed = _qa_row(row_id=None)
        task = _task(tmp_path, tokenizer, [_qa_row(), bad, unnamed])
        with pytest.raises(RowRefused) as error:
            task.preflight(n_train=10, max_seq_len=30)
        lines = str(error.value).splitlines()
        assert lines[0] == "3 of 3 rows would be refused:"
        assert lines[1].startswith("qa#0: encodes to")
        assert lines[2].startswith("agent#0: message 4: an image in an assistant message")
        assert lines[3].startswith("row 2: encodes to")

    def test_an_unknown_role_is_refused_by_name(self, tmp_path, tokenizer):
        row = _qa_row()
        row["messages"].insert(1, {"role": "function", "content": "result"})
        with pytest.raises(RowRefused, match=r"^qa#0: TemplateError: Unknown message role: function$"):
            _task(tmp_path, tokenizer, [row]).encode(0, max_seq_len=65536)

    def test_other_malformed_rows_are_refused_by_name(self, tmp_path, tokenizer, images):
        no_messages = {"id": "empty#0", "meta": {}}
        pathless = _qa_row(row_id="pathless#0")
        pathless["messages"][0]["content"] = [{"type": "image"}, {"type": "text", "text": "Q1?"}]
        arguments = _agent_row()
        arguments["id"] = "args#0"
        arguments["messages"][2]["tool_calls"][0]["function"]["arguments"] = "[1, 2]"
        task = _task(tmp_path, tokenizer, [no_messages, pathless, arguments, ["not", "a", "row"]])
        with pytest.raises(RowRefused) as error:
            task.preflight(n_train=4, max_seq_len=65536)
        lines = str(error.value).splitlines()
        assert lines[0] == "4 of 4 rows would be refused:"
        assert lines[1].startswith("empty#0: KeyError: ")
        assert lines[2] == "pathless#0: image 0 has no file path"
        assert lines[3] == "args#0: TemplateError: tool call arguments must be an object"
        assert lines[4].startswith("row 3: TypeError: ")

    def test_a_tokenizer_that_does_not_load_fails_once_with_its_own_error(self, tmp_path, monkeypatch):
        data = tmp_path / "rows.jsonl"
        data.write_text("".join(json.dumps(_qa_row(row_id=f"qa#{i}")) + "\n" for i in range(3)))
        task = InklingSFTTask(data=str(data), image_root=None, tokenizer_path=str(tmp_path / "no-tokenizer"))
        calls = []

        def from_pretrained(path):
            calls.append(path)
            raise OSError(f"no tokenizer at {path}")

        import transformers

        monkeypatch.setattr(transformers.AutoTokenizer, "from_pretrained", from_pretrained)
        with pytest.raises(OSError, match="no tokenizer at") as error:
            task.preflight(n_train=3, max_seq_len=65536)
        assert not isinstance(error.value, RowRefused)
        assert len(calls) == 1
        with pytest.raises(OSError, match="no tokenizer at"):
            task.encode(0, max_seq_len=65536)

    def test_preflight_passes_rows_the_job_takes(self, tmp_path, tokenizer, caplog):
        caplog.set_level(logging.INFO)
        _task(tmp_path, tokenizer, [_qa_row()]).preflight(n_train=4, max_seq_len=65536)
        assert "preflight: all 1 rows" in caplog.text


class TestJob:
    @pytest.mark.parametrize(("context", "max_seq_len"), [("standard", 65536), ("long", 262144)])
    def test_the_job_is_the_catalogs_lora_layout(self, context, max_seq_len):
        config = inkling_train.Config(context=context, data="rows.jsonl")
        body = job_body(config)
        (training_sub,) = [sub for sub in body["sub_job_configs"] if sub["job_type"] == "training"]
        training = training_sub["training_config"]
        assert training_sub["model_name"] == "thinkingmachines/Inkling-2-Small-MXFP8"
        assert body["hardware"] == "H200"
        assert training["max_seq_len"] == max_seq_len
        assert training["train_batch_size"] == 4
        assert training["optimizer"]["lr"] == 1e-4
        assert training["peft_config"]["peft_type"] == "Lora"
        assert training["sp_size"] == 8
        assert "fp32_parity" not in json.dumps(body)
        task = inkling_train.make_task(config)
        assert (task.sp_size, task.dp_size) == (8, 4)
        # The catalog's layout has no mb_spec: the job's default micro-batch budget.
        assert "mb_spec" not in training
        assert task.max_tokens_per_mb == inkling_task.DEFAULT_MAX_TOKENS_PER_MB == 10240
        assert task.tokenizer_path == "thinkingmachines/Inkling-2-Small-MXFP8"

    @pytest.mark.parametrize(
        ("context", "max_seq_len", "sp_size", "batch", "offload"),
        [("standard", 65536, 8, 4, False), ("long", 262144, 16, 2, True)],
    )
    def test_a_full_weight_job_is_the_catalogs_full_layout(self, context, max_seq_len, sp_size, batch, offload):
        config = inkling_train.Config(context=context, lora=False, data="rows.jsonl")
        body = job_body(config)
        # A training job alone: no sampler, so nothing to sync weights to during training.
        assert [sub["job_type"] for sub in body["sub_job_configs"]] == ["training"]
        training = body["sub_job_configs"][0]["training_config"]
        ds = training["ds_config"]
        assert body["hardware"] == "H200"
        assert "peft_config" not in training
        assert (training["max_seq_len"], training["n_gpus"], training["ep_size"], training["sp_size"]) == (
            max_seq_len,
            32,
            32,
            sp_size,
        )
        assert (training["train_batch_size"], ds["train_batch_size"], ds["train_micro_batch_size_per_gpu"]) == (
            batch,
            batch,
            1,
        )
        # The full-weight file's own rate.
        assert training["optimizer"]["lr"] == 2e-5
        assert ds["zero_optimization"]["offload_optimizer"]["device"] == "cpu"
        assert ds["bf16"] == {"enabled": True, "bf16_master_weights_and_grads": True, "bf16_optimizer_states": True}
        assert ds["data_types"] == {"grad_accum_dtype": "bf16"}
        assert training["model_options"]["checkpointing"]["offload"] is offload
        assert training["attn_implementation"] == "flex_attention"
        task = inkling_train.make_task(config)
        assert (task.sp_size, task.dp_size) == (sp_size, 32 // sp_size)
        # Neither full-weight file has an mb_spec either: the job's default micro-batch budget.
        assert "mb_spec" not in training
        assert task.max_tokens_per_mb == inkling_task.DEFAULT_MAX_TOKENS_PER_MB

    def test_an_lr_overrides_the_full_weight_files(self):
        config = inkling_train.Config(lora=False, lr=1e-5, data="rows.jsonl")
        assert inkling_train.training_config(config)["optimizer"]["lr"] == 1e-5

    @pytest.mark.parametrize("context", ["standard", "long"])
    def test_a_lora_job_keeps_the_lora_layout(self, context):
        training = inkling_train.training_config(inkling_train.Config(context=context, data="rows.jsonl"))
        ds = training["ds_config"]
        assert training["peft_config"]["r"] == 16
        assert (training["sp_size"], training["train_batch_size"], training["optimizer"]["lr"]) == (8, 4, 1e-4)
        assert ds["zero_optimization"]["stage"] == 2 and "offload_optimizer" not in ds["zero_optimization"]
        assert ds["bf16"] == {"enabled": True}
        assert ds["data_types"] == {"grad_accum_dtype": "fp32"}

    def test_the_task_takes_the_jobs_max_tokens_per_mb(self, monkeypatch):
        config = inkling_train.Config(data="rows.jsonl")
        training = {"sp_size": 4, "n_gpus": 8, "mb_spec": {"max_tokens_per_mb": 16384}}
        monkeypatch.setattr(inkling_train, "training_config", lambda config: training)
        task = inkling_train.make_task(config)
        assert (task.sp_size, task.dp_size, task.max_tokens_per_mb) == (4, 2, 16384)

    def test_the_examples_overrides_file_is_comment_only(self):
        # Every example ships an overrides.json with a "_comment"; this one keeps the catalog's layout as it is.
        overrides = json.loads((Path(inkling_train.__file__).parent / "overrides.json").read_text())
        assert set(overrides) == {"_comment"} and overrides["_comment"]

    def test_an_unknown_context_is_refused(self):
        with pytest.raises(ValueError, match="context must be one of"):
            inkling_train.make_task(inkling_train.Config(context="short", data="rows.jsonl"))

    def test_config_has_the_sft_examples_field_names(self):
        fields = set(inkling_train.Config.__chz_fields__)
        assert {
            "data", "image_root", "config", "max_steps", "eval_every", "log_path", "context", "lora", "preflight",
            "reasoning_effort", "tokenizer", "debug_image_tag",
        } <= fields
        assert inkling_train.Config().lora

    @pytest.mark.parametrize("tag", ["default", None, "", QWEN_IMAGE_TAG])
    def test_a_run_without_an_inkling_image_tag_is_refused_before_any_job(self, monkeypatch, tag):
        monkeypatch.setattr(inkling_train, "make_task", lambda config: pytest.fail("built the task"))
        monkeypatch.setattr(inkling_train, "train", lambda config, task: pytest.fail("created a job"))
        settings = {} if tag == "default" else {"debug_image_tag": tag}
        with pytest.raises(ValueError, match="debug_image_tag="):
            inkling_train.main(inkling_train.Config(data="rows.jsonl", **settings))

    def test_a_run_with_an_image_tag_goes_ahead(self, monkeypatch):
        seen = []
        monkeypatch.setattr(inkling_train, "train", lambda config, task: seen.append(config))
        inkling_train.main(inkling_train.Config(data="rows.jsonl", debug_image_tag=INKLING_IMAGE_TAG))
        [config] = seen
        assert config.debug_image_tag == INKLING_IMAGE_TAG

    def test_preflight_refuses_before_any_job(self, tmp_path, tokenizer, monkeypatch):
        data = tmp_path / "rows.jsonl"
        data.write_text(json.dumps(_qa_row()) + "\n")
        monkeypatch.setattr(inkling_task.InklingSFTTask, "tokenizer", lambda self: tokenizer)
        monkeypatch.setattr(inkling_train, "train", lambda config, task: pytest.fail("a job was started"))
        config = inkling_train.Config(
            data=str(data), preflight=True, max_seq_len=20, debug_image_tag=INKLING_IMAGE_TAG
        )
        with pytest.raises(RowRefused, match="qa#0: encodes to"):
            inkling_train.main(config)

    def test_the_entry_point_hands_the_task_to_the_runner(self, tmp_path, monkeypatch):
        seen = {}
        monkeypatch.setattr(inkling_train, "train", lambda config, task: seen.setdefault("task", task))
        task = inkling_train.main(
            inkling_train.Config(
                data="rows.jsonl",
                image_root="root",
                reasoning_effort="high",
                context="long",
                debug_image_tag=INKLING_IMAGE_TAG,
            )
        )
        assert seen["task"] is task
        assert (task.data, task.image_root, task.reasoning_effort, task.sp_size) == ("rows.jsonl", "root", "high", 8)
        assert callable(task.tokenizer)
