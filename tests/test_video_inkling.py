# Copyright 2025 Snowflake Inc.
# SPDX-License-Identifier: Apache-2.0

"""The synthetic video QA example on Inkling 2 Small: clips and answers, rows equal to sampling's frames, the loss
mask, the job, refused rows, and the held-out evaluation.

Rows render with the reduced Inkling 2 Small tokenizer in tests/fixtures/inkling-2-small-tokenizer and the vendored
chat template tests/fixtures/chat_templates/inkling-2-small.jinja, the ones tests/test_inkling_sft.py uses (real special
tokens and ids; byte tokens for any other text).
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from types import SimpleNamespace

import pytest

for _module in ("chz", "datasets", "jinja2", "numpy", "PIL", "transformers"):
    pytest.importorskip(_module)
import chz  # noqa: E402
import numpy as np  # noqa: E402

from cortex_training import media  # noqa: E402
from recipes import inkling_chat  # noqa: E402
from recipes.inkling_image_tag import QWEN_IMAGE_TAG  # noqa: E402
from recipes.sft_quickstart.inkling_sft import task as inkling_sft  # noqa: E402
from recipes.sft_quickstart.runner import collate_sequences  # noqa: E402
from recipes.sft_quickstart.runner import job_body  # noqa: E402
from recipes.sft_quickstart.video_inkling import clips  # noqa: E402
from recipes.sft_quickstart.video_inkling import evaluate  # noqa: E402
from recipes.sft_quickstart.video_inkling import train as video_train  # noqa: E402
from recipes.sft_quickstart.video_inkling.task import RowRefused  # noqa: E402
from recipes.sft_quickstart.video_inkling.task import VideoInklingTask  # noqa: E402
from recipes.sft_quickstart.video_inkling.task import check_batch  # noqa: E402
from recipes.sft_quickstart.video_inkling.task import row_messages  # noqa: E402
from tests.inkling_tokenizer import INKLING_TEMPLATE  # noqa: E402

# A stand-in for an image with Inkling 2 image support: the example names none.
INKLING_IMAGE_TAG = "release_inkling"

FIXTURES = Path(__file__).resolve().parent / "fixtures"
TOKENIZER = FIXTURES / "inkling-2-small-tokenizer"
USER, MODEL, END, MARKER, PAD, END_MESSAGE = 200000, 200001, 200006, 200005, 200054, 200010


@pytest.fixture(scope="module")
def tokenizer():
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(TOKENIZER)
    # The fixture has no template of its own: it takes the vendored one the other Inkling tests use.
    assert tokenizer.chat_template is None
    tokenizer.chat_template = INKLING_TEMPLATE.read_text()
    return tokenizer


def _task(tokenizer, **kwargs) -> VideoInklingTask:
    task = VideoInklingTask(tokenizer_path=str(TOKENIZER), **{"train_clips": 3, **kwargs})
    task._tokenizer = tokenizer
    return task


def _colour_pixels(frame: np.ndarray, colour: str) -> int:
    return int(np.all(frame == np.array(clips.COLOURS[colour], dtype=np.uint8), axis=-1).sum())


# ─── Clips ────────────────────────────────────────────────────────────────────


class TestClips:
    def test_a_clip_is_fixed_by_its_id(self):
        for split, index in (("train", 0), ("train", 41), ("heldout", 7)):
            first, again = clips.make_clip(split, index), clips.make_clip(split, index)
            assert first == again
            assert [clips.png(f) for f in clips.frames(first)] == [clips.png(f) for f in clips.frames(again)]
            assert clips.questions(first) == clips.questions(again)
        assert clips.make_clip("train", 1) != clips.make_clip("train", 2)

    def test_clip_shape_rate_and_length(self):
        for index in range(60):
            clip = clips.make_clip("train", index)
            assert (clip.width, clip.height) in ((160, 160), (240, 160))
            assert 4 <= clip.fps <= 8
            assert 2 <= clip.n_frames / clip.fps <= 4 and clip.n_frames <= 32
            frames = clips.frames(clip)
            assert len(frames) == clip.n_frames
            assert all(f.shape == (clip.height, clip.width, 3) and f.dtype == np.uint8 for f in frames)

    def test_splits_are_disjoint_in_ids_and_seeds(self):
        heldout = [clips.make_clip("heldout", i) for i in clips.split_indices("heldout")]
        train = [clips.make_clip("train", i) for i in clips.split_indices("train", 2000)]
        assert len(heldout) == clips.HELDOUT_CLIPS == 128
        assert not {c.clip_id for c in heldout} & {c.clip_id for c in train}
        assert not {c.seed for c in heldout} & {c.seed for c in train}
        assert max(clips.clip_seed("train", clips.MAX_TRAIN_CLIPS - 1), 0) < clips.clip_seed("heldout", 0)
        with pytest.raises(ValueError):
            clips.make_clip("heldout", 128)
        with pytest.raises(ValueError):
            clips.make_clip("train", clips.MAX_TRAIN_CLIPS)

    def test_every_clip_asks_each_question_type(self):
        seen = set()
        for index in range(30):
            qtypes = [q["qtype"] for q in clips.questions(clips.make_clip("train", index))]
            assert qtypes[:2] == ["direction", "bounces"] and qtypes[2] in ("first", "later")
            assert qtypes[3] == "appear_time"
            seen.update(qtypes)
        assert seen == set(clips.QTYPES)

    def test_direction_is_the_movers_motion_in_its_frames(self):
        for index in range(40):
            clip = clips.make_clip("train", index)
            mover = clip.shapes[0]
            answer = clips.questions(clip)[0]["answer"]
            path = [p for p in clips.track(clip, mover) if p is not None]
            dx, dy = path[-1][0] - path[0][0], path[-1][1] - path[0][1]
            expect = {(1, 0): "right", (-1, 0): "left", (0, 1): "down", (0, -1): "up"}[
                (int(np.sign(dx)), int(np.sign(dy)))
            ]
            assert answer == expect
            assert path[-1][2] == 0  # it never touches an edge
            for x, y, _ in path:
                assert clips.HALF <= x <= clip.width - clips.HALF and clips.HALF <= y <= clip.height - clips.HALF

    def test_bounces_are_the_bouncers_reversals(self):
        seen = set()
        for index in range(60):
            clip = clips.make_clip("train", index)
            bouncer = clip.shapes[1]
            answer = int(clips.questions(clip)[1]["answer"])
            path = [p for p in clips.track(clip, bouncer) if p is not None]
            axis = 0 if bouncer.vx else 1
            lo, hi = clips.HALF, (clip.width if axis == 0 else clip.height) - clips.HALF
            # Independently of the simulation: unfold the walls. The straight path start + v * t crosses a wall
            # line lo + m * (hi - lo) once per bounce, so the bounces are how many such lines it has passed.
            start, velocity = (bouncer.x, bouncer.vx) if axis == 0 else (bouncer.y, bouncer.vy)
            unfolded = start + velocity * (len(path) - 1)
            assert answer == abs(math.floor((unfolded - lo) / (hi - lo)))
            assert all(lo <= p[axis] <= hi for p in path)
            seen.add(answer)
        assert {0, 1, 2} <= seen

    def test_order_and_appearance_follow_the_frames(self):
        for index in range(40):
            clip = clips.make_clip("train", index)
            frames = clips.frames(clip)
            _, _, order, appears = clips.questions(clip)
            names = {shape.name: shape for shape in clip.shapes}
            # The shape drawn first is in no frame before its appearance frame and in that frame.
            for shape in clip.shapes:
                # No other shape covers it in the frame it appears in.
                x, y, _ = clips.track(clip, shape)[shape.appear]
                assert tuple(frames[shape.appear][round(y), round(x)]) == clips.COLOURS[shape.colour]
                others = [s for s in clip.shapes if s.colour == shape.colour and s is not shape]
                if not others:
                    assert _colour_pixels(frames[shape.appear], shape.colour) > 0
                    assert all(_colour_pixels(frames[i], shape.colour) == 0 for i in range(shape.appear))
            first, second = [n for n in names if f"the {n}" in order["question"]]
            pair = sorted((names[first], names[second]), key=lambda s: s.appear)
            assert order["qtype"] == ("first" if "appears first" in order["question"] else "later")
            assert order["answer"] == (pair[0] if order["qtype"] == "first" else pair[1]).name
            shape = next(names[n] for n in names if f"the {n} appear?" in appears["question"])
            # The answer is the timestamp sampling prints before the shape's first frame.
            assert f"<{appears['answer']} seconds>" == f"<{shape.appear / clip.fps:.1f} seconds>"
            assert shape.appear > 0

    def test_the_cli_writes_rows_and_frames(self, tmp_path):
        out = tmp_path / "data" / "train.jsonl"
        chz.nested_entrypoint(clips.main, argv=["split=train", "n=2", f"out={out}", f"image_root={tmp_path / 'img'}"])
        rows = [json.loads(line) for line in out.read_text().splitlines()]
        assert len(rows) == 8 and len({row["id"] for row in rows}) == 8
        keys = {"id", "clip_id", "split", "seed", "fps", "frames", "question", "answer", "qtype", "shapes"}
        assert all(set(row) == keys for row in rows)
        row = rows[2]
        clip = clips.make_clip("train", 0)
        assert row["id"] == "train-000000#q2" and row["clip_id"] == "train-000000" and row["split"] == "train"
        assert row["seed"] == clip.seed and row["fps"] == clip.fps and len(row["frames"]) == clip.n_frames
        assert [(tmp_path / "img" / p).read_bytes() for p in row["frames"]] == [
            clips.png(f) for f in clips.frames(clip)
        ]
        # The shapes the question names, as written in it, with the colour they are drawn in.
        for shape in row["shapes"]:
            assert f"the {shape['name']}" in row["question"]
            drawn = next(s for s in clip.shapes if s.name == shape["name"])
            assert tuple(shape["rgb"]) == clips.COLOURS[drawn.colour]
        assert row["answer"] in [shape["name"] for shape in row["shapes"]]

    def test_the_heldout_split_is_always_its_128_clips(self, tmp_path, monkeypatch):
        monkeypatch.setattr(clips, "HELDOUT_CLIPS", 2)  # the same rule, at a test's size
        out = tmp_path / "heldout.jsonl"
        assert clips.main(clips.Config(split="heldout", n=1, out=str(out), image_root=str(tmp_path))) == 8
        assert {json.loads(line)["clip_id"] for line in out.read_text().splitlines()} == {
            "heldout-000000",
            "heldout-000001",
        }
        assert len(clips.split_indices("heldout", 5)) == 2


class TestParser:
    @pytest.mark.parametrize(
        ("qtype", "text", "parsed"),
        [
            ("direction", "left", "left"),
            ("direction", " down.\n", "down"),
            ("direction", "Left", None),
            ("direction", "left.", "left"),
            ("direction", "to the left", None),
            ("direction", "left right", None),
            ("bounces", "3", "3"),
            ("bounces", "03", None),
            ("bounces", "three", None),
            ("bounces", "3 times", None),
            ("bounces", "-1", None),
            ("first", "red circle", "red circle"),
            ("later", "red circle", "red circle"),
            ("first", "the red circle", None),
            ("later", "red  circle", None),
            ("first", "pink circle", None),
            ("appear_time", "1.5", "1.5"),
            ("appear_time", "1.5 seconds", None),
            ("appear_time", "1.50", None),
            ("appear_time", "1", None),
            ("appear_time", "", None),
            ("appear_time", None, None),
        ],
    )
    def test_strict(self, qtype, text, parsed):
        assert clips.parse_answer(text, qtype) == parsed

    def test_unknown_qtype(self):
        with pytest.raises(ValueError):
            clips.parse_answer("left", "colour")

    def test_every_generated_answer_parses_to_itself(self):
        for index in range(50):
            for q in clips.questions(clips.make_clip("heldout", index)):
                assert clips.parse_answer(q["answer"], q["qtype"]) == q["answer"]
                assert clips.is_correct(q["answer"], q["qtype"], q["answer"])


# ─── Rows ─────────────────────────────────────────────────────────────────────


def _video_as_frames(clip, tokenizer, monkeypatch):
    """video_as_frames on the clip's generated frames: its decoder patched to return them, PNGs from PIL."""
    frames = clips.frames(clip)

    def decode(data, num_frames):
        assert data == b"clip"
        indices = media._frame_indices(len(frames), num_frames)
        return [frames[i] for i in indices], indices, float(clip.fps)

    monkeypatch.setattr(media, "_decode", decode)
    monkeypatch.setattr(media, "_png", clips.png)
    return media.video_as_frames(b"clip", tokenizer)


class TestRows:
    @pytest.mark.parametrize("index", [0, 1, 2])
    def test_the_frame_block_is_video_as_frames(self, tokenizer, monkeypatch, index):
        task = _task(tokenizer)
        row = task.rows()[index * 4 + 1]
        clip = clips.make_clip(*clips.parse_clip_id(row["clip_id"]))
        expected = _video_as_frames(clip, tokenizer, monkeypatch)
        sequence = task.encode(index * 4 + 1, max_seq_len=65536)
        ids, block = sequence.input_ids, expected.input_ids
        starts = [i for i in range(len(ids)) if ids[i : i + len(block)] == block]
        assert len(starts) == 1
        start = starts[0]
        # The block sits alone in the user's video segment: role token before it, end of message after it.
        assert ids[start - 1] == USER and ids[start + len(block)] == END_MESSAGE
        # The rest is the template on the row with no video, around the block.
        messages = row_messages(row)
        text_only = [{"role": "user", "content": messages[0]["content"][1:]}, messages[1]]
        rest = inkling_chat.training_ids_with_frames(text_only, tokenizer, [])
        assert ids[: start - 1] + ids[start + len(block) + 1 :] == rest
        # The frames travel as image media, in order, the same PNGs.
        assert sequence.media.kind == "image" and sequence.media.token_id == PAD
        assert list(sequence.media.items) == expected.images
        assert ids.count(MARKER) == len(expected.images) == clip.n_frames

    def test_rows_from_the_cli_encode_as_generated_rows(self, tmp_path, tokenizer):
        out = tmp_path / "train.jsonl"
        clips.write_split("train", out, tmp_path / "img", 2)
        from_file = _task(tokenizer, data=str(out), image_root=str(tmp_path / "img"))
        generated = _task(tokenizer, train_clips=2)
        assert len(from_file.rows()) == len(generated.rows()) == 8
        for index in range(8):
            a, b = from_file.encode(index, max_seq_len=65536), generated.encode(index, max_seq_len=65536)
            assert a.input_ids == b.input_ids and a.loss_mask == b.loss_mask and a.media.items == b.media.items

    def test_loss_is_on_the_answer_only_next_token_aligned(self, tokenizer):
        task = _task(tokenizer)
        for index in range(4):
            sequence = task.encode(index, max_seq_len=65536)
            ids, mask = sequence.input_ids, sequence.loss_mask
            start, end = ids.index(MODEL), len(ids)
            assert ids[-1] == END and ids.count(MODEL) == 1
            targets = [i + 1 for i, weight in enumerate(mask) if weight]
            assert targets == list(range(start, end))
            assert all(weight == 1.0 for weight in mask if weight)
            answer = task.rows()[index]["answer"]
            assert ids[start:] == inkling_chat.format_assistant({"role": "assistant", "content": answer}, tokenizer)

    def test_token_types_are_one_on_the_pads_in_a_batch(self, tokenizer):
        task = _task(tokenizer)
        sequences = [task.encode(index, max_seq_len=65536) for index in (0, 5)]
        kwargs, context = collate_sequences(sequences, pad_token_id=tokenizer.pad_token_id, max_seq_len=65536)
        ids = kwargs["input_ids"]
        assert kwargs["mm_token_type_ids"].eq(ids.eq(PAD).long()).all()
        assert len(kwargs["image_bytes"]) == sum(len(s.media.items) for s in sequences)

    def test_a_video_outside_a_user_or_tool_message_is_refused(self, tokenizer):
        messages = [
            {"role": "user", "content": "hi"},
            {"role": "assistant", "content": [{"type": "video", "video": ["a.png"]}]},
        ]
        with pytest.raises(ValueError, match="video in a assistant message"):
            inkling_chat.training_ids_with_frames(messages, tokenizer, [[MARKER, PAD]])

    def test_images_and_videos_take_their_own_media_in_order(self, tokenizer):
        messages = [
            {"role": "user", "content": [{"type": "image"}, {"type": "video", "video": []}]},
            {"role": "assistant", "content": "ok"},
        ]
        ids = inkling_chat.training_ids_with_frames(messages, tokenizer, [2, [7, MARKER, PAD, 8]])
        assert ids.count(PAD) == 3
        assert [7, MARKER, PAD, 8, END_MESSAGE] == ids[ids.index(7) : ids.index(7) + 5]
        with pytest.raises(ValueError, match="more images and videos than the row carries"):
            inkling_chat.training_ids_with_frames(messages, tokenizer, [2])
        with pytest.raises(ValueError, match="rendered 2 images and videos, the row carries 3"):
            inkling_chat.training_ids_with_frames(messages, tokenizer, [2, [MARKER, PAD], 1])


# ─── Refusals ─────────────────────────────────────────────────────────────────


class TestRefusals:
    def test_a_row_longer_than_the_context_is_refused_by_name(self, tokenizer):
        task = _task(tokenizer)
        n = len(task.encode(0, max_seq_len=65536).input_ids)
        task.encode(0, max_seq_len=n)
        with pytest.raises(RowRefused, match=rf"^train-000000#q0: encodes to {n} tokens.*max_seq_len={n - 1}"):
            task.encode(0, max_seq_len=n - 1)

    def test_rows_carry_no_filler_at_any_sp_size(self, tokenizer):
        # The job lets Inkling 2 images cross sequence-parallel windows, so a row is the template, nothing added.
        plain = _task(tokenizer).encode(0, max_seq_len=65536)
        for sp in (2, 8):
            assert _task(tokenizer, sp_size=sp).encode(0, max_seq_len=65536).input_ids == plain.input_ids

    def test_the_catalog_layout_keeps_the_examples_own_rows(self, tokenizer):
        task = video_train.make_task(video_train.Config(tokenizer=str(TOKENIZER), train_clips=3))
        task._tokenizer = tokenizer
        assert (task.sp_size, task.dp_size, task.max_tokens_per_mb) == (8, 4, inkling_sft.DEFAULT_MAX_TOKENS_PER_MB)
        task.preflight(n_train=12, max_seq_len=65536, train_batch_size=4)

    def test_a_step_whose_frames_cross_a_window_is_not_refused(self, tokenizer):
        # A micro-batch budget so small that every window cuts a frame's pads: the job lets Inkling 2 images cross
        # windows, so preflight refuses no step for it.
        task = _task(tokenizer, train_clips=2, sp_size=8, dp_size=1, max_tokens_per_mb=64)
        ids = task.encode(0, max_seq_len=65536).input_ids
        width = -(-len(ids) // 8)
        assert any(start // width != (end - 1) // width for start, end in inkling_sft.image_runs(ids))
        task.preflight(n_train=8, max_seq_len=65536, train_batch_size=4)

    def test_more_frames_than_sampling_takes_is_refused(self, tokenizer):
        task = _task(tokenizer, num_frames=4)
        with pytest.raises(RowRefused, match=r"^train-000000#q0: has \d+ frames, more than sampling takes"):
            task.encode(0, max_seq_len=65536)

    def test_missing_frames_are_refused_by_name(self, tmp_path, tokenizer):
        out = tmp_path / "train.jsonl"
        clips.write_split("train", out, tmp_path / "img", 1)
        (tmp_path / "img" / "train" / "train-000000" / "01.png").unlink()
        task = _task(tokenizer, data=str(out), image_root=str(tmp_path / "img"))
        with pytest.raises(RowRefused, match=r"^train-000000#q2: FileNotFoundError"):
            task.encode(2, max_seq_len=65536)

    def test_preflight_names_every_refused_row(self, tokenizer):
        task = _task(tokenizer, train_clips=2)
        n = len(task.encode(0, max_seq_len=65536).input_ids)
        with pytest.raises(RowRefused, match=r"^\d+ of 8 rows would be refused:\ntrain-000000#q0: encodes"):
            task.preflight(n_train=100, max_seq_len=n - 1, train_batch_size=4)
        task.preflight(n_train=8, max_seq_len=65536, train_batch_size=4)

    def test_the_row_cap_is_the_batchs_media_items_over_the_frames_a_row(self):
        check_batch(32)
        with pytest.raises(ValueError, match="at most 32 rows a step at 32 frames a row"):
            check_batch(33)
        check_batch(256, num_frames=4)
        with pytest.raises(ValueError, match="at most 256 rows a step at 4 frames a row"):
            check_batch(257, num_frames=4)
        with pytest.raises(ValueError, match="at most 32 rows a step"):
            check_batch(33, num_frames=-1)
        with pytest.raises(ValueError, match="at most 32 rows"):
            video_train.main(
                video_train.Config(train_batch_size=64, tokenizer=str(TOKENIZER), debug_image_tag=INKLING_IMAGE_TAG)
            )


# ─── Job ──────────────────────────────────────────────────────────────────────


class TestJob:
    def test_the_examples_overrides_file_is_comment_only(self):
        # Every example ships an overrides.json with a "_comment"; this one keeps the catalog's layout as it is.
        overrides = json.loads((Path(video_train.__file__).parent / "overrides.json").read_text())
        assert set(overrides) == {"_comment"} and overrides["_comment"]

    @pytest.mark.parametrize(("context", "max_seq_len"), [("standard", 65536), ("long", 262144)])
    def test_the_job_is_the_catalogs_lora_layout(self, context, max_seq_len):
        config = video_train.Config(context=context)
        body = job_body(config)
        assert body["hardware"] == "H200"
        training_sub = next(sub for sub in body["sub_job_configs"] if sub["job_type"] == "training")
        assert training_sub["model_name"] == "thinkingmachines/Inkling-2-Small-MXFP8"
        training = training_sub["training_config"]
        assert training["max_seq_len"] == max_seq_len
        assert training["train_batch_size"] == 4
        assert training["peft_config"]["peft_type"] == "Lora"
        assert training["sp_size"] == 8
        task = video_train.make_task(config)
        assert task.sp_size == 8 and task.data is None

    @pytest.mark.parametrize("tag", ["default", None, "", QWEN_IMAGE_TAG])
    def test_a_run_without_an_inkling_image_tag_is_refused_before_any_job(self, monkeypatch, tag):
        monkeypatch.setattr(video_train, "make_task", lambda config: pytest.fail("built the task"))
        monkeypatch.setattr(video_train, "train", lambda config, task: pytest.fail("created a job"))
        settings = {} if tag == "default" else {"debug_image_tag": tag}
        with pytest.raises(ValueError, match="debug_image_tag="):
            video_train.main(video_train.Config(**settings))

    def test_a_run_with_an_image_tag_goes_ahead(self, monkeypatch):
        seen = []
        monkeypatch.setattr(video_train, "make_task", lambda config: SimpleNamespace(num_frames=32))
        monkeypatch.setattr(video_train, "train", lambda config, task: seen.append(config))
        video_train.main(video_train.Config(debug_image_tag=INKLING_IMAGE_TAG))
        [config] = seen
        assert config.debug_image_tag == INKLING_IMAGE_TAG

    def test_an_unknown_context_is_refused(self):
        with pytest.raises(ValueError, match="context must be one of"):
            video_train.make_task(video_train.Config(context="short"))

    def test_train_reads_the_clis_jsonl(self, tmp_path, tokenizer):
        out = tmp_path / "train.jsonl"
        clips.write_split("train", out, tmp_path / "img", 1)
        config = video_train.Config(data=str(out), image_root=str(tmp_path / "img"), tokenizer=str(TOKENIZER))
        task = video_train.make_task(config)
        # The fixture has no template of its own: the task takes the vendored one through the tokenizer fixture.
        task._tokenizer = tokenizer
        assert [row["id"] for row in task.rows()] == [f"train-000000#q{i}" for i in range(4)]
        task.preflight(n_train=4, max_seq_len=65536, train_batch_size=4)

    def test_absolute_frame_paths_need_no_image_root(self, tmp_path, tokenizer):
        out = tmp_path / "train.jsonl"
        clips.write_split("train", out, tmp_path / "img", 1)
        rows = [json.loads(line) for line in out.read_text().splitlines()]
        for row in rows:
            row["frames"] = [str(tmp_path / "img" / p) for p in row["frames"]]
        out.write_text("".join(json.dumps(row) + "\n" for row in rows))
        task = video_train.make_task(video_train.Config(data=str(out), tokenizer=str(TOKENIZER)))
        task._tokenizer = tokenizer
        assert (
            task.encode(0, max_seq_len=65536).media.items == _task(tokenizer).encode(0, max_seq_len=65536).media.items
        )


# ─── Evaluation ───────────────────────────────────────────────────────────────


class TestEvaluate:
    def test_image_chunks_are_the_training_layout(self, tokenizer):
        row = evaluate.heldout_rows()[0]
        clip = clips.make_clip("heldout", 0)
        pngs = [clips.png(f) for f in clips.frames(clip)]
        chunks = evaluate.prompt_chunks(row, pngs, clip.fps, tokenizer)
        assert [c["data"] for c in chunks if c["type"] == "image"] == pngs
        # Expanding each image chunk to its marker and pads gives the row's training ids before the answer.
        expanded = []
        for chunk in chunks:
            if chunk["type"] == "image":
                expanded += [MARKER] + [PAD] * inkling_chat.tiles(chunk["data"])
            else:
                assert MARKER not in chunk["tokens"] and PAD not in chunk["tokens"]
                expanded += chunk["tokens"]
        task = _task(tokenizer)
        task._rows = [row]
        task.data = None
        ids = task.encode(0, max_seq_len=65536).input_ids
        assert expanded == ids[: ids.index(MODEL)]

    def test_video_mode_puts_the_clip_where_the_frames_go(self, tokenizer, monkeypatch):
        row = evaluate.heldout_rows()[0]
        clip = clips.make_clip("heldout", 0)
        pngs = [clips.png(f) for f in clips.frames(clip)]
        monkeypatch.setattr(evaluate, "mp4", lambda frames, fps: b"mp4:%d" % len(frames))
        chunks = evaluate.prompt_chunks(row, pngs, clip.fps, tokenizer, mode="video")
        assert [c["type"] for c in chunks] == ["encoded_text", "video", "encoded_text"]
        assert chunks[0]["tokens"][-1] == USER and chunks[2]["tokens"][0] == END_MESSAGE
        assert chunks[1] == {"type": "video", "data": b"mp4:%d" % clip.n_frames, "format": "mp4"}

    def test_exact_match_accuracy(self, tokenizer):
        rows = evaluate.heldout_rows()[:8]
        replies = {
            "direction": lambda a: a,  # right
            "bounces": lambda a: a + " times",  # unparsed
            "first": lambda a: a + ".",  # right
            "later": lambda a: a + ".",  # right
            "appear_time": lambda a: "9.9",  # wrong
        }
        answers = iter([replies[row["qtype"]](row["answer"]) for row in rows])
        batches = []

        def generate_fn(prompts, params):
            batches.append(len(prompts))
            assert params["temperature"] == 0.0
            return [
                {"token_ids": inkling_chat.format_assistant({"role": "assistant", "content": next(answers)}, tokenizer)}
                for _ in prompts
            ]

        report = evaluate.evaluate(rows, generate_fn, tokenizer, sampling_params={"temperature": 0.0}, batch_size=3)
        assert batches == [3, 3, 2]
        assert report["n"] == 8 and report["accuracy"] == 0.5
        orders = {row["qtype"] for row in rows} - {"direction", "bounces", "appear_time"}
        assert report["by_qtype"] == {"appear_time": 0.0, "bounces": 0.0, "direction": 1.0} | {q: 1.0 for q in orders}
        assert report["unparsed"] == {"bounces": 2}

    def test_replies_are_read_strictly(self, tokenizer):
        span = inkling_chat.format_assistant({"role": "assistant", "content": "left"}, tokenizer)
        assert evaluate.reply_text({"token_ids": span}, tokenizer) == "left"
        assert evaluate.reply_text({"token_ids": span[:-1]}, tokenizer) == "left"  # stopped on the end token
        assert evaluate.reply_text({"text": "left"}, tokenizer) == "left"
        # Not a span: the text is decoded and the parser decides.
        assert clips.parse_answer(evaluate.reply_text({"token_ids": [MODEL, 5, 6]}, tokenizer), "direction") is None
        assert evaluate.reply_text({"token_ids": tokenizer.encode("up", add_special_tokens=False)}, tokenizer) == "up"
        assert evaluate.reply_text({}, tokenizer) is None

    def test_prompts_are_model_inputs(self, tokenizer):
        from cortex_training.model_input import ImageChunk
        from cortex_training.model_input import ModelInput

        row = evaluate.heldout_rows()[0]
        clip = clips.make_clip("heldout", 0)
        pngs = [clips.png(f) for f in clips.frames(clip)]
        prompt = evaluate.model_input(evaluate.prompt_chunks(row, pngs, clip.fps, tokenizer))
        assert isinstance(prompt, ModelInput)
        images = [c for c in prompt.chunks if isinstance(c, ImageChunk)]
        assert [c.data for c in images] == pngs
        task = _task(tokenizer)
        task._rows = [row]
        assert prompt.length == task.encode(0, max_seq_len=65536).input_ids.index(MODEL)

    def test_main_samples_through_the_client_and_returns_its_metrics(self, tmp_path, tokenizer, monkeypatch):
        from recipes import utils

        out = tmp_path / "heldout.jsonl"
        monkeypatch.setattr(clips, "HELDOUT_CLIPS", 1)
        clips.write_split("heldout", out, tmp_path / "img")
        rows = [json.loads(line) for line in out.read_text().splitlines()]
        calls = []

        class Client:
            def generate(self, job_id, *, prompts, sampling_params):
                calls.append((job_id, prompts, sampling_params))
                return "req-1"

            def poll_request(self, job_id, request_id):
                assert (job_id, request_id) == ("job-1", "req-1")
                prompts = calls[-1][1]
                answers = [row["answer"] for row in rows][len(calls) * 16 - 16 :][: len(prompts)]
                return {
                    "results": [
                        {"token_ids": inkling_chat.format_assistant({"role": "assistant", "content": a}, tokenizer)}
                        for a in answers
                    ]
                }

        monkeypatch.setattr(utils, "make_client", lambda config, connection: Client())
        # The fixture has no template of its own: main's task takes the vendored one through the tokenizer fixture.
        monkeypatch.setattr(VideoInklingTask, "tokenizer", lambda self: tokenizer)
        metrics = evaluate.main(
            evaluate.Config(
                data=str(out),
                image_root=str(tmp_path / "img"),
                config=None,
                job_id="job-1",
                log_path=str(tmp_path / "log"),
                tokenizer=str(TOKENIZER),
            )
        )
        assert metrics["accuracy"] == 1.0 and metrics["n"] == 4
        assert json.loads((tmp_path / "log" / "metrics.json").read_text())["accuracy"] == 1.0
        prompt = calls[0][1][0].to_dict()["chunks"]
        frames = [c["data"] for c in prompt if c["type"] == "image"]
        assert frames == [(tmp_path / "img" / p).read_bytes() for p in rows[0]["frames"]]
        assert calls[0][2]["temperature"] == 0.0 and calls[0][2]["stop_token_ids"] == [END]


# ─── Answers read off the frames ──────────────────────────────────────────────


def _seen(frames, rgb):
    """Per frame: the centroid of the pixels drawn in ``rgb``, or None where there are none."""
    out = []
    for frame in frames:
        ys, xs = np.nonzero(np.all(frame == np.array(rgb, dtype=np.uint8), axis=-1))
        out.append((float(xs.mean()), float(ys.mean())) if len(xs) else None)
    return out


def _answer_from_frames(row, frames):
    """The row's answer as a viewer reads it off the frames, finding each named shape by its colour."""
    paths = {shape["name"]: _seen(frames, shape["rgb"]) for shape in row["shapes"]}
    first_frame = {name: next(i for i, p in enumerate(path) if p is not None) for name, path in paths.items()}
    qtype = row["qtype"]
    if qtype == "appear_time":
        (name,) = paths
        return f"{first_frame[name] / row['fps']:.1f}"
    if qtype in ("first", "later"):
        ordered = sorted(paths, key=lambda name: first_frame[name])
        return ordered[0] if qtype == "first" else ordered[-1]
    (path,) = [[p for p in path if p is not None] for path in paths.values()]
    if qtype == "direction":
        dx, dy = path[-1][0] - path[0][0], path[-1][1] - path[0][1]
        if abs(dx) > abs(dy):
            return "right" if dx > 0 else "left"
        return "down" if dy > 0 else "up"
    # bounces: reversals of travel along the axis it moves on
    axis = 0 if abs(path[1][0] - path[0][0]) > abs(path[1][1] - path[0][1]) else 1
    steps = [b[axis] - a[axis] for a, b in zip(path, path[1:])]
    return str(sum(1 for a, b in zip(steps, steps[1:]) if (a > 0) != (b > 0)))


class TestAnswersAreWhatTheFramesShow:
    @pytest.mark.parametrize(("split", "n"), [("heldout", 128), ("train", 300)])
    def test_every_answer(self, split, n):
        for index in range(n):
            clip = clips.make_clip(split, index)
            frames = clips.frames(clip)
            for row in clips.clip_rows(clip):
                assert _answer_from_frames(row, frames) == row["answer"], row["id"]
