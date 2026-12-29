# Copyright 2025 Snowflake Inc.
# SPDX-License-Identifier: Apache-2.0

"""The pi0.5 LIBERO recipe: LeRobot frames as pi0.5 batches, its step loss, schedule and loop."""

from __future__ import annotations

import importlib
import io
import json
import math
import os
import re
from contextlib import contextmanager
from fractions import Fraction
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from cortex_training import wire

# CI's pi05 parity job sets CT_PI05_PARITY=1 after installing the pinned dependencies, so a missing one
# fails these tests there instead of skipping them.
REQUIRE_DEPENDENCIES = os.environ.get("CT_PI05_PARITY") == "1"


def _dependency(name: str):
    """``name`` imported, or the test skipped when it is not installed (failed under CT_PI05_PARITY=1)."""
    return importlib.import_module(name) if REQUIRE_DEPENDENCIES else pytest.importorskip(name)


_dependency("chz")
pq = _dependency("pyarrow.parquet")
pa = _dependency("pyarrow")
pd = _dependency("pandas")
Image = _dependency("PIL.Image")

from recipes.sft_quickstart.pi05_libero import task as pi05  # noqa: E402
from recipes.sft_quickstart.pi05_libero import train as pi05_train  # noqa: E402
from recipes.utils import _forward_backward_payload  # noqa: E402

CAMERAS = ("observation.images.image", "observation.images.image2")
STATE_Q01 = [-1.0, -2.0, 0.0, 0.5, -0.5, -1.0, 0.0, -0.04]
STATE_Q99 = [1.0, 2.0, 1.0, 1.5, 0.5, 1.0, 0.0, 0.04]
ACTION_Q01 = [-0.5, -0.6, -0.7, -0.07, -0.1, -0.1, -1.0]
ACTION_Q99 = [0.7, 0.7, 0.8, 0.08, 0.1, 0.1, 1.0]
# Two episodes of 6 and 4 frames, across two data files.
EPISODES = ((0, 6, "put the bowl_on the plate\n"), (1, 4, "open the top drawer"))
CHAR_BASE = 1000
BOS_ID = 2
PAD_ID = 0


class CharTokenizer:
    """A tokenizer with ``<image>`` and ``<bos>`` as single tokens and one id per character."""

    bos_token = "<bos>"
    pad_token_id = PAD_ID

    def __call__(self, text: str) -> dict[str, list[int]]:
        ids = []
        for piece in re.split(r"(<image>|<bos>)", text):
            if piece == "<image>":
                ids.append(pi05.IMAGE_TOKEN_ID)
            elif piece == "<bos>":
                ids.append(BOS_ID)
            else:
                ids.extend(CHAR_BASE + ord(char) for char in piece)
        return {"input_ids": ids}


def _decode(ids) -> str:
    return "".join(chr(int(i) - CHAR_BASE) for i in ids if int(i) >= CHAR_BASE)


def _frame_color(row: int, camera: int) -> tuple[int, int, int]:
    return (20 * row + 10, 100 + 50 * camera, 200 - 15 * row)


def _png(color, size=(256, 256)) -> bytes:
    buffer = io.BytesIO()
    Image.new("RGB", size, color).save(buffer, format="PNG")
    return buffer.getvalue()


def _frames():
    """(row, episode, frame, task index, state, action) of every frame, in order."""
    row = 0
    for episode, length, _ in EPISODES:
        for frame in range(length):
            state = [0.1 * (row + 1)] * 8
            action = [0.01 * row + 0.001 * dim for dim in range(7)]
            yield row, episode, frame, episode, state, action
            row += 1


def _write_dataset(root: Path, *, video: bool = False, hf_images: bool = False, info_changes=None, stats_changes=None) -> Path:
    features = {
        **{key: {"dtype": "video" if video else "image", "shape": [256, 256, 3]} for key in CAMERAS},
        "observation.state": {"dtype": "float32", "shape": [8]},
        "action": {"dtype": "float32", "shape": [7]},
        "timestamp": {"dtype": "float32", "shape": [1]},
        **{name: {"dtype": "int64", "shape": [1]} for name in ("frame_index", "episode_index", "index", "task_index")},
    }
    info = {
        "codebase_version": "v3.0",
        "fps": 10.0,
        "data_path": "data/chunk-{chunk_index:03d}/file-{file_index:03d}.parquet",
        "video_path": "videos/{video_key}/chunk-{chunk_index:03d}/file-{file_index:03d}.mp4",
        "features": features,
    }
    info.update(info_changes or {})
    stats = {
        "observation.state": {"q01": STATE_Q01, "q99": STATE_Q99, "mean": [0.0] * 8, "std": [1.0] * 8},
        "action": {"q01": ACTION_Q01, "q99": ACTION_Q99, "mean": [0.0] * 7, "std": [1.0] * 7},
    }
    for key, value in (stats_changes or {}).items():
        stats[key] = value
    (root / "meta").mkdir(parents=True)
    (root / "meta" / "info.json").write_text(json.dumps(info))
    (root / "meta" / "stats.json").write_text(json.dumps(stats))
    tasks = pd.DataFrame({"task_index": [index for index, _, _ in EPISODES]}, index=[task for _, _, task in EPISODES])
    tasks.to_parquet(root / "meta" / "tasks.parquet")

    frames = list(_frames())
    # The first file ends mid-episode, and its row groups hold 4 rows each.
    for file_index, rows in enumerate((frames[:7], frames[7:])):
        columns = {
            "index": pa.array([row for row, *_ in rows], pa.int64()),
            "episode_index": pa.array([episode for _, episode, *_ in rows], pa.int64()),
            "frame_index": pa.array([frame for _, _, frame, *_ in rows], pa.int64()),
            "timestamp": pa.array([frame / 10.0 for _, _, frame, *_ in rows], pa.float32()),
            "task_index": pa.array([task for *_, task, _, _ in rows], pa.int64()),
            "observation.state": pa.array([state for *_, state, _ in rows], pa.list_(pa.float32())),
            "action": pa.array([action for *_, action in rows], pa.list_(pa.float32())),
        }
        if not video:
            for camera, key in enumerate(CAMERAS):
                columns[key] = pa.array(
                    [{"bytes": _png(_frame_color(row, camera)), "path": None} for row, *_ in rows],
                    pa.struct([("bytes", pa.binary()), ("path", pa.string())]),
                )
        path = root / "data" / "chunk-000" / f"file-{file_index:03d}.parquet"
        path.parent.mkdir(parents=True, exist_ok=True)
        if hf_images:
            # As LeRobot writes them: the image columns carry the datasets Image feature, decoded to PIL images.
            datasets = _dependency("datasets")
            table = pa.table(columns)
            features = datasets.Features.from_arrow_schema(table.schema)
            for key in CAMERAS:
                features[key] = datasets.Image()
            datasets.Dataset(table).cast(features).to_parquet(str(path))
        else:
            pq.write_table(pa.table(columns), path, row_group_size=4)
    if video:
        _write_videos(root, frames)
    return root


def _write_videos(root: Path, frames) -> None:
    """Both episodes in one video file per camera, the second starting 2 s in, as LeRobot v3.0 packs them."""
    av = _dependency("av")
    starts = {0: 0.0, 1: 2.0}
    for camera, key in enumerate(CAMERAS):
        path = root / "videos" / key / "chunk-000" / "file-000.mp4"
        path.parent.mkdir(parents=True)
        with av.open(str(path), "w") as container:
            stream = container.add_stream("mpeg4", rate=10)
            stream.codec_context.width = stream.codec_context.height = 256
            stream.codec_context.pix_fmt = "yuv420p"
            stream.codec_context.bit_rate = 8_000_000
            pts = 0
            for row, episode, frame, *_ in frames:
                target = int(round((starts[episode] + frame / 10.0) * 10))
                while pts < target:  # gap frames between the episodes
                    image = av.VideoFrame.from_ndarray(np.zeros((256, 256, 3), np.uint8), format="rgb24")
                    image.pts = pts
                    container.mux(stream.encode(image))
                    pts += 1
                image = av.VideoFrame.from_ndarray(np.full((256, 256, 3), _frame_color(row, camera), np.uint8), format="rgb24")
                image.pts = pts
                container.mux(stream.encode(image))
                pts += 1
            container.mux(stream.encode())
    episodes = [
        {
            "episode_index": episode,
            "length": length,
            **{f"videos/{key}/chunk_index": 0 for key in CAMERAS},
            **{f"videos/{key}/file_index": 0 for key in CAMERAS},
            **{f"videos/{key}/from_timestamp": starts[episode] for key in CAMERAS},
        }
        for episode, length, _ in EPISODES
    ]
    path = root / "meta" / "episodes" / "chunk-000" / "file-000.parquet"
    path.parent.mkdir(parents=True)
    pq.write_table(pa.Table.from_pylist(episodes), path)


def _dataset(root: Path) -> pi05.LeRobotDataset:
    return pi05.LeRobotDataset(root, cache_dir=root.parent / "hf-cache")


@pytest.fixture
def dataset(tmp_path) -> pi05.LeRobotDataset:
    return _dataset(_write_dataset(tmp_path / "libero"))


def _batcher(dataset, **kwargs) -> pi05.Pi05Batcher:
    # float32 images unless a test asks otherwise, so the pixel checks compare exact values.
    return pi05.Pi05Batcher(dataset=dataset, tokenizer=CharTokenizer(), **{"image_dtype": "float32", **kwargs})


# ─── The batch contract ──────────────────────────────────────────────────────


def test_a_batch_holds_exactly_the_contract_keys_shapes_and_dtypes(dataset):
    batch = pi05.Pi05Batcher(dataset=dataset, tokenizer=CharTokenizer()).batch([0, 3, 5, 9])
    seq_len = 2 * 256 + 200

    # The images default to bfloat16, the recipe's image_dtype.
    assert {key: (tuple(value.shape), value.dtype) for key, value in batch.items()} == {
        "pi05_observation_images": ((4, 2, 3, 224, 224), torch.bfloat16),
        "pi05_observation_image_mask": ((4, 2), torch.bool),
        "pi05_actions": ((4, 50, 32), torch.float32),
        "pi05_action_is_pad": ((4, 50), torch.bool),
        "input_ids": ((4, seq_len), torch.long),
        "attention_mask": ((4, seq_len), torch.long),
    }
    # The two LIBERO cameras, with no empty third slot.
    assert batch["pi05_observation_image_mask"].tolist() == [[True, True]] * 4


def test_the_payload_carries_the_batch_and_the_pi05_flow_loss_through_the_wire(dataset):
    kwargs = _batcher(dataset, image_dtype="bfloat16").batch([1, 2])
    loss = pi05.Pi05Flow(action_dim=7)

    frame = wire.loads(_forward_backward_payload(kwargs, context=loss.context({}), processing=loss.processing()))

    assert frame["processing"] == {"loss_fn": "pi05_flow", "config": {"action_dim": 7}}
    assert "context" not in frame
    assert set(frame["kwargs"]) == set(pi05.BATCH_KEYS)
    assert frame["kwargs"]["pi05_observation_images"].dtype == torch.bfloat16
    for key, value in kwargs.items():
        assert torch.equal(frame["kwargs"][key], value), key


@pytest.mark.parametrize("action_dim", [0, 33, 7.0, True, None])
def test_the_loss_refuses_an_action_dim_that_is_not_1_to_32(action_dim):
    with pytest.raises(ValueError, match="action_dim"):
        pi05.Pi05Flow(action_dim=action_dim)


def test_the_chunk_repeats_the_last_action_past_the_episode_end(dataset):
    batcher = _batcher(dataset)
    q01, q99 = torch.tensor(ACTION_Q01), torch.tensor(ACTION_Q99)

    # Frame 3 of episode 0 (rows 0 to 5): rows 3, 4 and 5, then row 5 again.
    sample = batcher.sample(3)
    expected_rows = [3, 4, 5] + [5] * 47
    assert sample["pi05_action_is_pad"].tolist() == [False] * 3 + [True] * 47
    assert torch.allclose(sample["pi05_actions"][:, :7], pi05.quantile_normalize(dataset.action[expected_rows], q01, q99))
    assert torch.count_nonzero(sample["pi05_actions"][:, 7:]) == 0
    # The first frame of episode 1 never reaches into episode 0's rows, nor past row 9.
    assert batcher.sample(6)["pi05_action_is_pad"].tolist() == [False] * 4 + [True] * 46


def test_action_horizon_marks_the_steps_after_it(dataset):
    sample = _batcher(dataset, action_horizon=2).sample(0)

    assert sample["pi05_action_is_pad"].tolist() == [False] * 2 + [True] * 48
    # Only the padding mask changes: the actions are the same chunk.
    assert torch.equal(sample["pi05_actions"], _batcher(dataset).sample(0)["pi05_actions"])


def test_state_and_actions_map_q01_to_minus_one_and_q99_to_one():
    q01, q99 = torch.tensor([0.0, -2.0, 3.0]), torch.tensor([1.0, 2.0, 3.0])

    assert pi05.quantile_normalize(torch.tensor([0.0, -2.0, 3.0]), q01, q99).tolist() == [-1.0, -1.0, -1.0]
    assert pi05.quantile_normalize(torch.tensor([1.0, 2.0, 3.0]), q01, q99).tolist()[:2] == [1.0, 1.0]
    assert pi05.quantile_normalize(torch.tensor([0.5, 0.0, 3.0]), q01, q99).tolist()[:2] == [0.0, 0.0]


def test_the_state_reaches_the_batch_only_through_the_prompt(dataset):
    batcher = _batcher(dataset)
    before = batcher.sample(4)
    dataset.state[4] = torch.tensor(STATE_Q99)
    after = batcher.sample(4)

    assert "state" not in before
    assert not torch.equal(before["input_ids"], after["input_ids"])
    # A dimension at q99 is 1.0, the last bin; dimension 6 has q01 == q99, which the processor maps to -1 (bin 0).
    length = int(after["attention_mask"].sum())
    assert _decode(after["input_ids"][513:length]).endswith("State: 255 255 255 255 255 255 0 255;\nAction: ")
    assert all(torch.equal(before[key], after[key]) for key in before if key not in ("input_ids", "attention_mask"))


def test_the_prompt_is_the_processors_image_tokens_bos_task_and_binned_state(dataset):
    batcher = _batcher(dataset)
    sample = batcher.sample(0)
    state = pi05.quantile_normalize(dataset.state[0], torch.tensor(STATE_Q01), torch.tensor(STATE_Q99))
    bins = " ".join(str(value) for value in pi05.discretize_state(state))
    ids = sample["input_ids"].tolist()
    length = int(sample["attention_mask"].sum())

    assert ids[:512] == [pi05.IMAGE_TOKEN_ID] * 512
    assert ids[512] == BOS_ID
    assert _decode(ids[513:length]) == f"Task: put the bowl on the plate, State: {bins};\nAction: "
    assert ids[length:] == [PAD_ID] * (len(ids) - length)
    assert sample["attention_mask"].tolist() == [1] * length + [0] * (len(ids) - length)


def test_the_state_bins_follow_the_processor_including_out_of_range_values():
    # 256 bins over [-1, 1]; a value below -1 falls in bin -1 and a value from the last edge up in 255.
    assert pi05.discretize_state(torch.tensor([-1.5, -1.0, 0.0, 0.999, 1.0, 2.0])) == [-1, 0, 128, 255, 255, 255]


@pytest.mark.parametrize(("image_resize", "fill"), [("lerobot", -1.0), ("transformers", 0.0)])
def test_a_missing_camera_is_a_masked_slot(dataset, image_resize, fill):
    sample = _batcher(dataset, cameras=(CAMERAS[1], None, CAMERAS[0]), image_resize=image_resize).sample(2)

    assert sample["pi05_observation_image_mask"].tolist() == [True, False, True]
    # Black (-1) as LeRobot fills an empty camera; zeros as PI05Processor pads a missing one.
    assert torch.all(sample["pi05_observation_images"][1] == fill)
    # One prompt image per present camera.
    assert sample["input_ids"].tolist().count(pi05.IMAGE_TOKEN_ID) == 512


def test_an_empty_slot_changes_only_the_image_slots_of_the_batch(dataset):
    two = _batcher(dataset, cameras=CAMERAS).batch([0, 4, 9])
    three = _batcher(dataset, cameras=(*CAMERAS, None)).batch([0, 4, 9])

    # The prompt counts only present cameras, so the tokens are the same; the third slot is the empty one.
    for key in pi05.BATCH_KEYS:
        if key in ("pi05_observation_images", "pi05_observation_image_mask"):
            assert torch.equal(three[key][:, :2], two[key]), key
        else:
            assert torch.equal(three[key], two[key]), key
    assert three["pi05_observation_image_mask"][:, 2].logical_not().all()


def test_one_camera_is_one_slot_and_one_prompt_image(dataset):
    batcher = _batcher(dataset, cameras=(CAMERAS[1],))
    sample = batcher.sample(5)

    assert sample["pi05_observation_images"].shape == (1, 3, 224, 224)
    assert sample["pi05_observation_image_mask"].tolist() == [True]
    assert sample["input_ids"].tolist().count(pi05.IMAGE_TOKEN_ID) == 256
    assert batcher.seq_len == 256 + 200


@pytest.mark.parametrize("image_resize", ["lerobot", "transformers"])
def test_images_are_resized_to_224_and_scaled_to_minus_one_to_one(dataset, image_resize):
    images = _batcher(dataset, image_resize=image_resize).sample(2)["pi05_observation_images"]
    red, green, blue = _frame_color(2, 0)

    expected = torch.tensor([red, green, blue]) / 255.0 * 2 - 1
    assert torch.allclose(images[0].mean(dim=(1, 2)), expected, atol=1e-6)
    for resize in (pi05.resize_with_pad, pi05.resize_image):
        white = resize(np.full((256, 256, 3), 255, np.uint8))
        assert white.shape == (3, 224, 224) and torch.all(white == 1.0)


@pytest.mark.parametrize(("image_resize", "resize"), [("lerobot", "resize_with_pad"), ("transformers", "resize_image")])
def test_each_image_route_goes_through_its_own_resize(dataset, image_resize, resize):
    noise = np.random.default_rng(2).integers(0, 256, (256, 256, 3), dtype=np.uint8)
    dataset.image = lambda row, key: noise

    images = _batcher(dataset, image_resize=image_resize).sample(0)["pi05_observation_images"]

    assert torch.equal(images[0], getattr(pi05, resize)(noise))


def test_lerobot_resize_bilinear_and_centres_black_bars_on_a_360_by_640_frame():
    # A 360 x 640 camera frame: 640 / 224 = 2.857, so 126 x 224 with 49 black rows above and below.
    image = pi05.resize_with_pad(np.full((360, 640, 3), 255, np.uint8))

    assert image.shape == (3, 224, 224)
    assert torch.all(image[:, :49] == -1.0) and torch.all(image[:, 175:] == -1.0)
    assert torch.all(image[:, 49:175] == 1.0)
    # The kernel is bilinear without antialiasing, on the [0, 1] float frame, as LeRobot's model.
    noise = np.random.default_rng(0).integers(0, 256, (256, 256, 3), dtype=np.uint8)
    pixels = torch.from_numpy(noise).permute(2, 0, 1)[None].float() / 255.0
    bilinear = F.interpolate(pixels, size=(224, 224), mode="bilinear", align_corners=False).clamp(0.0, 1.0)
    assert torch.equal(pi05.resize_with_pad(noise), bilinear[0] * 2.0 - 1.0)
    assert not torch.equal(pi05.resize_with_pad(noise), pi05.resize_image(noise))


RESIZE_SHAPES = ((256, 256, 3), (360, 640, 3), (480, 360, 3), (224, 224, 3), (100, 300, 3))


def _lerobot_float_resize(image):
    # LeRobot 0.7.1's pi0.5 image preprocessing on a float frame in [0, 1]: resize_with_pad_torch
    # (bilinear, clamp to [0, 1], centred 0.0 bars, skipped at 224 x 224), then * 2 - 1.
    pixels = torch.from_numpy(image).float().permute(2, 0, 1)[None] / 255.0
    height, width = image.shape[:2]
    if (height, width) != (224, 224):
        ratio = max(width / 224, height / 224)
        size = (int(height / ratio), int(width / ratio))
        pixels = F.interpolate(pixels, size=size, mode="bilinear", align_corners=False).clamp(0.0, 1.0)
        top, extra_h = divmod(224 - size[0], 2)
        left, extra_w = divmod(224 - size[1], 2)
        pixels = F.pad(pixels, (left, left + extra_w, top, top + extra_h), value=0.0)
    return pixels[0] * 2.0 - 1.0


@pytest.mark.parametrize("shape", RESIZE_SHAPES)
def test_lerobot_resize_is_lerobots_float_preprocessing_without_uint8_rounding(shape):
    image = np.random.default_rng(1).integers(0, 256, shape, dtype=np.uint8)
    expected = _lerobot_float_resize(image)

    assert torch.allclose(pi05.resize_with_pad(image), expected, rtol=0, atol=1e-6)
    if shape[:2] != (224, 224):
        # Rounding the resized frame to uint8 moves pixels by up to half a uint8 step (0.0039 in [-1, 1]).
        rounded = torch.round(expected.add(1.0).mul(127.5)).div(127.5).sub(1.0)
        assert not torch.allclose(rounded, expected, rtol=0, atol=1e-6)


def test_lerobot_resize_matches_lerobots_own_function():
    vla_utils = _dependency("lerobot.policies.common.vla_utils")
    for shape in RESIZE_SHAPES:
        image = np.random.default_rng(1).integers(0, 256, shape, dtype=np.uint8)
        frame = torch.from_numpy(image).float() / 255.0
        if shape[:2] != (224, 224):
            frame = vla_utils.resize_with_pad_torch(frame, 224, 224)[0]
        expected = frame.permute(2, 0, 1) * 2.0 - 1.0
        assert torch.allclose(pi05.resize_with_pad(image), expected, rtol=0, atol=1e-6), shape


def test_the_transformers_resize_keeps_the_aspect_ratio_and_pads_bottom_right():
    image = pi05.resize_image(np.full((112, 224, 3), 255, np.uint8))

    assert torch.all(image[:, :112, :] == 1.0)
    assert torch.all(image[:, 112:, :] == 0.0)


def test_frames_come_from_the_right_rows_across_files_and_row_groups(dataset):
    for row in (0, 3, 4, 6, 7, 9):
        assert tuple(dataset.image(row, CAMERAS[1])[0, 0]) == _frame_color(row, 1)
    assert dataset.task(7) == "open the top drawer"
    assert dataset.episode_end.tolist() == [6] * 6 + [10] * 4


def test_images_with_the_datasets_image_feature_decode_to_the_same_frames(tmp_path):
    hf = _dataset(_write_dataset(tmp_path / "hf", hf_images=True))

    for row in (0, 6, 9):
        assert tuple(hf.image(row, CAMERAS[0])[0, 0]) == _frame_color(row, 0)


def test_the_video_copy_gives_the_frames_of_the_image_copy(tmp_path):
    _dependency("av")
    video = _dataset(_write_dataset(tmp_path / "video", video=True))

    for row in (0, 5, 6, 9):
        for camera, key in enumerate(CAMERAS):
            decoded = video.image(row, key).reshape(-1, 3).mean(axis=0)
            assert np.allclose(decoded, _frame_color(row, camera), atol=4), (row, key, decoded)
    batch = _batcher(video).batch([6])
    assert batch["pi05_observation_images"].shape == (1, 2, 3, 224, 224)


class _LongVideo:
    """A 30 fps h264 video's PyAV container: frame k is shown at k/30 s and its pixels are k % 256."""

    skip_frames: set[str] = set()  # the codec's skip_frame settings packets were decoded with

    def __init__(self):
        self.codec = SimpleNamespace(name="h264", skip_frame="DEFAULT")
        self.streams = SimpleNamespace(video=[SimpleNamespace(time_base=Fraction(1, 30), codec_context=self.codec)])
        self._first = 0

    def seek(self, offset, *, stream, backward, any_frame):
        self._first = max(0, offset - 60)  # back to a key frame 2 s earlier, past SKIP_NONREF_UNTIL_S

    def demux(self, stream):
        k = self._first
        while True:
            frame = SimpleNamespace(time=float(k * stream.time_base), to_ndarray=lambda format, k=k: np.full((4, 4, 3), k % 256, np.uint8))
            yield SimpleNamespace(pts=k, decode=lambda frame=frame: (_LongVideo.skip_frames.add(self.codec.skip_frame), [frame])[1])
            k += 1


def test_a_float32_timestamp_far_into_a_video_names_its_frame(tmp_path, monkeypatch):
    root = _write_dataset(tmp_path / "long")
    info = json.loads((root / "meta" / "info.json").read_text())
    for key in CAMERAS:
        info["features"][key]["dtype"] = "video"
    (root / "meta" / "info.json").write_text(json.dumps(info))
    episodes = [{"episode_index": episode, **{f"videos/{key}/{name}": 0 for key in CAMERAS for name in ("chunk_index", "file_index")},
                 **{f"videos/{key}/from_timestamp": 0.0 for key in CAMERAS}} for episode, _, _ in EPISODES]
    (root / "meta" / "episodes" / "chunk-000").mkdir(parents=True)
    pq.write_table(pa.Table.from_pylist(episodes), root / "meta" / "episodes" / "chunk-000" / "file-000.parquet")
    video = _dataset(root)
    monkeypatch.setattr(pi05.VideoFrames, "_container", lambda self, path: _LongVideo())

    # Frame 78376 is shown at 2612.5333...s; float32 stores it as 2612.533447265625, 1.1e-4 s off.
    for k in range(78371, 78382):
        video.timestamp[0] = np.float32(k / 30)
        assert video.image(0, CAMERAS[0])[0, 0, 0] == k % 256, k
    # The frames 1 s or more before the one asked for were decoded skipping non-reference frames.
    assert _LongVideo.skip_frames == {"NONREF", "DEFAULT"}
    # A time between two frames still names none.
    video.timestamp[0] = np.float32(78376.5 / 30)
    with pytest.raises(ValueError, match="no frame within"):
        video.image(0, CAMERAS[0])
    # Past 2**19 s a float32 is coarser than half a frame period at the dataset's 10 fps.
    video.timestamp[0] = np.float32(2**19)
    with pytest.raises(ValueError, match="too coarse"):
        video.image(0, CAMERAS[0])


def _write_h264(path: Path, n_frames: int, *, gop: int, seed: int = 0) -> None:
    """``n_frames`` of moving noise at 30 fps in an h264 file, with B frames (some never referenced) and a keyframe every ``gop``."""
    av = _dependency("av")
    rng = np.random.default_rng(seed)
    base = rng.integers(0, 256, (72, 128, 3), dtype=np.uint8)
    path.parent.mkdir(parents=True, exist_ok=True)
    with av.open(str(path), "w") as container:
        stream = container.add_stream("libx264", rate=30, options={"g": str(gop), "bf": "3", "b-pyramid": "normal"})
        stream.codec_context.width, stream.codec_context.height = 128, 72
        stream.codec_context.pix_fmt = "yuv420p"
        for frame in range(n_frames):
            image = np.roll(base, 2 * frame, axis=1)
            image[:8] = rng.integers(0, 256, (8, 128, 3), dtype=np.uint8)
            container.mux(stream.encode(av.VideoFrame.from_ndarray(image, format="rgb24")))
        container.mux(stream.encode())


def _every_frame(path: Path) -> list[tuple[float, np.ndarray]]:
    """Each frame's time and pixels, decoded in one pass from the start, nothing skipped."""
    av = _dependency("av")
    with av.open(str(path)) as container:
        return [(float(frame.time), frame.to_ndarray(format="rgb24")) for frame in container.decode(video=0)]


@pytest.mark.parametrize("skip_until_s", [pi05.SKIP_NONREF_UNTIL_S, 0.1])
def test_h264_frames_found_by_seeking_are_the_frames_of_a_full_decode(tmp_path, monkeypatch, skip_until_s):
    # Non-reference frames are skipped on the way to the frame asked for: the frames decoded must not change.
    monkeypatch.setattr(pi05, "SKIP_NONREF_UNTIL_S", skip_until_s)
    path = tmp_path / "file-000.mp4"
    _write_h264(path, 150, gop=60)
    frames = _every_frame(path)
    videos = pi05.VideoFrames()
    order = np.random.default_rng(0).permutation(len(frames)).tolist()

    assert len(frames) == 150
    # Shuffled (seeks back and forward), then the first, the last (an episode's end) and around a keyframe.
    for index in order + [0, 149, 59, 60, 61, 149]:
        time, pixels = frames[index]
        assert np.array_equal(videos.frame(path, time), pixels), index
    # Within LeRobot's tolerance the nearest frame is returned; past it, none.
    assert np.array_equal(videos.frame(path, frames[149][0] + 0.5 * pi05.VIDEO_TOLERANCE_S), frames[149][1])
    assert np.array_equal(videos.frame(path, frames[90][0] - 0.5 * pi05.VIDEO_TOLERANCE_S), frames[90][1])
    with pytest.raises(ValueError, match="no frame within"):
        videos.frame(path, frames[90][0] + 0.5 / 30)
    with pytest.raises(ValueError, match="no frame within"):
        videos.frame(path, frames[149][0] + 1 / 30)


@pytest.mark.parametrize(
    "cameras",
    [
        (CAMERAS[1],),
        CAMERAS,
        (*CAMERAS, None),
        (CAMERAS[1], None, CAMERAS[0]),
        (*CAMERAS, CAMERAS[0]),
    ],
    ids=["1-slot", "2-slots", "3-slots-last-empty", "3-slots-middle-empty", "3-slots-all-present"],
)
@pytest.mark.parametrize("video", [False, True])
def test_a_batch_is_the_same_on_worker_threads_as_on_one_thread(tmp_path, video, cameras):
    if video:
        _dependency("av")
    root = _write_dataset(tmp_path / "libero", video=video)
    rows = [9, 0, 5, 6, 3, 9, 1, 8]

    serial = _batcher(_dataset(root), cameras=cameras, workers=1).batch(rows)
    threaded = _batcher(_dataset(root), cameras=cameras, workers=4)
    # One slot per camera name; the prompt has the image tokens of the present ones.
    assert serial["pi05_observation_images"].shape[1] == len(cameras)
    assert serial["pi05_observation_image_mask"][0].tolist() == [bool(key) for key in cameras]
    assert (serial["input_ids"] == pi05.IMAGE_TOKEN_ID).sum(dim=1).tolist() == [256 * sum(map(bool, cameras))] * len(rows)

    for _ in range(2):
        batch = threaded.batch(rows)
        assert batch.keys() == serial.keys()
        assert all(torch.equal(batch[key], serial[key]) for key in serial)
    assert all(torch.equal(threaded.sample(row)[key], serial[key][slot]) for slot, row in enumerate(rows) for key in serial)


@pytest.mark.parametrize("workers", [-1, 1.5, True])
def test_workers_is_a_count(dataset, workers):
    with pytest.raises(ValueError, match="workers must be"):
        _batcher(dataset, workers=workers)


# ─── Parity with transformers' PI05Processor ─────────────────────────────────


def test_the_sample_matches_transformers_pi05_processor(dataset):
    transformers = _dependency("transformers")
    _dependency("torchvision")
    if not hasattr(transformers, "PI05Processor"):
        if REQUIRE_DEPENDENCIES:
            pytest.fail(f"transformers {transformers.__version__} has no PI05Processor")
        pytest.skip("this transformers has no PI05Processor")
    from tokenizers import Tokenizer
    from tokenizers import models
    from tokenizers import pre_tokenizers

    vocab = {"<pad>": 0, "<eos>": 1, "<bos>": 2, "<unk>": 3}
    for char in sorted({char for _, _, task in EPISODES for char in task} | set("Task:State;Action,-0123456789 \n")):
        vocab.setdefault(char, len(vocab))
    backend = Tokenizer(models.WordLevel(vocab, unk_token="<unk>"))
    backend.pre_tokenizer = pre_tokenizers.Split("", "isolated")

    def tokenizer():
        return transformers.PreTrainedTokenizerFast(
            tokenizer_object=backend, bos_token="<bos>", eos_token="<eos>", pad_token="<pad>", unk_token="<unk>"
        )

    processor = transformers.PI05Processor(
        image_processor=transformers.PI0ImageProcessor(),
        tokenizer=tokenizer(),
        state_q01=STATE_Q01,
        state_q99=STATE_Q99,
        actions_q01=ACTION_Q01,
        actions_q99=ACTION_Q99,
    )
    ours = tokenizer()
    image_token_id = pi05.prepare_tokenizer(ours)
    assert image_token_id == processor.image_token_id
    batcher = _batcher(dataset, image_resize="transformers")
    batcher.tokenizer = ours
    # Noisy camera images, so the resize is compared on more than flat colors.
    noise = {key: np.random.default_rng(seed).integers(0, 256, (256, 256, 3), dtype=np.uint8) for seed, key in enumerate(CAMERAS)}
    dataset.image = lambda row, key: noise[key]
    row = 4
    sample = batcher.sample(row)
    rows, _ = pi05.action_window(row, int(dataset.episode_end[row]))

    expected = processor(
        images=[[dataset.image(row, key) for key in CAMERAS]],
        text=[dataset.task(row)],
        state=dataset.state[row : row + 1],
        actions=dataset.action[rows],
        padding="max_length",
        max_length=batcher.seq_len,
    )

    assert sample["input_ids"].tolist() == expected["input_ids"][0].tolist()
    assert sample["attention_mask"].tolist() == expected["attention_mask"][0].tolist()
    assert torch.allclose(sample["pi05_actions"], expected["actions"][0], atol=1e-6)
    # The processor emits one slot per given image, as the recipe's default two cameras do.
    assert sample["pi05_observation_images"].shape == expected["pixel_values"][0].shape
    assert torch.allclose(sample["pi05_observation_images"], expected["pixel_values"][0], atol=1e-6)
    assert sample["pi05_observation_image_mask"].tolist() == expected["pixel_attention_mask"][0].tolist()


# ─── Refusals ────────────────────────────────────────────────────────────────


def test_a_dataset_in_another_lerobot_format_is_refused(tmp_path):
    root = _write_dataset(tmp_path / "old", info_changes={"codebase_version": "v2.1"})

    with pytest.raises(ValueError, match="LeRobot format v2.1; this task reads format v3.0"):
        _dataset(root)


def test_statistics_without_quantiles_are_refused(tmp_path):
    root = _write_dataset(tmp_path / "mean_std", stats_changes={"action": {"mean": [0.0] * 7, "std": [1.0] * 7}})

    with pytest.raises(ValueError, match="no q01 and q99 for action"):
        _batcher(_dataset(root))


def test_a_prompt_over_the_text_budget_is_refused_not_truncated(dataset):
    batcher = _batcher(dataset, max_text_tokens=20)

    with pytest.raises(ValueError, match="over max_text_tokens=20"):
        batcher.sample(0)


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"cameras": ()}, "names 1 to 3 slots"),
        ({"cameras": (*CAMERAS, None, None)}, "names 1 to 3 slots"),
        ({"cameras": (None, None, None)}, "names no camera"),
        ({"cameras": ("observation.state", None, None)}, "not an image or video feature"),
        ({"action_horizon": 0}, "action_horizon must be 1 to 50"),
        ({"action_horizon": 51}, "action_horizon must be 1 to 50"),
        ({"image_dtype": "float16"}, "image_dtype must be one of"),
        ({"image_resize": "squash"}, "image_resize must be one of"),
    ],
)
def test_batcher_settings_outside_the_model_are_refused(dataset, kwargs, match):
    with pytest.raises(ValueError, match=match):
        _batcher(dataset, **kwargs)


def test_statistics_of_another_width_are_refused(tmp_path):
    root = _write_dataset(tmp_path / "wide", stats_changes={"action": {"q01": ACTION_Q01[:6], "q99": ACTION_Q99[:6]}})

    with pytest.raises(ValueError, match="action has 7 dimensions but its statistics have 6"):
        _batcher(_dataset(root))


def test_a_tokenizer_without_a_pad_token_is_refused(dataset):
    tokenizer = CharTokenizer()
    tokenizer.pad_token_id = None

    with pytest.raises(ValueError, match="no pad token"):
        pi05.Pi05Batcher(dataset=dataset, tokenizer=tokenizer)


def test_more_than_32_action_dimensions_are_refused(dataset):
    dataset.action = torch.zeros(len(dataset), 33)

    with pytest.raises(ValueError, match="at most 32"):
        _batcher(dataset)


def test_a_tokenizer_with_another_image_token_id_is_refused(monkeypatch):
    transformers = _dependency("transformers")

    class Tokenizer:
        def add_special_tokens(self, tokens):
            pass

        def add_tokens(self, tokens):
            pass

        def convert_tokens_to_ids(self, token):
            return 7

    monkeypatch.setattr(transformers.AutoTokenizer, "from_pretrained", lambda name: Tokenizer())

    with pytest.raises(ValueError, match="pi0.5 looks for 257152"):
        pi05.load_tokenizer("some/tokenizer")


# ─── The schedule, the data order and the job ────────────────────────────────


def test_the_learning_rate_is_openpis_pi05_libero_schedule():
    def lr(step):
        return pi05.openpi_learning_rate(step, peak_lr=5e-5, warmup_steps=10000, decay_steps=1000000, decay_lr=5e-5)

    assert lr(0) == pytest.approx(5e-5 / 10001)
    assert lr(5000) == pytest.approx(5e-5 / 10001 + (5e-5 - 5e-5 / 10001) / 2)
    assert lr(10000) == pytest.approx(5e-5)
    assert lr(29999) == pytest.approx(5e-5)
    # A real decay reaches decay_lr at decay_steps and stays there.
    assert pi05.openpi_learning_rate(30, peak_lr=1.0, warmup_steps=10, decay_steps=30, decay_lr=0.1) == pytest.approx(0.1)
    assert pi05.openpi_learning_rate(20, peak_lr=1.0, warmup_steps=10, decay_steps=30, decay_lr=0.1) == pytest.approx(
        0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi / 2))
    )


def test_each_pass_shuffles_every_frame_once():
    order = pi05.frame_order(10, 25, seed=3)

    assert len(order) == 25
    assert sorted(order[:10]) == list(range(10)) and sorted(order[10:20]) == list(range(10))
    assert not np.array_equal(order[:10], order[10:20])
    assert np.array_equal(order, pi05.frame_order(10, 25, seed=3))
    assert not np.array_equal(order, pi05.frame_order(10, 25, seed=4))


@pytest.mark.parametrize("lora", [False, True])
def test_the_job_is_the_catalogs_pi05_training_file(lora):
    body = pi05_train.job_body(pi05_train.Config(lora=lora))
    (sub_job,) = body["sub_job_configs"]
    training = sub_job["training_config"]

    assert sub_job["model_name"] == "lerobot/pi05_base"
    assert (training["model_provider"], training["n_gpus"], training["sp_size"]) == ("pi05", 8, 1)
    assert (training["train_batch_size"], training["optimizer"]["lr"]) == (256, 5e-05)
    assert training["optimizer"]["betas"] == [0.9, 0.95]
    assert ("peft_config" in training) is lora


def test_the_defaults_are_openpis_pi05_libero_settings():
    config = pi05_train.Config()

    # openpi's batch, schedule and steps; the full 50-step chunk and LeRobot's image preprocessing.
    assert (config.max_steps, config.warmup_steps, config.action_horizon) == (30000, 10000, 50)
    assert (config.image_resize, config.image_dtype) == ("lerobot", "bfloat16")
    assert pi05_train.camera_slots(config.cameras) == pi05.LIBERO_CAMERAS
    # The two LIBERO cameras (openpi's base and left wrist slots), with no empty third slot.
    assert pi05.LIBERO_CAMERAS == CAMERAS


def test_the_catalog_smoke_probe_sends_the_recipes_batch():
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "model-catalog"))
    import smoke_test_catalog as smoke

    # model-catalog/smoke_test_catalog.py's pi05 probe states the recipe's batch layout without importing it.
    assert (smoke.PI05_IMAGE_SIZE, smoke.PI05_IMAGE_SEQ_LENGTH, smoke.PI05_IMAGE_TOKEN_ID) == (
        pi05.IMAGE_SIZE,
        pi05.IMAGE_SEQ_LENGTH,
        pi05.IMAGE_TOKEN_ID,
    )
    assert (smoke.PI05_CHUNK_SIZE, smoke.PI05_MAX_ACTION_DIM, smoke.PI05_MAX_TEXT_TOKENS) == (
        pi05.CHUNK_SIZE,
        pi05.MAX_ACTION_DIM,
        pi05.MAX_TEXT_TOKENS,
    )
    assert smoke.PI05_CAMERA_SLOTS == tuple(key is not None for key in pi05.LIBERO_CAMERAS)
    assert smoke.PI05_ACTION_DIM == len(ACTION_Q01)


# ─── The training loop ───────────────────────────────────────────────────────


def _run(monkeypatch, tmp_path, restored_step=None, **settings):
    root = _write_dataset(tmp_path / "loop")
    calls = {"steps": [], "logged": [], "saved": 0, "saved_types": []}

    @contextmanager
    def running_job(client, body, job_id=None):
        calls["body"] = body
        yield "job-1"

    @contextmanager
    def setup_logging(config, client=None, job_id=None):
        yield type("Logger", (), {"log_metrics": lambda self, metrics, step: calls["logged"].append((step, metrics))})()

    def forward_backward_step(client, job_id, kwargs, context=None, learning_rate=None, processing=None):
        calls["steps"].append({"kwargs": kwargs, "context": context, "lr": learning_rate, "processing": processing})
        step_result = {"metrics": {"grad_norm": 1.0}}
        if restored_step is not None:
            # The job's step count: the restored step plus the steps taken since.
            step_result["global_steps"] = restored_step + len(calls["steps"])
        return {"avg_loss": 0.5, "metrics": {}}, step_result

    def save(client, job_id):
        calls["saved"] += 1
        return {"weights-only": {"checkpoint_id": "cp_final"}}

    def save_checkpoint(client, job_id, checkpoint_type="weights-only"):
        calls["saved_types"].append(checkpoint_type)
        return {"checkpoint_id": f"cp_{len(calls['saved_types'])}"}

    monkeypatch.setattr(pi05_train, "make_client", lambda config, connection: object())
    monkeypatch.setattr(pi05_train, "running_job", running_job)
    monkeypatch.setattr(pi05_train, "setup_logging", setup_logging)
    monkeypatch.setattr(pi05_train, "forward_backward_step", forward_backward_step)
    monkeypatch.setattr(pi05_train, "save_example_checkpoints", save)
    monkeypatch.setattr(pi05_train, "save_checkpoint", save_checkpoint)
    monkeypatch.setattr(pi05_train, "load_tokenizer", lambda name: CharTokenizer())
    config = pi05_train.Config(
        data=str(root),
        cache_dir=str(tmp_path / "hf-cache"),
        config="unused",
        log_path=str(tmp_path / "logs"),
        **{"train_batch_size": 8, **settings},
    )
    return pi05_train.main(config), calls


def test_each_step_sends_a_batch_of_frames_with_the_pi05_flow_loss_and_openpis_rate(monkeypatch, tmp_path):
    result, calls = _run(monkeypatch, tmp_path, max_steps=3, warmup_steps=2)

    assert result == {"job_id": "job-1", "checkpoint_id": "cp_final"}
    assert calls["saved"] == 1
    assert [step["lr"] for step in calls["steps"]] == pytest.approx([5e-5 / 3, 5e-5 / 3 + (5e-5 - 5e-5 / 3) / 2, 5e-5])
    for step in calls["steps"]:
        # The request: the pi05_flow loss with the dataset's 7 action dimensions, and the batch keys.
        assert step["processing"] == {"loss_fn": "pi05_flow", "config": {"action_dim": 7}}
        assert type(step["processing"]["config"]["action_dim"]) is int
        assert step["kwargs"]["pi05_actions"].shape == (8, 50, 32)
        assert step["kwargs"]["pi05_observation_images"].dtype == torch.bfloat16
        assert set(step["kwargs"]) == set(pi05.BATCH_KEYS)
    # The first 10 frames cover the 10-frame dataset once before any repeats.
    first_pass = torch.cat([step["kwargs"]["pi05_actions"][:, 0, 0] for step in calls["steps"]])[:10]
    assert len(set(first_pass.tolist())) == 10
    step, metrics = calls["logged"][0]
    assert step == 0 and metrics["train_loss"] == 0.5 and metrics["grad_norm"] == 1.0
    assert metrics["action_steps"] == float((~calls["steps"][0]["kwargs"]["pi05_action_is_pad"]).sum())


def test_each_step_gets_the_batch_of_its_own_frames_though_it_is_built_ahead(monkeypatch, tmp_path):
    _, calls = _run(monkeypatch, tmp_path, max_steps=3, seed=4)
    batcher = pi05.Pi05Batcher(dataset=_dataset(tmp_path / "loop"), tokenizer=CharTokenizer(), workers=1)
    order = pi05.frame_order(len(batcher.dataset), 3 * 8, seed=4)

    assert len(calls["steps"]) == 3
    for step, sent in enumerate(calls["steps"]):
        expected = batcher.batch(order[step * 8 : (step + 1) * 8].tolist())
        assert all(torch.equal(sent["kwargs"][key], expected[key]) for key in pi05.BATCH_KEYS), step
    assert all(metrics["time_batch_wait"] >= 0.0 for _, metrics in calls["logged"])


def test_a_batch_that_fails_on_the_prefetch_thread_stops_the_run(monkeypatch, tmp_path):
    built = []
    original = pi05.Pi05Batcher.batch

    def batch(self, rows):
        if built:
            raise RuntimeError("frame 3 is unreadable")
        built.append(rows)
        return original(self, rows)

    monkeypatch.setattr(pi05.Pi05Batcher, "batch", batch)
    with pytest.raises(RuntimeError, match="frame 3 is unreadable"):
        _run(monkeypatch, tmp_path, max_steps=3)


def test_the_run_settings_reach_the_batches(monkeypatch, tmp_path):
    _, calls = _run(
        monkeypatch,
        tmp_path,
        max_steps=1,
        action_horizon=2,
        image_dtype="float32",
        image_resize="transformers",
        cameras=",".join(CAMERAS) + ",",
    )
    kwargs = calls["steps"][0]["kwargs"]

    assert kwargs["pi05_action_is_pad"][:, 2:].all()
    assert kwargs["pi05_observation_images"].dtype == torch.float32
    # A trailing empty name is an empty third slot; the transformers route fills it with zeros, LeRobot's with -1.
    assert kwargs["pi05_observation_image_mask"][:, 2].logical_not().all()
    assert torch.all(kwargs["pi05_observation_images"][:, 2] == 0.0)


def test_an_ema_decay_is_refused_before_any_job_starts(monkeypatch, tmp_path):
    with pytest.raises(ValueError, match="no moving average"):
        _run(monkeypatch, tmp_path, ema_decay=0.999)


def test_a_batch_the_gpus_cannot_split_evenly_is_refused_before_any_job_starts(monkeypatch, tmp_path):
    # The catalog job has 8 GPUs; each data-parallel rank takes an equal share of the rows.
    with pytest.raises(ValueError, match="train_batch_size=12 must be a multiple of the job's n_gpus=8"):
        _run(monkeypatch, tmp_path, train_batch_size=12)


def test_prompts_longer_than_the_jobs_window_are_refused(monkeypatch, tmp_path):
    with pytest.raises(ValueError, match="over the job's max_seq_len=512"):
        _run(monkeypatch, tmp_path, max_seq_len=512)


def test_a_new_run_sends_no_source_checkpoint():
    (sub_job,) = pi05_train.job_body(pi05_train.Config())["sub_job_configs"]

    assert "source_checkpoint_info" not in sub_job


def test_a_resumed_run_creates_its_job_from_the_resumable_checkpoint():
    config = pi05_train.Config(resume_job_id="job-0", resume_checkpoint_id="cp_20", start_step=20)
    body = pi05_train.job_body(config)
    (sub_job,) = body["sub_job_configs"]

    assert sub_job["source_checkpoint_info"] == {"checkpoint_id": "cp_20", "source_job_id": "job-0"}
    # Only the checkpoint differs from a new run's job.
    del sub_job["source_checkpoint_info"]
    assert body == pi05_train.job_body(pi05_train.Config())


def test_save_every_saves_the_checkpoint_type_it_is_given(monkeypatch, tmp_path):
    _, calls = _run(monkeypatch, tmp_path / "resumable", max_steps=5, save_every=2, save_type="resumable")

    # Steps 2 and 4 save resumable checkpoints; the final one is weights-only.
    assert calls["saved_types"] == ["resumable", "resumable"] and calls["saved"] == 1
    _, calls = _run(monkeypatch, tmp_path / "weights-only", max_steps=3, save_every=2)
    assert calls["saved_types"] == ["weights-only"]


def test_a_resumed_run_starts_at_start_step_with_that_steps_rate_and_frames(monkeypatch, tmp_path):
    settings = {"max_steps": 4, "warmup_steps": 3, "seed": 5}
    _, full = _run(monkeypatch, tmp_path / "full", restored_step=0, **settings)
    _, resumed = _run(
        monkeypatch,
        tmp_path / "resumed",
        restored_step=2,
        resume_job_id="job-0", resume_checkpoint_id="cp_2", start_step=2, **settings
    )

    assert resumed["body"]["sub_job_configs"][0]["source_checkpoint_info"]["checkpoint_id"] == "cp_2"
    assert [step for step, _ in resumed["logged"]] == [2, 3]
    assert [step["lr"] for step in resumed["steps"]] == pytest.approx([step["lr"] for step in full["steps"][2:]])
    for done, again in zip(full["steps"][2:], resumed["steps"], strict=True):
        assert torch.equal(done["kwargs"]["pi05_actions"], again["kwargs"]["pi05_actions"])


def test_a_job_at_another_step_than_start_step_stops_the_run(monkeypatch, tmp_path):
    # The checkpoint was saved at step 3, not at the start_step=2 the run was given.
    with pytest.raises(RuntimeError, match="job job-1 is at global step 4, not 3"):
        _run(monkeypatch, tmp_path, restored_step=3, max_steps=4, resume_job_id="job-0", resume_checkpoint_id="cp_3", start_step=2)


@pytest.mark.parametrize(
    ("settings", "match"),
    [
        ({"save_type": "full"}, "save_type must be weights-only or resumable"),
        ({"start_step": 3}, "start_step=3 must be in"),
        ({"start_step": 1}, "start_step needs resume_job_id and resume_checkpoint_id"),
        ({"resume_job_id": "job-0", "resume_checkpoint_id": "cp_1"}, "resuming needs start_step="),
        ({"resume_job_id": "job-0", "resume_checkpoint_id": "cp_1", "start_step": 1, "job_id": "job-2"}, "omit job_id"),
        ({"resume_job_id": "job-0", "start_step": 1}, "source_job_id requires checkpoint_id"),
        ({"resume_checkpoint_id": "cp_1", "start_step": 1}, "checkpoint_id requires source_job_id"),
    ],
)
def test_resume_settings_that_do_not_fit_are_refused_before_any_job_starts(monkeypatch, tmp_path, settings, match):
    with pytest.raises(ValueError, match=match):
        _run(monkeypatch, tmp_path, max_steps=3, **settings)


def test_a_run_needs_data(monkeypatch, tmp_path):
    with pytest.raises(SystemExit, match="data= is required"):
        pi05_train.make_batcher(pi05_train.Config(), max_seq_len=1024)


# ─── One frame without a dataset (rows.build_batch) ──────────────────────────


def _frame_dict(dataset, row: int, slots=CAMERAS) -> dict:
    rows, past_end = pi05.action_window(row, int(dataset.episode_end[row]))
    return {
        "images": {key: dataset.image(row, key) for key in CAMERAS},
        "slots": list(slots),
        "present": [key in CAMERAS for key in slots],
        "state": dataset.state[row].numpy(),
        "task": dataset.task(row),
        "actions": dataset.action[rows].numpy(),
        "action_is_pad": past_end,
        "stats": {"observation.state": {"q01": STATE_Q01, "q99": STATE_Q99}, "actions": {"q01": ACTION_Q01, "q99": ACTION_Q99}},
    }


@pytest.fixture
def rows(monkeypatch):
    from recipes.sft_quickstart.pi05_libero import rows

    monkeypatch.setattr(rows, "_tokenizer", lambda tokenizer_dir: CharTokenizer())
    return rows


@pytest.mark.parametrize(("image_resize", "action_horizon"), [("lerobot", 50), ("transformers", 3)])
def test_build_batch_is_the_training_sample_of_the_frame(dataset, rows, image_resize, action_horizon):
    for row in (0, 4, 9):
        batch = rows.build_batch(
            _frame_dict(dataset, row), "tokenizer-dir", image_resize=image_resize, action_horizon=action_horizon, image_dtype="float32"
        )
        expected = _batcher(dataset, image_resize=image_resize, action_horizon=action_horizon).sample(row)

        assert list(batch) == list(pi05.BATCH_KEYS)
        for key in pi05.BATCH_KEYS:
            assert batch[key].shape == (1, *expected[key].shape), key
            assert torch.equal(batch[key][0], expected[key]), (row, key)


def test_build_batch_defaults_are_the_recipes(dataset, rows):
    config = pi05_train.Config()
    batch = rows.build_batch(_frame_dict(dataset, 2), "tokenizer-dir")
    expected = _batcher(
        dataset,
        cameras=pi05_train.camera_slots(config.cameras),
        action_horizon=config.action_horizon,
        image_resize=config.image_resize,
        image_dtype=config.image_dtype,
        max_text_tokens=config.max_text_tokens,
    ).sample(2)

    assert all(torch.equal(batch[key][0], expected[key]) for key in pi05.BATCH_KEYS)


def test_build_batch_puts_each_camera_in_its_slot(dataset, rows):
    batch = rows.build_batch(_frame_dict(dataset, 3, slots=("unused", CAMERAS[1], CAMERAS[0])), "tokenizer-dir")
    expected = _batcher(dataset, cameras=(None, CAMERAS[1], CAMERAS[0]), image_dtype="bfloat16").sample(3)

    assert batch["pi05_observation_image_mask"].tolist() == [[False, True, True]]
    assert torch.equal(batch["pi05_observation_images"][0], expected["pi05_observation_images"])


@pytest.mark.parametrize(
    ("change", "match"),
    [
        (lambda frames: frames.update(present=[True]), "name the same 1 to 3 camera slots"),
        (lambda frames: frames.update(slots=[*CAMERAS, "a", "b"], present=[True, True, False, False]), "1 to 3 camera slots"),
        (lambda frames: frames.update(present=[False, False]), "no camera slot is present"),
        (lambda frames: frames["images"].pop(CAMERAS[0]), "have no image"),
        (lambda frames: frames.update(actions=frames["actions"][:10]), r"actions must be \[50, d\]"),
        (lambda frames: frames.update(stats={"actions": {"q01": ACTION_Q01, "q99": ACTION_Q99}}), "no q01 and q99 for state"),
        (lambda frames: frames["stats"].update(actions={"q01": ACTION_Q01[:6], "q99": ACTION_Q99[:6]}), "statistics have 6"),
    ],
)
def test_build_batch_refuses_a_frame_pi05_cannot_take(dataset, rows, change, match):
    frames = _frame_dict(dataset, 0)
    change(frames)

    with pytest.raises(ValueError, match=match):
        rows.build_batch(frames, "tokenizer-dir")
