# Copyright 2025 Snowflake Inc.
# SPDX-License-Identifier: Apache-2.0

"""The pi0.5 FineART recipe: episode selection, its batches, the fetch plan and the held-out evaluation."""

from __future__ import annotations

import importlib
import json
import os
import re
import shutil
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import pytest
import torch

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

from recipes.sft_quickstart.pi05_fineart import data as fineart  # noqa: E402
from recipes.sft_quickstart.pi05_fineart import eval_heldout  # noqa: E402
from recipes.sft_quickstart.pi05_fineart import fetch  # noqa: E402
from recipes.sft_quickstart.pi05_fineart import metric  # noqa: E402
from recipes.sft_quickstart.pi05_fineart import train as fineart_train  # noqa: E402
from recipes.sft_quickstart.pi05_libero import task as pi05  # noqa: E402

CAMERAS = fineart.FINEART_CAMERAS
ALL_CAMERAS = (*CAMERAS, "observation.images.cam_low")
WIDTH = 14
HEIGHT_PX, WIDTH_PX = 360, 640
STATE_Q01 = [-1.0 - 0.1 * d for d in range(WIDTH)]
STATE_Q99 = [1.0 + 0.1 * d for d in range(WIDTH)]
ACTION_Q01 = [-1.5 + 0.05 * d for d in range(WIDTH)]
ACTION_Q99 = [1.5 + 0.05 * d for d in range(WIDTH)]
# (episode, length, task index) per data file: episodes 4, 7 and 9 share file 0, episode 12 is in file 1.
FILES = (((4, 5, 0), (7, 3, 1), (9, 4, 0)), ((12, 6, 1),))
TASKS = ("Fold the towel", "Stack the cups")
SUBTASKS = {
    7: [
        {"role": "assistant", "content": "grab the cup", "style": "subtask", "timestamp": 1 / 30, "camera": None},
        {"role": "assistant", "content": "place it", "style": "subtask", "timestamp": 2 / 30, "camera": None},
    ]
}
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


def _episodes():
    """(file, episode, length, task, first global index) in frame order."""
    index = 0
    for file_index, episodes in enumerate(FILES):
        for episode, length, task in episodes:
            yield file_index, episode, length, task, index
            index += length


def _info() -> dict:
    video = {"dtype": "video", "shape": [HEIGHT_PX, WIDTH_PX, 3]}
    return {
        "codebase_version": "v3.0",
        "fps": 30,
        "robot_type": "aloha",
        "data_path": "data/chunk-{chunk_index:03d}/file-{file_index:03d}.parquet",
        "video_path": "videos/{video_key}/chunk-{chunk_index:03d}/file-{file_index:03d}.mp4",
        "features": {
            "observation.state": {"dtype": "float32", "shape": [WIDTH]},
            "action": {"dtype": "float32", "shape": [WIDTH]},
            "language_persistent": {"dtype": "language", "shape": [1]},
            "timestamp": {"dtype": "float32", "shape": [1]},
            **{name: {"dtype": "int64", "shape": [1]} for name in ("frame_index", "episode_index", "index", "task_index")},
            **{key: dict(video) for key in ALL_CAMERAS},
        },
    }


def _data_table(episodes) -> "pa.Table":
    persistent_type = pa.list_(
        pa.struct([("role", pa.string()), ("content", pa.string()), ("style", pa.string()), ("timestamp", pa.float32()), ("camera", pa.string())])
    )
    columns = {name: [] for name in ("observation.state", "action", "language_persistent", "timestamp", "frame_index", "episode_index", "index", "task_index")}
    for _, episode, length, task, first in episodes:
        for frame in range(length):
            row = first + frame
            columns["observation.state"].append([0.01 * row + 0.1 * d for d in range(WIDTH)])
            columns["action"].append([0.02 * row - 0.05 * d for d in range(WIDTH)])
            columns["language_persistent"].append(SUBTASKS.get(episode, []))
            columns["timestamp"].append(frame / 30)
            columns["frame_index"].append(frame)
            columns["episode_index"].append(episode)
            columns["index"].append(row)
            columns["task_index"].append(task)
    types = {
        "observation.state": pa.list_(pa.float32(), WIDTH),
        "action": pa.list_(pa.float32(), WIDTH),
        "language_persistent": persistent_type,
        "timestamp": pa.float32(),
    }
    return pa.table({name: pa.array(values, types.get(name, pa.int64())) for name, values in columns.items()})


def _write_data_file(path: Path, episodes) -> None:
    """One row group per episode, as FineART writes them."""
    path.parent.mkdir(parents=True, exist_ok=True)
    table = _data_table(episodes)
    with pq.ParquetWriter(path, table.schema) as writer:
        start = 0
        for *_, length, _, _ in episodes:
            writer.write_table(table.slice(start, length))
            start += length


def _write_meta(root: Path, *, info_changes=None) -> None:
    info = _info()
    info.update(info_changes or {})
    (root / "meta" / "episodes" / "chunk-000").mkdir(parents=True)
    (root / "meta" / "info.json").write_text(json.dumps(info))
    (root / "README.md").write_text("FineART, a test copy\n")
    stats = {
        "observation.state": {"q01": STATE_Q01, "q99": STATE_Q99},
        "action": {"q01": ACTION_Q01, "q99": ACTION_Q99},
    }
    (root / "meta" / "stats.json").write_text(json.dumps(stats))
    pd.DataFrame({"task_index": [0, 1]}, index=list(TASKS)).to_parquet(root / "meta" / "tasks.parquet")
    rows = [
        {
            "episode_index": episode,
            "length": length,
            "data/chunk_index": 0,
            "data/file_index": file_index,
            "dataset_from_index": first,
            "dataset_to_index": first + length,
            **{f"videos/{key}/chunk_index": 0 for key in ALL_CAMERAS},
            **{f"videos/{key}/file_index": episode for key in ALL_CAMERAS},
            **{f"videos/{key}/from_timestamp": 0.0 for key in ALL_CAMERAS},
            "stats/action/min": [0.0] * WIDTH,
        }
        for file_index, episode, length, _, first in _episodes()
    ]
    pq.write_table(pa.Table.from_pylist(rows), root / "meta" / "episodes" / "chunk-000" / "file-000.parquet")
    # Idle-free segments: episode 4's frames 1-4, episode 7's all, episode 12's 0-1 and 3-5 (global index).
    (root / "meta" / "sampling").mkdir()
    np.savez(
        root / "meta" / "sampling" / "sampling_index.npz",
        seg_start=np.array([1, 5, 12, 15]),
        seg_len=np.array([4, 3, 2, 3]),
        seg_episode=np.array([4, 7, 12, 12]),
    )


def _write_dataset(root: Path, **kwargs) -> Path:
    _write_meta(root, **kwargs)
    for file_index in range(len(FILES)):
        rows = [entry for entry in _episodes() if entry[0] == file_index]
        _write_data_file(root / "data" / "chunk-000" / f"file-{file_index:03d}.parquet", rows)
    return root


@pytest.fixture
def root(tmp_path) -> Path:
    return _write_dataset(tmp_path / "fineart")


def _noise_image(row: int, key: str) -> np.ndarray:
    seed = row * 10 + CAMERAS.index(key)
    return np.random.default_rng(seed).integers(0, 256, (HEIGHT_PX, WIDTH_PX, 3), dtype=np.uint8)


def _dataset(root: Path, episodes=(4, 7, 12), **kwargs) -> fineart.FineArtDataset:
    dataset = fineart.FineArtDataset(root, episodes=episodes, **kwargs)
    dataset.image = _noise_image
    return dataset


def _batcher(dataset, **kwargs) -> pi05.Pi05Batcher:
    return pi05.Pi05Batcher(
        dataset=dataset, tokenizer=CharTokenizer(), cameras=CAMERAS, **{"image_dtype": "float32", **kwargs}
    )


# ─── Episode selection ───────────────────────────────────────────────────────


def test_only_the_named_episodes_are_read_from_the_shared_data_files(root):
    dataset = fineart.FineArtDataset(root, episodes=[12, 4])

    assert dataset.episode_index.tolist() == [4] * 5 + [12] * 6
    # Global frame indices survive, so a frame maps back to its video and its sampling segment.
    assert dataset.index.tolist() == list(range(0, 5)) + list(range(12, 18))
    assert dataset.episode_end.tolist() == [5] * 5 + [11] * 6
    assert len(dataset) == 11
    # The chunk of the last frame of episode 4 never reaches into episode 12.
    _, past_end = pi05.action_window(4, int(dataset.episode_end[4]))
    assert past_end == [False] + [True] * 49


def test_selection_keeps_each_frames_state_action_and_task(root):
    whole = pi05.LeRobotDataset(root)
    dataset = fineart.FineArtDataset(root, episodes=[7])

    rows = np.flatnonzero(whole.episode_index == 7)
    assert torch.equal(dataset.state, whole.state[rows]) and torch.equal(dataset.action, whole.action[rows])
    assert [dataset.task(row) for row in range(len(dataset))] == ["Stack the cups"] * 3
    assert len(whole) == 18


@pytest.mark.parametrize(
    ("episodes", "match"),
    [(None, "name the episodes"), ([], "names no episode"), ([4, 5, 6], r"no frames of 2 of the episodes asked for: \[5, 6\]")],
)
def test_episodes_that_are_missing_or_not_named_are_refused(root, episodes, match):
    with pytest.raises(ValueError, match=match):
        fineart.FineArtDataset(root, episodes=episodes)


def test_the_widths_come_from_info_json_and_must_match_the_data(tmp_path):
    good = _dataset(_write_dataset(tmp_path / "good"))
    assert (good.state_dim, good.action_dim) == (14, 14)

    info = _info()
    info["features"]["action"]["shape"] = [16]
    root = _write_dataset(tmp_path / "wide", info_changes={"features": info["features"]})
    with pytest.raises(ValueError, match="action has 14 dimensions in the data but 16 in meta/info.json"):
        fineart.FineArtDataset(root, episodes=[4])


def test_a_copy_without_the_three_cameras_is_refused(tmp_path):
    info = _info()
    del info["features"]["observation.images.cam_left_wrist"]
    root = _write_dataset(tmp_path / "two_cams", info_changes={"features": info["features"]})

    with pytest.raises(ValueError, match="no FineART video features"):
        fineart.FineArtDataset(root, episodes=[4])


def test_the_splits_are_the_fixed_disjoint_train_and_heldout_episodes():
    train, heldout = fineart.load_split("train"), fineart.load_split("heldout")

    assert (len(train["episodes"]), len(heldout["episodes"])) == (3096, 277)
    assert not set(train["episodes"]) & set(heldout["episodes"])
    assert train["source_revision"] == heldout["source_revision"] == fineart.REVISION
    assert fineart.split_episodes("heldout") == sorted(heldout["episodes"])


def test_a_limited_split_takes_one_episode_per_task_first():
    heldout = fineart.load_split("heldout")
    task_of = {episode: int(task) for task, episodes in heldout["by_task"].items() for episode in episodes}
    picked = fineart.split_episodes("heldout", 20)

    assert len(picked) == 20 and picked == sorted(picked)
    assert len({task_of[episode] for episode in picked}) == 20
    assert picked == fineart.split_episodes("heldout", 20)
    assert fineart.parse_episodes("12, 4,4", split="heldout", limit=None) == [4, 12]
    with pytest.raises(ValueError, match="split must be one of"):
        fineart.load_split("test")


def test_image_columns_with_a_selection_are_refused(tmp_path):
    root = _write_dataset(tmp_path / "images")
    dataset = pi05.LeRobotDataset(root, episodes=[4])
    dataset.features = {**dataset.features, CAMERAS[0]: {"dtype": "image"}}

    with pytest.raises(ValueError, match="select episodes only with videos"):
        dataset.image(0, CAMERAS[0])


# ─── Batches ─────────────────────────────────────────────────────────────────


def test_a_fineart_batch_has_three_cameras_and_fourteen_action_dims(root):
    batch = _batcher(_dataset(root)).batch([0, 6, 9])
    seq_len = 3 * 256 + 200

    assert {key: tuple(value.shape) for key, value in batch.items()} == {
        "pi05_observation_images": (3, 3, 3, 224, 224),
        "pi05_observation_image_mask": (3, 3),
        "pi05_actions": (3, 50, 32),
        "pi05_action_is_pad": (3, 50),
        "input_ids": (3, seq_len),
        "attention_mask": (3, seq_len),
    }
    assert batch["pi05_observation_image_mask"].all()
    assert torch.count_nonzero(batch["pi05_actions"][:, :, WIDTH:]) == 0
    assert torch.count_nonzero(batch["pi05_actions"][:, :, :WIDTH]) > 0
    assert batch["input_ids"][0].tolist().count(pi05.IMAGE_TOKEN_ID) == 768


def test_each_360_by_640_camera_is_resized_with_centred_black_bars(root):
    images = _batcher(_dataset(root)).sample(2)["pi05_observation_images"]

    for slot, key in enumerate(CAMERAS):
        assert torch.equal(images[slot], pi05.resize_with_pad(_noise_image(2, key)))
        assert torch.all(images[slot][:, :49] == -1.0) and torch.all(images[slot][:, 175:] == -1.0)


def test_the_prompt_is_the_episode_task_and_its_fourteen_state_bins(root):
    dataset = _dataset(root)
    sample = _batcher(dataset).sample(5)
    state = pi05.quantile_normalize(dataset.state[5], torch.tensor(STATE_Q01), torch.tensor(STATE_Q99))
    length = int(sample["attention_mask"].sum())
    text = _decode(sample["input_ids"][769:length])

    assert sample["input_ids"][768] == BOS_ID
    assert text == f"Task: Stack the cups, State: {' '.join(map(str, pi05.discretize_state(state)))};\nAction: "
    assert len(text.split("State: ")[1].split(";")[0].split()) == 14


def test_the_subtask_prompt_adds_the_active_subtask(root):
    dataset = _dataset(root, prompt="task+subtask")

    # Episode 7 (rows 5 to 7): no subtask at frame 0, "grab the cup" from 1/30 s, "place it" from 2/30 s.
    assert [dataset.task(row) for row in (5, 6, 7)] == ["Stack the cups", "Stack the cups. grab the cup", "Stack the cups. place it"]
    assert dataset.task(0) == "Fold the towel"
    assert fineart.active_subtask(0.5, [{"style": "event", "timestamp": 0.0, "content": "x"}]) is None
    with pytest.raises(ValueError, match="prompt must be one of"):
        fineart.FineArtDataset(root, episodes=[4], prompt="subtask")


def test_the_sample_matches_transformers_pi05_processor_on_a_fineart_frame(root):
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
    for char in sorted({char for task in TASKS for char in task} | set("Task:State;Action,-0123456789 \n")):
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
    assert pi05.prepare_tokenizer(ours) == processor.image_token_id
    dataset = _dataset(root)
    batcher = _batcher(dataset, image_resize="transformers")
    batcher.tokenizer = ours
    for row in (1, 7, 9):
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
        assert torch.allclose(sample["pi05_observation_images"], expected["pixel_values"][0], atol=1e-6)
        assert sample["pi05_observation_image_mask"].tolist() == expected["pixel_attention_mask"][0].tolist()


def test_the_video_frames_come_from_each_episodes_own_file(tmp_path):
    av = _dependency("av")
    root = _write_dataset(tmp_path / "video")
    colors = {}
    for _, episode, length, _, _ in _episodes():
        for camera, key in enumerate(ALL_CAMERAS):
            path = root / "videos" / key / "chunk-000" / f"file-{episode:03d}.mp4"
            path.parent.mkdir(parents=True, exist_ok=True)
            with av.open(str(path), "w") as container:
                stream = container.add_stream("mpeg4", rate=30)
                stream.codec_context.width, stream.codec_context.height = WIDTH_PX, HEIGHT_PX
                stream.codec_context.pix_fmt = "yuv420p"
                stream.codec_context.bit_rate = 8_000_000
                for frame in range(length):
                    color = (10 * episode + 20 * frame, 60 + 40 * camera, 200 - 10 * frame)
                    colors[(episode, frame, key)] = color
                    image = av.VideoFrame.from_ndarray(np.full((HEIGHT_PX, WIDTH_PX, 3), color, np.uint8), format="rgb24")
                    image.pts = frame
                    container.mux(stream.encode(image))
                container.mux(stream.encode())
    dataset = fineart.FineArtDataset(root, episodes=[7, 12])

    for row in range(len(dataset)):
        episode, frame = int(dataset.episode_index[row]), int(round(dataset.timestamp[row] * 30))
        for key in CAMERAS:
            decoded = dataset.image(row, key).reshape(-1, 3).mean(axis=0)
            assert np.allclose(decoded, colors[(episode, frame, key)], atol=4), (row, key)


# ─── The training run ────────────────────────────────────────────────────────


def _run(monkeypatch, root: Path, tmp_path, restored_step=None, **settings):
    calls = {"steps": [], "logged": []}

    @contextmanager
    def running_job(client, body, job_id=None):
        calls["body"] = body
        yield "job-1"

    @contextmanager
    def setup_logging(config, client=None, job_id=None):
        yield type("Logger", (), {"log_metrics": lambda self, metrics, step: calls["logged"].append(step)})()

    def forward_backward_step(client, job_id, kwargs, context=None, learning_rate=None, processing=None):
        calls["steps"].append({"kwargs": kwargs, "lr": learning_rate, "processing": processing})
        step_result = {"metrics": {}}
        if restored_step is not None:
            # The job's step count: the restored step plus the steps taken since.
            step_result["global_steps"] = restored_step + len(calls["steps"])
        return {"avg_loss": 0.5, "metrics": {}}, step_result

    pi05_train = fineart_train.pi05_train
    monkeypatch.setattr(pi05_train, "make_client", lambda config, connection: object())
    monkeypatch.setattr(pi05_train, "running_job", running_job)
    monkeypatch.setattr(pi05_train, "setup_logging", setup_logging)
    monkeypatch.setattr(pi05_train, "forward_backward_step", forward_backward_step)
    monkeypatch.setattr(pi05_train, "save_example_checkpoints", lambda client, job_id: {"weights-only": {"checkpoint_id": "cp"}})
    monkeypatch.setattr(fineart_train, "load_tokenizer", lambda name: CharTokenizer())
    monkeypatch.setattr(fineart.FineArtDataset, "image", lambda self, row, key: _noise_image(row, key))
    config = fineart_train.Config(data=str(root), config="unused", log_path=str(tmp_path / "logs"), **{"train_batch_size": 8, **settings})
    return fineart_train.main(config), calls


def test_each_step_sends_fineart_batches_with_its_action_width(monkeypatch, root, tmp_path):
    result, calls = _run(monkeypatch, root, tmp_path, episodes="4,12", max_steps=2, warmup_steps=1)

    assert result == {"job_id": "job-1", "checkpoint_id": "cp"}
    for step in calls["steps"]:
        assert step["processing"] == {"loss_fn": "pi05_flow", "config": {"action_dim": 14}}
        assert step["kwargs"]["pi05_observation_images"].shape == (8, 3, 3, 224, 224)
    # Episode 7 is not named: none of its frames' actions start a chunk.
    firsts = torch.cat([step["kwargs"]["pi05_actions"][:, 0, 0] for step in calls["steps"]])
    whole = pi05.LeRobotDataset(root)
    q01, q99 = (torch.tensor(q[:1]) for q in (ACTION_Q01, ACTION_Q99))
    first_actions = pi05.quantile_normalize(whole.action[:, :1], q01, q99)[:, 0]
    named = first_actions[np.isin(whole.episode_index, [4, 12])]
    assert torch.allclose(torch.sort(firsts[:11]).values, torch.sort(named).values)
    assert not torch.isin(first_actions[whole.episode_index == 7], firsts).any()


def test_a_resumed_fineart_run_starts_at_start_step_with_that_steps_rate_and_frames(monkeypatch, root, tmp_path):
    settings = {"episodes": "4,12", "max_steps": 4, "warmup_steps": 3, "decay_steps": 6, "seed": 5}
    _, full = _run(monkeypatch, root, tmp_path / "full", restored_step=0, **settings)
    _, resumed = _run(
        monkeypatch,
        root,
        tmp_path / "resumed",
        restored_step=2,
        resume_job_id="job-0",
        resume_checkpoint_id="cp_2",
        start_step=2,
        **settings,
    )

    assert resumed["body"]["sub_job_configs"][0]["source_checkpoint_info"] == {"checkpoint_id": "cp_2", "source_job_id": "job-0"}
    assert resumed["logged"] == [2, 3]
    # FineART's own schedule, at steps 2 and 3.
    assert [step["lr"] for step in resumed["steps"]] == pytest.approx([step["lr"] for step in full["steps"][2:]])
    for done, again in zip(full["steps"][2:], resumed["steps"], strict=True):
        assert torch.equal(done["kwargs"]["pi05_actions"], again["kwargs"]["pi05_actions"])
        assert torch.equal(done["kwargs"]["pi05_observation_images"], again["kwargs"]["pi05_observation_images"])


def test_the_defaults_are_openpis_pi05_aloha_pen_uncap_settings():
    config = fineart_train.Config()
    body = fineart_train.pi05_train.job_body(config, example_dir=fineart_train.EXAMPLE_DIR)
    training = body["sub_job_configs"][0]["training_config"]

    assert (config.max_steps, config.warmup_steps, config.decay_steps, config.decay_lr) == (12000, 1000, 30000, 2.5e-6)
    assert (training["train_batch_size"], training["optimizer"]["lr"]) == (64, 2.5e-5)
    assert training["fp32_masters"] is True
    assert fineart_train.pi05_train.camera_slots(config.cameras) == CAMERAS
    assert (config.split, config.prompt, config.image_resize) == ("train", "task", "lerobot")
    assert training["max_seq_len"] >= 3 * 256 + config.max_text_tokens


def test_a_fineart_run_needs_data():
    with pytest.raises(SystemExit, match="pi05_fineart/README.md"):
        fineart_train.make_batcher(fineart_train.Config(), max_seq_len=1024)


# ─── The fetch ───────────────────────────────────────────────────────────────


class FakeHub:
    """The Hub as a local FineART tree: sizes, footers, row groups and downloads, with every read recorded."""

    def __init__(self, source: Path, video_bytes: int = 1000):
        self.source = source
        self.video_bytes = video_bytes
        self.downloads: list[str] = []
        self.row_group_reads: list[tuple[str, list[int]]] = []

    def sizes(self, paths):
        return {path: (self.video_bytes if path.startswith("videos/") else (self.source / path).stat().st_size) for path in paths}

    def parquet_metadata(self, path):
        return pq.ParquetFile(self.source / path).metadata

    def read_row_groups(self, path, row_groups):
        self.row_group_reads.append((path, list(row_groups)))
        return pq.ParquetFile(self.source / path).read_row_groups(row_groups)

    def download(self, path, root):
        self.downloads.append(path)
        target = Path(root) / path
        target.parent.mkdir(parents=True, exist_ok=True)
        if path.startswith("videos/"):
            target.write_bytes(b"v" * self.video_bytes)
        else:
            shutil.copy(self.source / path, target)
        return target


def _local_copy(tmp_path) -> Path:
    """A local copy that holds the metadata only, as after the metadata download."""
    local = tmp_path / "local"
    _write_meta(local)
    return local


def _expected_data_bytes(source: Path, picks: dict[str, list[int]]) -> int:
    total = 0
    for path, groups in picks.items():
        metadata = pq.ParquetFile(source / path).metadata
        total += metadata.serialized_size + 8
        for group in groups:
            row_group = metadata.row_group(group)
            total += sum(row_group.column(j).total_compressed_size for j in range(row_group.num_columns))
    return total


def test_the_dry_run_counts_the_episodes_row_groups_footers_and_videos_and_writes_nothing(root, tmp_path):
    local = _local_copy(tmp_path)
    hub = FakeHub(root)

    summary = fetch.fetch(fetch.Config(root=str(local), episodes="7,12", max_bytes=1e9, dry_run=True), hub=hub)

    data = _expected_data_bytes(root, {"data/chunk-000/file-000.parquet": [1], "data/chunk-000/file-001.parquet": [0]})
    assert summary["video_files"] == 6 and summary["video_bytes"] == 6000
    assert (summary["data_files"], summary["data_row_groups"], summary["data_bytes"]) == (2, 2, data)
    assert summary["total_bytes"] == 6000 + data and summary["dry_run"] is True
    # Only the footer was read: no rows, no videos, no data files.
    assert hub.downloads == [] and hub.row_group_reads == []
    assert not (local / "data").exists() and not (local / "videos").exists()
    assert not (local / "MANIFEST.md").exists()


def test_a_plan_over_the_byte_budget_is_refused_before_any_download(root, tmp_path):
    hub = FakeHub(root)

    with pytest.raises(ValueError, match="over max_bytes=5,000"):
        fetch.fetch(fetch.Config(root=str(_local_copy(tmp_path)), episodes="7,12", max_bytes=5000), hub=hub)
    assert hub.downloads == [] and hub.row_group_reads == []


def test_the_fetch_writes_only_the_named_episodes_and_merges_later_ones(root, tmp_path):
    local = _local_copy(tmp_path)
    hub = FakeHub(root)

    fetch.fetch(fetch.Config(root=str(local), episodes="7,12", cameras=CAMERAS[0], max_bytes=1e9), hub=hub)

    assert hub.row_group_reads == [("data/chunk-000/file-000.parquet", [1]), ("data/chunk-000/file-001.parquet", [0])]
    assert sorted(hub.downloads) == [f"videos/{CAMERAS[0]}/chunk-000/file-{e:03d}.mp4" for e in (7, 12)]
    assert fetch.local_episodes(local / "data/chunk-000/file-000.parquet") == {7}
    manifest = (local / "MANIFEST.md").read_text()
    assert fineart.REVISION in manifest and "cc-by-4.0" in manifest and "rows of episodes [7]" in manifest

    # A second fetch adds episode 4 to the same file, in frame order, and does not fetch 7 or 12 again.
    hub.downloads.clear()
    summary = fetch.fetch(fetch.Config(root=str(local), episodes="4,7,12", cameras=CAMERAS[0], max_bytes=1e9), hub=hub)
    assert summary["data_row_groups"] == 1 and hub.downloads == [f"videos/{CAMERAS[0]}/chunk-000/file-004.mp4"]
    written = pq.read_table(local / "data/chunk-000/file-000.parquet")
    assert written.column("index").to_pylist() == list(range(0, 8))
    assert pq.ParquetFile(local / "data/chunk-000/file-000.parquet").metadata.num_row_groups == 2
    dataset = fineart.FineArtDataset(local, episodes=[4, 7, 12])
    source = fineart.FineArtDataset(root, episodes=[4, 7, 12])
    assert torch.equal(dataset.action, source.action) and dataset.index.tolist() == source.index.tolist()


def test_a_row_group_that_mixes_episodes_is_refused(tmp_path):
    path = tmp_path / "mixed.parquet"
    episodes = [entry for entry in _episodes() if entry[0] == 0]
    pq.write_table(_data_table(episodes), path, row_group_size=4)

    with pytest.raises(ValueError, match="holds frames of episodes other than"):
        fetch.row_groups_of(pq.ParquetFile(path).metadata, {4: (0, 5)})


def test_an_unknown_episode_is_refused(root, tmp_path):
    with pytest.raises(ValueError, match=r"FineART has no episodes \[5\]"):
        fetch.fetch(fetch.Config(root=str(_local_copy(tmp_path)), episodes="5", dry_run=True), hub=FakeHub(root))


# ─── The held-out evaluation ─────────────────────────────────────────────────


def _sampling_index(root: Path) -> dict:
    with np.load(root / eval_heldout.SAMPLING_INDEX) as loaded:
        return {key: loaded[key] for key in loaded.files}


def test_start_frames_are_every_50th_frame_of_the_idle_free_segments():
    index = {"seg_start": np.array([100, 400, 900]), "seg_len": np.array([120, 30, 10]), "seg_episode": np.array([3, 3, 8])}

    starts = eval_heldout.start_frames(index, np.array([3, 5]))
    assert {episode: frames.tolist() for episode, frames in starts.items()} == {3: [100, 150, 200, 400], 5: []}
    # The middle of each third, and the middle frame alone (not the first, where the robot is often at rest).
    assert eval_heldout.spread(np.arange(10), 3).tolist() == [1, 5, 8]
    assert eval_heldout.spread(np.arange(10), 1).tolist() == [5]
    assert eval_heldout.spread(np.arange(2), 3).tolist() == [0, 1]
    with pytest.raises(ValueError, match="at least 1"):
        eval_heldout.spread(np.arange(2), 0)


def test_the_scores_are_heldout_error_of_the_unnormalized_chunks(root):
    dataset = _dataset(root)
    batcher = _batcher(dataset)
    noises = []

    def exact(batch, noise):
        noises.append(noise)
        return batch["pi05_actions"]  # the normalized recorded chunk: zero error once mapped back

    def zeros(batch, noise):
        noises.append(noise)
        return torch.zeros(len(batch["input_ids"]), 50, 32)

    report = eval_heldout.evaluate(
        batcher, {"base": zeros, "tuned": exact}, sampling_index=_sampling_index(root), max_chunks_per_episode=None, seed=3
    )

    # Episode 4: frame 1; episode 7: frame 5; episode 12: frames 12 and 15.
    assert (report["chunks"], report["episodes"]) == (4, 3)
    tuned, base, hold = (report["policies"][name] for name in ("tuned", "base", "hold"))
    assert tuned["l1"] == pytest.approx(0.0, abs=1e-5) and tuned["l2"] == pytest.approx(0.0, abs=1e-5)
    rows = [1, 5, 12 - 4, 15 - 4]  # dataset rows of the start frames (episode 9 is not loaded)
    targets, pads = [], []
    for row in rows:
        window, past_end = pi05.action_window(row, int(dataset.episode_end[row]))
        targets.append(dataset.action[window].numpy())
        pads.append(past_end)
    q01, q99 = np.array(ACTION_Q01), np.array(ACTION_Q99)
    zero_pred = np.repeat(((0.0 + 1.0) / 2.0 * (q99 - q01) + q01)[None, None], 4 * 50, 0).reshape(4, 50, WIDTH)
    assert base["l1"] == pytest.approx(metric.heldout_error(zero_pred, np.stack(targets), np.stack(pads), q01, q99)["l1"], rel=1e-5)
    hold_pred = np.stack([np.repeat(dataset.state[row][None].numpy(), 50, 0) for row in rows])
    assert hold["l1"] == pytest.approx(metric.heldout_error(hold_pred, np.stack(targets), np.stack(pads), q01, q99)["l1"], rel=1e-5)
    # The tuned policy is compared to the base episode by episode.
    episodes = report["per_episode_l1"]
    differences = [episodes["tuned"][e] - episodes["base"][e] for e in episodes["base"]]
    assert tuned["minus_base_l1_mean"] == pytest.approx(np.mean(differences))
    assert tuned["minus_base_l1_se"] == pytest.approx(np.std(differences, ddof=1) / np.sqrt(3))
    assert base["episode_l1_se"] == pytest.approx(np.std(list(episodes["base"].values()), ddof=1) / np.sqrt(3))
    # Both policies start each chunk from the same fixed noise.
    assert all(torch.equal(a, b) for a, b in zip(noises[:4], noises[4:]))
    assert torch.equal(noises[0][0], eval_heldout.chunk_noise(3, 1))
    assert not torch.equal(eval_heldout.chunk_noise(3, 1), eval_heldout.chunk_noise(4, 1))
    assert "tuned" in eval_heldout.format_report(report)


def test_the_chunks_per_episode_are_capped(root):
    report = eval_heldout.evaluate(
        _batcher(_dataset(root)), {}, sampling_index=_sampling_index(root), max_chunks_per_episode=1, seed=0
    )

    assert report["chunks"] == 3 and set(report["policies"]) == {"hold"}


def test_a_start_frame_outside_the_loaded_episodes_is_refused(root):
    index = {"seg_start": np.array([20]), "seg_len": np.array([2]), "seg_episode": np.array([4])}

    with pytest.raises(ValueError, match="start frame 20 of episode 4 is not in"):
        eval_heldout.evaluate(_batcher(_dataset(root)), {}, sampling_index=index, max_chunks_per_episode=None, seed=0)


@pytest.mark.parametrize(
    ("settings", "match"),
    [({}, "name no policy"), ({"adapter": "a", "full": "b"}, "give one"), ({"adapter": "a"}, "needs base="), ({"base": "b", "dtype": "f16"}, "dtype")],
)
def test_the_policies_to_evaluate_must_be_named_once(settings, match):
    with pytest.raises(ValueError, match=match):
        eval_heldout.load_samplers(eval_heldout.Config(**settings))


def test_the_unnormalize_inverts_the_batch_normalization():
    q01, q99 = torch.tensor([0.0, -2.0, 3.0]), torch.tensor([1.0, 2.0, 3.0])
    values = torch.tensor([0.25, 1.5, 3.0])

    assert torch.allclose(eval_heldout.quantile_unnormalize(pi05.quantile_normalize(values, q01, q99), q01, q99), values)
