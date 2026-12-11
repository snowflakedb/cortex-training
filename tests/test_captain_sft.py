# Copyright 2025 Snowflake Inc.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Multi-image supervised rows, the SFT runner's media and constant-normalizer paths, and the CaPtain task."""

from __future__ import annotations

import io
import sys
from contextlib import contextmanager
from types import SimpleNamespace

import pytest
import torch

from cortex_training import wire
from recipes.utils import RowMedia
from recipes.utils import TrainSequence
from recipes.utils import _forward_backward_payload
from recipes.utils import media_batch_inputs

PAD = 9
PNG_BYTES = b"\x89PNG\r\n\x1a\nfake-image"


def _as_bytes(tensor) -> bytes:
    assert tensor.dtype == torch.uint8 and tensor.dim() == 1
    return tensor.numpy().tobytes()


def _sequence(
    input_ids: list[int], media: RowMedia | None = None, weight: float = 1.0
) -> TrainSequence:
    return TrainSequence(
        input_ids=input_ids,
        loss_mask=[0.0] * (len(input_ids) - 2) + [weight, 0.0],
        media=media,
    )


def _client_media(*grids: tuple[int, int, int]) -> dict[str, torch.Tensor]:
    grid = torch.tensor(grids)
    return {
        "pixel_values": torch.ones(int(grid.prod(dim=-1).sum()), 6),
        "image_grid_thw": grid,
    }


class TestRowMedia:
    def test_sets_exactly_one_of_items_or_media(self):
        with pytest.raises(ValueError, match="exactly one"):
            RowMedia(kind="image", token_id=PAD)
        with pytest.raises(ValueError, match="exactly one"):
            RowMedia(
                kind="image",
                token_id=PAD,
                items=(b"a",),
                media=_client_media((1, 2, 2)),
            )

    def test_names_a_known_kind_and_its_keys(self):
        with pytest.raises(ValueError, match="media kind"):
            RowMedia(kind="audio", token_id=PAD, items=(b"a",))
        with pytest.raises(ValueError, match="image_grid_thw"):
            RowMedia(
                kind="image", token_id=PAD, media={"pixel_values": torch.ones(4, 6)}
            )

    def test_preprocessing_follows_what_it_holds(self):
        assert (
            RowMedia(kind="image", token_id=PAD, items=(b"a",)).preprocessing
            == "server"
        )
        assert (
            RowMedia(
                kind="image", token_id=PAD, media=_client_media((1, 2, 2))
            ).preprocessing
            == "client"
        )


class TestMultiItemRows:
    def _ids(self):
        return torch.tensor([[1, 5, 5, 5, 2], [3, 4, 0, 0, 0], [6, 5, 7, 0, 0]])

    def test_server_items_repeat_their_row_id(self):
        first = RowMedia(kind="image", token_id=5, items=(b"a", b"b", b"c"))
        third = RowMedia(kind="image", token_id=5, items=(PNG_BYTES,))

        out = media_batch_inputs(self._ids(), [first, None, third])

        assert set(out) == {"mm_token_type_ids", "image_bytes", "image_row_ids"}
        assert [_as_bytes(item) for item in out["image_bytes"]] == [
            b"a",
            b"b",
            b"c",
            PNG_BYTES,
        ]
        assert out["image_row_ids"].tolist() == [0, 0, 0, 2]
        assert out["mm_token_type_ids"].tolist() == [
            [0, 1, 1, 1, 0],
            [0] * 5,
            [0, 1, 0, 0, 0],
        ]

    def test_client_items_keep_one_grid_row_each(self):
        first = RowMedia(
            kind="image", token_id=5, media=_client_media((1, 2, 2), (1, 2, 4))
        )
        third = RowMedia(kind="image", token_id=5, media=_client_media((1, 2, 2)))

        out = media_batch_inputs(self._ids(), [first, None, third])

        assert out["image_grid_thw"].tolist() == [[1, 2, 2], [1, 2, 4], [1, 2, 2]]
        assert out["image_row_ids"].tolist() == [0, 0, 2]
        assert out["pixel_values"].shape == (16, 6)

    def test_server_and_client_rows_do_not_mix(self):
        server = RowMedia(kind="image", token_id=5, items=(b"a",))
        client = RowMedia(kind="image", token_id=5, media=_client_media((1, 2, 2)))
        with pytest.raises(ValueError, match="not a mix"):
            media_batch_inputs(self._ids(), [server, None, client])


def _runner():
    for dependency in ("chz", "datasets", "tinker_cookbook"):
        pytest.importorskip(dependency)
    from recipes.sft_quickstart import runner

    return runner


class TestRunnerMedia:
    def test_collate_sequences_adds_media_only_when_a_row_carries_it(self):
        runner = _runner()
        media = RowMedia(kind="image", token_id=5, items=(b"a", b"b"))
        kwargs, context = runner.collate_sequences(
            [_sequence([1, 5, 5, 2], media), _sequence([3, 4, 2])],
            pad_token_id=PAD,
            max_seq_len=8,
        )
        text_only, _ = runner.collate_sequences(
            [_sequence([3, 4, 2])], pad_token_id=PAD, max_seq_len=8
        )

        assert kwargs["image_row_ids"].tolist() == [0, 0]
        assert kwargs["mm_token_type_ids"].tolist() == [[0, 1, 1, 0], [0, 0, 0, 0]]
        assert context["loss_mask"].shape == (2, 4)
        assert "mm_token_type_ids" not in text_only

    def test_media_processing_goes_with_encoded_media_only(self):
        runner = _runner()
        server, _ = runner.collate_sequences(
            [_sequence([1, 5, 2], RowMedia(kind="image", token_id=5, items=(b"a",)))],
            pad_token_id=PAD,
            max_seq_len=8,
        )
        client, _ = runner.collate_sequences(
            [
                _sequence(
                    [1, 5, 2],
                    RowMedia(kind="image", token_id=5, media=_client_media((1, 2, 2))),
                )
            ],
            pad_token_id=PAD,
            max_seq_len=8,
        )
        settings = {"mm_processor_kwargs": {"max_pixels": 1024}}

        assert runner.batch_media_processing(SimpleNamespace(), server) == {}
        assert (
            runner.batch_media_processing(
                SimpleNamespace(media_processing=settings), server
            )
            == settings
        )
        assert (
            runner.batch_media_processing(
                SimpleNamespace(media_processing=settings), client
            )
            is None
        )

    def test_a_server_batch_round_trips_the_wire(self):
        runner = _runner()
        media = RowMedia(kind="image", token_id=5, items=(PNG_BYTES, b"\xff\xd8jpeg"))
        kwargs, context = runner.collate_sequences(
            [_sequence([1, 5, 5, 2], media)], pad_token_id=PAD, max_seq_len=8
        )
        from recipes.sft_quickstart.captain.task import ConstantNormalizedCrossEntropy

        loss = ConstantNormalizedCrossEntropy(4.0)
        context = loss.context(context)

        frame = wire.loads(
            _forward_backward_payload(
                kwargs,
                context=context,
                processing=loss.processing(),
                media_processing={},
            )
        )
        frame = frame[0] if isinstance(frame, tuple) else frame

        assert frame["media_processing"] == {}
        assert frame["processing"] == {
            "loss_fn": "weighted_cross_entropy",
            "post": ["compute_logprobs"],
        }
        assert [_as_bytes(item) for item in frame["kwargs"]["image_bytes"]] == [
            PNG_BYTES,
            b"\xff\xd8jpeg",
        ]
        assert frame["context"]["logprob_weights_shifted"].tolist() == [
            [0.0, 0.0, 0.25, 0.0]
        ]


class _Config(SimpleNamespace):
    """A runner config; a class of its own so the runner finds no example overrides.json for it."""


def _captain(**settings):
    from recipes.sft_quickstart.captain.task import CaptainTask

    return CaptainTask(captain_repo="unused", data="unused", image_root=None, processor="unused", **settings)


class TestConstantNormalizer:
    def test_weights_are_the_loss_mask_over_the_constant(self):
        from recipes.sft_quickstart.captain.task import ConstantNormalizedCrossEntropy

        context = {"loss_mask": torch.tensor([[0.0, 1.0, 0.5, 0.0]])}

        out = ConstantNormalizedCrossEntropy(2.0).context(context)

        assert out["logprob_weights_shifted"].tolist() == [[0.0, 0.5, 0.25, 0.0]]
        assert out["loss_mask"] is context["loss_mask"]
        assert "logprob_weights_shifted" not in context

    def test_a_zero_constant_is_refused_rather_than_ignored(self):
        with pytest.raises(ValueError, match="positive"):
            _captain(loss_tokens_per_step=0)

    def _train(self, monkeypatch, *, metrics, client=None, **settings):
        runner = _runner()
        import datasets

        calls = []
        logged = []

        @contextmanager
        def running_job(client, body, job_id=None):
            calls.append(body)
            yield "job"

        def forward_backward_step(client, job_id, kwargs, **step):
            calls.append(step)
            return {"avg_loss": 3.0, "metrics": dict(metrics)}, {"global_steps": len(calls)}

        monkeypatch.setattr(
            runner,
            "build_renderer",
            lambda *args, **kwargs: (SimpleNamespace(pad_token_id=PAD), None, "fake"),
        )
        monkeypatch.setattr(runner, "make_client", lambda *args, **kwargs: client or object())
        monkeypatch.setattr(runner, "running_job", running_job)
        monkeypatch.setattr(
            runner,
            "setup_logging",
            lambda *args, **kwargs: SimpleNamespace(
                log_metrics=lambda metrics, step: logged.append(metrics),
                close=lambda: None,
            ),
        )
        monkeypatch.setattr(runner, "forward_backward_step", forward_backward_step)
        monkeypatch.setattr(
            runner,
            "save_example_checkpoints",
            lambda client, job_id: {"weights-only": {}},
        )
        monkeypatch.setattr(runner, "log_saved_checkpoints", lambda **kwargs: None)

        media = RowMedia(kind="image", token_id=5, items=(PNG_BYTES,))
        captain = _captain(**settings)
        task = SimpleNamespace(
            name="fake",
            load_dataset=lambda n_train: datasets.Dataset.from_dict({"index": list(range(n_train))}),
            build_sequence=lambda row, renderer, max_seq_len: _sequence([1, 5, 7, 2], media, weight=2.0),
            sample_prompt=lambda: None,
            step_loss=captain.step_loss,
            adjust_job=captain.adjust_job,
            job_started=captain.job_started,
        )
        config = _Config(
            config="unused",
            connection=None,
            job_id=None,
            model="Qwen/Qwen3.5-4B",
            context="standard",
            hardware="h200",
            lora=False,
            job_config=None,
            lr=1e-5,
            train_batch_size=8,
            max_seq_len=64,
            pad_to_max_length=False,
            max_steps=1,
            debug_image_tag=None,
            enable_thinking=False,
            renderer_name=None,
        )
        runner.train(config, task)
        body, *steps = calls
        return body, steps, logged

    def test_a_constant_sends_weighted_cross_entropy(self, monkeypatch):
        _, steps, logged = self._train(
            monkeypatch,
            loss_tokens_per_step=4.0,
            metrics={"weighted_cross_entropy_objective_sum": 6.0},
        )

        (step,) = steps
        assert step["processing"] == {"loss_fn": "weighted_cross_entropy", "post": ["compute_logprobs"]}
        assert step["media_processing"] == {}
        assert step["context"]["logprob_weights_shifted"].sum().item() == pytest.approx(8 * 2.0 / 4.0)
        # 6.0 * 4 / (8 rows * weight 2), not the server's avg_loss.
        assert logged[0]["train_nll"] == pytest.approx(1.5)
        assert logged[0]["train_loss"] == pytest.approx(6.0)

    def test_without_a_constant_the_step_is_causal_cross_entropy(self, monkeypatch):
        _, steps, logged = self._train(monkeypatch, metrics={})

        (step,) = steps
        assert step["processing"]["loss_fn"] == "causal_cross_entropy"
        assert "logprob_weights_shifted" not in step["context"]
        assert logged[0]["train_nll"] == 3.0
        assert "train_loss" not in logged[0]

    def test_a_task_without_hooks_trains_on_causal_cross_entropy(self, monkeypatch):
        runner = _runner()
        assert runner.CausalCrossEntropy().metrics({"avg_loss": 2.5}, 10.0) == {"train_nll": 2.5}
        assert runner.CausalCrossEntropy().processing() == runner.causal_cross_entropy_processing()

    def test_a_missing_objective_metric_fails_clearly(self, monkeypatch):
        with pytest.raises(RuntimeError, match="weighted_cross_entropy_objective_sum"):
            self._train(monkeypatch, loss_tokens_per_step=4.0, metrics={})

    @staticmethod
    def _job(training_config):
        return {"sub_jobs": [{"job_type": "training", "training_config": training_config}]}

    def test_a_running_job_that_dropped_freeze_vision_stops_before_training(self, monkeypatch):
        client = SimpleNamespace(get_job=lambda job_id: self._job({"max_seq_len": 64}))

        with pytest.raises(RuntimeError, match="freeze_vision"):
            self._train(monkeypatch, metrics={}, client=client, freeze_vision=True)

    def test_a_running_job_that_kept_freeze_vision_trains(self, monkeypatch):
        client = SimpleNamespace(get_job=lambda job_id: self._job({"freeze_vision": True}))

        body, steps, _ = self._train(monkeypatch, metrics={}, client=client, freeze_vision=True)

        (training,) = [sub for sub in body["sub_job_configs"] if sub["job_type"] == "training"]
        assert training["training_config"]["freeze_vision"] is True
        assert len(steps) == 1

    def test_without_freeze_vision_the_job_is_not_read(self, monkeypatch):
        def no_get_job(job_id):
            raise AssertionError("only a freeze_vision run reads the job record")

        body, steps, _ = self._train(monkeypatch, metrics={}, client=SimpleNamespace(get_job=no_get_job))

        (training,) = [sub for sub in body["sub_job_configs"] if sub["job_type"] == "training"]
        assert "freeze_vision" not in training["training_config"]
        assert "source_checkpoint_info" not in training
        assert len(steps) == 1


def test_freeze_vision_dropped_reads_the_training_sub_job():
    from recipes.sft_quickstart.captain.task import freeze_vision_dropped

    def job(*subs):
        return {"sub_jobs": list(subs)}

    sampling = {"job_type": "sampling", "inference_config": {}}
    assert freeze_vision_dropped(job(sampling, {"job_type": "training", "training_config": {}}))
    assert freeze_vision_dropped(job({"job_type": "training", "training_config": None}))
    assert not freeze_vision_dropped(job({"job_type": "training", "training_config": {"freeze_vision": True}}))
    assert not freeze_vision_dropped(job(sampling))


def _training_sub(body):
    (training,) = [sub for sub in body["sub_job_configs"] if sub["job_type"] == "training"]
    return training


def test_external_stage_path_starts_the_training_sub_job_from_it():
    runner = _runner()
    from recipes.sft_quickstart.captain.train import Config

    body = runner.job_body(Config(config="unused"))
    plain = runner.job_body(Config(config="unused"))
    _captain(external_stage_path="@DB.SCHEMA.STAGE/untied").adjust_job(body)
    _captain().adjust_job(plain)
    training, plain_training = _training_sub(body), _training_sub(plain)

    assert training["source_checkpoint_info"] == {"external_stage_path": "@DB.SCHEMA.STAGE/untied"}
    assert "source_checkpoint_info" not in plain_training
    assert training["training_config"]["model_options"] == {"numerics": {"fp32_parity": False}}
    assert training["model_name"] == "Qwen/Qwen3.5-4B"
    assert training["training_config"]["train_batch_size"] == 16
    assert training["training_config"]["max_seq_len"] == 66048


def test_freeze_vision_is_sent_only_when_asked():
    runner = _runner()
    from recipes.sft_quickstart.captain.train import Config

    def training_config(**settings):
        body = runner.job_body(Config(config="unused"))
        _captain(**settings).adjust_job(body)
        return _training_sub(body)["training_config"]

    assert training_config(freeze_vision=True)["freeze_vision"] is True
    assert "freeze_vision" not in training_config()


def test_a_default_run_takes_the_examples_release_image():
    runner = _runner()
    from recipes.sft_quickstart.captain import train as captain_train

    body = runner.job_body(captain_train.Config(config="unused"))

    assert body["debug"] == {"job": {"image_tag": captain_train.EXAMPLE_IMAGE_TAG}}
    assert captain_train.EXAMPLE_IMAGE_TAG.startswith("release_")


def test_the_entry_point_hands_the_captain_options_to_the_task(monkeypatch):
    from recipes.sft_quickstart.captain import train as captain_train

    seen = {}
    monkeypatch.setattr(captain_train, "train", lambda config, task: seen.setdefault("task", task))

    captain_train.main(
        captain_train.Config(
            config="unused",
            captain_repo="repo",
            data="rows.jsonl",
            external_stage_path="@DB.SCHEMA.STAGE/untied",
            freeze_vision=True,
        )
    )

    task = seen["task"]
    assert task.loss_tokens_per_step == 13205.9
    assert task.external_stage_path == "@DB.SCHEMA.STAGE/untied"
    assert task.freeze_vision is True
    assert task.processor == "Qwen/Qwen3.5-4B"


# ─── The CaPtain task ────────────────────────────────────────────────────────

IMAGE_TOKEN = 50


class _FakeProcessor:
    image_token = "<|image_pad|>"
    image_processor = SimpleNamespace(merge_size=2)
    tokenizer = SimpleNamespace(convert_tokens_to_ids=lambda token: IMAGE_TOKEN)


class _FakeSource:
    """RolloutSFTDataset's surface: rows, processor, image_root, mask settings and items."""

    def __init__(self, rows, image_root, *, mask_p=0.0, items=None):
        self.rows = rows
        self.processor = _FakeProcessor()
        self.image_root = image_root
        self.mask_p = mask_p
        self.mask_seed = 0
        self.max_length = 2
        self.items = items

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        return self.items[index]


def _item(n_images: int, *, loss_weight: float | None = None) -> dict:
    # Each image is a 1x2x2 grid, one placeholder token after the 2x2 merge.
    input_ids = torch.tensor([1] + [IMAGE_TOKEN] * n_images + [2, 3, 4])
    labels = torch.full_like(input_ids, -100)
    labels[-2:] = input_ids[-2:]
    item = {"input_ids": input_ids, "labels": labels}
    if n_images:
        item["image_grid_thw"] = torch.tensor([[1, 2, 2]] * n_images)
        item["pixel_values"] = torch.ones(4 * n_images, 6)
    if loss_weight is not None:
        item["loss_weight"] = torch.tensor(loss_weight)
    return item


def _png(tmp_path, name, mode="RGB"):
    from PIL import Image

    path = tmp_path / name
    Image.new(mode, (4, 4)).save(path, format="PNG")
    return path


def _task(tmp_path, source, **settings):
    pytest.importorskip("datasets")
    from recipes.sft_quickstart.captain.task import CaptainTask

    task = CaptainTask(
        captain_repo=str(tmp_path),
        data="unused",
        image_root=None,
        processor="unused",
        **settings,
    )
    task._dataset = source
    task._captain = SimpleNamespace(
        maybe_mask_row=lambda row, p, rng: ({**row, "images": row["images"][:1]}, True)
    )
    return task


class TestCaptainTask:
    def test_rows_repeat_in_file_order(self, tmp_path):
        task = _task(tmp_path, _FakeSource([{}, {}, {}], None))

        assert task.load_dataset(n_train=7)["index"] == [0, 1, 2, 0, 1, 2, 0]

    def test_preflight_lists_every_row_captain_rejects(self, tmp_path):
        class Source(_FakeSource):
            def __getitem__(self, index):
                if index in (1, 3):
                    raise ValueError(f"row {index} is {100 + index} tokens, exceeding --max-length={self.max_length}")
                return _item(0)

        source = Source([{}] * 5, None)
        task = _task(tmp_path, source)

        with pytest.raises(ValueError, match=r"2 of 4 rows") as error:
            task.preflight(n_train=4, max_seq_len=64)

        assert "row 1: row 1 is 101 tokens" in str(error.value)
        assert "row 3:" in str(error.value)
        assert source.max_length == 64
        task.preflight(n_train=1, max_seq_len=64)

    def test_a_row_carries_its_weighted_labels_and_image_files(self, tmp_path):
        pytest.importorskip("PIL")
        paths = [_png(tmp_path, "a.png"), _png(tmp_path, "b.png")]
        rows = [{"images": [path.name for path in paths]}]
        source = _FakeSource(rows, tmp_path, items=[_item(2, loss_weight=0.5)])
        task = _task(tmp_path, source)

        sequence = task.build_sequence({"index": 0}, None, max_seq_len=128)

        assert source.max_length == 128
        assert sequence.input_ids == [1, IMAGE_TOKEN, IMAGE_TOKEN, 2, 3, 4]
        # labels supervise tokens 4 and 5, so logits 3 and 4 carry the row weight.
        assert sequence.loss_mask == [0.0, 0.0, 0.0, 0.5, 0.5, 0.0]
        assert sequence.media.items == tuple(path.read_bytes() for path in paths)
        assert sequence.media.token_id == IMAGE_TOKEN

    def test_the_text_hint_mask_drops_the_same_images(self, tmp_path):
        pytest.importorskip("PIL")
        _png(tmp_path, "a.png")
        source = _FakeSource(
            [{"images": ["a.png", "b.png"]}], tmp_path, mask_p=1.0, items=[_item(1)]
        )

        sequence = _task(tmp_path, source).build_sequence(
            {"index": 0}, None, max_seq_len=128
        )

        assert len(sequence.media.items) == 1

    def test_client_preprocessing_sends_the_processor_tensors(self, tmp_path):
        source = _FakeSource([{"images": ["a.png"]}], tmp_path, items=[_item(1)])

        sequence = _task(tmp_path, source, media_preprocessing="client").build_sequence(
            {"index": 0}, None, max_seq_len=128
        )

        assert sequence.media.preprocessing == "client"
        assert sequence.media.media["image_grid_thw"].tolist() == [[1, 2, 2]]

    def test_a_text_only_row_has_no_media(self, tmp_path):
        source = _FakeSource([{}], None, items=[_item(0)])

        assert (
            _task(tmp_path, source)
            .build_sequence({"index": 0}, None, max_seq_len=128)
            .media
            is None
        )

    def test_placeholder_and_image_counts_are_checked(self, tmp_path):
        item = _item(2)
        item["image_grid_thw"] = torch.tensor([[1, 2, 2]])
        source = _FakeSource([{"images": ["a.png", "b.png"]}], tmp_path, items=[item])
        with pytest.raises(ValueError, match="placeholder"):
            _task(tmp_path, source).build_sequence({"index": 0}, None, max_seq_len=128)

        source = _FakeSource(
            [{"images": ["a.png", "b.png"]}], tmp_path, items=[_item(1)]
        )
        with pytest.raises(ValueError, match="lists 2 images"):
            _task(tmp_path, source).build_sequence({"index": 0}, None, max_seq_len=128)

    def test_unknown_media_preprocessing_is_refused(self, tmp_path):
        with pytest.raises(ValueError, match="media_preprocessing"):
            _task(tmp_path, _FakeSource([], None), media_preprocessing="both")


def test_images_go_as_their_file_bytes_unless_the_server_cannot_read_them(tmp_path):
    pytest.importorskip("PIL")
    from PIL import Image

    from recipes.sft_quickstart.captain.task import encoded_image

    rgb = _png(tmp_path, "rgb.png")
    rgba = _png(tmp_path, "rgba.png", mode="RGBA")

    assert encoded_image(rgb) == rgb.read_bytes()
    converted = Image.open(io.BytesIO(encoded_image(rgba)))
    assert (converted.format, converted.mode) == ("PNG", "RGB")


def test_import_captain_sft_needs_a_checkout(tmp_path, monkeypatch):
    from recipes.sft_quickstart.captain.task import import_captain_sft

    with pytest.raises(FileNotFoundError, match="captain_repo"):
        import_captain_sft(tmp_path)

    train_dir = tmp_path / "sft" / "train"
    train_dir.mkdir(parents=True)
    (train_dir / "train_sft.py").write_text("MARKER = 'captain'\n")
    monkeypatch.setattr(sys, "path", list(sys.path))
    monkeypatch.delitem(sys.modules, "train_sft", raising=False)
    try:
        assert import_captain_sft(tmp_path).MARKER == "captain"
    finally:
        sys.modules.pop("train_sft", None)
