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

"""Media prompts in the GRPO runner and the training batch's media leaves."""

from __future__ import annotations

import random
from contextlib import nullcontext
from types import SimpleNamespace

import pytest
import torch

from cortex_training import wire
from cortex_training.model_input import EncodedTextChunk
from cortex_training.model_input import ImageChunk
from cortex_training.model_input import ModelInput
from cortex_training.model_input import VideoChunk
from recipes.utils import MediaPrompt
from recipes.utils import _forward_backward_payload
from recipes.utils import collate
from recipes.utils import encoded_media_batch
from recipes.utils import media_batch_inputs
from recipes.utils import sequence_from_rollout

PLACEHOLDER = 18
PNG_BYTES = b"\x89PNG\r\n\x1a\nfake-image"
SETTINGS = {"media_io_kwargs": {"video": {"video_backend": "pynvvideocodec"}}, "video_pruning_rate": 0.0}
# An attached job's sampler, created with other settings than the body built here.
LIVE_SETTINGS = {"mm_processor_kwargs": {"fps": 2}}


def _video_prompt(tubelets: int = 1) -> MediaPrompt:
    return MediaPrompt(
        model_input=ModelInput(chunks=(EncodedTextChunk(tokens=(1,)), VideoChunk(data=b"clip", format="mp4"))),
        kind="video",
        media={
            "pixel_values_videos": torch.ones(tubelets * 4, 6),
            "video_grid_thw": torch.tensor([[tubelets, 2, 2]]),
        },
        token_id=PLACEHOLDER,
    )


def _server_prompt(data: bytes, kind: str = "video") -> MediaPrompt:
    chunk = VideoChunk(data=data, format="mp4") if kind == "video" else ImageChunk(data=data, format="png")
    model_input = ModelInput(chunks=(EncodedTextChunk(tokens=(1,)), chunk, EncodedTextChunk(tokens=(2,))))
    return MediaPrompt(model_input=model_input, kind=kind, token_id=PLACEHOLDER)


def _as_bytes(tensor) -> bytes:
    assert tensor.dtype == torch.uint8 and tensor.dim() == 1
    return tensor.numpy().tobytes()


def _batch(*rows: list[int]):
    kwargs, _ = collate([sequence_from_rollout(row, [7], advantage=0.0) for row in rows], pad_token_id=0, max_seq_len=64)
    return kwargs


class TestMediaBatchInputs:
    def test_rows_with_media_get_their_items_and_token_types(self):
        kwargs = _batch([1, PLACEHOLDER, 2], [3, 4], [5, PLACEHOLDER, PLACEHOLDER])
        first, second = _video_prompt(1), _video_prompt(2)

        out = media_batch_inputs(kwargs["input_ids"], [first, None, second])

        assert out["mm_token_type_ids"].tolist() == [[0, 2, 0, 0], [0, 0, 0, 0], [0, 2, 2, 0]]
        assert out["pixel_values_videos"].shape == (12, 6)
        assert out["video_grid_thw"].tolist() == [[1, 2, 2], [2, 2, 2]]
        assert out["video_row_ids"].tolist() == [0, 2]
        assert "pixel_values" not in out

    def test_server_preprocessing_sends_the_encoded_items_and_no_tensors(self):
        kwargs = _batch([1, PLACEHOLDER, 2], [3, 4], [5, PLACEHOLDER, PLACEHOLDER])
        first, second = _server_prompt(b"first-mp4"), _server_prompt(b"second-mp4")

        out = media_batch_inputs(kwargs["input_ids"], [first, None, second])

        assert set(out) == {"mm_token_type_ids", "video_bytes", "video_row_ids"}
        assert [_as_bytes(item) for item in out["video_bytes"]] == [b"first-mp4", b"second-mp4"]
        assert out["video_row_ids"].dtype == torch.long
        assert encoded_media_batch(out) and not encoded_media_batch(media_batch_inputs(kwargs["input_ids"], [None] * 3))

    def test_row_ids_and_token_types_are_the_same_either_way(self):
        kwargs = _batch([1, PLACEHOLDER, 2], [3, 4], [5, PLACEHOLDER, PLACEHOLDER])
        server = media_batch_inputs(kwargs["input_ids"], [_server_prompt(b"a"), None, _server_prompt(b"b")])
        client = media_batch_inputs(kwargs["input_ids"], [_video_prompt(), None, _video_prompt()])

        assert torch.equal(server["mm_token_type_ids"], client["mm_token_type_ids"])
        assert server["video_row_ids"].tolist() == client["video_row_ids"].tolist() == [0, 2]

    def test_server_preprocessed_images_go_as_image_bytes(self):
        kwargs = _batch([PLACEHOLDER, 1], [2, PLACEHOLDER])

        out = media_batch_inputs(kwargs["input_ids"], [None, _server_prompt(PNG_BYTES, kind="image")])

        assert set(out) == {"mm_token_type_ids", "image_bytes", "image_row_ids"}
        assert [_as_bytes(item) for item in out["image_bytes"]] == [PNG_BYTES]
        assert out["image_row_ids"].tolist() == [1]
        assert out["mm_token_type_ids"].tolist() == [[0, 0, 0], [0, 1, 0]]

    def test_a_kind_is_not_mixed_across_server_and_client_in_a_batch(self):
        kwargs = _batch([1, PLACEHOLDER], [2, PLACEHOLDER])
        with pytest.raises(ValueError, match="not a mix"):
            media_batch_inputs(kwargs["input_ids"], [_server_prompt(b"a"), _video_prompt()])

    def test_every_row_needs_an_entry(self):
        kwargs = _batch([1, PLACEHOLDER], [2])
        with pytest.raises(ValueError, match="1 media entries for 2 rows"):
            media_batch_inputs(kwargs["input_ids"], [None])

    def test_a_media_prompt_names_a_known_kind_and_its_keys(self):
        with pytest.raises(ValueError, match="media kind"):
            MediaPrompt(model_input=ModelInput.from_ints([1]), kind="audio", token_id=PLACEHOLDER, media={})
        with pytest.raises(ValueError, match="video_grid_thw"):
            MediaPrompt(
                model_input=_video_prompt().model_input,
                kind="video",
                token_id=PLACEHOLDER,
                media={"pixel_values_videos": torch.ones(1)},
            )

    @pytest.mark.parametrize("media", [None, _video_prompt().media], ids=["server", "client"])
    def test_a_media_prompt_holds_one_item_of_its_kind(self, media):
        assert _server_prompt(b"clip").preprocessing == "server" and _video_prompt().preprocessing == "client"
        text_only = ModelInput.from_ints([1, PLACEHOLDER, 2])
        with pytest.raises(ValueError, match="needs one VideoChunk, got 0"):
            MediaPrompt(model_input=text_only, kind="video", token_id=PLACEHOLDER, media=media)
        two = ModelInput(chunks=(VideoChunk(data=b"a", format="mp4"), VideoChunk(data=b"b", format="mp4")))
        with pytest.raises(ValueError, match="needs one VideoChunk, got 2"):
            MediaPrompt(model_input=two, kind="video", token_id=PLACEHOLDER, media=media)
        with pytest.raises(ValueError, match="needs one ImageChunk, got 0"):
            MediaPrompt(
                model_input=_server_prompt(b"clip").model_input, kind="image", token_id=PLACEHOLDER, media=media
            )

    @pytest.mark.parametrize("client", [False, True])
    def test_a_media_prompt_s_model_input_holds_no_other_media(self, client):
        image, video = ImageChunk(data=PNG_BYTES, format="png"), VideoChunk(data=b"clip", format="mp4")
        mixed = ModelInput(chunks=(EncodedTextChunk(tokens=(1,)), image, video))
        media = {"pixel_values": torch.ones(4, 6), "image_grid_thw": torch.tensor([[1, 2, 2]])} if client else None
        with pytest.raises(ValueError, match="holds no media but that one ImageChunk; got ImageChunk, VideoChunk"):
            MediaPrompt(model_input=mixed, kind="image", token_id=PLACEHOLDER, media=media)
        assert MediaPrompt(model_input=ModelInput(chunks=(image,)), kind="image", token_id=PLACEHOLDER, media=media)


class TestForwardBackwardPayload:
    def test_media_processing_rides_beside_kwargs(self):
        kwargs = {"input_ids": torch.ones(1, 2, dtype=torch.long)}
        assert wire.loads(_forward_backward_payload(kwargs, media_processing=SETTINGS))["media_processing"] == SETTINGS
        assert wire.loads(_forward_backward_payload(kwargs, media_processing={}))["media_processing"] == {}
        assert "media_processing" not in wire.loads(_forward_backward_payload(kwargs))


class TestRunnerMediaPrompts:
    @pytest.fixture
    def runner(self):
        for dependency in ("chz", "datasets", "tinker_cookbook"):
            pytest.importorskip(dependency)
        from recipes.rl_quickstart import runner

        return runner

    def test_a_media_prompt_samples_its_model_input_and_trains_on_the_expansion(self, runner):
        prompt = _video_prompt()
        assert runner.generate_prompt(prompt) is prompt.model_input
        assert runner.rollout_prompt_tokens(prompt, {"prompt_token_ids": [1, PLACEHOLDER, PLACEHOLDER]}) == [
            1,
            PLACEHOLDER,
            PLACEHOLDER,
        ]

    def test_a_media_result_without_its_expansion_is_refused(self, runner):
        with pytest.raises(RuntimeError, match="prompt_token_ids"):
            runner.rollout_prompt_tokens(_video_prompt(), {"token_ids": [7]})

    def test_a_short_step_is_padded_from_spare_rollouts_that_carry_no_loss(self, runner):
        prompt = _video_prompt()
        datums = [sequence_from_rollout([1, PLACEHOLDER], [7, 8], advantage=0.5)]
        media, sample_ids = [prompt], ["kept"]
        spare = [
            (prompt, {"prompt_token_ids": [1, PLACEHOLDER], "token_ids": [9]}, "spare-0"),
            (prompt, {"prompt_token_ids": [1, PLACEHOLDER], "token_ids": []}, "spare-empty"),
            (prompt, {"prompt_token_ids": [1, PLACEHOLDER], "token_ids": [9, 9]}, "spare-1"),
            (prompt, {"prompt_token_ids": [1, PLACEHOLDER], "token_ids": [9]}, "spare-2"),
        ]

        assert runner.pad_to_data_parallel(datums, media, sample_ids, spare, dp_size=3) == 2

        assert sample_ids == ["kept", "spare-0", "spare-1"]
        assert [d.advantage for d in datums] == [0.5, 0.0, 0.0]
        assert all(weight == 0.0 for d in datums[1:] for weight in d.loss_mask)
        assert datums[2].input_ids == [1, PLACEHOLDER, 9, 9] and media == [prompt] * 3

    def test_an_empty_or_full_step_gets_no_padding(self, runner):
        spare = [(_video_prompt(), {"prompt_token_ids": [1, PLACEHOLDER], "token_ids": [9]}, "spare")]
        assert runner.pad_to_data_parallel([], [], [], spare, dp_size=8) == 0
        full = [sequence_from_rollout([1], [2], advantage=1.0)] * 2
        assert runner.pad_to_data_parallel(list(full), [None] * 2, ["a", "b"], spare, dp_size=2) == 0

    def test_a_spare_rollout_that_sampled_the_placeholder_does_not_pad(self, runner):
        prompt = _video_prompt()
        datums = [sequence_from_rollout([1, PLACEHOLDER], [7], advantage=0.5)]
        media, sample_ids = [prompt], ["kept"]
        spare = [
            (prompt, {"prompt_token_ids": [1, PLACEHOLDER], "token_ids": [9, PLACEHOLDER]}, "spare-placeholder"),
            (prompt, {"prompt_token_ids": [1, PLACEHOLDER], "token_ids": [9]}, "spare-clean"),
        ]

        assert runner.pad_to_data_parallel(datums, media, sample_ids, spare, dp_size=3) == 1

        assert sample_ids == ["kept", "spare-clean"]
        assert all(PLACEHOLDER not in d.input_ids[2:] for d in datums)

    def test_a_spare_rollout_that_sampled_another_kinds_placeholder_does_not_pad(self, runner):
        prompt = _video_prompt()
        other = PLACEHOLDER + 1
        datums = [sequence_from_rollout([1, PLACEHOLDER], [7], advantage=0.5)]
        media, sample_ids = [prompt], ["kept"]
        spare = [
            (prompt, {"prompt_token_ids": [1, PLACEHOLDER], "token_ids": [9, other]}, "spare-other"),
            (prompt, {"prompt_token_ids": [1, PLACEHOLDER], "token_ids": [9]}, "spare-clean"),
        ]
        ids = frozenset({PLACEHOLDER, other})

        assert runner.pad_to_data_parallel(datums, media, sample_ids, spare, dp_size=3, placeholder_ids=ids) == 1
        assert sample_ids == ["kept", "spare-clean"]
        assert runner.samples_media_placeholder([1, 2], [other], ids)
        assert not runner.samples_media_placeholder([1, 2], [other], frozenset())

    def test_token_prompts_pass_through(self, runner):
        assert runner.generate_prompt([1, 2]) == [1, 2]
        assert runner.rollout_prompt_tokens([1, 2], {"prompt_token_ids": [9]}) == [1, 2]

    @pytest.mark.parametrize(
        ("preprocessing", "vllm_config", "attached", "sent"),
        [
            ("server", {"tensor_parallel_size": 4, "extra_engine_kwargs": SETTINGS}, False, SETTINGS),
            ("server", {"tensor_parallel_size": 4}, False, {}),
            ("server", {"tensor_parallel_size": 4, "extra_engine_kwargs": SETTINGS}, True, LIVE_SETTINGS),
            ("client", {"tensor_parallel_size": 4, "extra_engine_kwargs": SETTINGS}, False, None),
        ],
    )
    def test_a_step_trains_on_the_expansion_with_the_samplers_media_settings(
        self, runner, monkeypatch, preprocessing, vllm_config, attached, sent
    ):
        from recipes.rl_quickstart.math_grpo import train as math_train

        prompt = _server_prompt(b"clip") if preprocessing == "server" else _video_prompt(2)
        body = {
            "sub_job_configs": [
                {
                    "job_type": "training",
                    "model_name": "m",
                    "training_config": {"max_seq_len": 64, "n_gpus": 2, "optimizer": {"lr": 1e-5}},
                },
                {
                    "job_type": "sampling",
                    "model_name": "m",
                    "inference_config": {"max_seq_len": 64, "vllm_config": vllm_config},
                },
            ]
        }
        expanded = [1, PLACEHOLDER, PLACEHOLDER, 2]
        steps: list[dict] = []

        class _Client:
            def wait_for_job(self, job_id):
                pass

            def sampling_media_processing(self, job_id):
                assert job_id == "job-1"
                return LIVE_SETTINGS

            def generate(self, job_id, *, prompts, sampling_params):
                assert prompts == [prompt.model_input] * 2
                return "request-1"

            def poll_request(self, job_id, request_id):
                return {
                    "results": [
                        {"text": "right", "token_ids": [3], "prompt_token_ids": expanded},
                        {"text": "wrong", "token_ids": [4], "prompt_token_ids": expanded},
                    ]
                }

        class _Task:
            name = evaluation_name = "one clip"

            def load(self, seed):
                return SimpleNamespace(train=[("clip", "right")], test=None)

            def build_prompt(self, problem, renderer):
                return prompt

            def score_response(self, response, answer, *, result, max_tokens):
                return float(response == answer), {}

        renderer = SimpleNamespace(get_stop_sequences=lambda: ["<|im_end|>"])
        ml_logger = SimpleNamespace(log_metrics=lambda *args, **kwargs: None, close=lambda: None)
        monkeypatch.setattr(runner, "job_body", lambda config: body)
        tokenizer = SimpleNamespace(pad_token_id=0, eos_token_id=0)
        monkeypatch.setattr(runner, "build_renderer", lambda model, renderer_name=None: (tokenizer, renderer, "fake"))
        monkeypatch.setattr(runner, "make_client", lambda *args, **kwargs: _Client())
        monkeypatch.setattr(runner, "running_job", lambda client, body, job_id=None: nullcontext(job_id or "job-1"))
        monkeypatch.setattr(runner, "write_job_record", lambda config, body: None)
        monkeypatch.setattr(runner, "setup_logging", lambda *args, **kwargs: ml_logger)
        monkeypatch.setattr(
            runner,
            "forward_backward_step",
            lambda client, job_id, kwargs, **rest: steps.append({"kwargs": kwargs, **rest}) or ({"avg_loss": 0.0}, {}),
        )
        monkeypatch.setattr(runner, "sync_weights", lambda *args, **kwargs: None)
        monkeypatch.setattr(runner, "save_example_checkpoints", lambda client, job_id: {})
        monkeypatch.setattr(runner, "log_saved_checkpoints", lambda **kwargs: None)
        config = math_train.Config(
            job_id="job-1" if attached else None, problems_per_batch=1, group_size=2, max_steps=1, eval_every=0
        )

        runner.train(config, _Task())

        [step] = steps
        kwargs = step["kwargs"]
        assert step["media_processing"] == sent
        assert kwargs["input_ids"].tolist() == [expanded + [3], expanded + [4]]
        assert kwargs["mm_token_type_ids"].tolist() == [[0, 2, 2, 0, 0]] * 2
        assert kwargs["video_row_ids"].tolist() == [0, 1]
        if preprocessing == "server":
            assert [_as_bytes(item) for item in kwargs["video_bytes"]] == [b"clip", b"clip"]
            assert "pixel_values_videos" not in kwargs and "video_grid_thw" not in kwargs
        else:
            assert kwargs["pixel_values_videos"].shape == (16, 6) and "video_bytes" not in kwargs
