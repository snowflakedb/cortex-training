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

"""Encoded media in training batches: the bytes leaves and the sampling job's media settings."""

from __future__ import annotations

from unittest.mock import MagicMock

import pytest
import torch

import cortex_training.client.core as nc
from cortex_training import wire
from cortex_training.client import encoded_media_items
from cortex_training.client import media_processing_from_job
from cortex_training.client.model_input import ImageChunk
from cortex_training.client.model_input import VideoChunk

PNG = b"\x89PNG\r\n\x1a\nfake-image"
MP4 = b"\x00\x00\x00\x18ftypmp42fake-video"
SETTINGS = {"media_io_kwargs": {"video": {"video_backend": "pynvvideocodec"}}, "video_pruning_rate": 0.0}


@pytest.fixture
def media_input(monkeypatch):
    monkeypatch.setenv(nc.MEDIA_INPUT_ENV, "1")


def _as_bytes(tensor) -> bytes:
    assert tensor.dtype == torch.uint8 and tensor.dim() == 1
    return tensor.numpy().tobytes()


class TestEncodedMediaItems:
    def test_items_become_uint8_tensors_in_order(self):
        leaf = encoded_media_items(
            [MP4, bytearray(PNG), VideoChunk(data=MP4, format="mp4"), ImageChunk(data=PNG, format="png")]
        )
        assert [_as_bytes(item) for item in leaf] == [MP4, PNG, MP4, PNG]

    def test_an_item_that_is_not_bytes_or_a_chunk_is_refused(self):
        with pytest.raises(TypeError, match="media item 1 must be bytes"):
            encoded_media_items([MP4, "a path"])


class TestForwardBackwardFrame:
    def test_bytes_leaves_and_media_processing_round_trip(self, media_input):
        kwargs = {
            "input_ids": torch.ones(1, 4, dtype=torch.long),
            "video_bytes": encoded_media_items([MP4]),
            "video_row_ids": torch.tensor([0]),
        }
        frame = wire.loads(nc.serialize_forward_backward_args(kwargs=kwargs, media_processing=SETTINGS))
        assert frame["media_processing"] == SETTINGS
        assert [_as_bytes(item) for item in frame["kwargs"]["video_bytes"]] == [MP4]

    def test_empty_media_processing_is_sent_for_a_default_job(self, media_input):
        frame = wire.loads(nc.serialize_forward_backward_args(kwargs={}, media_processing={}))
        assert frame["media_processing"] == {}

    def test_without_media_processing_the_frame_is_as_before(self):
        frame = wire.loads(nc.serialize_forward_backward_args(kwargs={"input_ids": torch.ones(1, 2)}))
        assert set(frame) == {"args", "kwargs"}

    def test_media_processing_is_internal_only(self, monkeypatch):
        monkeypatch.delenv(nc.MEDIA_INPUT_ENV, raising=False)
        with pytest.raises(ValueError, match=nc.MEDIA_INPUT_ENV):
            nc.serialize_forward_backward_args(kwargs={}, media_processing=SETTINGS)

    def test_media_processing_must_be_a_dict(self, media_input):
        with pytest.raises(ValueError, match="media_processing must be a dict"):
            nc.serialize_forward_backward_args(kwargs={}, media_processing="pynvvideocodec")


_TRAINING = {"sub_job_id": "j:training:0", "job_type": "training", "training_config": {"max_seq_len": 8192}}


def _sampling(sub_job_id, vllm_config, job_type="sampling"):
    return {"sub_job_id": sub_job_id, "job_type": job_type, "inference_config": {"vllm_config": vllm_config}}


class TestMediaProcessingFromJob:
    def test_extra_engine_kwargs_win_over_top_level_keys(self):
        job = {
            "sub_jobs": [
                _TRAINING,
                _sampling(
                    "j:sampling:0",
                    {
                        "tensor_parallel_size": 4,
                        "trust_remote_code": True,
                        "video_pruning_rate": 0.7,
                        "extra_engine_kwargs": {**SETTINGS, "max_num_seqs": 64},
                    },
                ),
            ]
        }
        assert media_processing_from_job(job) == {**SETTINGS, "trust_remote_code": True}

    def test_a_create_job_body_is_read_like_a_record(self):
        body = {
            "sub_job_configs": [
                {"job_type": "training", "training_config": {}},
                {
                    "job_type": "JOB_TYPE_SAMPLING",
                    "inference_config": {"vllm_config": {"extra_engine_kwargs": SETTINGS}},
                },
            ]
        }
        assert media_processing_from_job(body) == SETTINGS

    def test_a_job_with_default_media_settings_gives_an_empty_dict(self):
        record = {"sub_jobs": [_TRAINING, _sampling("j:sampling:0", {"tensor_parallel_size": 1})]}
        assert media_processing_from_job(record) == {}
        body = {"sub_job_configs": [{"job_type": "sampling", "inference_config": {}}]}
        assert media_processing_from_job(body) == {}

    def test_a_log_prob_sub_job_is_not_the_sampler(self):
        log_prob = _sampling("j:log_prob:0", {"extra_engine_kwargs": SETTINGS}, "log_prob")
        assert media_processing_from_job({"sub_jobs": [log_prob, _sampling("j:sampling:0", {})]}) == {}

    def test_several_sampling_sub_jobs_need_a_sub_job_id(self):
        job = {
            "sub_jobs": [_sampling("j:sampling:0", {}), _sampling("j:sampling:1", {"extra_engine_kwargs": SETTINGS})]
        }
        with pytest.raises(ValueError, match="has 2 sampling sub-jobs"):
            media_processing_from_job(job)
        assert media_processing_from_job(job, sub_job_id="j:sampling:1") == SETTINGS

    def test_a_job_with_no_sampling_sub_job_is_refused(self):
        with pytest.raises(ValueError, match="has 0 sampling sub-jobs"):
            media_processing_from_job({"sub_jobs": [_TRAINING]})


class TestSamplingMediaProcessing:
    def _client(self, job) -> nc.CortexTrainingClient:
        client = nc.CortexTrainingClient(base_url="http://test.local", database="DB", schema="SCH")
        client.get_job = MagicMock(return_value=job)
        return client

    def test_it_reads_the_job_record(self, media_input):
        client = self._client(
            {"sub_jobs": [_TRAINING, _sampling("j:sampling:0", {"extra_engine_kwargs": SETTINGS})]}
        )
        assert client.sampling_media_processing("j") == SETTINGS
        client.get_job.assert_called_once_with("j")

    def test_it_is_internal_only(self, monkeypatch):
        monkeypatch.delenv(nc.MEDIA_INPUT_ENV, raising=False)
        client = self._client({})
        with pytest.raises(ValueError, match=nc.MEDIA_INPUT_ENV):
            client.sampling_media_processing("j")
        client.get_job.assert_not_called()
