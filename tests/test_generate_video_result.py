"""A video-output generate result: the MP4 comes back as a 1-D ``uint8`` tensor of its bytes.

The server sends ``results[i]["media"][j]["data"]`` in the DSSST1 frame's tensor
section. ``poll_request()`` and a waited ``generate()`` keep it as that tensor,
byte for byte, and return the result's ``settings`` as sent.
"""

from __future__ import annotations

import base64
import hashlib
from unittest.mock import MagicMock

import pytest
import torch

from cortex_training import wire
from cortex_training.client.core import CortexTrainingClient

# An MP4 ``ftyp`` box, then bytes that cover every value, so a lossy or
# reordering decode cannot pass.
MP4 = b"\x00\x00\x00\x18ftypisom\x00\x00\x02\x00isomiso2" + bytes(range(256)) * 100
VIDEO_PARAMS = {"output_modality": "video", "size": "64x32", "num_frames": 9, "fps": 16,
                "num_inference_steps": 7, "guidance_scale": 5.0, "flow_shift": 3.0, "seed": 42}
SETTINGS = {"size": "64x32", "num_frames": 9, "fps": 16, "num_inference_steps": 7,
            "guidance_scale": 5.0, "flow_shift": None, "seed": 42,
            "condition_sha256": hashlib.sha256(b"conditioning").hexdigest()}


def _response(body: dict) -> MagicMock:
    resp = MagicMock()
    resp.status_code = 200
    resp.json.return_value = body
    return resp


def _client(post_json: dict, get_json: dict | None = None) -> CortexTrainingClient:
    client = CortexTrainingClient(base_url="http://test.local", database="DB", schema="SCH")
    client._session = MagicMock()
    client._session.post.return_value = _response(post_json)
    client._session.get.return_value = _response(get_json or {})
    return client


# Every prompt of a request on a video-generating sub-job asks for video output (the server refuses a mix),
# so a video request has two video results and the text result comes from a request of its own.
MP4S = (MP4, MP4[::-1])


def _results() -> dict:
    return {
        "job_id": "j1",
        "results": [
            {
                "text": "",
                "token_ids": torch.tensor([], dtype=torch.int64),
                "finish_reason": "stop",
                "media": [{"type": "video", "format": "mp4",
                           "data": torch.frombuffer(bytearray(data), dtype=torch.uint8)}],
                "settings": SETTINGS,
            }
            for data in MP4S
        ],
    }


def _text_results() -> dict:
    return {
        "job_id": "j1",
        "results": [{"text": "hi", "token_ids": torch.tensor([1, 2, 3]), "finish_reason": "stop"}],
    }


def _done(results: dict) -> dict:
    payload = wire.dumps(results)
    return {
        "request_id": "g1",
        "job_id": "j1",
        "status": "REQUEST_STATE_DONE",
        "result": {"content_type": "application/octet-stream", "encoding": "base64",
                   "wire_format": "DSSST1", "payload_b64": base64.b64encode(payload).decode("ascii")},
    }


def _assert_video_result(result: dict) -> None:
    assert len(result["results"]) == len(MP4S)
    for item, expected in zip(result["results"], MP4S):
        [media] = item["media"]
        assert media["type"] == "video" and media["format"] == "mp4"
        data = media["data"]
        assert torch.is_tensor(data) and data.dtype == torch.uint8 and data.dim() == 1
        assert data.numpy().tobytes() == expected
        assert item["settings"] == SETTINGS
        assert item["token_ids"] == []
        assert "prompt_token_ids" not in item


def test_poll_request_returns_generated_video_as_uint8_bytes():
    c = _client({"request_id": "g1"}, get_json=_done(_results()))
    request_id = c.generate("j1", prompts=["waves", "rain"], sampling_params=VIDEO_PARAMS)
    _assert_video_result(c.poll_request("j1", request_id))


def test_waited_generate_returns_generated_video_as_uint8_bytes():
    c = _client(_done(_results()))
    handle = c.generate("j1", prompts=["waves", "rain"], sampling_params=VIDEO_PARAMS, wait_seconds=40)
    _assert_video_result(handle.result)
    c._session.get.assert_not_called()


def test_chunked_result_returns_generated_video_as_uint8_bytes():
    chunks = wire.encode_result_chunks(_results(), max_bytes=12_000)
    assert len(chunks) > 1
    events = [{"type": "result_chunk", "payload_b64": base64.b64encode(chunk).decode("ascii")} for chunk in chunks]
    c = _client({"request_id": "g1", "job_id": "j1", "status": "REQUEST_STATE_DONE",
                 "events": events, "next_cursor": ""})
    _assert_video_result(c.generate("j1", prompts=["waves", "rain"], sampling_params=VIDEO_PARAMS, wait_seconds=40).result)


def test_a_text_result_still_comes_back_as_lists():
    c = _client({"request_id": "g1"}, get_json=_done(_text_results()))
    request_id = c.generate("j1", prompts=["hello"])
    [text] = c.poll_request("j1", request_id)["results"]
    assert text == {"text": "hi", "token_ids": [1, 2, 3], "finish_reason": "stop"}


def test_video_sampling_params_are_sent_unchanged():
    c = _client({"request_id": "g1"})
    params = [VIDEO_PARAMS, {**VIDEO_PARAMS, "condition_frame_indexes_vision": [0, 1],
                             "condition_video_keep": "first"}]
    c.generate("j1", prompts=["a", "b"], sampling_params=params)
    sent = wire.loads(c._session.post.call_args.kwargs["data"])
    assert sent["sampling_params"] == params


@pytest.mark.parametrize("data", [MP4, bytearray(MP4), memoryview(MP4)])
def test_mp4_bytes_become_a_uint8_tensor(data):
    restored = CortexTrainingClient._restore_generate_result_lists(
        [{"media": [{"type": "video", "format": "mp4", "data": data}], "settings": SETTINGS}]
    )
    tensor = restored[0]["media"][0]["data"]
    assert tensor.dtype == torch.uint8 and tensor.dim() == 1
    assert tensor.numpy().tobytes() == MP4
    assert restored[0]["settings"] == SETTINGS
