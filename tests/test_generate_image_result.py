"""An image-output generate result: the image comes back as a 1-D ``uint8`` tensor of its bytes.

The server sends ``results[i]["media"][j]["data"]`` in the DSSST1 frame's tensor
section. ``poll_request()`` and a waited ``generate()`` keep it as that tensor,
while token ids and other numeric lists still come back as Python lists.
"""

from __future__ import annotations

import base64
import hashlib
from unittest.mock import MagicMock

import pytest
import torch

from cortex_training import wire
from cortex_training.client.core import CortexTrainingClient

# A PNG signature and IHDR start, then bytes that cover every value, so a lossy
# or reordering decode cannot pass.
PNG = b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR" + bytes(range(256)) * 100
IMAGE_PARAMS = {"output_modality": "image", "size": "64x32", "num_inference_steps": 7,
                "guidance_scale": 3.5, "seed": 42}
SETTINGS = {"size": "64x32", "num_inference_steps": 7, "guidance_scale": 3.5, "seed": 42}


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


# Every prompt of a request on a image-generating sub-job asks for image output (the server refuses a mix),
# so a image request has two image results and the text result comes from a request of its own.
PNGS = (PNG, PNG[::-1])


def _results() -> dict:
    return {
        "job_id": "j1",
        "results": [
            {
                "text": "",
                "token_ids": torch.tensor([], dtype=torch.int64),
                "finish_reason": "stop",
                "media": [{"type": "image", "format": "png",
                           "data": torch.frombuffer(bytearray(data), dtype=torch.uint8)}],
                "settings": SETTINGS,
            }
            for data in PNGS
        ],
    }


def _text_results() -> dict:
    return {
        "job_id": "j1",
        "results": [{"text": "hi", "token_ids": torch.tensor([1, 2, 3]), "finish_reason": "stop", "logprobs": torch.tensor([0.5, -0.25])}],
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


def _assert_image_result(result: dict) -> None:
    assert len(result["results"]) == len(PNGS)
    for item, expected in zip(result["results"], PNGS):
        [media] = item["media"]
        assert media["type"] == "image" and media["format"] == "png"
        data = media["data"]
        assert torch.is_tensor(data) and data.dtype == torch.uint8 and data.dim() == 1
        assert hashlib.sha256(data.numpy().tobytes()).hexdigest() == hashlib.sha256(expected).hexdigest()
        assert item["settings"] == SETTINGS
        assert item["token_ids"] == []


def test_poll_request_returns_generated_image_as_uint8_bytes():
    c = _client({"request_id": "g1"}, get_json=_done(_results()))
    request_id = c.generate("j1", prompts=["a fox", "a cat"], sampling_params=IMAGE_PARAMS)
    _assert_image_result(c.poll_request("j1", request_id))


def test_waited_generate_returns_generated_image_as_uint8_bytes():
    c = _client(_done(_results()))
    handle = c.generate("j1", prompts=["a fox", "a cat"], sampling_params=IMAGE_PARAMS, wait_seconds=40)
    _assert_image_result(handle.result)
    c._session.get.assert_not_called()


def test_chunked_result_returns_generated_image_as_uint8_bytes():
    chunks = wire.encode_result_chunks(_results(), max_bytes=12_000)
    assert len(chunks) > 1
    events = [{"type": "result_chunk", "payload_b64": base64.b64encode(chunk).decode("ascii")} for chunk in chunks]
    c = _client({"request_id": "g1", "job_id": "j1", "status": "REQUEST_STATE_DONE",
                 "events": events, "next_cursor": ""})
    _assert_image_result(c.generate("j1", prompts=["a fox", "a cat"], sampling_params=IMAGE_PARAMS, wait_seconds=40).result)


def test_a_text_result_still_comes_back_as_lists():
    c = _client({"request_id": "g1"}, get_json=_done(_text_results()))
    request_id = c.generate("j1", prompts=["hello"])
    [text] = c.poll_request("j1", request_id)["results"]
    assert text == {"text": "hi", "token_ids": [1, 2, 3], "finish_reason": "stop", "logprobs": [0.5, -0.25]}


def test_image_sampling_params_are_sent_unchanged():
    c = _client({"request_id": "g1"})
    params = [{"output_modality": "image", "size": "8x8"}, IMAGE_PARAMS]
    c.generate("j1", prompts=["a", "b"], sampling_params=params)
    sent = wire.loads(c._session.post.call_args.kwargs["data"])
    assert sent["sampling_params"] == params
    assert type(sent["sampling_params"][1]["seed"]) is int
    assert type(sent["sampling_params"][1]["guidance_scale"]) is float


@pytest.mark.parametrize("data", [PNG, bytearray(PNG)])
def test_media_bytes_become_a_uint8_tensor(data):
    restored = CortexTrainingClient._restore_generate_result_lists(
        [{"media": [{"type": "image", "format": "png", "data": data}], "token_ids": torch.tensor([4])}]
    )
    assert restored[0]["media"][0]["data"].numpy().tobytes() == PNG
    assert restored[0]["token_ids"] == [4]
