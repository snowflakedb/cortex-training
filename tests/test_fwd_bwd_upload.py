"""forward_backward uploads: lazy chunk encoding, opt-in upload knobs, and resends under faults.

Fake transports only: the client's session is a ``MagicMock``.
"""

from __future__ import annotations

import hashlib
import json
import os
import struct
import tracemalloc

import pytest
import requests

from cortex_training import wire
from tests.test_client import _make_client
from tests.test_client import nc
from tests.test_client import _make_error_response
from tests.test_client import _make_response

MIB = 1024 * 1024


def _canonical(frame: bytes):
    """A chunk frame's content: sizes, parsed header metadata, tensor table, payload bytes."""
    n = struct.unpack("<Q", frame[:8])[0]
    header = json.loads(frame[8 : 8 + n])
    meta = {key: json.loads(value) for key, value in header.pop("__metadata__").items()}
    return len(frame), n, meta, header, frame[8 + n :]


def _reference_chunks(frame: bytes, *, max_bytes: int, group_id: str, operation: str | None) -> list[bytes]:
    """The chunks main's encoder built: every chunk up front, through ``wire.dumps``."""
    sha = hashlib.sha256(frame).hexdigest()
    payload_size = max_bytes - wire._DEFAULT_CHUNK_OVERHEAD_BYTES
    while True:
        ranges = [(s, min(s + payload_size, len(frame))) for s in range(0, len(frame), payload_size)] or [(0, 0)]
        chunks = []
        for idx, (start, end) in enumerate(ranges):
            desc = {
                "chunk_idx": idx,
                "total_chunks": len(ranges),
                "frame_sha256": sha,
                "frame_size_bytes": len(frame),
                "chunk_group_id": group_id,
            }
            if operation is not None:
                desc["operation"] = operation
            chunks.append(
                wire.dumps({"payload": wire._bytes_to_tensor(frame[start:end])}, metadata={"request_chunk": desc})
            )
        if all(len(c) <= max_bytes for c in chunks):
            return chunks
        payload_size = max(1, payload_size // 2)


class TestLazyChunkEncoding:
    @pytest.mark.parametrize("size", [1, 8193, 100_000, 250_000, MIB + 17])
    @pytest.mark.parametrize("max_bytes", [9000, 20_000, 65_536, MIB])
    @pytest.mark.parametrize("operation", [None, "fwd-bwd"])
    def test_matches_reference_encoding(self, size, max_bytes, operation):
        frame = os.urandom(size)
        ref = _reference_chunks(frame, max_bytes=max_bytes, group_id="g", operation=operation)
        new = wire.encode_byte_chunks(
            frame, kind="request", operation=operation, max_bytes=max_bytes, chunk_group_id="g", force_chunk=True
        )
        assert [_canonical(c) for c in new] == [_canonical(c) for c in ref]
        assert wire.decode_byte_chunks(new, kind="request") == frame
        for chunk in new:
            assert wire.loads(chunk)["payload"].dtype == wire.torch.uint8

    def test_plan_yields_same_bytes_and_is_deterministic(self):
        frame = os.urandom(300_000)
        plan = wire.ByteChunkPlan(frame, kind="request", operation="fwd-bwd", max_bytes=65_536, force_chunk=True)
        first = list(plan)
        assert [plan.chunk(i) for i in range(plan.total_chunks)] == first
        meta = [wire.read_byte_chunk_metadata(c) for c in first]
        assert {m["chunk_group_id"] for m in meta} == {plan.chunk_group_id}
        assert {m["frame_sha256"] for m in meta} == {hashlib.sha256(frame).hexdigest()}
        assert all(len(c) <= 65_536 for c in first)

    def test_passthrough_unchanged(self):
        frame = b"abc"
        assert wire.encode_byte_chunks(frame, kind="request", max_bytes=1000) == [frame]
        assert wire.encode_byte_chunks(frame, kind="request") == [frame]

    def test_peak_memory_is_one_chunk_not_the_frame(self):
        frame = os.urandom(64 * MIB)
        max_bytes = 4 * MIB

        tracemalloc.start()
        try:
            tracemalloc.reset_peak()
            for chunk in wire.ByteChunkPlan(frame, kind="request", max_bytes=max_bytes, force_chunk=True):
                del chunk
            _, lazy_peak = tracemalloc.get_traced_memory()
            tracemalloc.reset_peak()
            chunks = _reference_chunks(frame, max_bytes=max_bytes, group_id="g", operation=None)
            _, eager_peak = tracemalloc.get_traced_memory()
            del chunks
        finally:
            tracemalloc.stop()
        # Lazy: about one chunk on top of the frame. Main: every chunk at once.
        assert lazy_peak < 2 * max_bytes
        assert eager_peak > len(frame)


def _sent_metadata(c):
    return [wire.read_byte_chunk_metadata(call.kwargs["data"]) for call in c._session.post.call_args_list]


class TestUploadFaults:
    def test_resets_and_timeouts_mid_chunk_resend_same_chunk(self, monkeypatch):
        monkeypatch.setattr(nc.time, "sleep", lambda *_: None)
        c = _make_client()
        c._MAX_FWD_BWD_BYTES = 64 * 1024
        c._session.post.side_effect = [
            _make_response({"chunk_cached": True}),
            requests.exceptions.ConnectionError("connection reset by peer"),
            requests.exceptions.ReadTimeout("read timed out"),
            _make_response({"chunk_cached": True}),
            requests.exceptions.ConnectionError("connection reset by peer"),
            _make_response({"request_id": "r1"}),
        ]
        frame = os.urandom(150 * 1024)

        assert c.forward_backward("j1", frame) == "r1"

        sent = [call.kwargs["data"] for call in c._session.post.call_args_list]
        meta = [wire.read_byte_chunk_metadata(chunk) for chunk in sent]
        assert [m["chunk_idx"] for m in meta] == [0, 1, 1, 1, 2, 2]
        assert len({m["chunk_group_id"] for m in meta}) == 1
        assert len({m["frame_sha256"] for m in meta}) == 1
        assert sent[1] == sent[2] == sent[3]
        assert sent[4] == sent[5]
        assert wire.decode_byte_chunks([sent[0], sent[3], sent[5]], kind="request") == frame
        # Nothing is sent after the final chunk succeeded.
        assert c._session.post.call_count == 6


    def test_chunk_retries_gives_up_after_exactly_that_many(self, monkeypatch):
        monkeypatch.setattr(nc.time, "sleep", lambda *_: None)
        c = nc.CortexTrainingClient(base_url="http://x", database="D", schema="S", fwd_bwd_chunk_retries=2)
        c._session = _make_client()._session
        c._session.post.side_effect = [requests.exceptions.ConnectTimeout("connect timed out")] * 3 + [
            _make_response({"request_id": "never"})
        ]
        with pytest.raises(requests.exceptions.ConnectTimeout):
            c.forward_backward("j1", b"x" * 100)
        assert c._session.post.call_count == 3

    def test_chunk_retries_resend_until_success(self, monkeypatch):
        monkeypatch.setattr(nc.time, "sleep", lambda *_: None)
        c = _make_client()
        c._MAX_FWD_BWD_BYTES = 64 * 1024
        c._fwd_bwd_upload = nc._resolve_upload_policy(None, None, 3)
        c._session.post.side_effect = [
            requests.exceptions.ConnectionError("reset"),
            requests.exceptions.ConnectionError("reset"),
            _make_response({"chunk_cached": True}),
            requests.exceptions.ReadTimeout("timeout"),
            _make_response({"request_id": "r1"}),
        ]
        assert c.forward_backward("j1", os.urandom(100 * 1024)) == "r1"
        sent = [call.kwargs["data"] for call in c._session.post.call_args_list]
        meta = [wire.read_byte_chunk_metadata(chunk) for chunk in sent]
        assert [m["chunk_idx"] for m in meta] == [0, 0, 0, 1, 1]
        assert len({m["chunk_group_id"] for m in meta}) == 1
        assert sent[0] == sent[1] == sent[2] and sent[3] == sent[4]

    def test_restart_409_replays_once_then_raises(self, monkeypatch):
        monkeypatch.setattr(nc.time, "sleep", lambda *_: None)
        c = _make_client()
        c._MAX_FWD_BWD_BYTES = 64 * 1024

        def restart():
            return _make_error_response(
                {"detail": {"code": "chunk_group_restart_required", "message": "restart from chunk 0"}}
            )

        c._session.post.side_effect = [
            _make_response({"chunk_cached": True}),
            restart(),
            requests.exceptions.ConnectionError("reset"),
            _make_response({"chunk_cached": True}),
            restart(),
        ]
        with pytest.raises(nc.ChunkGroupRestartError):
            c.forward_backward("j1", os.urandom(100 * 1024))
        sent = [call.kwargs["data"] for call in c._session.post.call_args_list]
        meta = [wire.read_byte_chunk_metadata(chunk) for chunk in sent]
        assert [m["chunk_idx"] for m in meta] == [0, 1, 0, 0, 1]
        assert sent[0] == sent[2] == sent[3] and sent[1] == sent[4]


_ENVS = (
    "CORTEX_TRAINING_FWD_BWD_CHUNK_BYTES",
    "CORTEX_TRAINING_FWD_BWD_MIN_UPLOAD_BYTES_PER_S",
    "CORTEX_TRAINING_FWD_BWD_CHUNK_RETRIES",
)


@pytest.fixture
def clean_knob_envs(monkeypatch):
    for name in _ENVS:
        monkeypatch.delenv(name, raising=False)
    return monkeypatch


def _client(**knobs):
    c = nc.CortexTrainingClient(base_url="http://test.local", database="DB", schema="SCH", **knobs)
    c._session = _make_client()._session
    return c


class TestUploadKnobs:
    @pytest.mark.parametrize(
        "knobs",
        [
            {},
            {"fwd_bwd_chunk_bytes": None, "fwd_bwd_min_upload_bytes_per_s": None, "fwd_bwd_chunk_retries": None},
            {"fwd_bwd_chunk_bytes": 60 * MIB},
        ],
    )
    def test_defaults_unchanged(self, clean_knob_envs, knobs):
        c = _client(**knobs)
        c._session.post.return_value = _make_response({"request_id": "r1"})
        frame = os.urandom(1000)
        assert c.forward_backward("j1", frame) == "r1"
        assert c.forward_backward("j1", frame, accumulate=None) == "r1"
        for call in c._session.post.call_args_list:
            (url,) = call.args
            assert url == f"{c._prefix}/j1/forward-backward"
            # The keyword arguments main sends: no timeout or retry overrides.
            assert set(call.kwargs) == {"data", "headers"}
            assert call.kwargs["headers"] == {"Content-Type": "application/octet-stream"}
            meta = wire.read_byte_chunk_metadata(call.kwargs["data"])
            ref = _reference_chunks(
                frame,
                max_bytes=nc.CortexTrainingClient._MAX_FWD_BWD_BYTES,
                group_id=meta["chunk_group_id"],
                operation="fwd-bwd",
            )
            assert [_canonical(call.kwargs["data"])] == [_canonical(r) for r in ref]

    def test_chunk_bytes_argument_and_env(self, clean_knob_envs):
        assert _client(fwd_bwd_chunk_bytes=MIB)._fwd_bwd_upload.chunk_bytes == MIB
        clean_knob_envs.setenv("CORTEX_TRAINING_FWD_BWD_CHUNK_BYTES", str(2 * MIB))
        assert _client()._fwd_bwd_upload.chunk_bytes == 2 * MIB
        assert _client(fwd_bwd_chunk_bytes=MIB)._fwd_bwd_upload.chunk_bytes == MIB

    def test_chunk_bytes_sizes_requests(self, clean_knob_envs):
        c = _client(fwd_bwd_chunk_bytes=64 * 1024)
        c._session.post.side_effect = [_make_response({"chunk_cached": True})] * 3 + [
            _make_response({"request_id": "r1"})
        ]
        frame = os.urandom(200 * 1024)
        assert c.forward_backward("j1", frame) == "r1"
        sent = [call.kwargs["data"] for call in c._session.post.call_args_list]
        assert len(sent) == 4 and all(len(s) <= 64 * 1024 for s in sent)
        assert wire.decode_byte_chunks(sent, kind="request") == frame

    def test_timeout_scales_with_chunk_bytes(self, clean_knob_envs):
        c = _client(fwd_bwd_chunk_bytes=MIB, fwd_bwd_min_upload_bytes_per_s=1000.0, request_timeout=(5.0, 60.0))
        c._session.post.side_effect = [
            _make_response({"chunk_cached": True}),
            _make_response({"chunk_cached": True}),
            _make_response({"request_id": "r1"}),
        ]
        c.forward_backward("j1", os.urandom(2 * MIB + 10))
        calls = c._session.post.call_args_list
        for call in calls[:-1]:
            assert call.kwargs["timeout"] == (5.0, max(60.0, len(call.kwargs["data"]) / 1000.0))
        assert "timeout" not in calls[-1].kwargs

    def test_fast_rate_keeps_read_timeout(self, clean_knob_envs):
        c = _client(fwd_bwd_chunk_bytes=64 * 1024, fwd_bwd_min_upload_bytes_per_s=1e9)
        c._session.post.side_effect = [_make_response({"chunk_cached": True}), _make_response({"request_id": "r"})]
        c.forward_backward("j1", os.urandom(100 * 1024))
        assert c._session.post.call_args_list[0].kwargs["timeout"] == c.request_timeout

    def test_env_knobs_parsed(self, clean_knob_envs):
        clean_knob_envs.setenv("CORTEX_TRAINING_FWD_BWD_MIN_UPLOAD_BYTES_PER_S", "250000")
        clean_knob_envs.setenv("CORTEX_TRAINING_FWD_BWD_CHUNK_RETRIES", "20")
        assert _client()._fwd_bwd_upload == nc._UploadPolicy(None, 250000.0, 20)
        assert _client(fwd_bwd_chunk_retries=1)._fwd_bwd_upload.chunk_retries == 1

    @pytest.mark.parametrize(
        "kwargs",
        [
            {"fwd_bwd_chunk_bytes": 1000},
            {"fwd_bwd_min_upload_bytes_per_s": 0},
            {"fwd_bwd_chunk_retries": -1},
            {"fwd_bwd_chunk_retries": True},
        ],
    )
    def test_invalid_knobs_refused(self, clean_knob_envs, kwargs):
        with pytest.raises(ValueError):
            _client(**kwargs)

    def test_invalid_env_refused(self, clean_knob_envs):
        clean_knob_envs.setenv("CORTEX_TRAINING_FWD_BWD_CHUNK_BYTES", "lots")
        with pytest.raises(ValueError, match="CORTEX_TRAINING_FWD_BWD_CHUNK_BYTES"):
            _client()

    def test_for_job_keeps_upload_knobs(self, clean_knob_envs):
        c = _client(fwd_bwd_chunk_bytes=MIB, fwd_bwd_chunk_retries=3)
        child = c.for_job({"database_name": "OTHER_DB", "schema_name": "OTHER_SCH"})
        assert child._fwd_bwd_upload == c._fwd_bwd_upload


class TestIterByteChunks:
    def test_is_lazy_iterator_equal_to_list(self):
        frame = os.urandom(300_000)
        it = wire.iter_byte_chunks(frame, kind="request", operation="fwd-bwd", max_bytes=65_536, chunk_group_id="g")
        assert not isinstance(it, list)
        assert iter(it) is it
        got = list(it)
        ref = wire.encode_byte_chunks(frame, kind="request", operation="fwd-bwd", max_bytes=65_536, chunk_group_id="g")
        assert got == ref

    def test_forward_backward_peak_memory(self, clean_knob_envs):
        frame = os.urandom(64 * MIB)
        c = _client(fwd_bwd_chunk_bytes=4 * MIB)

        class Session:
            def post(self, url, data=None, **kwargs):
                meta = wire.read_byte_chunk_metadata(data)
                last = meta["chunk_idx"] == meta["total_chunks"] - 1
                return _make_response({"request_id": "r1"} if last else {"chunk_cached": True})

            def close(self):
                pass

        c._session = Session()
        tracemalloc.start()
        try:
            tracemalloc.reset_peak()
            assert c.forward_backward("j1", frame) == "r1"
            _, peak = tracemalloc.get_traced_memory()
        finally:
            tracemalloc.stop()
        assert peak < 16 * MIB  # about two 4 MiB chunks; main held all 64 MiB of chunks


def _kwargs(rows: int = 5, seq: int = 4):
    ids = wire.torch.arange(rows * seq, dtype=wire.torch.int64).reshape(rows, seq)
    return {"input_ids": ids, "labels": ids.clone()}


def _decoded(call):
    return wire.loads(wire.decode_byte_chunks([call.kwargs["data"]], kind="request"))


class TestGradientAccumulation:
    def test_forward_backward_wire_unchanged_without_accumulate(self):
        c = _make_client(post_json={"request_id": "r1"})
        frame = nc.serialize_forward_backward_args((), _kwargs())
        c.forward_backward("j1", frame)
        assert wire.decode_byte_chunks([c._session.post.call_args.kwargs["data"]], kind="request") == frame

    @pytest.mark.parametrize("flag", [True, False])
    def test_forward_backward_accumulate_sets_top_level_key(self, flag):
        c = _make_client(post_json={"request_id": "r1"})
        frame = nc.serialize_forward_backward_args((), _kwargs())
        c.forward_backward("j1", frame, accumulate=flag)
        obj = _decoded(c._session.post.call_args)
        original = wire.loads(frame)
        assert obj["accumulate"] is flag
        assert set(obj) == {"args", "kwargs", "accumulate"}
        assert wire.torch.equal(obj["kwargs"]["input_ids"], original["kwargs"]["input_ids"])
        assert wire.read_metadata(wire.decode_byte_chunks([c._session.post.call_args.kwargs["data"]],
                                                          kind="request")) == wire.read_metadata(frame)

    def test_accumulate_is_keyword_only_and_bool(self):
        c = _make_client(post_json={"request_id": "r1"})
        frame = nc.serialize_forward_backward_args((), _kwargs())
        with pytest.raises(TypeError):
            c.forward_backward("j1", frame, True)
        with pytest.raises(ValueError):
            c.forward_backward("j1", frame, accumulate="yes")

    def test_step_body_unchanged_by_default_and_carries_normaliser(self):
        c = _make_client(post_json={"request_id": "s1"})
        c.step("j1")
        assert c._session.post.call_args.kwargs["json"] == {}
        c.step("j1", 1e-4)
        assert c._session.post.call_args.kwargs["json"] == {"learning_rate": 1e-4}
        c.step("j1", grad_accumulation_normalization=None)
        assert c._session.post.call_args.kwargs["json"] == {}
        for value in nc.GRAD_ACCUMULATION_NORMALIZATIONS:
            c.step("j1", learning_rate=1e-4, grad_accumulation_normalization=value)
            assert c._session.post.call_args.kwargs["json"] == {
                "learning_rate": 1e-4,
                "grad_accumulation_normalization": value,
            }
        calls = c._session.post.call_count
        with pytest.raises(ValueError):
            c.step("j1", grad_accumulation_normalization="mean")
        assert c._session.post.call_count == calls

    def test_split_by_items_flags_all_but_last_then_one_step(self):
        c = _make_client()
        c._session.post.side_effect = [_make_response({"request_id": f"r{i}"}) for i in range(3)] + [
            _make_response({"request_id": "s1"})
        ]
        kwargs = _kwargs()
        ids = c.forward_backward_accumulated(
            "j1", kwargs, max_items=2, grad_accumulation_normalization="num_sequences", learning_rate=0.5
        )
        assert ids == ["r0", "r1", "r2", "s1"]
        calls = c._session.post.call_args_list
        assert [call.args[0].rsplit("/", 1)[1] for call in calls] == ["forward-backward"] * 3 + ["step"]
        decoded = [_decoded(call) for call in calls[:-1]]
        assert [d.get("accumulate") for d in decoded] == [True, True, None]
        assert "accumulate" not in decoded[-1]
        assert [int(d["kwargs"]["input_ids"].shape[0]) for d in decoded] == [2, 2, 1]
        joined = wire.torch.cat([d["kwargs"]["input_ids"] for d in decoded])
        assert wire.torch.equal(joined, kwargs["input_ids"])
        assert calls[-1].kwargs["json"] == {"learning_rate": 0.5, "grad_accumulation_normalization": "num_sequences"}

    def test_split_by_bytes_packs_as_many_rows_as_fit(self):
        c = _make_client(post_json={"request_id": "r"})
        kwargs = _kwargs(rows=40, seq=64)
        two = len(wire.with_top_level_value(nc.serialize_forward_backward_args(
            (), {k: v[:2].clone() for k, v in kwargs.items()}), "accumulate", True))
        three = len(wire.with_top_level_value(nc.serialize_forward_backward_args(
            (), {k: v[:3].clone() for k, v in kwargs.items()}), "accumulate", True))
        assert three > two
        c.forward_backward_accumulated("j1", kwargs, max_bytes=two)
        calls = c._session.post.call_args_list[:-1]
        decoded = [_decoded(call) for call in calls]
        assert all(int(d["kwargs"]["input_ids"].shape[0]) == 2 for d in decoded)
        assert len(decoded) == 20
        for call in calls:
            frame = wire.decode_byte_chunks([call.kwargs["data"]], kind="request")
            assert len(frame) <= two

    def test_media_processing_goes_to_every_pass(self):
        c = _make_client(post_json={"request_id": "r"})
        c.forward_backward_accumulated("j1", _kwargs(rows=3), max_items=2, media_processing={"fps": 2})
        decoded = [_decoded(call) for call in c._session.post.call_args_list[:-1]]
        assert [d["media_processing"] for d in decoded] == [{"fps": 2}, {"fps": 2}]

    def test_split_one_part_is_plain_call(self):
        c = _make_client()
        c._session.post.side_effect = [_make_response({"request_id": "r0"}), _make_response({"request_id": "s1"})]
        kwargs = _kwargs(rows=2)
        assert c.forward_backward_accumulated("j1", kwargs, max_items=8) == ["r0", "s1"]
        sent = wire.decode_byte_chunks([c._session.post.call_args_list[0].kwargs["data"]], kind="request")
        ref = nc.serialize_forward_backward_args((), kwargs)
        # Two serializations differ only in safetensors' header key order.
        assert len(sent) == len(ref) and wire.read_metadata(sent) == wire.read_metadata(ref)
        obj = wire.loads(sent)
        assert set(obj) == {"args", "kwargs"}
        assert all(wire.torch.equal(obj["kwargs"][k], v) for k, v in kwargs.items())
        assert c._session.post.call_args_list[1].kwargs["json"] == {}

    def test_split_refuses_what_it_cannot_split(self):
        c = _make_client(post_json={"request_id": "r"})
        with pytest.raises(ValueError):
            c.forward_backward_accumulated("j1", _kwargs(), max_bytes=8)
        with pytest.raises(ValueError):
            c.forward_backward_accumulated("j1", _kwargs(), max_items=0)
        with pytest.raises(ValueError):
            c.forward_backward_accumulated("j1", _kwargs(), max_items=1, grad_accumulation_normalization="avg")
        bad = {"a": wire.torch.zeros(2, 3), "b": wire.torch.zeros(3, 3)}
        with pytest.raises(ValueError):
            c.forward_backward_accumulated("j1", bad, max_items=1)
        assert c._session.post.call_count == 0
