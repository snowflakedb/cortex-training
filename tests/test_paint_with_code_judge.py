# Copyright 2025 Snowflake Inc.
# SPDX-License-Identifier: Apache-2.0

"""The Cortex AI_COMPLETE pairwise judge, with a fake Snowflake connection only."""

from __future__ import annotations

import base64
import io
import json
import re
import threading
import time

import pytest

from recipes.rl_quickstart.paint_with_code import judge as cortex
from recipes.rl_quickstart.paint_with_code import task as paint

_PUT = re.compile(r"PUT 'file://(?P<local>[^']+)' '(?P<stage>[^']+)/(?P<prefix>[^']+)/'")


class _FakeConnection:
    """Records every statement and its bound parameters; ``reply(a, b)`` answers AI_COMPLETE from
    the two images, decoded from the inline base64 parameters (or read from the stage, for the
    ``stage`` fallback)."""

    def __init__(self, reply=lambda a, b: "A", *, fail_on=None, delay=0.0, warehouse="WH"):
        self.reply = reply
        self.warehouse = warehouse
        self.fail_on = fail_on
        self.delay = delay
        self.staged: dict[str, bytes] = {}
        self.statements: list[tuple[str, tuple | None, float | None]] = []
        self.lock = threading.Lock()
        self.in_flight = 0
        self.peak = 0

    def cursor(self):
        return _FakeCursor(self)


class _FakeCursor:
    def __init__(self, connection):
        self.connection = connection
        self.row = None

    def execute(self, sql, params=None, timeout=None):
        conn = self.connection
        with conn.lock:
            conn.statements.append((sql, params, timeout))
        if conn.fail_on and conn.fail_on in sql:
            raise ConnectionError("connection reset")
        put = _PUT.match(sql)
        if put:
            with open(put["local"], "rb") as handle:
                data = handle.read()
            name = put["local"].rsplit("/", 1)[1]
            with conn.lock:
                conn.staged[f"{put['prefix']}/{name}"] = data
        elif "AI_COMPLETE" in sql:
            with conn.lock:
                conn.in_flight += 1
                conn.peak = max(conn.peak, conn.in_flight)
            try:
                time.sleep(conn.delay)
                if "TO_BINARY" in sql:
                    _, _, text_a, text_b = params
                    images = (base64.b64decode(text_a, validate=True), base64.b64decode(text_b, validate=True))
                else:
                    _, _, stage_a, path_a, stage_b, path_b = params
                    assert stage_a == stage_b
                    images = (conn.staged[path_a], conn.staged[path_b])
                answer = conn.reply(*images)
            finally:
                with conn.lock:
                    conn.in_flight -= 1
            self.row = (answer,)
        elif "CURRENT_WAREHOUSE()" in sql:
            self.row = (conn.warehouse,)
        return self

    def fetchone(self):
        return self.row

    def close(self):
        pass


def _details(text, prompt_tokens=1500, completion_tokens=1):
    return json.dumps(
        {
            "choices": [{"messages": text}],
            "usage": {
                "prompt_tokens": prompt_tokens,
                "completion_tokens": completion_tokens,
                "total_tokens": prompt_tokens + completion_tokens,
            },
        }
    )


_INLINE = (
    "PROMPT(%s, TO_FILE(TO_BINARY(%s, 'BASE64'), 'image/png'), TO_FILE(TO_BINARY(%s, 'BASE64'), 'image/png'))"
)


def test_one_inline_call_binds_both_images_in_order_with_the_prompt():
    seen = []
    conn = _FakeConnection(lambda a, b: seen.append((a, b)) or _details("B"))
    judge = cortex.CortexPairwiseJudge(conn)
    assert judge(b"image-a", b"image-b") == "B"
    assert seen == [(b"image-a", b"image-b")]
    assert len(conn.statements) == 1
    (sql, params, timeout) = conn.statements[0]
    assert sql.startswith("SELECT AI_COMPLETE(model => %s, prompt => " + _INLINE)
    assert "PUT" not in sql and "STAGE" not in sql.upper() and "@" not in sql
    model, prompt, text_a, text_b = params
    assert model == "qwen3-vl-235b-a22b"
    assert (text_a, text_b) == (base64.b64encode(b"image-a").decode(), base64.b64encode(b"image-b").decode())
    assert text_a not in sql and text_b not in sql
    assert prompt.index("{0}") < prompt.index("{1}")
    assert "hibiscus" in prompt and "{subject}" not in prompt
    assert timeout == cortex.DEFAULT_TIMEOUT_S


def test_many_inline_calls_never_put_or_create_a_stage():
    conn = _FakeConnection(lambda a, b: "A")
    judge = cortex.CortexPairwiseJudge(conn)
    assert judge.stage is None
    for i in range(5):
        judge(bytes([i]) * 10, b"reference")
    assert len(conn.statements) == 5
    assert all(s.startswith("SELECT AI_COMPLETE(") and "TO_BINARY" in s for s, _, _ in conn.statements)
    assert not any(s.lstrip().upper().startswith(("PUT", "CREATE")) for s, _, _ in conn.statements)


def test_model_and_subject_are_configurable():
    conn = _FakeConnection(lambda a, b: "A")
    judge = cortex.CortexPairwiseJudge(conn, model="other-vl", subject="a rose")
    judge(b"a", b"b")
    params = [s for s in conn.statements if "AI_COMPLETE" in s[0]][0][1]
    assert params[0] == "other-vl" and "a rose" in params[1]


def test_the_stage_fallback_puts_each_image_once_and_reads_it_from_the_stage():
    seen = []
    conn = _FakeConnection(lambda a, b: seen.append((a, b)) or "A")
    judge = cortex.CortexPairwiseJudge(conn, stage="@DB.SCHEMA.PAINT_JUDGE")
    judge(b"image-a", b"image-b")
    assert seen == [(b"image-a", b"image-b")]
    sql, params, _ = [s for s in conn.statements if "AI_COMPLETE" in s[0]][0]
    assert "PROMPT(%s, TO_FILE(%s, %s), TO_FILE(%s, %s))" in sql and "TO_BINARY" not in sql
    assert params[2] == params[4] == "@DB.SCHEMA.PAINT_JUDGE"
    assert not any(s.startswith("CREATE") for s, _, _ in conn.statements)


def test_an_image_already_staged_is_not_put_again():
    conn = _FakeConnection(lambda a, b: "A")
    judge = cortex.CortexPairwiseJudge(conn, stage="@S")
    judge(b"candidate-1", b"reference")
    judge(b"reference", b"candidate-1")
    judge(b"candidate-2", b"reference")
    puts = [s for s, _, _ in conn.statements if s.startswith("PUT")]
    assert len(puts) == 3
    assert all("AUTO_COMPRESS = FALSE" in s for s in puts)


@pytest.mark.parametrize(
    "reply, vote",
    [
        ("A", "A"),
        ("B", "B"),
        (" b ", "B"),
        ("a\n", "A"),
        ("B.", "B"),
        ("**A**", "A"),
        ("**B** is better", "B"),
        ("**A** is the red image.", "A"),
        ("*B*.", "B"),
        ("__A__", "A"),
        ("`B`", "B"),
        ("(A)", "A"),
        ("A: the colours are softer", "A"),
        ("B\n\nPainting B has a clearer flower.", "B"),
        ("I pick A", None),
        ("Answer: B", None),
        ("**Answer:** A", None),
        ("a painting B is better", None),
        ("A or B", None),
        ("**A** and **B** are equal", None),
        ("AB", None),
        ("A/B", None),
        ("A's", None),
        ("", None),
        ("**", None),
        ("...", None),
        ("junk", None),
        (None, None),
        (7, None),
    ],
)
def test_reply_parsing_reads_the_first_word(reply, vote):
    assert cortex.parse_vote(reply) == vote
    conn = _FakeConnection(lambda a, b: _details(reply) if isinstance(reply, str) else None)
    assert cortex.CortexPairwiseJudge(conn)(b"a", b"b") == vote


def test_plain_string_reply_is_parsed_without_token_counts():
    conn = _FakeConnection(lambda a, b: "A")
    judge = cortex.CortexPairwiseJudge(conn)
    assert judge(b"a", b"b") == "A"
    assert judge.take_usage() == {"calls": 1, "votes": 1, "input_tokens": 0, "output_tokens": 0}


def test_tokens_are_counted_per_call_and_reset_per_step():
    conn = _FakeConnection(lambda a, b: _details("A", 1000, 2) if a != b"junk" else _details("hmm", 900, 5))
    judge = cortex.CortexPairwiseJudge(conn, credits_per_million_tokens=2.0)
    judge(b"a", b"b")
    judge(b"junk", b"b")
    usage = judge.take_usage()
    assert usage == {"calls": 2, "votes": 1, "input_tokens": 1900, "output_tokens": 7, "credits": pytest.approx(1907 * 2.0 / 1e6)}
    assert judge.take_usage()["calls"] == 0


def test_concurrency_is_bounded():
    conn = _FakeConnection(lambda a, b: "A", delay=0.02)
    judge = cortex.CortexPairwiseJudge(conn, max_concurrency=3)
    threads = [threading.Thread(target=judge, args=(bytes([i]), b"ref")) for i in range(24)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert conn.peak == 3
    assert judge.take_usage()["calls"] == 24


def test_a_batch_asks_every_vote_at_once_through_the_bound(monkeypatch):
    """score_many judges all samples together: 4 renders x 4 references x 2 orders = 32 votes,
    at most max_concurrency in flight, and the pool is filled."""
    conn = _FakeConnection(lambda a, b: "A", delay=0.02)
    judge = cortex.CortexPairwiseJudge(conn, max_concurrency=8)
    code = "function setup() {}"
    responses = [f"```javascript\n{code} // {i}\n```" for i in range(4)]
    task = paint.PaintTask(
        renderer=lambda c: (c.encode(), {"render": "ok"}),
        probe=lambda png: 0.0,
        judge=judge,
        references=lambda: [b"r1", b"r2", b"r3", b"r4"],
    )
    monkeypatch.setattr(paint, "gate_sketch", lambda code, png: (True, {}))
    scored = task.score_many(responses)
    assert len(scored) == 4 and all(meta.get("wins") == 0.5 for _, meta in scored)
    assert judge.take_usage()["calls"] == 32
    assert conn.peak == 8


@pytest.mark.parametrize(("fail_on", "stage"), [("AI_COMPLETE", None), ("AI_COMPLETE", "@S"), ("PUT", "@S")])
def test_infrastructure_errors_raise_never_none(fail_on, stage):
    conn = _FakeConnection(lambda a, b: "A", fail_on=fail_on)
    judge = cortex.CortexPairwiseJudge(conn, stage=stage)
    with pytest.raises(paint.JudgeUnavailable, match="connection reset"):
        judge(b"a", b"b")


def test_a_judge_that_is_down_drops_the_sample_as_infrastructure(monkeypatch):
    conn = _FakeConnection(lambda a, b: "A", fail_on="AI_COMPLETE")
    judge = cortex.CortexPairwiseJudge(conn)
    with pytest.raises(paint.JudgeUnavailable):
        paint.win_rate(judge, b"candidate", [b"r1", b"r2"])
    task = paint.PaintTask(
        renderer=lambda c: (b"png", {"render": "ok"}),
        probe=lambda png: 0.0,
        judge=judge,
        references=lambda: [b"r1", b"r2", b"r3", b"r4"],
    )
    monkeypatch.setattr(paint, "gate_sketch", lambda code, png: (True, {}))
    reward, meta = task.score_many(["```javascript\nfunction setup() {}\n```"])[0]
    assert reward is None and meta["infra"] == "judge"


def test_one_vote_down_drops_the_sample_instead_of_leaving_out_a_reference():
    calls = []

    def flaky(a, b):
        calls.append(1)
        if len(calls) == 3:
            raise paint.JudgeUnavailable("quota")
        return "A"

    with pytest.raises(paint.JudgeUnavailable):
        paint.win_rate(flaky, b"candidate", [b"r1", b"r2", b"r3", b"r4"])


def test_train_judge_is_off_by_default_and_cortex_behind_the_flag():
    pytest.importorskip("chz")
    from recipes.rl_quickstart.paint_with_code import train

    config = train.Config()
    assert config.judge == "none"
    assert train.make_judge(config, None) == (None, None)
    on = train.Config(judge="cortex", judge_model="other-vl", judge_stage="@S", judge_concurrency=4)
    judge, references = train.make_judge(on, _FakeConnection())
    assert isinstance(judge, cortex.CortexPairwiseJudge)
    assert (judge.model, judge.stage, judge.max_concurrency) == ("other-vl", "@S", 4)
    assert callable(references)
    with pytest.raises(SystemExit, match="none or cortex"):
        train.make_judge(train.Config(judge="other"), None)


@pytest.mark.parametrize("stage", [None, "@S"])
def test_the_call_uses_named_arguments_with_fixed_settings(stage):
    conn = _FakeConnection(lambda a, b: _details("A"))
    judge = cortex.CortexPairwiseJudge(conn, stage=stage)
    judge(b"a", b"b")
    sql = [s for s in conn.statements if "AI_COMPLETE" in s[0]][0][0]
    form = _INLINE if stage is None else "PROMPT(%s, TO_FILE(%s, %s), TO_FILE(%s, %s))"
    assert "AI_COMPLETE(model => %s, prompt => " + form in sql
    assert "model_parameters => {'temperature': 0, 'max_tokens': 8}" in sql
    assert "show_details => TRUE" in sql
    assert "{}, NULL, TRUE" not in sql


def test_max_tokens_is_configurable_and_checked():
    conn = _FakeConnection(lambda a, b: _details("A"))
    cortex.CortexPairwiseJudge(conn, max_tokens=3)(b"a", b"b")
    sql = [s for s in conn.statements if "AI_COMPLETE" in s[0]][0][0]
    assert "'temperature': 0, 'max_tokens': 3}" in sql
    for bad in (0, -1, 2.5, "8; DROP", True):
        with pytest.raises(ValueError, match="max_tokens"):
            cortex.CortexPairwiseJudge(conn, max_tokens=bad)
    for bad in (0, -1, 2.5, "1MB", True):
        with pytest.raises(ValueError, match="max_image_bytes"):
            cortex.CortexPairwiseJudge(conn, max_image_bytes=bad)


def test_the_show_details_response_shape_is_parsed():
    raw = json.dumps(
        {
            "choices": [{"messages": "B"}],
            "created": 1700000000,
            "model": "qwen3-vl-235b-a22b",
            "usage": {"completion_tokens": 1, "prompt_tokens": 1834, "total_tokens": 1835},
        }
    )
    assert cortex.parse_response(raw) == ("B", 1834, 1)
    assert cortex.parse_response(json.loads(raw)) == ("B", 1834, 1)
    assert cortex.parse_response("A") == ("A", None, None)


def test_preflight_passes_on_a_good_connection_and_is_not_counted():
    seen = []
    conn = _FakeConnection(lambda a, b: seen.append((a, b)) or _details("**A**", 300, 1))
    judge = cortex.CortexPairwiseJudge(conn)
    assert judge.preflight() == "A"
    ((a, b),) = seen
    assert a.startswith(b"\x89PNG\r\n\x1a\n") and b.startswith(b"\x89PNG") and a != b
    assert judge.take_usage()["calls"] == 0
    judge_calls = [s for s, _, _ in conn.statements if "AI_COMPLETE" in s]
    assert len(judge_calls) == 1 and "TO_BINARY" in judge_calls[0]
    assert not any(s.startswith(("PUT", "CREATE")) for s, _, _ in conn.statements)


@pytest.mark.parametrize("reply", ["", "I", "The first", "I think painting A", "A or B", "junk"])
def test_preflight_fails_on_a_starved_or_chatty_reply(reply):
    conn = _FakeConnection(lambda a, b: _details(reply))
    judge = cortex.CortexPairwiseJudge(conn, max_tokens=2)
    with pytest.raises(cortex.JudgePreflightError, match="not a readable A or B.*max_tokens.*now 2"):
        judge.preflight()
    assert len([s for s, _, _ in conn.statements if "AI_COMPLETE" in s]) == 1


@pytest.mark.parametrize(
    ("conn_kwargs", "stage", "match"),
    [
        ({"warehouse": None}, None, "no current warehouse"),
        ({"fail_on": "CURRENT_WAREHOUSE"}, None, "not usable"),
        ({"fail_on": "AI_COMPLETE"}, None, "model 'qwen3-vl-235b-a22b' and inline images"),
        ({"fail_on": "PUT"}, "@S", "stage '@S'.*SNOWFLAKE_SSE"),
        ({"fail_on": "AI_COMPLETE"}, "@S", "model 'qwen3-vl-235b-a22b'"),
    ],
)
def test_preflight_raises_a_clear_error_on_a_failing_connection(conn_kwargs, stage, match):
    judge = cortex.CortexPairwiseJudge(_FakeConnection(lambda a, b: "A", **conn_kwargs), stage=stage)
    with pytest.raises(cortex.JudgePreflightError, match=match):
        judge.preflight()


def test_preflight_raises_when_the_reply_has_no_text():
    conn = _FakeConnection(lambda a, b: json.dumps({"choices": [{}], "usage": {}}))
    with pytest.raises(cortex.JudgePreflightError, match="no reply text"):
        cortex.CortexPairwiseJudge(conn).preflight()


def test_train_runs_the_judge_preflight_and_stops_on_failure():
    pytest.importorskip("chz")
    from recipes.rl_quickstart.paint_with_code import train

    train.judge_preflight(cortex.CortexPairwiseJudge(_FakeConnection(lambda a, b: "A")))
    bad = cortex.CortexPairwiseJudge(_FakeConnection(lambda a, b: "A", warehouse=None))
    with pytest.raises(SystemExit, match="warehouse"):
        train.judge_preflight(bad)
    on = train.Config(judge="cortex", judge_stage="@S", judge_max_tokens=4)
    assert train.make_judge(on, _FakeConnection())[0].max_tokens == 4


def _noisy_png(side: int) -> bytes:
    """A ``side`` x ``side`` RGB PNG of random pixels, which compresses badly, so it is large."""
    image = pytest.importorskip("PIL.Image")
    import random

    rng = random.Random(0)
    picture = image.frombytes("RGB", (side, side), bytes(rng.getrandbits(8) for _ in range(side * side * 3)))
    out = io.BytesIO()
    picture.save(out, format="PNG")
    return out.getvalue()


def test_an_image_at_or_under_the_limit_is_sent_unchanged():
    png = cortex.tiny_png((10, 20, 30), size=32)
    assert cortex.shrink_png(png, len(png)) is png
    conn = _FakeConnection(lambda a, b: "A")
    cortex.CortexPairwiseJudge(conn, max_image_bytes=len(png))(png, png)
    assert conn.statements[0][1][2] == base64.b64encode(png).decode()


def test_an_image_over_the_limit_is_downscaled_to_fit_and_reencoded_once():
    image = pytest.importorskip("PIL.Image")
    big = _noisy_png(400)
    limit = 100_000
    assert len(big) > limit
    seen = []
    conn = _FakeConnection(lambda a, b: seen.append((a, b)) or "A")
    judge = cortex.CortexPairwiseJudge(conn, max_image_bytes=limit)
    assert judge(big, b"small") == "A"
    assert judge(b"other", big) == "A"
    (a1, b1), (a2, b2) = seen
    assert b1 == b"small" and a2 == b"other"
    assert a1 == b2 and len(a1) <= limit
    picture = image.open(io.BytesIO(a1))
    assert picture.format == "PNG" and 64 <= picture.size[0] < 400 and picture.size[0] == picture.size[1]
    assert len(judge._shrunk) == 1
    assert cortex.MAX_IMAGE_BYTES * 4 / 3 * 2 < 1_000_000 and cortex.MAX_IMAGE_BYTES < 3_750_000


def test_two_images_at_the_limit_keep_the_statement_under_a_megabyte():
    png = cortex.tiny_png((1, 2, 3))
    at_limit = png + b"\x00" * (cortex.MAX_IMAGE_BYTES - len(png))
    conn = _FakeConnection(lambda a, b: "A")
    cortex.CortexPairwiseJudge(conn)(at_limit, at_limit)
    ((sql, params, _),) = conn.statements
    assert len(params[2]) == len(params[3]) == len(base64.b64encode(at_limit))
    assert len(sql) + sum(len(str(p)) for p in params) < 1_000_000


def test_a_large_image_that_cannot_be_reencoded_drops_the_call_as_infrastructure():
    conn = _FakeConnection(lambda a, b: "A")
    judge = cortex.CortexPairwiseJudge(conn, max_image_bytes=100)
    with pytest.raises(paint.JudgeUnavailable, match="over the 100-byte limit.*could not be re-encoded"):
        judge(b"not a png" * 50, b"small")
    assert conn.statements == []


def test_a_large_image_that_does_not_fit_downscaled_drops_the_call():
    pytest.importorskip("PIL.Image")
    big = _noisy_png(200)
    conn = _FakeConnection(lambda a, b: "A")
    judge = cortex.CortexPairwiseJudge(conn, max_image_bytes=200)
    with pytest.raises(paint.JudgeUnavailable, match="does not fit even downscaled"):
        judge(b"small", big)
    assert conn.statements == []


def test_without_pillow_a_large_image_drops_the_call(monkeypatch):
    import builtins

    real_import = builtins.__import__

    def no_pil(name, *args, **kwargs):
        if name == "PIL" or name.startswith("PIL."):
            raise ImportError("No module named 'PIL'")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", no_pil)
    conn = _FakeConnection(lambda a, b: "A")
    with pytest.raises(paint.JudgeUnavailable, match="could not be re-encoded: ImportError"):
        cortex.CortexPairwiseJudge(conn, max_image_bytes=10)(cortex.tiny_png((1, 2, 3)), b"b")
    assert conn.statements == []


class _CountingProbe:
    """A batched probe that records where and how many calls run at once; its first batch
    comes back short, so those PNGs are left for score_many to probe again."""

    def __init__(self):
        self.lock = threading.Lock()
        self.in_flight = 0
        self.peak = 0
        self.calls = 0
        self.threads: list[str] = []

    def score_many(self, pngs):
        with self.lock:
            self.calls += 1
            first = self.calls == 1
            self.in_flight += 1
            self.peak = max(self.peak, self.in_flight)
            self.threads.append(threading.current_thread().name)
        try:
            time.sleep(0.01)
            return [] if first else [0.0] * len(pngs)
        finally:
            with self.lock:
                self.in_flight -= 1

    def __call__(self, png):
        return self.score_many([png])[0]


def test_with_a_judge_no_probe_call_runs_inside_the_judge_pool(monkeypatch):
    probe = _CountingProbe()
    task = paint.PaintTask(
        renderer=lambda c: (c.encode(), {"render": "ok"}),
        probe=probe,
        judge=lambda a, b: "A",
        references=lambda: [b"r1", b"r2"],
    )
    monkeypatch.setattr(paint, "gate_sketch", lambda code, png: (True, {}))
    responses = [f"```javascript\nfunction setup() {{}} // {i}\n```" for i in range(6)]
    scored = task.score_many(responses)
    assert all(reward is not None and meta["wins"] == 0.5 for reward, meta in scored)
    assert probe.calls >= 2 and probe.peak == 1
    assert not any(name.startswith("paint-judge") for name in probe.threads)


def test_with_a_judge_a_probe_still_missing_is_a_probe_drop(monkeypatch):
    class Short(_CountingProbe):
        def score_many(self, pngs):
            super().score_many(pngs)
            return []

    probe = Short()
    task = paint.PaintTask(
        renderer=lambda c: (c.encode(), {"render": "ok"}),
        probe=probe,
        judge=lambda a, b: "A",
        references=lambda: [b"r1"],
    )
    monkeypatch.setattr(paint, "gate_sketch", lambda code, png: (True, {}))
    responses = [f"```javascript\nfunction setup() {{}} // {i}\n```" for i in range(3)]
    assert all(reward is None and meta["infra"] == "hpsv3" for reward, meta in task.score_many(responses))
    assert not any(name.startswith("paint-judge") for name in probe.threads)
