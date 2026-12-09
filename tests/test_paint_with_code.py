# Copyright 2025 Snowflake Inc.
# SPDX-License-Identifier: Apache-2.0

"""Offline tests for the paint-with-code recipe: no network, no browser, no weights.

DRAFT (call 1): extraction / gate cells that need the published lists are added in call 2.
"""

from __future__ import annotations

import contextlib
import io
import math

import pytest

PIL = pytest.importorskip("PIL")
from PIL import Image  # noqa: E402

from recipes.rl_quickstart.paint_with_code import task as paint  # noqa: E402


def _png(painted: bool) -> bytes:
    image = Image.new("RGB", (600, 600), (220, 200, 170))
    if painted:
        image.paste((30, 40, 180), (100, 100, 200, 200))
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return buffer.getvalue()


PAINTED = _png(True)
BLANK = _png(False)


# ─── Length score ─────────────────────────────────────────────────────────────


@pytest.mark.parametrize(
    ("tokens", "expected"),
    [(149, 0.0), (150, 0.0), (3000, 1.0), (6000, 1.0), (6001, 0.0)],
)
def test_length_score_boundaries(tokens, expected):
    assert paint.length_score("x" * (tokens * paint.CHARS_PER_TOKEN)) == pytest.approx(expected)


def test_length_score_is_linear_between_150_and_3000():
    assert paint.length_score("x" * (1575 * 4)) == pytest.approx(0.5)


# ─── Pigment gate ─────────────────────────────────────────────────────────────


def test_blank_render_fails_the_pigment_gate():
    assert paint.painted_fraction(BLANK) == 0.0
    assert paint.painted_fraction(PAINTED) > paint.MIN_PAINTED_FRACTION


# ─── Reward combination and judge votes ───────────────────────────────────────


def test_combine_reward_formula():
    assert paint.combine_reward(1.0, 0.0, 1.0) == pytest.approx(0.05 + 0.05 + 0.15 + 0.60)
    assert paint.combine_reward(0.0, 4.0, 0.0) == pytest.approx(0.05 + 0.30 / (1 + math.exp(-1.0)))


def test_win_rate_judges_each_reference_in_both_orders():
    calls = []

    def judge(a, b):
        calls.append((a, b))
        return "A"

    # "A" both times: the sample wins as A, loses as B, so each pair scores 0.5.
    assert paint.win_rate(judge, b"s", [b"r1", b"r2", b"r3", b"r4"]) == pytest.approx(0.5)
    assert len(calls) == 8
    assert calls[:2] == [(b"s", b"r1"), (b"r1", b"s")]


def test_win_rate_leaves_out_a_reference_missing_a_vote():
    def judge(a, b):
        return None if a == b"r1" else "A"

    # r1 lacks its second vote, so only r2 counts: 1 (as A) and 0 (as B) -> 0.5.
    assert paint.win_rate(judge, b"s", [b"r1", b"r2"]) == pytest.approx(0.5)


def test_win_rate_without_any_vote_is_none():
    assert paint.win_rate(lambda a, b: None, b"s", [b"r1", b"r2"]) is None


# ─── score_response with each scorer succeeding, failing and partially voting ──

VALID = """```javascript
function setup() {
  createCanvas(600, 600, WEBGL);
  brush.scaleBrushes(3);
  angleMode(DEGREES);
  noLoop();
}
function draw() {
  brush.circle(0, 0, 120);
}
```"""


def _task(**kwargs):
    defaults = dict(
        renderer=lambda code: (PAINTED, {"render": "ok"}),
        probe=lambda png: 0.0,
        judge=None,
        references=None,
    )
    defaults.update(kwargs)
    return paint.PaintTask(**defaults)


def _score(task_):
    return task_.score_response(VALID, None, result={}, max_tokens=None)


def test_all_scorers_succeed():
    reward, meta = _score(_task(judge=paint.StubJudge(), references=lambda: [b"x"] * 4))
    length = paint.length_score(paint.extract_sketch(VALID))
    assert meta["gate"] == "ok"
    assert reward == pytest.approx(paint.combine_reward(length, 0.0, meta["wins"]))


def test_no_judge_scores_wins_zero():
    reward, meta = _score(_task())
    assert meta["wins"] == 0.0
    assert reward == pytest.approx(0.05 + 0.05 * meta["length"] + 0.15)


def test_render_unavailable_drops_the_sample():
    reward, meta = _score(_task(renderer=lambda code: (None, {"render": "unavailable"})))
    assert reward is None
    assert meta["render"] == "unavailable"


def test_render_failure_scores_zero():
    reward, meta = _score(_task(renderer=lambda code: (None, {"render": "fail", "reason": "sketch_error"})))
    assert reward == 0.0


def test_probe_failure_drops_the_sample():
    reward, meta = _score(_task(probe=lambda png: None))
    assert reward is None


def test_judge_without_votes_drops_the_sample():
    reward, _ = _score(_task(judge=lambda a, b: None, references=lambda: [b"x"] * 4))
    assert reward is None


def test_judge_partial_votes_still_score():
    # References 1-3 get both votes ("A" each time: 0.5 each); reference 4 misses one and is left out.
    votes = iter(["A"] * 6 + ["A", None])
    reward, meta = _score(_task(judge=lambda a, b: next(votes), references=lambda: [b"x"] * 4))
    assert meta["wins"] == pytest.approx(0.5)
    assert reward == pytest.approx(paint.combine_reward(meta["length"], 0.0, 0.5))


def test_scorers_that_raise_drop_the_sample():
    def down(*args):
        raise ConnectionError("down")

    assert _score(_task(renderer=down))[0] is None
    assert _score(_task(probe=down))[0] is None
    assert _score(_task(judge=down, references=lambda: [b"x"] * 4))[0] is None


def test_setup_and_draw_as_function_expressions_are_accepted():
    code = CODE.replace("function setup()", "setup = function()").replace("function draw()", "const draw = () =>")
    assert paint.extract_sketch(_fenced(code)).strip() == code.strip()


def test_blank_render_scores_zero_with_pigment_gate():
    reward, meta = _score(_task(renderer=lambda code: (BLANK, {"render": "ok"})))
    assert reward == 0.0
    assert meta["gate"] == "pigment"


# ─── Group advantages ─────────────────────────────────────────────────────────


def test_group_where_every_sample_is_dropped():
    assert paint.group_advantages([None] * 8) == [None] * 8


def test_group_where_all_rewards_are_equal():
    assert paint.group_advantages([0.4] * 8) == [0.0] * 8


def test_advantages_use_kept_samples_only():
    advantages = paint.group_advantages([1.0, None, 0.0])
    assert advantages[1] is None
    assert advantages[0] == pytest.approx(1.0, abs=1e-5)
    assert advantages[2] == pytest.approx(-1.0, abs=1e-5)


# ─── Renderer refusal and time limit ──────────────────────────────────────────


def test_render_refuses_cleanly_without_the_browser(monkeypatch, tmp_path):
    for name in paint.CHROMIUM_ENV_VARS + ("PAINT_RENDER_HOME",):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("PATH", str(tmp_path))
    png, meta = paint.render_sketch("function setup(){}")
    assert png is None
    assert meta["render"] == "unavailable"


def _fake_render_home(tmp_path, monkeypatch, node_script: str):
    for package in paint.RENDER_PACKAGES:
        (tmp_path / "node_modules" / package).mkdir(parents=True)
        (tmp_path / "node_modules" / package / "package.json").write_text("{}")
    chromium = tmp_path / "chromium"
    chromium.write_text("#!/bin/sh\n")
    chromium.chmod(0o755)
    node = tmp_path / "node"
    node.write_text("#!/bin/sh\n" + node_script)
    node.chmod(0o755)
    monkeypatch.setenv("PAINT_RENDER_HOME", str(tmp_path))
    monkeypatch.setenv("PAINT_RENDER_CHROMIUM", str(chromium))
    monkeypatch.setenv("PAINT_RENDER_NODE", str(node))


def test_render_time_limit(monkeypatch, tmp_path):
    _fake_render_home(tmp_path, monkeypatch, "sleep 30\n")
    png, meta = paint.render_sketch("x", timeout=0.5)
    assert png is None
    assert meta == {"render": "fail", "reason": "timeout"}


def test_render_reads_the_png_line(monkeypatch, tmp_path):
    _fake_render_home(tmp_path, monkeypatch, "echo PNGB64:aGVsbG8=\n")
    assert paint.render_sketch("x") == (b"hello", {"render": "ok"})


def test_render_sketch_error_is_a_failure(monkeypatch, tmp_path):
    _fake_render_home(tmp_path, monkeypatch, "echo boom >&2; exit 2\n")
    png, meta = paint.render_sketch("x")
    assert png is None
    assert meta["render"] == "fail"
    assert meta["reason"] == "sketch_error"


# ─── The loop with a fake client ──────────────────────────────────────────────


class _FakeTokenizer:
    pad_token_id = 0
    eos_token_id = 9

    def apply_chat_template(self, messages, *, add_generation_prompt, tokenize, **kwargs):
        assert add_generation_prompt and tokenize
        return [1, 2, 3, len(messages[-1]["content"]) % 7 + 4]


class _FakeClient:
    """Duck-typed generate / forward_backward / step / weight_sync / poll_request."""

    def __init__(self, texts):
        self.texts = texts
        self.calls: list[str] = []
        self.batches: list[dict] = []
        self._pending: dict[str, dict] = {}
        self._n = 0

    def _request(self, result: dict) -> str:
        self._n += 1
        request_id = f"req-{self._n}"
        self._pending[request_id] = result
        return request_id

    def generate(self, job_id, *, prompts, sampling_params):
        self.calls.append("generate")
        results = [
            {"text": self.texts[i % len(self.texts)], "token_ids": [5, 6, 9], "finish_reason": "stop"}
            for i in range(len(prompts))
        ]
        return self._request({"results": results})

    def forward_backward(self, job_id, payload):
        from cortex_training import wire

        self.calls.append("forward_backward")
        frame = wire.loads(payload)
        frame = frame[0] if isinstance(frame, tuple) else frame
        self.batches.append(frame)
        return self._request({"avg_loss": 0.5, "metrics": {}})

    def step(self, job_id, learning_rate=None):
        self.calls.append("step")
        return self._request({"metrics": {}})

    def weight_sync(self, job_id, **kwargs):
        self.calls.append("weight_sync")
        return self._request({})

    def poll_request(self, job_id, request_id):
        return self._pending.pop(request_id)


class _Logger:
    def __init__(self):
        self.rows = []

    def log_metrics(self, metrics, step):
        self.rows.append((step, dict(metrics)))

    def close(self):
        pass


def test_loop_runs_a_few_steps_with_a_fake_client(monkeypatch, tmp_path):
    pytest.importorskip("chz")
    from recipes.rl_quickstart.paint_with_code import train

    short = VALID
    long = VALID.replace("brush.circle(0, 0, 120);", "brush.circle(0, 0, 120);\n" + "// pad\n" * 400)
    client = _FakeClient([short, long, "no code here", short])
    ml_logger = _Logger()

    @contextlib.contextmanager
    def fake_running_job(client_, body, job_id=None):
        yield "job-1"

    monkeypatch.setattr(train, "make_client", lambda *args, **kwargs: client)
    monkeypatch.setattr(train, "setup_logging", lambda *args, **kwargs: ml_logger)
    monkeypatch.setattr(train, "running_job", fake_running_job)
    monkeypatch.setattr(train, "write_job_record", lambda *args: None)
    monkeypatch.setattr(train, "load_tokenizer", lambda name: _FakeTokenizer())
    monkeypatch.setattr(train, "save_example_checkpoints", lambda *args: {})
    monkeypatch.setattr(train, "log_saved_checkpoints", lambda **kwargs: None)

    class _Task(paint.PaintTask):
        def load(self, *, seed=0):
            prompts = [f"prompt {i}" for i in range(6)]
            return paint.PaintProblems(train=[(p, None) for p in prompts], test=None)

    task = _Task(renderer=lambda code: (PAINTED, {"render": "ok"}), probe=lambda png: 0.0)
    config = train.Config(max_steps=3, problems_per_batch=2, group_size=4, log_path=str(tmp_path))
    train.run(config, task)

    assert client.calls.count("generate") == 3
    assert client.calls.count("forward_backward") == 3
    assert client.calls.count("step") == 3
    assert client.calls.count("weight_sync") == 3
    context = client.batches[0]["context"]
    assert "advantages" in context and "loss_mask" in context
    assert [step for step, _ in ml_logger.rows] == [0, 1, 2]


# ─── Extraction and gates (rules stated in the published summary) ─────────────

CODE = paint.extract_sketch(VALID)


def _fenced(code: str) -> str:
    return f"Here is the painting.\n```javascript\n{code}\n```\n"


def test_valid_completion_extracts_and_passes_the_gates():
    assert CODE is not None
    ok, meta = paint.gate_sketch(CODE, PAINTED)
    assert ok and meta["gate"] == "ok"


def test_no_fence_is_refused():
    assert paint.extract_sketch(CODE) is None


def test_no_setup_or_draw_is_refused():
    assert paint.extract_sketch(_fenced(CODE.replace("function draw()", "function paint()"))) is None
    assert paint.extract_sketch(_fenced(CODE.replace("function setup()", "function init()"))) is None


def test_over_24000_chars_is_refused():
    padded = CODE + "\n//" + "x" * (paint.MAX_SKETCH_CHARS - len(CODE))
    assert len(padded) > paint.MAX_SKETCH_CHARS
    assert paint.extract_sketch(_fenced(padded)) is None


@pytest.mark.parametrize("token", paint.BANNED_TOKENS)
def test_each_banned_token_is_refused(token):
    assert paint.extract_sketch(_fenced(CODE + f"\n// {token}\n")) is None


def test_data_image_uri_is_refused():
    assert paint.extract_sketch(_fenced(CODE + '\nconst p = "data:image/png;base64,AAAA";\n')) is None


def test_text_call_fails_the_text_gate():
    ok, meta = paint.gate_sketch(CODE.replace("brush.circle(0, 0, 120);", 'brush.circle(0, 0, 120);\ntext("hi", 0, 0);'), None)
    assert not ok and meta["gate"] == "text"


def test_not_webgl_fails():
    ok, meta = paint.gate_sketch(CODE.replace("WEBGL", "P2D"), None)
    assert not ok and meta["gate"] == "not_webgl"


def test_no_circle_or_end_shape_fails():
    ok, meta = paint.gate_sketch(CODE.replace("brush.circle(0, 0, 120);", ""), None)
    assert not ok and meta["gate"] == "no_brush_paint"


def test_gate_reasons_are_comma_joined():
    ok, meta = paint.gate_sketch(CODE.replace("WEBGL", "P2D").replace("brush.circle(0, 0, 120);", ""), None)
    assert meta["gate"] == "not_webgl,no_brush_paint"


def test_blank_render_fails_the_gate():
    ok, meta = paint.gate_sketch(CODE, BLANK)
    assert not ok and meta["gate"] == "pigment"
