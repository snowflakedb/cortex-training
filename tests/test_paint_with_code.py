# Copyright 2025 Snowflake Inc.
# SPDX-License-Identifier: Apache-2.0

"""Offline tests for the paint-with-code recipe: no network, no browser, no probe weights."""

from __future__ import annotations

import contextlib
import io
import math
import sys
import textwrap
import time

import pytest

pytest.importorskip("PIL")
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

CODE = textwrap.dedent(
    """\
    async function setup() {
      createCanvas(600, 600, WEBGL);
      brush.scaleBrushes(3);
      angleMode(DEGREES);
      noLoop();
    }

    function draw() {
      translate(-width / 2, -height / 2);
      background("#f1e4cf");
      brush.noStroke();
      brush.fill("#d94a5a", 200);
      brush.beginShape(0.2);
      brush.vertex(300, 100);
      brush.vertex(420, 300);
      brush.vertex(300, 420);
      brush.endShape(true);
      brush.circle(300, 300, 40, 0.2);
    }"""
)


def _fenced(code: str) -> str:
    return f"Here is the painting.\n```javascript\n{code}\n```\n"


VALID = _fenced(CODE)


# ─── Prompts ──────────────────────────────────────────────────────────────────


def test_prompts_follow_the_published_split():
    combos = [("hibiscus", palette) for palette in paint.PALETTES]
    import random

    random.Random(7).shuffle(combos)
    expected = [paint.USER_TEMPLATE.format(species=s, palette=p) for s, p in combos]
    train = paint.train_prompts()
    assert len(train) == 224 and train[:8] == expected and train[8:16] == expected
    assert paint.eval_prompts() == expected
    assert len(paint.PALETTES) == 8 and paint.PALETTES[0] == "peach"


def test_build_prompt_uses_the_system_prompt_and_the_chat_template():
    seen = {}

    class Tokenizer:
        def apply_chat_template(self, messages, **kwargs):
            seen["messages"], seen["kwargs"] = messages, kwargs
            return [1, 2, 3]

    task = paint.PaintTask(probe=paint.StubProbe())
    assert task.build_prompt("Paint a peach hibiscus", Tokenizer(), reasoning_effort="none") == [1, 2, 3]
    assert seen["messages"][0] == {"role": "system", "content": paint.SYSTEM_PROMPT}
    assert seen["messages"][1] == {"role": "user", "content": "Paint a peach hibiscus"}
    assert seen["kwargs"]["reasoning_effort"] == "none"
    assert paint.SYSTEM_PROMPT.startswith("You paint watercolours by writing a p5.js 2.x sketch")


# ─── Extraction ───────────────────────────────────────────────────────────────


def test_valid_completion_extracts_and_passes_the_gates():
    assert paint.extract_sketch(VALID) == CODE
    ok, meta = paint.gate_sketch(CODE, PAINTED)
    assert ok and meta["gate"] == "ok"


def test_inkling_markers_around_the_answer_are_ignored():
    wrapped = "<|message_model|><|content_text|>" + VALID + "<|content_model_end_sampling|>"
    assert paint.extract_sketch(wrapped) == CODE


def test_no_fence_is_refused():
    assert paint.extract_sketch(CODE) is None


def test_no_setup_or_draw_is_refused():
    code = CODE.replace("async function setup()", "async function init()").replace("function draw()", "function paint()")
    assert paint.extract_sketch(_fenced(code)) is None


def test_setup_assigned_as_a_function_expression_is_accepted():
    code = CODE.replace("async function setup()", "setup = function()")
    assert paint.extract_sketch(_fenced(code)) == code


def test_exactly_24000_chars_is_accepted_and_one_more_is_refused():
    exact = CODE + "\n//" + "x" * (24000 - len(CODE) - 3)
    assert len(exact) == 24000
    assert paint.extract_sketch(_fenced(exact)) == exact
    assert paint.extract_sketch(_fenced(exact + "x")) is None


@pytest.mark.parametrize(
    "token",
    ["loadImage", "loadBytes", "loadJSON", "fetch", "XMLHttpRequest", "WebSocket", "document.", "window.",
     "eval", "import", "require"],
)
def test_each_banned_token_is_refused(token):
    # Modal's pattern ends in a word boundary, so a dotted token is banned before a name: document.body.
    use = f"{token}body" if token.endswith(".") else f"{token}(x)"
    assert paint.extract_sketch(_fenced(CODE + f"\n// {use}\n")) is None


def test_banned_words_inside_longer_names_are_allowed():
    assert paint.extract_sketch(_fenced(CODE + "\nconst important = 1, evaluate = 2;\n")) is not None


def test_data_image_uri_is_refused():
    assert paint.extract_sketch(_fenced(CODE + '\nconst p = "DATA : image/png;base64,AAAA";\n')) is None


# ─── Gates ────────────────────────────────────────────────────────────────────


def _gate(code: str, png: bytes = PAINTED) -> str:
    return paint.gate_sketch(code, png)[1]["gate"]


def test_text_call_fails_the_text_gate():
    assert _gate(CODE.replace("brush.noStroke();", 'brush.noStroke();\ntext("hi", 0, 0);')) == "text"


def test_bare_p5_shape_fails():
    assert _gate(CODE.replace("brush.noStroke();", "brush.noStroke();\nellipse(1, 2, 3);")) == "bare_p5"


def test_commented_out_calls_do_not_fail_the_gates():
    assert _gate(CODE + "\n// ellipse(1, 2, 3); text('x');\n/* rect(0, 0, 1, 1); brush.spray() */") == "ok"


def test_unknown_brush_method_fails():
    assert _gate(CODE.replace("brush.noStroke();", "brush.noStroke();\nbrush.spray(1);")) == "unknown_brush"


def test_brush_load_is_known():
    assert _gate(CODE.replace("brush.noStroke();", "brush.load();\nbrush.noStroke();")) == "ok"


def test_not_webgl_fails():
    assert _gate(CODE.replace("WEBGL", "P2D")) == "not_webgl"


def test_no_circle_or_end_shape_fails():
    code = CODE.replace("brush.endShape(true);", "").replace("brush.circle(300, 300, 40, 0.2);", "")
    assert _gate(code) == "no_brush_paint"


def test_gate_reasons_are_comma_joined_in_order():
    code = CODE.replace("WEBGL", "P2D").replace("brush.endShape(true);", "").replace(
        "brush.circle(300, 300, 40, 0.2);", ""
    )
    assert _gate(code, BLANK) == "not_webgl,no_brush_paint,pigment"


def test_blank_render_fails_the_pigment_gate():
    assert paint.paint_fraction(BLANK) == 0.0
    assert paint.paint_fraction(PAINTED) == pytest.approx(100 * 100 / (600 * 600))
    assert _gate(CODE, BLANK) == "pigment"


# ─── Length score ─────────────────────────────────────────────────────────────


@pytest.mark.parametrize(
    ("tokens", "expected"),
    [(149, 0.0), (150, 0.0), (3000, 1.0), (6000, 1.0), (6001, 0.0)],
)
def test_length_score_boundaries(tokens, expected):
    assert paint.length_score("x" * (tokens * 4)) == pytest.approx(expected)


def test_length_score_is_linear_between_150_and_3000():
    assert paint.length_score("x" * (1575 * 4)) == pytest.approx(0.5)


# ─── Reward with each scorer succeeding, failing and partially voting ─────────


def _task(**kwargs):
    defaults = dict(renderer=lambda code: (PAINTED, {"render": "ok"}), probe=lambda png: 0.0)
    defaults.update(kwargs)
    return paint.PaintTask(**defaults)


def _score(task_, response=VALID):
    return task_.score_response(response, None, result={}, max_tokens=None)


def _expected(mu: float, wins: float) -> float:
    length = paint.length_score(CODE)
    return round(0.05 + 0.05 * length + 0.30 / (1 + math.exp(-mu / 4)) + 0.60 * wins, 4)


def test_all_scorers_succeed():
    def judge(a, b):
        return "A" if a == PAINTED else "B"  # the sample wins in both orders

    reward, meta = _score(_task(probe=lambda png: 2.0, judge=judge, references=lambda: [b"r"] * 4))
    assert meta["wins"] == 1.0
    assert reward == _expected(2.0, 1.0)


def test_no_judge_scores_wins_zero():
    reward, _ = _score(_task(probe=lambda png: 4.0))
    assert reward == _expected(4.0, 0.0)


def test_render_unavailable_drops_the_sample():
    reward, meta = _score(_task(renderer=lambda code: (None, {"render": "unavailable"})))
    assert reward is None and meta["infra"] == "render"


def test_render_failure_scores_zero():
    assert _score(_task(renderer=lambda code: (None, {"render": "fail"})))[0] == 0.0


def test_gate_failure_scores_zero():
    response = _fenced(CODE.replace("brush.noStroke();", "brush.noStroke();\nrect(0, 0, 9, 9);"))
    reward, meta = _score(_task(), response)
    assert reward == 0.0 and meta["gate"] == "bare_p5"


def test_no_valid_sketch_scores_zero():
    assert _score(_task(), "no code") == (0.0, {"gate": "no valid sketch"})


def test_probe_failure_drops_the_sample():
    reward, meta = _score(_task(probe=lambda png: None))
    assert reward is None and meta["infra"] == "hpsv3"


def test_judge_without_votes_drops_the_sample():
    reward, meta = _score(_task(judge=lambda a, b: None, references=lambda: [b"r"] * 4))
    assert reward is None and meta["infra"] == "judge"


def test_judge_partial_votes_leave_out_a_reference_missing_a_vote():
    def judge(a, b):
        if b"r4" in (a, b) and a == b"r4":
            return None  # reference 4 misses its flipped vote
        return "A"

    reward, meta = _score(_task(judge=judge, references=lambda: [b"r1", b"r2", b"r3", b"r4"]))
    # References 1-3: "A" in both orders -> 1 then 0 -> 0.5 each; reference 4 is left out.
    assert meta["wins"] == 0.5
    assert reward == _expected(0.0, 0.5)


@pytest.mark.parametrize("scorer", ["renderer", "probe", "judge"])
def test_scorers_that_raise_are_infrastructure_failures(scorer):
    def down(*args):
        raise ConnectionError("down")

    kwargs = {scorer: down}
    if scorer == "judge":
        kwargs["references"] = lambda: [b"r"] * 4
    assert _score(_task(**kwargs))[0] is None


def test_score_many_matches_score_response_and_batches_the_probe():
    calls = []

    class Probe:
        def __call__(self, png):
            raise AssertionError("score_many should use the batched call")

        def score_many(self, pngs):
            calls.append(len(pngs))
            return [1.0] * len(pngs)

    task = _task(probe=Probe())
    responses = [VALID, "no code", VALID, _fenced(CODE.replace("WEBGL", "P2D"))]
    scored = task.score_many(responses)
    assert [reward for reward, _ in scored] == [_expected(1.0, 0.0), 0.0, _expected(1.0, 0.0), 0.0]
    # PNGs go to the probe as their renders end, several in one call when several are ready.
    assert sum(calls) == 2
    assert scored == [task.score_response(r, None, result={}, max_tokens=None) for r in responses]


def test_score_many_probes_each_render_as_soon_as_it_ends():
    import threading

    probed = threading.Event()
    calls = []
    slow_waited = []

    class Probe:
        def score_many(self, pngs):
            calls.append(len(pngs))
            probed.set()
            return [1.0] * len(pngs)

    def renderer(code):
        if "slow" in code:
            # Finishes only once the fast render's PNG has been probed.
            slow_waited.append(probed.wait(timeout=10))
        return PAINTED, {"render": "ok"}

    slow = _fenced(CODE + "\n// slow")
    task = paint.PaintTask(renderer=renderer, probe=Probe(), render_workers=2)
    scored = task.score_many([slow, VALID])
    assert slow_waited == [True]
    assert sum(calls) == 2 and len(calls) == 2
    one_by_one = [task.score_response(r, None, result={}, max_tokens=None) for r in (slow, VALID)]
    assert scored == one_by_one


# ─── Group advantages ─────────────────────────────────────────────────────────


def test_group_where_every_sample_is_dropped():
    assert paint.group_advantages([None] * 8) == [None] * 8


def test_group_where_all_rewards_are_equal():
    assert paint.group_advantages([0.4] * 8) == [0.0] * 8


@pytest.mark.parametrize("reward", [0.1, 0.4, 0.7])
@pytest.mark.parametrize("size", [3, 8])
def test_equal_unrepresentable_rewards_give_exact_zeros(reward, size):
    # Python 3.11's float sum is not compensated; neither the mean nor the zeros may depend on it.
    assert paint.group_advantages([reward] * size) == [0.0] * size
    assert paint.group_advantages([reward] * size + [None]) == [0.0] * size + [None]


def test_advantages_use_kept_samples_only_with_the_sample_std():
    advantages = paint.group_advantages([1.0, None, 0.0])
    std = math.sqrt(0.5)
    assert advantages[1] is None
    assert advantages[0] == pytest.approx(0.5 / (std + 1e-6))
    assert advantages[2] == pytest.approx(-0.5 / (std + 1e-6))


# ─── Renderer refusal and time limit ──────────────────────────────────────────


def test_render_refuses_cleanly_without_the_browser(monkeypatch, tmp_path):
    for name in paint.CHROMIUM_ENV_VARS:
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("PAINT_RENDER_HOME", str(tmp_path))
    monkeypatch.setenv("PATH", str(tmp_path))
    png, meta = paint.render_sketch(CODE)
    assert png is None and meta["render"] == "unavailable"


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


def test_chromium_is_found_from_the_env_vars_in_order(monkeypatch, tmp_path):
    paths = {}
    for name in paint.CHROMIUM_ENV_VARS:
        path = tmp_path / name
        path.write_text("#!/bin/sh\n")
        path.chmod(0o755)
        paths[name] = str(path)
    for name in paint.CHROMIUM_ENV_VARS:
        monkeypatch.setenv(name, paths[name])
    assert paint.find_chromium() == paths["PAINT_RENDER_CHROMIUM"]
    monkeypatch.delenv("PAINT_RENDER_CHROMIUM")
    assert paint.find_chromium() == paths["PUPPETEER_EXECUTABLE_PATH"]


def test_render_time_limit(monkeypatch, tmp_path):
    _fake_render_home(tmp_path, monkeypatch, "sleep 30\n")
    png, meta = paint.render_sketch("x", timeout=0.5)
    assert png is None and meta["render"] == "unavailable"


def _alive(pid: int) -> bool:
    try:
        with open(f"/proc/{pid}/stat") as f:
            return f.read().split(")")[-1].split()[0] != "Z"
    except FileNotFoundError:
        return False


def test_render_timeout_leaves_no_detached_browser(monkeypatch, tmp_path):
    # Like puppeteer: node starts the browser in its own session (out of node's process group)
    # and closes it from its SIGTERM handler; a SIGKILL to node's group would leave it running.
    _fake_render_home(tmp_path, monkeypatch, "")
    pid_file = tmp_path / "browser.pid"
    node = tmp_path / "node"
    node.write_text(
        textwrap.dedent(
            f"""\
            #!{sys.executable}
            import signal, subprocess, sys, time
            browser = subprocess.Popen(["sleep", "300"], start_new_session=True)
            open({str(pid_file)!r}, "w").write(str(browser.pid))
            def close(*_):
                browser.kill()
                browser.wait()
                sys.exit(0)
            signal.signal(signal.SIGTERM, close)
            time.sleep(300)
            """
        )
    )
    png, meta = paint.render_sketch("x", timeout=1.0)
    assert png is None and meta["render"] == "unavailable"
    pid = int(pid_file.read_text())
    for _ in range(50):
        if not _alive(pid):
            break
        time.sleep(0.1)
    assert not _alive(pid)


def test_render_passes_a_watchdog_under_the_timeout(monkeypatch, tmp_path):
    _fake_render_home(tmp_path, monkeypatch, 'printf "PNGB64:"; printf "$PAINT_RENDER_WATCHDOG_MS" | base64\n')
    png, _ = paint.render_sketch("x", timeout=180)
    assert int(png) == 170_000


@pytest.mark.skipif(
    paint.render_modules() is None or paint.find_chromium() is None or paint.find_node() is None,
    reason="needs node, chromium and the render packages",
)
def test_real_render_of_a_draw_that_never_returns_leaves_no_chromium():
    before = _chromium_pids()
    hang = CODE.replace('background("#f1e4cf");', 'background("#f1e4cf"); while (true) {}')
    png, meta = paint.render_sketch(hang, timeout=30)
    assert png is None and meta["render"] == "unavailable"
    time.sleep(2)
    assert _chromium_pids() - before == set()


def _chromium_pids() -> set[int]:
    import os

    pids = set()
    for entry in os.listdir("/proc"):
        if entry.isdigit():
            try:
                with open(f"/proc/{entry}/cmdline", "rb") as f:
                    if b"chromium-profile" in f.read() and _alive(int(entry)):
                        pids.add(int(entry))
            except OSError:
                pass
    return pids


def test_render_reads_the_png_line(monkeypatch, tmp_path):
    _fake_render_home(tmp_path, monkeypatch, "printf PNGB64:aGVsbG8=\n")
    assert paint.render_sketch("x") == (b"hello", {"render": "ok"})


def test_sketch_error_is_a_failure_and_render_error_is_unavailable(monkeypatch, tmp_path):
    _fake_render_home(tmp_path, monkeypatch, 'echo "SKETCH_ERROR: boom" >&2; exit 2\n')
    assert paint.render_sketch("x")[1]["render"] == "fail"
    (tmp_path / "node").write_text('#!/bin/sh\necho "RENDER_ERROR: crash" >&2; exit 3\n')
    assert paint.render_sketch("x")[1]["render"] == "unavailable"


# ─── Probe server protocol and reference pool ─────────────────────────────────


# A stand-in for hpsv3 shaped like the real reward model: bf16 hidden states meet a float32
# head, called the way hpsv3 calls it (autocast for CUDA, which does nothing on CPU).
FAKE_HPSV3 = textwrap.dedent(
    """\
    import math
    import os
    import sys
    import torch

    class Model(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.rm_head = torch.nn.Linear(4, 2, bias=False)
            with torch.no_grad():
                self.rm_head.weight.fill_(0.25)

    class HPSv3RewardInferencer:
        def __init__(self, device):
            assert device == "cpu"
            self.model = Model()
            print("loading on stdout")
            os.write(1, b"native write on fd 1\\n")

        def reward(self, prompts, image_paths):
            assert not torch.is_grad_enabled()
            sizes = [os.path.getsize(p) for p in image_paths]
            if os.environ.get("FAKE_HPSV3_MODE") == "hang":
                import time
                time.sleep(60)
            hidden = torch.tensor([[float(n)] * 4 for n in sizes], dtype=torch.bfloat16)
            with torch.autocast(device_type="cuda", dtype=torch.float32, enabled=False):
                out = self.model.rm_head(hidden)
            if os.environ.get("FAKE_HPSV3_MODE") == "nan":
                out[0, 0] = math.nan
            return out
    """
)


def _fake_probe_python(tmp_path, mode: str = "") -> str:
    fake = tmp_path / "hpsv3"
    fake.mkdir()
    (fake / "__init__.py").write_text(FAKE_HPSV3)
    python = tmp_path / "python"
    # The real probe Python has hpsv3 installed; this one finds the fake through PYTHONPATH.
    python.write_text(
        f'#!/bin/sh\nshift\nFAKE_HPSV3_MODE={mode} PYTHONPATH={tmp_path} exec {sys.executable} "$@"\n'
    )
    python.chmod(0o755)
    return str(python)


def test_hpsv3_probe_scores_a_bf16_model_with_a_float32_head_on_cpu(tmp_path):
    from recipes.rl_quickstart.paint_with_code import probe as probe_module

    probe = probe_module.HPSv3Probe(python=_fake_probe_python(tmp_path))
    try:
        # mu = 4 * 0.25 * size, computed in float32 as autocast does on CUDA; the stdout and
        # fd 1 writes while loading did not reach the protocol stream.
        assert probe.score_many([b"abc", b"de"]) == [3.0, 2.0]
        assert probe(b"x") == 1.0
    finally:
        probe.close()


def test_without_the_dtype_hook_the_head_refuses_bf16(tmp_path):
    torch = pytest.importorskip("torch")
    head = torch.nn.Linear(4, 2)
    with pytest.raises(RuntimeError, match="dtype"):
        head(torch.ones(1, 4, dtype=torch.bfloat16))
    sys.path.insert(0, str(paint.RENDER_SCRIPT.parent))
    try:
        import probe_server
    finally:
        sys.path.pop(0)

    class Inferencer:
        model = torch.nn.Module()

    Inferencer.model.rm_head = head
    probe_server.match_head_dtype(Inferencer)
    assert head(torch.ones(1, 4, dtype=torch.bfloat16)).dtype == torch.float32


def test_hpsv3_probe_non_finite_mu_is_a_dropped_sample(tmp_path):
    from recipes.rl_quickstart.paint_with_code import probe as probe_module

    probe = probe_module.HPSv3Probe(python=_fake_probe_python(tmp_path, "nan"))
    try:
        assert probe.score_many([b"abc", b"de"]) == [None, 2.0]
    finally:
        probe.close()


def test_hpsv3_probe_that_does_not_answer_is_a_dropped_sample(tmp_path):
    from recipes.rl_quickstart.paint_with_code import probe as probe_module

    probe = probe_module.HPSv3Probe(python=_fake_probe_python(tmp_path, "hang"), image_timeout=1.0)
    try:
        assert probe.score_many([b"abc"]) == [None]
    finally:
        probe.close()


def test_hpsv3_probe_down_returns_none(tmp_path):
    from recipes.rl_quickstart.paint_with_code import probe as probe_module

    probe = probe_module.HPSv3Probe(python=str(tmp_path / "missing-python"))
    assert probe.score_many([b"a", b"b"]) == [None, None]


def test_reference_pool_drops_cc_by_sa_and_draws_two_love_two_okay():
    from recipes.rl_quickstart.paint_with_code.references import ReferencePool

    rows = [
        {"tier": "love", "image": b"L1", "reference_photo_licence": "cc-by"},
        {"tier": "love", "image": b"L2", "reference_photo_licence": "cc-by"},
        {"tier": "love", "image": b"L3", "reference_photo_licence": "cc-by-sa"},
        {"tier": "okay", "image": b"O1", "reference_photo_licence": "cc0"},
        {"tier": "okay", "image": b"O2", "reference_photo_licence": "cc-by"},
        {"tier": "bad", "image": b"B1", "reference_photo_licence": "cc-by"},
    ]
    pool = ReferencePool(rows, seed=0)
    assert pool.pools() == {"love": [b"L1", b"L2"], "okay": [b"O1", b"O2"]}
    picked = pool()
    assert sorted(picked[:2]) == [b"L1", b"L2"] and sorted(picked[2:]) == [b"O1", b"O2"]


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
        self.sync_formats: list[str | None] = []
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
        self.sync_formats.append(kwargs.get("weight_format"))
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

    long = _fenced(CODE + "\n" + "// pad\n" * 400)
    # Per group of 4: a short sketch, a long one, no sketch, and one whose probe is down.
    client = _FakeClient([VALID, long, "no code here", _fenced(CODE + "\n// probe down")])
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

    renders = {}

    def renderer(code):
        renders[code] = renders.get(code, 0) + 1
        return PAINTED, {"render": "ok"}

    def probe(png):
        return 0.0

    class _Task(paint.PaintTask):
        def score_many(self, responses):
            scored = super().score_many(responses)
            return [(None, {"infra": "hpsv3"}) if "probe down" in r else s for r, s in zip(responses, scored)]

    task = _Task(renderer=renderer, probe=probe)
    config = train.Config(max_steps=3, problems_per_batch=2, group_size=4, log_path=str(tmp_path))
    train.run(config, task)

    assert client.calls.count("generate") == 3
    assert client.calls.count("forward_backward") == 3
    assert client.calls.count("step") == 3
    assert client.sync_formats == ["lora"] * 3
    context = client.batches[0]["context"]
    assert "advantages" in context and "loss_mask" in context
    # 2 groups x 3 kept samples per step: the dropped sample is not trained on.
    assert context["advantages"].shape[0] == 6
    processing = client.batches[0]["processing"]
    assert processing["loss_fn"] == "grpo"
    assert [step for step, _ in ml_logger.rows] == [0, 1, 2]
    assert ml_logger.rows[0][1]["rollouts/dropped"] == 2


def test_loop_builds_the_catalog_inkling_lora_job():
    pytest.importorskip("chz")
    from recipes.rl_quickstart.paint_with_code import train

    config = train.Config(config="unused")
    body = train.job_body(config)
    subs = {sub["job_type"]: sub for sub in body["sub_job_configs"]}
    assert subs["training"]["model_name"] == "thinkingmachines/Inkling-2-Small-MXFP8"
    assert subs["training"]["training_config"]["n_gpus"] == 32
    assert subs["sampling"]["inference_config"]["n_gpus"] == 8
    assert subs["training"]["training_config"]["peft_config"]["r"] > 0
    assert (config.problems_per_batch, config.group_size) == (8, 8)


def test_preflight_fails_fast_without_a_renderer_or_a_probe(monkeypatch):
    pytest.importorskip("chz")
    from recipes.rl_quickstart.paint_with_code import train

    monkeypatch.setattr(train, "render_sketch", lambda code: (None, {"render": "unavailable"}))
    with pytest.raises(SystemExit, match="renderer"):
        train.preflight(lambda png: 0.0)
    monkeypatch.setattr(train, "render_sketch", lambda code: (PAINTED, {"render": "ok"}))
    with pytest.raises(SystemExit, match="PAINT_PROBE_PYTHON"):
        train.preflight(lambda png: None)
    train.preflight(lambda png: 0.0)


def test_train_cycles_the_prompts_up_to_max_steps():
    from recipes.rl_quickstart.paint_with_code import train

    problems = [(prompt, None) for prompt in paint.train_prompts()]
    batches = train.train_batches(problems, 8, 100)
    assert len(batches) == 100 and all(len(batch) == 8 for batch in batches)
    flat = [problem for batch in batches for problem in batch]
    assert flat[:224] == problems and flat[224:448] == problems
    assert len(train.train_batches(problems, 8, None)) == 28
    assert train.train_batches(problems, 8, 2) == [problems[:8], problems[8:16]]


def test_readme_installs_matplotlib_and_tensorboard_in_the_probe_python():
    readme = (paint.RENDER_SCRIPT.parent / "README.md").read_text()
    install = [line for line in readme.splitlines() if "pip install hpsv3==1.0.0" in line]
    assert install and all(word in install[0] for word in ("matplotlib", "tensorboard"))
