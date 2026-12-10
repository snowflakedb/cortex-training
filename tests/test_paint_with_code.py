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
    watchdog = tmp_path / "watchdog"
    _fake_render_home(
        tmp_path, monkeypatch, f'printf "$PAINT_RENDER_WATCHDOG_MS" > {watchdog}; printf PNGB64:{_b64(PAINTED)}\n'
    )
    assert paint.render_sketch("x", timeout=180) == (PAINTED, {"render": "ok"})
    assert int(watchdog.read_text()) == 170_000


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


# Full-canvas noise from the seeded Math.random: a PNG of about 1 MB, far over a 64 KB pipe.
NOISE = textwrap.dedent(
    """\
    function setup() {
      createCanvas(600, 600, WEBGL);
      noLoop();
    }

    function draw() {
      const g = createGraphics(600, 600);
      g.pixelDensity(1);
      g.loadPixels();
      for (let i = 0; i < g.pixels.length; i += 4) {
        g.pixels[i] = Math.floor(Math.random() * 256);
        g.pixels[i + 1] = Math.floor(Math.random() * 256);
        g.pixels[i + 2] = Math.floor(Math.random() * 256);
        g.pixels[i + 3] = 255;
      }
      g.updatePixels();
      image(g, -width / 2, -height / 2, width, height);
    }"""
)


@pytest.mark.skipif(
    paint.render_modules() is None or paint.find_chromium() is None or paint.find_node() is None,
    reason="needs node, chromium and the render packages",
)
def test_real_render_of_a_png_over_64_kb_is_intact():
    png, meta = paint.render_sketch(NOISE)
    assert meta == {"render": "ok"}
    assert len(png) > 4 * 65536
    image = Image.open(io.BytesIO(png))
    image.load()
    assert image.size == (600, 600)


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


def _b64(data: bytes) -> str:
    import base64

    return base64.b64encode(data).decode()


def test_render_reads_the_png_line(monkeypatch, tmp_path):
    _fake_render_home(tmp_path, monkeypatch, f"printf PNGB64:{_b64(PAINTED)}\n")
    assert paint.render_sketch("x") == (PAINTED, {"render": "ok"})


@pytest.mark.parametrize(
    "reply",
    [
        "PNGB64:" + _b64(PAINTED)[:-1],  # cut: one more than a multiple of 4
        "PNGB64:" + _b64(PAINTED)[: len(_b64(PAINTED)) // 8 * 4],  # cut on a base64 boundary
        "PNGB64:" + _b64(PAINTED)[:-8] + "!!!!" + _b64(PAINTED)[-4:],  # not base64
        "PNGB64:aGVsbG8=",  # not a PNG
        "PNGB64:",  # empty
        "no png line",
    ],
)
def test_render_reply_that_is_not_a_whole_png_is_unavailable(monkeypatch, tmp_path, reply):
    _fake_render_home(tmp_path, monkeypatch, f"printf '%s' '{reply}'\n")
    png, meta = paint.render_sketch("x")
    assert png is None and meta["render"] == "unavailable" and meta["stderr"]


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


# ─── Beyond the published recipe ──────────────────────────────────────────────


def _subject_of(prompt: str) -> str:
    return next(
        subject for subject, _ in paint.SUBJECTS if f" {subject} in watercolour" in prompt
    )


def test_published_prompts_and_answers_are_the_default():
    task_ = _task(probe=lambda png: 0.0)
    assert (task_.prompt_set, task_.probe_shaping, task_.color_weight) == ("published", "sigmoid", 0.0)
    problems = task_.load()
    assert problems.train == [(prompt, None) for prompt in paint.train_prompts()]
    assert problems.test == [(prompt, None) for prompt in paint.eval_prompts()]
    assert paint.train_prompts("published") == paint.train_prompts()

    class Tokenizer:
        def apply_chat_template(self, messages, **kwargs):
            assert messages[0]["content"] == paint.SYSTEM_PROMPT
            return [1]

    task_.build_prompt("x", Tokenizer())


def test_default_reward_and_shaping_are_unchanged():
    for length, mu, wins in [(0.0, -3.0, 0.0), (0.4, 8.5, 0.0), (1.0, 2.0, 0.75)]:
        old = round(0.05 + 0.05 * length + 0.30 / (1 + math.exp(-mu / 4)) + 0.60 * wins, 4)
        assert paint.combine_reward(length, mu, wins) == old
    task_ = _task(probe=lambda png: 4.0)
    scored = task_.score_many([VALID, "no code here"])
    assert task_.shape_group(scored) is scored
    assert scored[0][0] == _expected(4.0, 0.0) and "colour" not in scored[0][1] and "_terms" not in scored[0][1]


def test_varied_subjects_are_broad_and_the_held_out_split_is_by_subject():
    categories = {category for _, category in paint.SUBJECTS}
    assert len(paint.SUBJECTS) >= 40 and categories == {"flower", "animal", "still life", "landscape", "building"}
    train_subjects, held_out = paint.split_subjects()
    assert paint.split_subjects() == (train_subjects, held_out)  # seeded, deterministic
    assert set(train_subjects) | set(held_out) == {subject for subject, _ in paint.SUBJECTS}
    assert 0.15 <= len(held_out) / len(paint.SUBJECTS) <= 0.25
    by_category = dict(paint.SUBJECTS)
    assert {by_category[subject] for subject in held_out} == categories
    train = paint.train_prompts("varied")
    test = paint.eval_prompts("varied")
    assert len(train) == paint.N_TRAIN and train == paint.train_prompts("varied")
    assert test == paint.eval_prompts("varied")
    train_seen = {_subject_of(prompt) for prompt in train}
    eval_seen = {_subject_of(prompt) for prompt in test}
    assert eval_seen == set(held_out)
    assert not train_seen & eval_seen
    assert train_seen <= set(train_subjects)


def test_varied_prompts_frame_each_subject_for_its_category():
    rose = paint.varied_prompt("rose", "crimson")
    fox = paint.varied_prompt("red fox", "amber")
    assert "one bloom" in rose and "stem and leaves" in rose
    assert "bloom" not in fox and "stem" not in fox and "animal" in fox
    for prompt in paint.train_prompts("varied") + paint.eval_prompts("varied"):
        assert paint.prompt_palette(prompt) in paint.PALETTES
    varied_system = paint.VARIED_SYSTEM_PROMPT.lower()
    for part in ("flower", "petal", "bloom", "stem", "leaf", "leaves", "lobe", "species"):
        assert part not in varied_system, part
    # The same p5.brush technique guidance as the published system prompt.
    for line in ("Use exactly this skeleton:", "These ten brush methods exist.", "brush.fillBleed between 0.2 and 0.3"):
        assert line in paint.SYSTEM_PROMPT and line in paint.VARIED_SYSTEM_PROMPT
    assert all(method in paint.VARIED_SYSTEM_PROMPT for method in paint.BRUSH_METHODS)

    class Tokenizer:
        def apply_chat_template(self, messages, **kwargs):
            assert messages[0]["content"] == paint.VARIED_SYSTEM_PROMPT
            return [1]

    _task(probe=lambda png: 0.0, prompt_set="varied").build_prompt(fox, Tokenizer())
    with pytest.raises(ValueError):
        paint.train_prompts("other")


def test_group_ranks_scale_to_unit_interval_with_average_ties():
    assert paint.group_ranks([5.0]) == [0.5]
    assert paint.group_ranks([1.0, 3.0, 2.0]) == [0.0, 1.0, 0.5]
    assert paint.group_ranks([2.0, 1.0, 2.0, 4.0]) == [0.5, 0.0, 0.5, 1.0]
    assert paint.group_ranks([7.0, 7.0]) == [0.5, 0.5]


def test_group_rank_replaces_the_probe_term_over_kept_samples():
    mus = iter([9.0, 8.5, 9.5])
    task_ = _task(probe=lambda png: next(mus), probe_shaping="group_rank")
    scored = [_score(task_) for _ in range(3)] + [(0.0, {"gate": "no valid sketch"}), (None, {"infra": "render"})]
    shaped = task_.shape_group(scored)
    length = paint.length_score(CODE)
    for (reward, meta), rank in zip(shaped[:3], [0.5, 0.0, 1.0]):
        assert meta["probe"] == rank
        assert reward == round(0.05 + 0.05 * length + 0.30 * rank, 4)
    assert shaped[3:] == scored[3:]
    alone = task_.shape_group([scored[0]])
    assert alone[0][0] == round(0.05 + 0.05 * length + 0.30 * 0.5, 4)


def test_colour_score_prefers_the_named_palette():
    image = Image.new("RGB", (100, 100), (240, 235, 225))
    image.paste((200, 30, 40), (20, 20, 80, 80))
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    red = buffer.getvalue()
    crimson, indigo = paint.colour_score(red, "crimson"), paint.colour_score(red, "indigo")
    assert 0.0 <= indigo < crimson <= 1.0
    assert paint.colour_score(BLANK, "crimson") == 0.0


def test_colour_term_adds_to_the_reward_with_the_prompts_palette():
    task_ = _task(probe=lambda png: 4.0, color_weight=0.2)
    problems = task_.load()
    assert all(answer == paint.prompt_palette(prompt) for prompt, answer in problems.train)
    reward, meta = task_.score_response(VALID, "indigo", result={}, max_tokens=None)
    colour = paint.colour_score(PAINTED, "indigo")  # PAINTED is a blue square
    assert meta["colour"] == round(colour, 3) and colour > paint.colour_score(PAINTED, "butter")
    length = paint.length_score(CODE)
    assert reward == round(0.05 + 0.05 * length + 0.30 / (1 + math.exp(-1.0)) + 0.2 * colour, 4)
    assert task_.score_many([VALID], answers=["indigo"])[0] == (reward, meta)


def _run_loop(monkeypatch, tmp_path, task_, texts, **config_kwargs):
    from recipes.rl_quickstart.paint_with_code import train

    client = _FakeClient(texts)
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
    config = train.Config(problems_per_batch=2, group_size=4, log_path=str(tmp_path), **config_kwargs)
    train.run(config, task_)
    return client, ml_logger


def test_loop_defaults_keep_todays_advantages_and_metrics(monkeypatch, tmp_path):
    pytest.importorskip("chz")
    long = _fenced(CODE + "\n" + "// pad\n" * 400)
    task_ = _task(probe=lambda png: 1.0)
    client, ml_logger = _run_loop(monkeypatch, tmp_path, task_, [VALID, long, "no code here", VALID], max_steps=2)
    rewards = [_expected(1.0, 0.0), _score(task_, long)[0], 0.0, _expected(1.0, 0.0)]
    want = paint.group_advantages(rewards) * 2
    context = client.batches[0]["context"]
    got = [float(row[mask > 0][0]) for row, mask in zip(context["advantages"], context["loss_mask"])]
    assert got == pytest.approx(want, rel=1e-6, abs=1e-6)
    assert client.calls.count("generate") == 2
    for _, row in ml_logger.rows:
        assert not any(name.startswith(("eval/", "groups/")) for name in row)


def test_loop_drops_low_std_groups_and_counts_them(monkeypatch, tmp_path):
    pytest.importorskip("chz")
    long = _fenced(CODE + "\n" + "// pad\n" * 400)
    # Group 1 alternates a short and a long sketch (reward std about 0.007); group 2 differs only
    # by a slightly longer sketch (std about 0.0006), which is not a constant group.
    near = _fenced(CODE + "\n" + "// pad\n" * 40)
    texts = [VALID, long, VALID, long, VALID, VALID, VALID, near]
    task_ = _task(probe=lambda png: 1.0)
    client, ml_logger = _run_loop(monkeypatch, tmp_path, task_, texts, max_steps=1, min_group_reward_std=0.005)
    assert ml_logger.rows[0][1]["groups/dropped_low_std"] == 1
    assert client.batches[0]["context"]["advantages"].shape[0] == 4
    # Off (0.0): both groups train.
    client, ml_logger = _run_loop(monkeypatch, tmp_path, _task(probe=lambda png: 1.0), texts, max_steps=1)
    assert client.batches[0]["context"]["advantages"].shape[0] == 8


def test_loop_logs_held_out_eval_every_n_steps(monkeypatch, tmp_path):
    pytest.importorskip("chz")
    task_ = _task(probe=lambda png: 2.0, prompt_set="varied")
    client, ml_logger = _run_loop(
        monkeypatch, tmp_path, task_, [VALID, "no code here"], max_steps=4, eval_every=2
    )
    # 4 training batches plus 2 evals, and the evals do not train.
    assert client.calls.count("generate") == 6 and client.calls.count("forward_backward") == 4
    has_eval = [step for step, row in ml_logger.rows if "eval/reward_mean" in row]
    assert has_eval == [1, 3]
    row = ml_logger.rows[1][1]
    assert row["eval/gate_pass"] == 0.5
    assert row["eval/mu_mean"] == 2.0
    assert row["eval/reward_mean"] == pytest.approx((_expected(2.0, 0.0) + 0.0) / 2)


def test_eval_judge_usage_is_logged_apart_from_the_steps(monkeypatch, tmp_path):
    pytest.importorskip("chz")

    class Judge:
        calls = 0

        def __call__(self, a, b):
            Judge.calls += 1
            return "A"

        def take_usage(self):
            calls, Judge.calls = Judge.calls, 0
            return {"calls": calls}

    task_ = _task(probe=lambda png: 2.0, judge=Judge(), references=lambda: [b"r"])
    _, ml_logger = _run_loop(monkeypatch, tmp_path, task_, [VALID], max_steps=2, eval_every=1)
    # Each training step: 2 prompts x 4 samples x 1 reference x 2 orders; each eval: 8 prompts x 2.
    for _, row in ml_logger.rows:
        assert row["judge/calls"] == 16.0
        assert row["eval/judge/calls"] == 2.0 * len(paint.eval_prompts())
