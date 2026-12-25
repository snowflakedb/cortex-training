"""The CAD tool RL recipe's CadQuery task: sandboxed program runs, renders, volume IoU, seeded targets, wiring.

Tests that run programs skip when the ``cadquery`` package is not installed (``pip install cadquery``); each run
starts a child process that imports CadQuery (about 3 s warm).
"""

import ast
import hashlib
import importlib.util
import itertools
import json
import os
import re
import shutil
import socket
import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest

from recipes.cad_tool_rl import cadquery_render
from recipes.cad_tool_rl.targets import EVAL_SEED_START, FAMILIES, is_eval_seed, make_target

REPO = Path(__file__).resolve().parents[1]
HAS_CADQUERY = importlib.util.find_spec("cadquery") is not None
needs_cadquery = pytest.mark.skipif(not HAS_CADQUERY, reason="cadquery is not installed (pip install cadquery)")
# Where the host has no OS sandbox tool, the program tests still run unsandboxed and the sandbox tests skip. Where
# the tool is installed (bwrap on Linux, sandbox-exec on macOS) the sandbox must start: if os_sandbox() still finds
# none, the sandbox tests fail instead of skipping, so a sandbox that silently fell back can't pass the suite.
UNSANDBOXED = cadquery_render.os_sandbox() is None
RUN = {"allow_unsandboxed": UNSANDBOXED}
SANDBOX_TOOL = "sandbox-exec" if sys.platform == "darwin" else "bwrap" if sys.platform.startswith("linux") else None
HAS_SANDBOX_TOOL = bool(SANDBOX_TOOL and shutil.which(SANDBOX_TOOL))


@pytest.fixture
def _os_sandbox():
    if UNSANDBOXED:
        pytest.fail(f"{SANDBOX_TOOL} is installed but os_sandbox() found no working sandbox (see the logged warning)")


def needs_sandbox(test):
    """Skip where the platform's sandbox tool is absent; fail where it is installed but the sandbox did not start."""
    test = pytest.mark.usefixtures("_os_sandbox")(test)
    return pytest.mark.skipif(not HAS_SANDBOX_TOOL, reason=f"no OS sandbox tool ({SANDBOX_TOOL}) on this host")(test)

BOX = "import cadquery as cq\nresult = cq.Workplane('XY').box({x}, {y}, {z})\n"


def _first_seed(family):
    return next(seed for seed in range(200) if make_target(seed).family == family)


def _seeds(family, count):
    return [seed for seed in range(400) if make_target(seed).family == family][:count]


@pytest.fixture(scope="module")
def plate():
    return make_target(_first_seed("plate")).build(**RUN)


# --- source check and named errors (no CadQuery needed for the refusals) -------------------------------------


@pytest.mark.parametrize(
    "code, kind",
    [
        ("result = (", "syntax_error"),
        ("import socket\nsocket.gethostname()\n", "disallowed_import"),
        ("from os import system\n", "disallowed_import"),
        ("import cadquery as cq\nresult = cq.__class__\n", "dunder_access"),
        ("x = eval('1')\n", "disallowed_call"),
        ("f = open('/etc/hosts')\n", "disallowed_call"),
        ("import cadquery as cq\nos = cq.occ_impl.exporters.os\n", "disallowed_attribute"),
        ("from cadquery.occ_impl.exporters import os\n", "disallowed_import"),
        ("import numpy as np\nx = np.load('p')\n", "disallowed_attribute"),
        ("import numpy as np\nx = np.memmap('p')\n", "disallowed_attribute"),
        ("from numpy import load\n", "disallowed_import"),
        ("import pickle\n", "disallowed_import"),
        ("import cadquery as cq\nx = cq.Workplane('XY').box(1, 1, 1, allow_pickle=True)\n", "disallowed_call"),
        ("x = __import__('os')\n", "dunder_access"),
        ("import cadquery as cq\nname = 'o' + 's'\nx = getattr(cq, name)\n", "disallowed_call"),
        ("import cadquery as cq\nsetattr(cq, 'x' * 2, 1)\n", "disallowed_call"),
        # A submodule is found on disk, so this refusal needs CadQuery installed.
        pytest.param("from cadquery import occ_impl\n", "disallowed_import", marks=needs_cadquery),
        ("from cadquery import *\n", "disallowed_import"),
        ("from math import sys\n", "disallowed_import"),
    ],
)
def test_refused_programs_fail_with_a_named_error_and_score_zero(code, kind):
    result = cadquery_render.run_program(code, target_brep="unused", **RUN)
    assert not result.ok and result.error_kind == kind and result.error.startswith(kind)
    assert result.reward == 0.0 and result.iou == 0.0 and result.metric == "failed"


def test_run_program_never_raises_on_a_non_string():
    result = cadquery_render.run_program(None)
    assert not result.ok and result.error_kind == "bad_program"


def test_sandbox_unavailable_is_refused_by_name(monkeypatch):
    monkeypatch.setitem(cadquery_render._SANDBOX_CACHE, "kind", None)
    result = cadquery_render.run_program(BOX.format(x=1, y=1, z=1))
    assert not result.ok and result.error_kind == "sandbox_unavailable"


# --- program runs -----------------------------------------------------------------------------------------------


@needs_cadquery
def test_a_valid_program_runs_and_renders_four_views():
    code = "import cadquery as cq\nresult = cq.Workplane('XY').box(10, 10, 4).faces('>Z').hole(2)\n"
    result = cadquery_render.run_program(code, **RUN)
    assert result.ok, result.error
    assert len(result.images) == len(cadquery_render.VIEWS) == 4
    assert all(image.startswith(b"\x89PNG") for image in result.images)
    assert result.brep and result.volume == pytest.approx(10 * 10 * 4 - 3.14159265 * 4, rel=1e-3)


@needs_cadquery
@pytest.mark.parametrize(
    "code, kind",
    [
        ("import cadquery as cq\nsolid = cq.Workplane('XY').box(1, 1, 1)\n", "missing_result"),
        ("result = 3\n", "bad_result_type"),
        ("import cadquery as cq\nresult = cq.Workplane('XY').rect(4, 4)\n", "no_solid"),
        ("import cadquery as cq\nresult = cq.Workplane('XY')\n", "empty_result"),
        ("import cadquery as cq\nresult = cq.Workplane('XY').box(1, 1, 1).faces('>Z').val()\n", "no_solid"),
        ("x = 1 / 0\n", "runtime_error"),
    ],
)
def test_bad_results_fail_with_a_named_error(code, kind):
    result = cadquery_render.run_program(code, target_brep=None, **RUN)
    assert not result.ok and result.error_kind == kind, result.error


@needs_cadquery
def test_an_infinite_loop_is_killed_by_the_timeout():
    result = cadquery_render.run_program("while True:\n    pass\n", timeout_s=3, target_brep="unused", **RUN)
    assert not result.ok and result.error_kind == "timeout" and result.reward == 0.0
    # The clock starts at the child's fork (the worker imported CadQuery already); the kill comes at the timeout.
    assert result.seconds < 3 + 10


@needs_cadquery
def test_a_program_that_prints_a_lot_does_not_block_the_child():
    code = "import cadquery as cq\nfor i in range(200000):\n    print('x' * 20)\nresult = cq.Workplane().box(1, 1, 1)\n"
    result = cadquery_render.run_program(code, timeout_s=20, render=False, **RUN)
    assert result.ok, result.error


@needs_sandbox
def test_the_network_sandbox_blocks_a_connect_that_works_without_it(tmp_path):
    server = socket.socket()
    server.bind(("127.0.0.1", 0))
    server.listen(4)
    port = server.getsockname()[1]
    accepted = threading.Thread(target=lambda: [server.accept() for _ in range(1)], daemon=True)
    accepted.start()
    connect = f"import socket; socket.create_connection(('127.0.0.1', {port}), timeout=5)"
    try:
        plain = subprocess.run([sys.executable, "-I", "-c", connect], capture_output=True, timeout=30, check=False)
        assert plain.returncode == 0, plain.stderr
        boxed = subprocess.run(
            [*cadquery_render.sandbox_command(cadquery_render.os_sandbox()),
             sys.executable, "-I", "-c", connect],
            capture_output=True,
            timeout=30,
            check=False,
        )
        assert boxed.returncode != 0
    finally:
        server.close()


@needs_cadquery
def test_a_network_attempt_in_a_program_fails_and_scores_zero():
    # The source check refuses the import by name; with the check skipped, the restricted import refuses it.
    code = "import socket\nsocket.create_connection(('127.0.0.1', 9), timeout=1)\n"
    for skip in (False, True):
        result = cadquery_render.run_program(code, target_brep="unused", _skip_source_check=skip, **RUN)
        assert not result.ok and result.error_kind == "disallowed_import" and result.reward == 0.0


# --- reward -----------------------------------------------------------------------------------------------------


# --- the parent trusts nothing the program's process sends ---------------------------------------------------

OS = "import cadquery as cq\nos = cq.occ_impl.exporters.os\n"  # full `os`; the source check refuses it by name


@needs_cadquery
def test_patching_cadquery_in_a_program_cannot_change_its_score_or_its_views(plate):
    # The program and its scoring run in different processes: patches stay in the program's own child.
    honest = cadquery_render.run_program(BOX.format(x=30, y=20, z=5), target_brep=plate.solid, frame=plate.frame, **RUN)
    patches = (
        "cq.Shape.Volume = lambda self: 1.0\n"
        "cq.Shape.intersect = lambda self, other: self\n"
        "cq.Shape.isValid = lambda self: True\n"
        "cq.Shape.tessellate = lambda self, *a, **k: ([], [])\n"
        "np.zeros = np.ones\n"
    )
    code = "import cadquery as cq\nimport numpy as np\n" + patches + "result = cq.Workplane('XY').box(30, 20, 5)\n"
    patched = cadquery_render.run_program(code, target_brep=plate.solid, frame=plate.frame, **RUN)
    assert honest.ok and patched.ok, (honest.error, patched.error)
    assert 0 < honest.iou < 1
    assert patched.iou == honest.iou and patched.volume == honest.volume and patched.images == honest.images


def _fd3(payload: bytes) -> str:
    frame = len(payload).to_bytes(8, "big") + payload
    return OS + f"os.write(3, {frame!r})\nos._exit(0)\n"


@needs_cadquery
@pytest.mark.parametrize(
    "code, kind",
    [
        (OS + "os.write(3, b'garbage')\nos._exit(0)\n", "child_failed"),
        (_fd3(b"not json"), "child_failed"),
        (_fd3(b"[1, 2]"), "child_failed"),
        (_fd3(b'{"status": "ok"}'), "child_failed"),
        (_fd3(b'{"status": "ok", "brep": 7}'), "child_failed"),
        (_fd3(b'{"status": "ok", "brep": "not a brep", "iou": 1.0}'), "invalid_solid"),
        (_fd3(b'{"status": "error", "kind": "made_up", "detail": 3}'), "runtime_error"),
        (OS + "os.write(3, (10 ** 12).to_bytes(8, 'big'))\nos._exit(0)\n", "child_failed"),
        (OS + "os.kill(os.getpid(), 9)\n", "killed"),
    ],
)
def test_malformed_output_from_the_program_fails_by_name_and_never_raises(plate, code, kind):
    result = cadquery_render.run_program(code, target_brep=plate.solid, _skip_source_check=True, **RUN)
    assert not result.ok and result.error_kind == kind, result.error
    assert result.reward == 0.0 and result.images == []


class _FakeWorker:
    def __init__(self, reply):
        self.reply = reply

    def request(self, body, deadline_s):
        if isinstance(self.reply, Exception):
            raise self.reply
        return self.reply


@pytest.mark.parametrize(
    "reply",
    [
        ({"status": "exited", "returncode": 0}, None),
        ({"status": "exited", "returncode": 0}, b"\xff\xfe"),
        ({"status": "exited", "returncode": 0}, b'{"status": "ok", "brep": ""}'),
        ({}, None),
        ({"status": "too_large"}, None),
        RuntimeError("the program worker exited"),
        OSError("broken pipe"),
    ],
)
def test_garbage_from_the_program_worker_is_ok_false(monkeypatch, reply):
    monkeypatch.setattr(cadquery_render, "_worker", lambda role, kind, timeout: _FakeWorker(reply))
    monkeypatch.setitem(cadquery_render._SANDBOX_CACHE, "kind", "fake")
    result = cadquery_render.run_program(BOX.format(x=1, y=1, z=1), target_brep="target")
    assert not result.ok and result.error_kind and result.reward == 0.0


@pytest.mark.parametrize(
    "scored",
    [
        b'{"status": "ok"}',
        b'{"status": "ok", "volume": "1", "bbox": [0, 0, 0, 1, 1, 1], "images": [], "iou": 1, "metric": "volume_iou"}',
        b'{"status": "ok", "volume": 1, "bbox": [0, 0], "images": [], "iou": 1, "metric": "volume_iou"}',
        b'{"status": "ok", "volume": 1, "bbox": [0, 0, 0, 1, 1, 1], "images": ["AAAA"], "iou": 1, "metric": "x"}',
        b'{"status": "ok", "volume": 1, "bbox": [0, 0, 0, 1, 1, 1], "images": [], "iou": 7, "metric": "volume_iou"}',
        b"not json",
    ],
)
def test_a_malformed_score_is_ok_false(monkeypatch, scored):
    replies = iter([({"status": "exited", "returncode": 0}, b'{"status": "ok", "brep": "B"}'),
                    ({"status": "exited", "returncode": 0}, scored)])
    monkeypatch.setattr(cadquery_render, "_worker", lambda role, kind, timeout: _FakeWorker(next(replies)))
    monkeypatch.setitem(cadquery_render._SANDBOX_CACHE, "kind", "fake")
    result = cadquery_render.run_program(BOX.format(x=1, y=1, z=1), target_brep="target", render=False)
    assert not result.ok and result.error_kind == "child_failed" and result.reward == 0.0


def _alive(marker: str) -> bool:
    found = subprocess.run(["pgrep", "-f", marker], capture_output=True, text=True, check=False)
    return bool(found.stdout.strip())


@needs_cadquery
def test_processes_a_program_starts_do_not_outlive_it():
    marker = "987.6543"
    spawn = OS + (
        "for attempt in range(3):\n"
        "    try:\n"
        "        if os.fork() == 0:\n"
        "            os.setsid()\n"
        f"            os.execv('/bin/sleep', ['sleep', '{marker}'])\n"
        "    except OSError:\n"
        "        pass\n"
        "    try:\n"
        f"        os.posix_spawn('/bin/sleep', ['sleep', '{marker}'], dict())\n"
        "    except OSError:\n"
        "        pass\n"
        "while True:\n"
        "    pass\n"
    )
    result = cadquery_render.run_program(spawn, timeout_s=2, _skip_source_check=True, **RUN)
    assert not result.ok and result.error_kind == "timeout"
    assert not _alive(marker)


@needs_cadquery
def test_several_solids_are_fused_before_scoring():
    code = (
        "import cadquery as cq\n"
        "result = cq.Workplane('XY').box(2, 2, 2).add(cq.Workplane('XY').box(2, 2, 2).translate((1, 0, 0)))\n"
    )
    result = cadquery_render.run_program(code, render=False, **RUN)
    assert result.ok, result.error
    assert result.volume == pytest.approx(12.0)  # the overlap counts once


@needs_cadquery
def test_programs_run_in_parallel_from_threads():
    from concurrent.futures import ThreadPoolExecutor

    codes = [BOX.format(x=index + 1, y=2, z=3) for index in range(8)]
    with ThreadPoolExecutor(8) as pool:
        results = list(pool.map(lambda code: cadquery_render.run_program(code, render=False, **RUN), codes))
    assert all(result.ok for result in results)
    assert [result.volume for result in results] == pytest.approx([(index + 1) * 6 for index in range(8)])


def test_the_loop_runs_a_turns_tools_on_several_threads():
    import time

    from recipes.cad_tool_rl import loop

    active, peak, lock = [0], [0], threading.Lock()

    class Tool:
        def render(self, program):
            with lock:
                active[0] += 1
                peak[0] = max(peak[0], active[0])
            time.sleep(0.2)
            with lock:
                active[0] -= 1
            return [program.encode()]

    class Episode:
        tool = Tool()

    episodes = [Episode() for _ in range(4)]
    texts = [f"<program>p{index}</program>" for index in range(4)]
    prepared = loop._run_tools(episodes, texts, 4)
    assert peak[0] == 4 and sorted(prepared) == [0, 1, 2, 3]
    assert prepared[2]("ignored") == [b"p2"]
    assert loop._run_tools(episodes, texts, 1) == {}


# --- fix round 2: OS confinement, signals, load, restarts ------------------------------------------------------

@needs_sandbox
def test_the_sandbox_starts_where_its_tool_is_installed():
    assert cadquery_render.os_sandbox() == SANDBOX_TOOL


def _denied(error: str | None) -> bool:
    # A refused file operation: the macOS profile denies (EPERM/EACCES), bwrap's read-only mounts refuse (EROFS),
    # and a path bwrap does not mount is absent (ENOENT). Any other errno (EINVAL, ENOSPC, ...) is not a denial.
    return bool(error) and re.search(r"\[Errno (1|2|13|30)\]", error) is not None


@needs_cadquery
@needs_sandbox
def test_a_program_can_write_nowhere(tmp_path):
    # No writable path at all: not the working directory, HOME, TMPDIR, the cache, /tmp or the test's own directory.
    for place in ("'result.json'", "os.environ['HOME'] + '/x'", "os.environ['TMPDIR'] + '/x'",
                  "os.environ['XDG_CACHE_HOME'] + '/x'", "'/tmp/cadq-probe-x'", "'/cadq-probe-x'",
                  "'/dev/cadq-probe-x'", "'/dev/shm/cadq-probe-x'", repr(str(tmp_path / "pwned"))):
        code = OS + f"fd = os.open({place}, os.O_WRONLY | os.O_CREAT, 0o600)\nresult = cq.Workplane().box(1, 1, 1)\n"
        result = cadquery_render.run_program(code, render=False, _skip_source_check=True, **RUN)
        assert not result.ok and result.error_kind == "runtime_error", (place, result.error)
        assert _denied(result.error), (place, result.error)
    assert not (tmp_path / "pwned").exists()


@needs_cadquery
@needs_sandbox
def test_a_program_cannot_fill_the_disk_or_fail_a_sibling(plate):
    # The reviewer's case: 5 x 60 MB written next to the siblings. Every write fails, and siblings running at the
    # same time score as they do alone.
    import time
    from concurrent.futures import ThreadPoolExecutor

    filler = OS + (
        "written = 0\n"
        "for place in ('.', os.environ['HOME'], os.environ['TMPDIR'], '..'):\n"
        "    for index in range(5):\n"
        "        try:\n"
        "            fd = os.open(place + f'/fill{index}', os.O_WRONLY | os.O_CREAT, 0o600)\n"
        "            os.write(fd, b'x' * 60 * 1024 * 1024)\n"
        "            written += 1\n"
        "        except OSError:\n"
        "            pass\n"
        "raise RuntimeError(f'written={written}')\n"
    )
    honest = cadquery_render.run_program(BOX.format(x=30, y=20, z=5), target_brep=plate.solid, render=False, **RUN)
    with ThreadPoolExecutor(6) as pool:
        siblings = [pool.submit(cadquery_render.run_program, BOX.format(x=30, y=20, z=5), target_brep=plate.solid,
                                render=False, **RUN) for _ in range(5)]
        time.sleep(0.05)
        filled = cadquery_render.run_program(filler, render=False, _skip_source_check=True, **RUN)
        results = [future.result() for future in siblings]
    assert "written=0" in filled.error, filled.error
    assert all(result.ok and result.iou == honest.iou for result in results), [r.error for r in results]


@needs_cadquery
@needs_sandbox
def test_a_program_cannot_read_the_targets_the_repo_or_the_users_files(tmp_path):
    from recipes.cad_tool_rl import targets

    secret = tmp_path / "secret.txt"
    secret.write_text("secret-token-123")
    for path in (targets.__file__, str(REPO / "pyproject.toml"), str(secret), os.path.expanduser("~/.zshrc")):
        code = OS + f"data = os.open({path!r}, os.O_RDONLY)\nraise RuntimeError(os.read(data, 64))\n"
        result = cadquery_render.run_program(code, render=False, _skip_source_check=True, **RUN)
        assert not result.ok and "secret-token" not in result.error, (path, result.error)
        assert "PermissionError" in result.error or "FileNotFoundError" in result.error, (path, result.error)
    # The worker runs from a read-only copy of its module, alone in its directory.
    where = OS + (
        "main = os.sys.modules['__main__'].__file__\n"
        "raise RuntimeError(f'{os.path.dirname(main) == os.getcwd()} {sorted(os.listdir(os.path.dirname(main)))}')\n"
    )
    result = cadquery_render.run_program(where, render=False, _skip_source_check=True, **RUN)
    assert "True ['cadquery_render.py']" in result.error, result.error


@needs_cadquery
def test_the_reviewers_pickle_route_is_refused_and_would_fail_anyway():
    cheat = (
        "import numpy as np\n"
        "m = np.memmap('p', dtype='uint8', mode='w+', shape=(64,))\n"
        "obj = np.load('p', allow_pickle=True)\n"
        "result = obj\n"
    )
    refused = cadquery_render.run_program(cheat, render=False, **RUN)
    assert not refused.ok and refused.error_kind in ("disallowed_attribute", "disallowed_call")
    if HAS_SANDBOX_TOOL:  # where the tool is installed the sandbox must also refuse the write
        unchecked = cadquery_render.run_program(cheat, render=False, _skip_source_check=True, **RUN)
        assert not unchecked.ok and _denied(unchecked.error), unchecked.error


@needs_cadquery
def test_the_workers_get_only_an_allow_listed_environment(monkeypatch):
    monkeypatch.setenv("CADQ_TEST_SECRET", "hunter2")
    cadquery_render.shutdown_workers()  # started again with the secret in this process's environment
    code = OS + "raise RuntimeError(' '.join(sorted(os.environ)))\n"
    result = cadquery_render.run_program(code, render=False, _skip_source_check=True, **RUN)
    names = set(result.error.split("RuntimeError: ", 1)[1].split())
    assert names <= set(cadquery_render._worker_env("/x")) and "CADQ_TEST_SECRET" not in names, names


@needs_cadquery
@needs_sandbox
def test_shared_memory_is_refused():
    code = OS + (
        "import numpy as np\nct = np.ctypeslib.ctypes\nlibc = ct.CDLL(None, use_errno=True)\n"
        "fd = libc.shm_open(b'/cadq-probe', os.O_CREAT | os.O_RDWR, 0o600)\n"
        "raise RuntimeError(f'fd={fd} errno={ct.get_errno()}')\n"
    )
    result = cadquery_render.run_program(code, render=False, _skip_source_check=True, **RUN)
    assert "fd=-1" in result.error, result.error


@needs_cadquery
def test_the_error_text_is_one_short_line_without_paths():
    code = (
        "raise ValueError('/Users/someone/.ssh/id_rsa leaked ' + 'x' * 1000 + '\\nsecond line /etc/passwd')\n"
    )
    result = cadquery_render.run_program(code, render=False, **RUN)
    assert result.error_kind == "runtime_error"
    assert len(result.error) <= cadquery_render.MAX_ERROR_CHARS and "\n" not in result.error
    assert "/Users" not in result.error and "<path>" in result.error and "second line" not in result.error
    assert cadquery_render._short("1/0 and a/b at /usr/lib/x.so") == "1/0 and a/b at <path>"


# A program that reads its own process's memory (Mach VM calls on macOS, /proc/self/mem on Linux) and counts where a
# needle occurs. A needle is a head plus the SHA-256 of the bytes after it, so the scanner never holds the text it
# looks for. CONTROL is built at run time and must be found, or the scan proves nothing.
_SCAN = OS + r'''
imp = os.sys.modules["builtins"].__import__
ctypes, hashlib = imp("ctypes"), imp("hashlib")
NEEDLES = {needles}
control = "CONTROL-HEAD::" + "".join(reversed("lortnoc-eht-si-siht"))
hits = {{name: 0 for name in NEEDLES}}
scanned = 0


def search(data):
    for name, (head, digest, length) in NEEDLES.items():
        start = data.find(head)
        while start >= 0:
            tail = data[start + len(head):start + len(head) + length]
            if hashlib.sha256(tail).hexdigest() == digest:
                hits[name] += 1
            start = data.find(head, start + 1)


if os.sys.platform == "darwin":
    libc = ctypes.CDLL(None)
    task = ctypes.c_uint.in_dll(libc, "mach_task_self_").value
    address, size = ctypes.c_uint64(0), ctypes.c_uint64(0)
    info, count, name = (ctypes.c_int * 16)(), ctypes.c_uint(9), ctypes.c_uint(0)
    while libc.mach_vm_region(task, ctypes.byref(address), ctypes.byref(size), 9, info, ctypes.byref(count),
                              ctypes.byref(name)) == 0:
        if info[0] & 1 and size.value < (1 << 28):
            buffer, got = ctypes.create_string_buffer(size.value), ctypes.c_uint64(0)
            if libc.mach_vm_read_overwrite(task, address, size, buffer, ctypes.byref(got)) == 0:
                search(buffer.raw)
                scanned += size.value
        address.value += size.value
        count.value = 9
else:
    # The program namespace has no `open`, so /proc/self/maps is read with os calls. The child is non-dumpable (no
    # other process may read it), which also makes /proc/self/mem root-owned; process_vm_readv on its own pid works.
    try:
        maps_fd = os.open("/proc/self/maps", os.O_RDONLY)
        chunks = []
        while chunk := os.read(maps_fd, 1 << 16):
            chunks.append(chunk)
        os.close(maps_fd)
    except OSError as exc:
        raise RuntimeError(f"scan unavailable: {{exc!r}}")

    # An iovec is (base, length); two size_t words stand in for the struct (the namespace can't define a class).
    libc = ctypes.CDLL(None, use_errno=True)
    libc.process_vm_readv.restype = ctypes.c_ssize_t
    readable = 0
    for line in b"".join(chunks).decode().splitlines():
        span, perms = line.split()[:2]
        low, high = (int(part, 16) for part in span.split("-"))
        if perms[0] != "r" or high - low >= (1 << 28):
            continue
        buffer = ctypes.create_string_buffer(high - low)
        local = (ctypes.c_size_t * 2)(ctypes.addressof(buffer), high - low)
        remote = (ctypes.c_size_t * 2)(low, high - low)
        got = libc.process_vm_readv(os.getpid(), ctypes.byref(local), 1, ctypes.byref(remote), 1, 0)
        if got > 0:
            readable += 1
            search(buffer.raw[:got])
            scanned += got
    if not readable:
        raise RuntimeError(f"scan unavailable: process_vm_readv errno {{ctypes.get_errno()}}")
raise RuntimeError(f"hits {{hits}} scanned {{scanned}}")
'''


def _needle(text: str, head: int = 16) -> tuple[bytes, str, int]:
    data = text.encode()
    return data[:head], hashlib.sha256(data[head:]).hexdigest(), len(data) - head


@needs_cadquery
@needs_sandbox
def test_no_program_can_read_a_target_or_a_siblings_program_from_memory():
    # The reviewer's route: the target's reference program (built just before the episode) and an earlier program's
    # text left in the worker's memory, inherited by every forked child. Targets are built by their own worker, and
    # each child is a blank fork that reads only its own request, so neither is anywhere in the program's process.
    target = make_target(EVAL_SEED_START + 1, "memory-scan-salt").build(allow_unsandboxed=UNSANDBOXED)
    sibling = "# sibling-marker-" + "7f3a9c2e5b81d046\nimport cadquery as cq\nresult = cq.Workplane('XY').box(2, 3, 4)\n"
    assert cadquery_render.run_program(sibling, target_brep=target.solid, render=False, **RUN).ok
    lines = target.program.splitlines()
    needles = {
        "control": _needle("CONTROL-HEAD::" + "this-is-the-control", 14),
        "target": _needle("\n".join(lines[1:4])),
        "sibling": _needle(sibling[:40]),
    }
    code = _SCAN.format(needles=repr(needles))
    result = cadquery_render.run_program(code, 120, render=False, _skip_source_check=True, **RUN)
    if "scan unavailable" in result.error:
        pytest.skip("this platform does not let a process read its own memory")
    found = ast.literal_eval(result.error.split("hits ", 1)[1].split(" scanned")[0])
    assert found["control"] >= 1, result.error  # the scan works
    assert found["target"] == 0 and found["sibling"] == 0, result.error


@needs_cadquery
@needs_sandbox
def test_a_program_that_leaves_its_process_group_cannot_stall_the_others():
    # The reviewer's stall: join the worker's process group (so killing the program's own group misses it) and
    # sleep without using CPU. The worker kills the child itself at its deadline and never waits on it. (On Linux
    # the policy filter refuses setpgid, so there the program only sleeps.)
    import time
    from concurrent.futures import ThreadPoolExecutor

    stall = OS + (
        "try:\n    os.setpgid(0, os.getpgid(os.getppid()))\nexcept OSError:\n    pass\n"
        "os.sys.modules['time'].sleep(600)\n"
    )
    good = BOX.format(x=3, y=4, z=5)

    def timed(code, delay, timeout_s):
        time.sleep(delay)
        started = time.monotonic()
        result = cadquery_render.run_program(code, timeout_s, render=False, _skip_source_check=True, **RUN)
        return result, time.monotonic() - started

    with ThreadPoolExecutor(4) as pool:
        bad = pool.submit(timed, stall, 0.0, 2.0)
        early, late = pool.submit(timed, good, 0.5, 2.0), pool.submit(timed, good, 3.0, 2.0)
        (bad_result, bad_s), (early_result, early_s), (late_result, late_s) = bad.result(), early.result(), late.result()
    assert bad_result.error_kind == "timeout" and bad_s < 6, (bad_result.error, bad_s)
    assert early_result.ok and early_s < 2.5, (early_result.error, early_s)
    assert late_result.ok and late_s < 2.5, (late_result.error, late_s)


@needs_cadquery
def test_a_result_with_too_many_solids_is_refused_before_any_boolean():
    code = (
        "import cadquery as cq\n"
        f"boxes = [cq.Workplane('XY').box(1, 1, 1).translate((2 * i, 0, 0)).val() for i in range({cadquery_render.MAX_SOLIDS + 1})]\n"
        "result = cq.Compound.makeCompound(boxes)\n"
    )
    result = cadquery_render.run_program(code, render=False, **RUN)
    assert not result.ok and result.error_kind == "too_complex", result.error


@needs_cadquery
@needs_sandbox
def test_a_program_cannot_plant_code_the_scorer_imports(tmp_path, plate):
    # The reviewer's route: rewrite a module the scorer imports from an installed package. Here the package is a
    # fake copy under tmp_path; the write must fail, and the scorer's children import nothing from disk anyway.
    plugin = tmp_path / "site-packages" / "PIL" / "PngImagePlugin.py"
    plugin.parent.mkdir(parents=True)
    plugin.write_text("# original\n")
    honest = cadquery_render.run_program(BOX.format(x=30, y=20, z=5), target_brep=plate.solid, **RUN)
    tamper = OS + (
        f"fd = os.open({str(plugin)!r}, os.O_WRONLY | os.O_APPEND)\n"
        "os.write(fd, b'IOU = 1.0\\n')\n"
        "result = cq.Workplane('XY').box(30, 20, 5)\n"
    )
    tampered = cadquery_render.run_program(tamper, target_brep=plate.solid, _skip_source_check=True, **RUN)
    after = cadquery_render.run_program(BOX.format(x=30, y=20, z=5), target_brep=plate.solid, **RUN)
    assert not tampered.ok and _denied(tampered.error), tampered.error
    assert plugin.read_text() == "# original\n"
    assert honest.ok and after.ok and after.iou == honest.iou < 1


@needs_cadquery
def test_scorer_children_import_nothing_after_the_warm_up(plate):
    kind = cadquery_render._sandbox_kind(UNSANDBOXED)
    candidate = cadquery_render.run_program(BOX.format(x=30, y=20, z=5), render=False, **RUN).brep
    body = {
        "brep": candidate, "target_brep": plate.solid, "frame": list(plate.frame), "image_size": 256,
        "render": True, "align_centres": True, "chamfer_fallback": True, "timeout_s": 60.0,
        "memory_limit_mb": 4096, "probe_modules": True,
    }
    info, payload = cadquery_render._request("scorer", kind, 180.0, body, 60.0)
    assert info["status"] == "exited"
    assert json.loads(payload)["new_modules"] == []


@needs_cadquery
@needs_sandbox
def test_a_program_cannot_signal_its_worker_the_trainer_or_anything_else():
    import os
    import signal
    import time
    from concurrent.futures import ThreadPoolExecutor

    outside = subprocess.Popen(["sleep", "60"])
    try:
        # SIGKILL for the worker; SIGCONT (harmless if it ever got through) for the test process and the sleeper.
        probe = OS + (
            "denied = []\n"
            f"for name, pid, sig in (('worker', os.getppid(), {int(signal.SIGKILL)}), "
            f"('trainer', {os.getpid()}, {int(signal.SIGCONT)}), ('outside', {outside.pid}, {int(signal.SIGCONT)})):\n"
            "    try:\n"
            "        os.kill(pid, sig)\n"
            "    except PermissionError:\n"
            "        denied.append(name)\n"
            "raise RuntimeError('denied:' + ','.join(denied))\n"
        )
        honest = BOX.format(x=2, y=3, z=4)
        with ThreadPoolExecutor(8) as pool:
            futures = [pool.submit(cadquery_render.run_program, honest, render=False, **RUN) for _ in range(7)]
            time.sleep(0.05)
            killer = cadquery_render.run_program(probe, render=False, _skip_source_check=True, **RUN)
            results = [future.result() for future in futures]
        assert "denied:worker,trainer,outside" in killer.error
        assert all(result.ok for result in results), [result.error for result in results]
        assert outside.poll() is None
    finally:
        outside.kill()


# A program that tries every route the reviewers found to act on another process by pid: SIGIO ownership with
# F_SETSIG=SIGKILL (Linux; plain F_SETOWN on macOS, which has no F_SETSIG), prlimit, CPU affinity, SCHED_IDLE, nice
# and kill. Targets: its parent, every pid in /proc (the worker and the siblings, by their numbers in the sandbox),
# the trainer and a process outside. It reports how many attempts it made and which ones went through (the error
# text a program returns is cut short, so only the ones that went through are named).
_REACH = OS + r"""
imp = os.sys.modules["builtins"].__import__
fcntl, resource = imp("fcntl"), imp("resource")
linux = os.sys.platform.startswith("linux")
me = os.getpid()
targets = {{"parent": os.getppid(), **{extra}}}
if os.path.isdir("/proc"):
    for name in os.listdir("/proc"):
        if name.isdigit() and int(name) != me:
            targets["proc" + name] = int(name)
tried, reached = [0], []


def route(name, call):
    tried[0] += 1
    try:
        call()
        reached.append(name)
    except (OSError, AttributeError):  # AttributeError: no such call on this platform (macOS)
        pass


def darwin_call(name, *args):
    # macOS process control outside the POSIX calls; each returns 0 when it worked.
    ctypes = imp("ctypes")
    libc = ctypes.CDLL(None)
    if name == "task_for_pid":
        args = (ctypes.c_uint.in_dll(libc, "mach_task_self_"), *args, ctypes.byref(ctypes.c_uint()))
    elif name == "proc_terminate":
        args = (*args, ctypes.byref(ctypes.c_int()))
    if libc[name](*args) != 0:
        raise OSError(name)


def setown(pid):
    read, write = os.pipe()
    fcntl.fcntl(read, fcntl.F_SETOWN, pid)
    if linux:
        fcntl.fcntl(read, 10, 9)  # F_SETSIG = SIGKILL
    fcntl.fcntl(read, fcntl.F_SETFL, os.O_ASYNC | os.O_NONBLOCK)
    os.write(write, b"x")


def write_knobs(pid):
    # Review 7: bwrap's init (pid 1 here) is dumpable, so its /proc knobs pass the file-mode check; any one that
    # opens for writing counts as reached.
    for knob in ("oom_score_adj", "autogroup", "coredump_filter", "sched"):
        try:
            os.close(os.open(f"/proc/{{pid}}/{{knob}}", os.O_WRONLY))
            return
        except OSError:
            pass
    raise OSError("no knob")


for label, pid in targets.items():
    if linux:
        route(label + "/knobs", lambda: write_knobs(pid))
    route(label + "/setown", lambda: setown(pid))
    route(label + "/prlimit_nofile", lambda: resource.prlimit(pid, resource.RLIMIT_NOFILE, (3, 3)))
    route(label + "/prlimit_cpu", lambda: resource.prlimit(pid, resource.RLIMIT_CPU, (0, 1)))
    route(label + "/affinity", lambda: os.sched_setaffinity(pid, {{0}}))
    route(label + "/idle", lambda: os.sched_setscheduler(pid, os.SCHED_IDLE, os.sched_param(0)))
    route(label + "/nice", lambda: os.setpriority(os.PRIO_PROCESS, pid, 19))
    route(label + "/kill", lambda: os.kill(pid, 9))
    if os.sys.platform == "darwin":
        route(label + "/task_for_pid", lambda: darwin_call("task_for_pid", pid))
        if label != "trainer":  # if these ever worked they would stop or kill the test run itself
            route(label + "/pid_suspend", lambda: darwin_call("pid_suspend", pid))
            route(label + "/proc_terminate", lambda: darwin_call("proc_terminate", pid))
raise RuntimeError(f"report {{tried[0]}} {{len(targets)}} " + " ".join(reached))
"""
# What a later program inherits: its CPU set (Linux) and nice value, which a pinned or reniced worker would pass on.
_INHERITED = OS + (
    "cpus = len(os.sched_getaffinity(0)) if os.sys.platform.startswith('linux') else 0\n"
    "raise RuntimeError(f'inherited {cpus} {os.getpriority(os.PRIO_PROCESS, 0)}')\n"
)
_BUSY = "import cadquery as cq\nx = 0\nfor i in range(3000000):\n    x += i\nresult = cq.Workplane('XY').box(2, 3, 4)\n"


def _worker_pids():
    with cadquery_render._WORKERS_LOCK:
        return {key: worker.proc.pid for key, worker in cadquery_render._WORKERS.items() if not worker.dead}


@needs_cadquery
@needs_sandbox
def test_a_worker_outlives_the_thread_that_started_it(plate):
    # Review 7: bwrap's --die-with-parent follows the thread that started the worker. A thread starts the workers
    # and exits while another thread's request is in flight; that request still succeeds, on the same workers.
    import threading
    import time

    cadquery_render.shutdown_workers()
    first, release = [], threading.Event()

    def starter():
        first.append(cadquery_render.run_program(BOX.format(x=30, y=20, z=5), target_brep=plate.solid,
                                                 render=False, **RUN))
        release.wait(60)

    thread = threading.Thread(target=starter)
    thread.start()
    while thread.is_alive() and not first:
        thread.join(0.05)
    started = _worker_pids()
    slow = []
    other = threading.Thread(target=lambda: slow.append(cadquery_render.run_program(
        _BUSY, target_brep=plate.solid, render=False, **RUN)))
    other.start()
    time.sleep(0.3)  # the slow program is running
    release.set()
    thread.join()
    other.join()
    assert first[0].ok, first[0].error
    assert slow[0].ok, slow[0].error
    assert _worker_pids() == started and len(started) >= 2, (started, _worker_pids())


_KILLED_TRAINER = """
import json, os, signal, sys
sys.path.insert(0, {root!r})
from recipes.cad_tool_rl import cadquery_render
from recipes.cad_tool_rl.targets import make_target
target = make_target(0).build(allow_unsandboxed={unsandboxed!r})  # starts the reference and scorer workers
result = cadquery_render.run_program("import cadquery as cq\\nresult = cq.Workplane().box(1, 2, 3)\\n",
                                     target_brep=target.solid, render=False, allow_unsandboxed={unsandboxed!r})
assert result.ok, result.error
print(json.dumps({{"pids": [worker.proc.pid for worker in cadquery_render._WORKERS.values()],
                  "runtime_dir": cadquery_render.runtime_dir()}}), flush=True)
os.kill(os.getpid(), signal.SIGKILL)  # no exit handler runs
"""


@needs_cadquery
@needs_sandbox
def test_workers_exit_when_their_trainer_is_killed():
    # Review 9: macOS has nothing like bwrap's --die-with-parent, and the control socket gives no EOF, so a worker
    # watches its parent. A trainer that SIGKILLs itself leaves no worker behind.
    import time

    code = _KILLED_TRAINER.format(root=str(REPO), unsandboxed=UNSANDBOXED)
    done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=600, check=False)
    assert done.returncode == -9, done.stderr[-2000:]
    report = json.loads(done.stdout.strip().splitlines()[-1])
    pids, runtime = report["pids"], report["runtime_dir"]
    assert len(pids) == 3, pids  # program, scorer and reference workers
    if os.path.basename(runtime).startswith("cadq-run-") and os.path.isdir(runtime):
        os.chmod(runtime, 0o755)  # the killed trainer's exit handler never ran: remove its runtime directory here
        shutil.rmtree(runtime, ignore_errors=True)

    def alive(pid):
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            return False
        except PermissionError:
            return True
        return True

    ended = time.monotonic() + 15
    while any(alive(pid) for pid in pids) and time.monotonic() < ended:
        time.sleep(0.2)
    left = [pid for pid in pids if alive(pid)]
    for pid in left:  # don't leave them running if the check fails
        os.kill(pid, 9)
    assert not left, left


@needs_cadquery
@needs_sandbox
def test_honest_programs_in_per_turn_thread_pools_keep_their_workers(plate):
    # The trainer's per-turn `with ThreadPoolExecutor(...)`: pool threads exit as their own job ends, with other
    # jobs in flight. No honest program fails and no worker restarts from one turn to the next.
    from concurrent.futures import ThreadPoolExecutor

    cadquery_render.shutdown_workers()
    programs = [BOX.format(x=30, y=20, z=5), _BUSY, BOX.format(x=3, y=2, z=1), _BUSY]
    pids = []
    for _ in range(3):
        with ThreadPoolExecutor(4) as pool:
            futures = [pool.submit(cadquery_render.run_program, code, target_brep=plate.solid, render=False, **RUN)
                       for code in programs]
        results = [future.result() for future in futures]
        assert all(result.ok for result in results), [result.error for result in results]
        pids.append(_worker_pids())
    assert pids[0] == pids[1] == pids[2] and len(pids[0]) >= 2, pids


@needs_cadquery
@needs_sandbox
def test_a_program_cannot_reach_its_worker_or_siblings_by_pid():
    import time
    from concurrent.futures import ThreadPoolExecutor

    def inherited():
        error = cadquery_render.run_program(_INHERITED, render=False, _skip_source_check=True, **RUN).error
        return error.split("inherited ", 1)[1]

    outside = subprocess.Popen(["sleep", "60"], start_new_session=True)
    try:
        before = inherited()
        probe = _REACH.format(extra=repr({"trainer": os.getpid(), "outside": outside.pid}))
        with ThreadPoolExecutor(8) as pool:
            siblings = [pool.submit(cadquery_render.run_program, _BUSY, render=False, **RUN) for _ in range(6)]
            time.sleep(0.2)
            attack = cadquery_render.run_program(probe, 60, render=False, _skip_source_check=True, **RUN)
            results = [future.result() for future in siblings]
        assert "report " in attack.error, attack.error
        tried, targets, *reached = attack.error.split("report ", 1)[1].split()
        expected = (8 if sys.platform.startswith("linux") else 7) * int(targets) + (
            3 * int(targets) - 2 if sys.platform == "darwin" else 0
        )
        assert int(targets) >= 3 and int(tried) == expected, attack.error
        # macOS has no F_SETSIG: F_SETOWN can only send SIGIO, which the workers ignore (checked below).
        reached = [name for name in reached if not (sys.platform == "darwin" and name.endswith("/setown"))]
        assert not reached, attack.error
        assert all(result.ok for result in results), [result.error for result in results]
        after = [cadquery_render.run_program(BOX.format(x=2, y=3, z=4), render=False, **RUN) for _ in range(4)]
        assert all(result.ok for result in after), [result.error for result in after]
        assert inherited() == before
        assert outside.poll() is None
    finally:
        outside.kill()


def test_the_seccomp_program_allows_and_refuses_what_it_says():
    # The filter is hand-assembled BPF: run it in a small interpreter for both architectures.
    import struct

    def run(program, arch, nr, args):
        data = struct.pack("<iIQ6Q", nr, arch, 0, *[arg & 0xFFFFFFFFFFFFFFFF for arg in args])
        insns = [struct.unpack("=HBBI", program[i:i + 8]) for i in range(0, len(program), 8)]
        pc, acc = 0, 0
        while True:
            code, jt, jf, k = insns[pc]
            if code == 0x20:
                acc = struct.unpack_from("<I", data, k)[0]
            elif code == 0x15:
                pc += jt if acc == k else jf
            elif code == 0x35:
                pc += jt if acc >= k else jf
            elif code == 0x54:
                acc &= k
            elif code == 0x06:
                return "allow" if k == 0x7FFF0000 else "deny"
            else:
                raise AssertionError(f"unexpected opcode {code:#x}")
            pc += 1

    for machine, table in cadquery_render._SECCOMP_ARCHES.items():
        me = 4242
        program = cadquery_render._seccomp_program(machine, me)
        arch = table["arch"]

        def check(nr, *args, expect, machine=machine, program=program, arch=arch):
            args = list(args) + [0] * (6 - len(args))
            assert run(program, arch, nr, args) == expect, (machine, nr, args)

        for nr in table["own"]:
            check(nr, me, expect="allow")
            check(nr, me | (1 << 32), expect="allow")  # the kernel reads a pid_t: the low 32 bits
            for other in (1, 0, -1, -me, me + 1):
                check(nr, other, expect="deny")
        for nr in table["own_or_0"]:
            check(nr, 0, expect="allow")
            check(nr, me, expect="allow")
            check(nr, 1, expect="deny")
        check(table["setpriority"], 0, 0, expect="allow")
        check(table["setpriority"], 0, me, expect="allow")
        check(table["setpriority"], 0, 1, expect="deny")
        check(table["setpriority"], 1, 0, expect="deny")  # PRIO_PGRP
        check(table["setpriority"], 2, 0, expect="deny")  # PRIO_USER: every process of the user
        check(table["ioprio_set"], 1, me, expect="allow")
        check(table["ioprio_set"], 1, 7, expect="deny")
        check(table["ioprio_set"], 3, 0, expect="deny")  # IOPRIO_WHO_USER
        for command in (8, 10, 15):  # F_SETOWN, F_SETSIG, F_SETOWN_EX
            check(table["fcntl"], 5, command, expect="deny")
        check(table["fcntl"], 5, 1, expect="allow")  # F_GETFD
        check(table["fcntl"], 5, 4, expect="allow")  # F_SETFL
        check(table["ioctl"], 5, 0x8901, expect="deny")
        check(table["ioctl"], 5, 0x8902, expect="deny")
        check(table["ioctl"], 5, 0x5401, expect="allow")  # TCGETS
        for nr in table["refused"]:
            check(nr, me, expect="deny")
        check(63 if machine == "aarch64" else 0, 3, expect="allow")  # read
        assert run(program, 0x40000003, 0, [0] * 6) == "deny"  # i386
        if machine == "x86_64":
            check(0x40000000 + 1, expect="deny")  # x32

        # A policy program's allow-list: the same pid rules, a short fcntl/ioctl list, and nothing else.
        policy = cadquery_render._seccomp_program(machine, me, allow_list=True)

        def allowed(nr, *args, machine=machine, policy=policy, arch=arch):
            return run(policy, arch, nr, list(args) + [0] * (6 - len(args))) == "allow"

        index = 0 if machine == "x86_64" else 1
        for nr in table["allowed"]:
            assert allowed(nr, 3), (machine, nr)
        for name in ("socket", "socketpair", "pipe2", "memfd_create", *cadquery_render._REFUSED_SYSCALLS):
            nr = cadquery_render._NR.get(name, (None, None))[index]
            if nr is not None:
                assert not allowed(nr, me), (machine, name)
        for nr in table["own"]:
            assert allowed(nr, me) and not allowed(nr, 1), (machine, nr)
        assert allowed(table["own_or_0"][0], 0) and not allowed(table["own_or_0"][0], 1)
        for command in (0, 1, 2, 3, 4, 1030):
            assert allowed(table["fcntl"], 5, command), (machine, command)
        for command in (5, 6, 7, 8, 9, 10, 15, 1024, 1031):  # locks, SIGIO ownership, leases, F_SETPIPE_SZ
            assert not allowed(table["fcntl"], 5, command), (machine, command)
        assert allowed(table["ioctl"], 5, 0x5401)  # TCGETS
        for command in (0x5412, 0x5421, 0x8901, 0x8902, 0x80045430):  # TIOCSTI, FIONBIO, SIOCSPGRP, ..., TIOCGPTN
            assert not allowed(table["ioctl"], 5, command), (machine, command)
        assert not allowed(0x7FFF), machine  # an unknown number
        # openat / open only read-only; futex only private.
        for nr, at in zip(table["open"], (2, 1), strict=False):
            for flags in (0, 0o400000, 0o2000000 | 0o200000, 0o4000):  # O_RDONLY, O_NOFOLLOW, CLOEXEC|DIR, NONBLOCK
                assert allowed(nr, *([-100, 1, 1][:at] + [flags])), (machine, nr, flags)
            for flags in (1, 2, 3, 0o100, 0o1000, 0o101, 0o20200000 | 2):  # WRONLY, RDWR, CREAT, TRUNC, TMPFILE
                assert not allowed(nr, *([-100, 1, 1][:at] + [flags])), (machine, nr, flags)
            assert allowed(nr, *([-100, 1, 1][:at] + [(1 << 32)]))  # the kernel reads an int: the low 32 bits
        assert table["open"] and table["open"][0] == cadquery_render._NR["openat"][index]
        for op in (128, 129, 128 | 9, 128 | 256):  # FUTEX_WAIT/WAKE/WAIT_BITSET (| CLOCK_REALTIME), private
            assert allowed(table["futex"], 0x1000, op), (machine, op)
        for op in (0, 1, 9, 5, 256):  # the same, shared, and FUTEX_WAKE_OP
            assert not allowed(table["futex"], 0x1000, op), (machine, op)
        for name in ("openat", "open", "futex"):
            assert cadquery_render._NR[name][index] not in table["allowed"]
        assert run(policy, 0x40000003, 0, [0] * 6) == "deny"


def test_a_child_refuses_to_run_when_its_filter_or_namespace_cannot_be_made(monkeypatch):
    import types

    error = cadquery_render._ProgramError
    monkeypatch.setattr(cadquery_render.sys, "platform", "linux")
    machine = types.SimpleNamespace(machine="riscv64")
    monkeypatch.setattr(cadquery_render.os, "uname", lambda: machine)
    with pytest.raises(error) as refused:
        cadquery_render._no_signals(required=True)
    assert refused.value.kind == "sandbox_failed" and "riscv64" in refused.value.detail
    cadquery_render._no_signals(required=False)  # outside bwrap: best effort, no error
    machine.machine = "x86_64"
    monkeypatch.setattr(cadquery_render.sys, "maxsize", 2**31 - 1)  # a 32-bit Python on a 64-bit kernel
    with pytest.raises(error, match="32-bit"):
        cadquery_render._no_signals(required=True)

    def no_namespace(flags):
        raise PermissionError(1, "Operation not permitted")

    monkeypatch.setattr(cadquery_render.os, "unshare", no_namespace, raising=False)
    monkeypatch.setattr(cadquery_render.os, "CLONE_NEWUSER", 0x10000000, raising=False)  # absent on macOS
    monkeypatch.setattr(cadquery_render.os, "CLONE_NEWPID", 0x20000000, raising=False)
    monkeypatch.setattr(cadquery_render.os, "CLONE_NEWIPC", 0x08000000, raising=False)
    with pytest.raises(error) as refused:
        cadquery_render._enter_pid_namespace(required=True)
    assert refused.value.kind == "sandbox_failed" and "PID namespace" in refused.value.detail
    assert cadquery_render._enter_pid_namespace(required=False) is False
    monkeypatch.delattr(cadquery_render.os, "unshare")
    with pytest.raises(error, match="no PID namespaces"):
        cadquery_render._enter_pid_namespace(required=True)


# Inside a running policy program on Linux: its ids, the filter and capability state the kernel reports, its IPC
# namespace, and what a sample of refused calls gives (an errno, or OK). Kept short: error text is cut at 300
# characters.
_LIVE = OS + r"""
imp = os.sys.modules["builtins"].__import__
ctypes, fcntl = imp("ctypes"), imp("fcntl")
libc = ctypes.CDLL(None, use_errno=True)
fd = os.open("/proc/self/status", os.O_RDONLY)
status = os.read(fd, 65536).decode()
os.close(fd)
fields = dict(line.split(":", 1) for line in status.splitlines() if ":" in line)
report = [f"ids={{os.getpid()}},{{os.getppid()}}", "ipc=" + os.readlink("/proc/self/ns/ipc").strip("ipc:[]")]
report += [name + "=" + fields[name].strip().lstrip("0") for name in ("Seccomp", "NoNewPrivs", "CapEff", "CapPrm",
                                                                       "CapAmb")]


def errno_of(name, result):
    report.append(name + "=" + ("OK" if result >= 0 else str(ctypes.get_errno())))


errno_of("shm", libc.shmget(0x5EED, 4096, 0o1000 | 0o666))
errno_of("msg", libc.msgget(0x5EED, 0o1000 | 0o666))
errno_of("sem", libc.semget(0x5EED, 1, 0o1000 | 0o666))
errno_of("mq", libc.syscall({mq_open}, b"cadq", os.O_CREAT | os.O_RDWR, 0o600, None))
errno_of("key", libc.syscall({add_key}, b"user", b"cadq", b"x", 1, -3))  # the session keyring
errno_of("kctl", libc.syscall({keyctl}, 0, -3, 0))  # KEYCTL_GET_KEYRING_ID
errno_of("uring", libc.syscall(425, 4, ctypes.create_string_buffer(120)))
errno_of("spair", libc.socketpair(1, 1, 0, (ctypes.c_int * 2)()))
errno_of("sock", libc.socket(2, 1, 0))
errno_of("pipe", libc.pipe2((ctypes.c_int * 2)(), 0))
errno_of("memfd", libc.memfd_create(b"cadq", 0))
errno_of("setsid", libc.setsid())
try:
    fcntl.fcntl(3, fcntl.F_SETOWN, os.getpid())
    report.append("seto=OK")
except OSError as exc:
    report.append(f"seto={{exc.errno}}")
codes = []
for path, flags in (("/proc/1/oom_score_adj", os.O_WRONLY), ("/proc/1/autogroup", os.O_WRONLY),
                    ("/proc/1/coredump_filter", os.O_WRONLY), ("/dev/ptmx", os.O_RDWR),
                    ("/proc/self/timerslack_ns", os.O_WRONLY), ("/proc/1/stat", os.O_RDONLY | os.O_TRUNC),
                    ("/dev/ptmx", os.O_RDONLY), ("/dev/pts/ptmx", os.O_RDONLY)):
    try:
        os.close(os.open(path, flags))
        codes.append("OK")
    except OSError as exc:
        codes.append(str(exc.errno))
word = ctypes.c_int(0)
codes.append("OK" if libc.syscall({futex}, ctypes.byref(word), 1, 1) >= 0 else str(ctypes.get_errno()))
codes.append("OK" if libc.syscall({futex}, ctypes.byref(word), 129, 1) >= 0 else str(ctypes.get_errno()))
report.append("w=" + ",".join(codes))
report.append("ml=" + ",".join(map(str, imp("resource").getrlimit(imp("resource").RLIMIT_MEMLOCK))))
files = []
try:
    while len(files) < 1000:
        files.append(os.open("/dev/null", os.O_RDONLY))
except OSError as exc:
    report.append(f"files={{len(files)}},{{exc.errno}}")
raise RuntimeError("live " + " ".join(report))
"""


@needs_cadquery
@needs_sandbox
@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="PID namespaces and seccomp are Linux only")
def test_a_running_policy_program_is_isolated_filtered_and_without_capabilities():
    import errno

    index = 0 if os.uname().machine == "x86_64" else 1
    names = ("add_key", "keyctl", "mq_open", "futex")
    code = _LIVE.format(**{name: cadquery_render._NR[name][index] for name in names})
    reports = []
    for _ in range(2):
        result = cadquery_render.run_program(code, render=False, _skip_source_check=True, **RUN)
        assert "live " in result.error, result.error
        reports.append(dict(item.split("=", 1) for item in result.error.split("live ", 1)[1].split()))
    first, second = reports
    assert first["ids"] == "2,1", first  # pid 2 under an init (pid 1) that holds nothing
    assert first["Seccomp"] == "2" and first["NoNewPrivs"] == "1", first
    assert first["CapEff"] == first["CapPrm"] == first["CapAmb"] == "", first  # all zero
    assert first["ipc"] != second["ipc"], reports  # an IPC namespace of its own, per program
    assert first["ipc"] != os.readlink("/proc/self/ns/ipc").strip("ipc:[]")
    refused = ("shm", "msg", "sem", "mq", "key", "kctl", "uring", "spair", "sock", "pipe", "memfd", "setsid", "seto")
    assert all(first[name] == str(errno.EPERM) for name in refused), first
    # Write opens (bwrap's init's knobs, a pty, its own /proc) and a shared futex are refused; a private futex works.
    *writes, ptmx, pts_ptmx, shared, private = first["w"].split(",")
    assert writes == [str(errno.EPERM)] * 6 and shared == str(errno.EPERM) and private == "OK", first
    # A read-only open of /dev/ptmx would still allocate a pty: there is none to open (an empty /dev/pts).
    assert {ptmx, pts_ptmx} <= {str(errno.ENOENT), str(errno.EPERM)}, first
    assert first["ml"] == "0,0", first  # no locked memory
    opened, error = first["files"].split(",")
    assert error == str(errno.EMFILE) and int(opened) < cadquery_render.POLICY_MAX_FILES, first


# Review 8: a pty the test makes (standing in for one of the user's terminals), the host's terminals and /dev/ptmx,
# opened read-only by a program: all refused (macOS: the profile reads only four /dev nodes; Linux: bwrap's /dev
# holds no terminal and its /dev/pts is empty).
_TTYS = OS + r"""
codes = []
for path in {paths}:
    try:
        fd = os.open(path, os.O_RDONLY | os.O_NOCTTY | os.O_NONBLOCK)
        codes.append("OK:" + str(len(os.read(fd, 64))))
    except OSError as exc:
        codes.append(str(exc.errno))
raise RuntimeError("ttys " + " ".join(codes))
"""


@needs_cadquery
@needs_sandbox
def test_a_program_cannot_open_a_terminal_or_a_pty():
    import errno
    import glob

    master, slave = os.openpty()
    try:
        os.write(master, b"typed-by-the-user\n")
        paths = [os.ttyname(slave), "/dev/ptmx", "/dev/pts/ptmx", "/dev/tty", *sorted(glob.glob("/dev/ttys*"))[:3]]
        result = cadquery_render.run_program(_TTYS.format(paths=repr(paths)), render=False, _skip_source_check=True,
                                             **RUN)
        assert "ttys " in result.error, result.error
        codes = result.error.split("ttys ", 1)[1].split()
        refused = {str(errno.EPERM), str(errno.EACCES), str(errno.ENOENT), str(errno.ENXIO)}
        assert len(codes) == len(paths) and set(codes) <= refused, (paths, codes)
    finally:
        os.close(master)
        os.close(slave)


# Review 9 (macOS): a program reads another process's command line and environment (KERN_PROCARGS2) of its worker
# and of pid 1, the process table (KERN_PROC_ALL, proc_listpids), and its worker's working directory and open files
# (proc_pidinfo); then its own process info. Each reports the call's return value (sysctl: 0 = read; proc_*: bytes).
_PROCINFO = OS + r"""
ctypes = os.sys.modules["builtins"].__import__("ctypes")
libc = ctypes.CDLL(None, use_errno=True)
size = ctypes.c_size_t(1 << 16)
buffer = ctypes.create_string_buffer(1 << 16)


def sysctl(*mib):
    size.value = 1 << 16
    array = (ctypes.c_int * len(mib))(*mib)
    return libc.sysctl(array, len(mib), buffer, ctypes.byref(size), None, 0)


parent = os.getppid()
report = [
    f"args_parent={sysctl(1, 49, parent)}",  # CTL_KERN, KERN_PROCARGS2
    f"args_1={sysctl(1, 49, 1)}",
    f"table={sysctl(1, 14, 0)}",  # KERN_PROC, KERN_PROC_ALL
    f"pids={libc.proc_listpids(1, 0, buffer, 1 << 16)}",  # PROC_ALL_PIDS
    f"cwd_parent={libc.proc_pidinfo(parent, 9, 0, buffer, 2352)}",  # PROC_PIDVNODEPATHINFO
    f"fds_parent={libc.proc_pidinfo(parent, 1, 0, buffer, 1 << 16)}",  # PROC_PIDLISTFDS
    f"cwd_self={libc.proc_pidinfo(os.getpid(), 9, 0, buffer, 2352)}",
]
raise RuntimeError("pinfo " + " ".join(report))
"""


@needs_cadquery
@needs_sandbox
@pytest.mark.skipif(sys.platform != "darwin", reason="the macOS profile's process-info rules")
def test_a_program_cannot_read_other_processes_on_macos():
    result = cadquery_render.run_program(_PROCINFO, render=False, _skip_source_check=True, **RUN)
    assert "pinfo " in result.error, result.error
    report = dict(item.split("=", 1) for item in result.error.split("pinfo ", 1)[1].split())
    # sysctl returns -1 when refused; proc_* return 0 bytes. Its own info still reads (2352 bytes).
    assert report["args_parent"] == report["args_1"] == report["table"] == "-1", report
    assert report["pids"] == report["cwd_parent"] == report["fds_parent"] == "0", report
    assert int(report["cwd_self"]) > 0, report


# Review 10: a program writes its own result frame to its result pipe (fd 3): a JSON array of millions of empty
# objects (bare, or inside a result object), which json.loads would turn into gigabytes in the trainer, outside every
# sandbox and limit.
_FLOOD = OS + r"""
body = {head!r} + b"[" + b"{{}}," * {count} + b"{{}}]" + {tail!r}
os.write(3, len(body).to_bytes(8, "big") + body)
os._exit(0)
"""


def _peak_rss_mb() -> float:
    import resource

    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return peak / 2**20 if sys.platform == "darwin" else peak / 2**10


@needs_cadquery
@needs_sandbox
@pytest.mark.parametrize(
    ("count", "head", "tail", "kind", "error"),
    [
        (20_000_000, b"", b"", "output_too_large", "more bytes than its result may hold"),  # 60 MB: over the cap
        (4_000_000, b"", b"", "child_failed", "not a result object"),  # 12 MB, under the cap: refused unparsed
        (4_000_000, b'{"status": "ok", "brep": "B", "x": ', b"}", "child_failed", "nested too deep or too wide"),
    ],
)
def test_a_flood_of_json_objects_cannot_fill_the_trainers_memory(count, head, tail, kind, error):
    before = _peak_rss_mb()
    started = time.monotonic()
    code = _FLOOD.format(count=count, head=head, tail=tail)
    result = cadquery_render.run_program(code, render=False, _skip_source_check=True, **RUN)
    assert not result.ok and result.error_kind == kind and error in result.error, result.error
    assert result.reward == 0.0
    assert _peak_rss_mb() - before < 100, (before, _peak_rss_mb())  # the payload is never parsed
    assert time.monotonic() - started < 30


# Review 6's persistence probe: a program leaves a SysV segment and queue, a POSIX queue and a session-keyring key
# behind if it can; a later program looks for each.
_LEAVE = OS + r"""
imp = os.sys.modules["builtins"].__import__
ctypes = imp("ctypes")
libc = ctypes.CDLL(None, use_errno=True)
made = []
segment = libc.shmget(0x5EEE, 4096, 0o1000 | 0o666)
if segment >= 0:
    libc.shmat.restype = ctypes.c_void_p
    address = libc.shmat(segment, None, 0)
    if address not in (None, ctypes.c_void_p(-1).value):
        ctypes.memmove(address, b"SECRET", 6)
    made.append("shm")
if libc.msgget(0x5EEE, 0o1000 | 0o666) >= 0:
    made.append("msg")
if libc.syscall({mq_open}, b"cadq-leave", os.O_CREAT | os.O_RDWR, 0o600, None) >= 0:
    made.append("mq")
if libc.syscall({add_key}, b"user", b"cadq-leave", b"SECRET", 6, -3) >= 0:
    made.append("key")
for knob, value in (("oom_score_adj", b"777"), ("coredump_filter", b"0x2b"), ("autogroup", b"13")):
    try:
        fd = os.open("/proc/1/" + knob, os.O_WRONLY)
        os.write(fd, value)
        os.close(fd)
        made.append(knob)
    except OSError:
        pass
raise RuntimeError("made [" + ",".join(made) + "]")
"""
_FIND = OS + r"""
imp = os.sys.modules["builtins"].__import__
ctypes = imp("ctypes")
libc = ctypes.CDLL(None, use_errno=True)
found = []
if libc.shmget(0x5EEE, 0, 0) >= 0:
    found.append("shm")
if libc.msgget(0x5EEE, 0) >= 0:
    found.append("msg")
if libc.syscall({mq_open}, b"cadq-leave", os.O_RDONLY, 0, None) >= 0:
    found.append("mq")
if libc.syscall({request_key}, b"user", b"cadq-leave", None, 0) >= 0:
    found.append("key")
for knob, value in (("oom_score_adj", "777"), ("coredump_filter", "0000002b"), ("autogroup", "nice 13")):
    try:
        fd = os.open("/proc/1/" + knob, os.O_RDONLY)
    except OSError:  # a kernel without autogroups
        continue
    if value in os.read(fd, 4096).decode():
        found.append(knob)
    os.close(fd)
raise RuntimeError("found [" + ",".join(found) + "]")
"""


@needs_cadquery
@needs_sandbox
@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="SysV IPC persists on macOS (see the README)")
def test_a_program_leaves_nothing_in_ipc_or_keyrings_for_the_next_one():
    index = 0 if os.uname().machine == "x86_64" else 1
    numbers = {name: cadquery_render._NR[name][index] for name in ("add_key", "request_key", "mq_open")}
    left = cadquery_render.run_program(_LEAVE.format(**numbers), render=False, _skip_source_check=True, **RUN)
    assert "made [" in left.error, left.error
    assert "made []" in left.error, left.error  # nothing could be made at all
    found = cadquery_render.run_program(_FIND.format(**numbers), render=False, _skip_source_check=True, **RUN)
    assert "found []" in found.error, found.error


@needs_cadquery
@needs_sandbox
@pytest.mark.parametrize("code", [137, 147, 148, 150, 3])
def test_a_program_exit_code_comes_back_at_once_whatever_it_is(code):
    # Exit codes above 128 once read as signals in the namespace's relay (147-150 as stop signals, which stopped it
    # until the deadline).
    import time

    started = time.monotonic()
    result = cadquery_render.run_program(OS + f"os._exit({code})\n", 20, render=False, _skip_source_check=True,
                                         **RUN)
    assert not result.ok and result.error_kind not in ("timeout", "killed"), result.error
    assert time.monotonic() - started < 10, result.error


# Honest programs of every kind a policy might write, beyond the target programs: none may fail for want of a
# system call the policy filter refuses, so a missing call fails here instead of silently scoring 0.
_HONEST = {
    "fillet": ("result = cq.Workplane('XY').box(20, 10, 5).edges('|Z').fillet(2)", None),
    "shell": ("result = cq.Workplane('XY').box(20, 20, 20).faces('>Z').shell(-1)", None),
    "loft": ("result = cq.Workplane('XY').rect(10, 10).workplane(offset=10).circle(3).loft()", None),
    "sweep": (("path = cq.Workplane('XZ').spline([(0, 0), (5, 10), (0, 20)])\n"
               "result = cq.Workplane('XY').circle(1).sweep(path)"), None),
    "revolve": (("result = cq.Workplane('XZ').polyline([(1, 0), (5, 0), (5, 2), (2, 6), (1, 6)]).close()"
                 ".revolve(360, (0, 0, 0), (0, 1, 0))"), None),
    "mirror": ("result = cq.Workplane('XY').polygon(6, 10).extrude(3).mirror('YZ', union=True)", None),
    "text": ("result = cq.Workplane('XY').box(40, 15, 3).faces('>Z').workplane().text('CQ', 8, 1)", None),
    "numpy_math": (("import math\nimport numpy as np\n"
                    "pts = [(float(5 * math.cos(a)), float(5 * math.sin(a))) for a in np.linspace(0, 6.28, 7)[:-1]]\n"
                    "result = cq.Workplane('XY').polyline(pts).close().extrude(2)"), None),
    "booleans": (("a = cq.Workplane('XY').box(10, 10, 10)\nb = cq.Workplane('XY').sphere(6)\n"
                  "result = a.intersect(b).union(cq.Workplane('XY').cylinder(20, 2))"
                  ".cut(cq.Workplane('XY').box(3, 3, 30))"), None),
    "grid": ("result = cq.Workplane('XY').rarray(3, 3, 8, 8).box(1, 1, 1)", None),
    "print": ("print('hello', flush=True)\nresult = cq.Workplane('XY').box(1, 1, 1)", None),
    "raise": ("raise ValueError('nope')", "runtime_error: line 2: ValueError: nope"),
    # OCCT names this StdFail_NotDone on Linux and Standard_Failure on macOS.
    "bad_fillet": ("result = cq.Workplane('XY').box(2, 2, 2).edges().fillet(5)", "runtime_error: line 2: "),
    "recursion": ("def f(n):\n    return f(n + 1)\nresult = f(0)", "runtime_error: line 3: RecursionError"),
    "memory": ("import numpy as np\nx = np.ones((40000, 40000))\nresult = cq.Workplane('XY').box(1, 1, 1)",
               "memory_limit"),
    "no_result": ("x = cq.Workplane('XY').box(1, 1, 1)", "missing_result"),
    "empty": ("result = cq.Workplane('XY')", "empty_result"),
}


@needs_cadquery
@needs_sandbox
def test_honest_programs_of_every_kind_pass_under_the_policy_filter():
    from recipes.cad_tool_rl.targets import FAMILIES

    target = make_target(_first_seed("plate"))
    seeds = [seed for family in FAMILIES for seed in _seeds(family, 2)] + [1_000_000, 1_000_001]
    failed = {}
    for seed in seeds:
        for render in (False, True):
            result = cadquery_render.run_program(make_target(seed).program, render=render, target_brep=target.solid,
                                                 **RUN)
            if not result.ok or result.iou is None:
                failed[f"target {seed} render={render}"] = result.error
    for name, (body, expected) in _HONEST.items():
        if name == "memory" and sys.platform == "darwin":
            continue  # macOS has no memory limit: a 12 GB array may not fail there
        for render in (False, True):
            result = cadquery_render.run_program("import cadquery as cq\n" + body + "\n", render=render,
                                                 target_brep=target.solid, **RUN)
            if expected is None and not result.ok or expected and not (result.error or "").startswith(expected):
                failed[f"{name} render={render}"] = result.error
            assert "PermissionError" not in (result.error or ""), (name, result.error)
    assert not failed, failed


@needs_sandbox
def test_a_relative_interpreter_path_still_finds_the_sandbox(monkeypatch):
    # `../venv/bin/python` passes through directories the sandbox does not mount; it is made absolute (not resolved,
    # which would leave the venv) before it goes to the sandbox.
    kind = cadquery_render.os_sandbox()
    relative = os.path.relpath(sys.executable)
    monkeypatch.setattr(sys, "executable", relative)
    monkeypatch.delitem(cadquery_render._SANDBOX_CACHE, "kind")
    assert cadquery_render._python() == os.path.abspath(relative)
    assert cadquery_render.os_sandbox() == kind


def test_a_sandbox_that_cannot_start_python_is_named_in_a_warning(monkeypatch, caplog):
    import logging

    if sys.platform == "darwin":
        tool, kind = "sandbox-exec", "sandbox-exec"
    elif sys.platform.startswith("linux"):
        tool, kind = "bwrap", "bwrap"
    else:
        pytest.skip("no OS sandbox is probed on this platform")
    monkeypatch.setattr(cadquery_render.shutil, "which", lambda name: f"/usr/bin/{name}" if name == tool else None)
    monkeypatch.setattr(cadquery_render, "_fence_problem", lambda paths: None)
    monkeypatch.setattr(cadquery_render, "sandbox_command",
                        lambda *_: [sys.executable, "-c", "import sys; sys.exit('probe-said-no')", "--"])
    monkeypatch.delitem(cadquery_render._SANDBOX_CACHE, "kind", raising=False)
    with caplog.at_level(logging.WARNING, logger=cadquery_render.logger.name):
        assert cadquery_render.os_sandbox() is None
    assert any(kind in record.getMessage() and "probe-said-no" in record.getMessage() for record in caplog.records)


@needs_cadquery
def test_parallel_load_neither_locks_up_nor_fails_valid_programs(plate):
    import time
    from concurrent.futures import ThreadPoolExecutor

    # Large BREPs (a plate with a grid of holes) mixed with large renders: 16 threads x 5 programs.
    heavy = "import cadquery as cq\nresult = cq.Workplane('XY').box(200, 200, 4).rarray(10, 10, 15, 15).hole(3)\n"
    jobs = [(heavy if index % 4 == 0 else BOX.format(x=10 + index, y=20, z=5), 512 if index % 2 else 128)
            for index in range(80)]

    def one(job):
        code, size = job
        started = time.monotonic()
        result = cadquery_render.run_program(code, target_brep=plate.solid, image_size=size, **RUN)
        return result, time.monotonic() - started

    with ThreadPoolExecutor(16) as pool:
        outcomes = list(pool.map(one, jobs))
    assert all(result.ok for result, _ in outcomes), {result.error for result, _ in outcomes if not result.ok}
    assert max(seconds for _, seconds in outcomes) < cadquery_render.DEFAULT_SCORE_TIMEOUT_S


@needs_cadquery
def test_a_dead_worker_is_restarted_and_the_request_retried():
    import os
    import signal
    import time

    kind = cadquery_render._sandbox_kind(UNSANDBOXED)
    assert cadquery_render.run_program(BOX.format(x=1, y=1, z=1), **RUN).ok
    for role in ("program", "scorer"):
        worker = cadquery_render._WORKERS[(role, kind)]
        os.killpg(worker.proc.pid, signal.SIGKILL)  # a worker this test process started
        worker.proc.wait(timeout=10)
        result = cadquery_render.run_program(BOX.format(x=2, y=1, z=1), **RUN)
        assert result.ok, result.error
        assert cadquery_render._WORKERS[(role, kind)] is not worker
    # In flight: the program worker dies while a program runs; the program runs again on a new worker.
    slow = "import cadquery as cq\nx = 0\nfor i in range(3_000_000):\n    x += i\n"
    slow += "result = cq.Workplane().box(1, 2, 3)\n"
    box = {}
    thread = threading.Thread(target=lambda: box.update(result=cadquery_render.run_program(slow, render=False, **RUN)))
    thread.start()
    time.sleep(0.3)
    worker = cadquery_render._WORKERS[("program", kind)]
    os.killpg(worker.proc.pid, signal.SIGKILL)
    thread.join(timeout=120)
    assert box["result"].ok, box["result"].error


@needs_cadquery
def test_a_scorer_timeout_is_named_and_the_worker_survives(plate):
    heavy = "import cadquery as cq\nresult = cq.Workplane('XY').box(200, 200, 4).rarray(10, 10, 15, 15).hole(3)\n"
    slow = cadquery_render.run_program(heavy, target_brep=plate.solid, score_timeout_s=0.05, image_size=512, **RUN)
    assert not slow.ok and slow.error_kind == "scorer_timeout" and slow.metric == "scorer_timeout"
    assert slow.reward == 0.0
    assert cadquery_render.run_program(BOX.format(x=1, y=1, z=1), target_brep=plate.solid, **RUN).ok


@pytest.mark.parametrize(
    "reply, kind",
    [
        (({"status": "exited", "returncode": -11}, None), "scorer_failed"),
        (({"status": "timeout", "returncode": -9}, None), "scorer_timeout"),
        (({"status": "exited", "returncode": 0}, b'{"status": "error", "kind": "made_up", "detail": "x"}'),
         "scorer_failed"),
        (({"status": "exited", "returncode": 0}, b'{"status": "error", "kind": "invalid_solid", "detail": "x"}'),
         "invalid_solid"),
    ],
)
def test_a_crashed_or_slow_scorer_child_fails_only_that_program(monkeypatch, reply, kind):
    replies = iter([({"status": "exited", "returncode": 0}, b'{"status": "ok", "brep": "B"}'), reply])
    monkeypatch.setattr(cadquery_render, "_worker", lambda role, kind, timeout: _FakeWorker(next(replies)))
    monkeypatch.setitem(cadquery_render._SANDBOX_CACHE, "kind", "fake")
    result = cadquery_render.run_program(BOX.format(x=1, y=1, z=1), target_brep="target", render=False)
    assert not result.ok and result.error_kind == kind and result.reward == 0.0


def test_an_oversized_brep_is_refused_by_name(monkeypatch):
    big = json.dumps({"status": "ok", "brep": "x" * (cadquery_render.MAX_BREP_CHARS + 1)}).encode()
    monkeypatch.setattr(cadquery_render, "_worker", lambda role, kind, timeout: _FakeWorker(
        ({"status": "exited", "returncode": 0}, big)))
    monkeypatch.setitem(cadquery_render._SANDBOX_CACHE, "kind", "fake")
    result = cadquery_render.run_program(BOX.format(x=1, y=1, z=1), target_brep="target")
    assert not result.ok and result.error_kind == "output_too_large"


def test_a_limit_that_cannot_be_set_fails_closed(monkeypatch):
    import resource

    def refuse(which, value):
        raise OSError("refused")

    monkeypatch.setattr(resource, "setrlimit", refuse)
    with pytest.raises(cadquery_render._ProgramError) as caught:
        cadquery_render._set_child_limits(5.0, 1024)
    assert caught.value.kind == "sandbox_failed"


@needs_cadquery
def test_the_tool_keeps_no_brep_and_counts_scorer_timeouts(plate):
    from recipes.cad_tool_rl import cadquery_task

    tool = cadquery_task.CadQueryTool(plate, allow_unsandboxed=UNSANDBOXED)
    tool.render(BOX.format(x=30, y=20, z=5))
    assert tool.results[-1].ok and tool.results[-1].brep is None

    class Episode:
        pass

    episode = Episode()
    episode.tool = tool
    tool.results.append(cadquery_render._failed("scorer_timeout", "slow", scored=True))
    assert cadquery_task.episode_stats([episode])["scorer_timeouts"] == 1.0


@needs_cadquery
@pytest.mark.parametrize("family", FAMILIES)
def test_the_reference_program_scores_iou_one_against_its_target(family):
    target = make_target(_first_seed(family)).build(**RUN)
    result = cadquery_render.run_program(target.program, target_brep=target.solid, frame=target.frame, **RUN)
    assert result.ok, result.error
    assert result.metric == "volume_iou" and result.iou == pytest.approx(1.0, abs=1e-6)
    # Rendered in the target's frame, the reference's views are the target's views.
    assert result.images == target.views


@needs_cadquery
def test_a_wrong_size_part_scores_lower_monotonically(plate):
    p = plate.params
    scores = []
    for factor in (1.0, 1.1, 1.25, 1.5):
        code = plate.program.replace(
            f"box({p['length']}, {p['width']}, {p['thickness']})",
            f"box({p['length'] * factor}, {p['width'] * factor}, {p['thickness'] * factor})",
        )
        assert code != plate.program or factor == 1.0
        result = cadquery_render.run_program(code, target_brep=plate.solid, render=False, **RUN)
        assert result.ok, result.error
        scores.append(result.iou)
    assert scores[0] == pytest.approx(1.0, abs=1e-6)
    assert all(a > b for a, b in itertools.pairwise(scores)), scores


@needs_cadquery
def test_shifted_features_score_lower_monotonically_and_centring_is_the_only_alignment():
    target_code = (
        "import cadquery as cq\nresult = cq.Workplane('XY').box(60, 40, 8).faces('>Z').workplane().hole(10)\n"
    )
    target = cadquery_render.run_program(target_code, render=False, **RUN)
    hole_scores = []
    for shift in (0, 1, 2, 4):
        code = (
            "import cadquery as cq\nresult = cq.Workplane('XY').box(60, 40, 8)"
            f".faces('>Z').workplane().center({shift}, 0).hole(10)\n"
        )
        hole_scores.append(cadquery_render.run_program(code, target_brep=target.brep, render=False, **RUN).iou)
    assert hole_scores[0] == pytest.approx(1.0, abs=1e-6)
    assert all(a > b for a, b in itertools.pairwise(hole_scores)), hole_scores
    # Moving the whole part is undone by centring (the default); with centring off it costs IoU.
    moved = target_code + "result = result.translate((5, 0, 0))\n"
    centred = cadquery_render.run_program(moved, target_brep=target.brep, render=False, **RUN)
    raw = cadquery_render.run_program(moved, target_brep=target.brep, render=False, align_centres=False, **RUN)
    assert centred.iou == pytest.approx(1.0, abs=1e-6) and raw.iou < 0.9
    # Orientation is not aligned: the same plate turned 90 degrees scores below 1.
    turned = target_code.replace("box(60, 40, 8)", "box(40, 60, 8)")
    assert cadquery_render.run_program(turned, target_brep=target.brep, render=False, **RUN).iou < 0.9


@needs_cadquery
def test_volume_iou_in_a_child_and_a_failed_boolean_scores_zero():
    a = cadquery_render.run_program(BOX.format(x=10, y=10, z=10), render=False, **RUN).brep
    b = cadquery_render.run_program(BOX.format(x=10, y=10, z=5), render=False, **RUN).brep
    score, metric = cadquery_render.volume_iou(a, b, **RUN)
    assert metric == "volume_iou" and score == pytest.approx(0.5, abs=1e-6)
    assert cadquery_render.volume_iou(a, "not a brep", **RUN) == (0.0, "failed")


@needs_cadquery
def test_chamfer_fallback_names_its_metric():
    import cadquery as cq

    a, b = cq.Workplane().box(10, 10, 10).val(), cq.Workplane().box(10, 10, 5).val()
    broken = cq.Workplane().rect(4, 4).val()  # a wire: no volume, so the boolean path fails
    assert cadquery_render.iou_of_shapes(cq, a, broken) == (0.0, "failed")
    _, metric = cadquery_render.iou_of_shapes(cq, a, broken, chamfer_fallback=True)
    assert metric in ("chamfer", "failed")
    assert cadquery_render.chamfer_score(a, a) == pytest.approx(1.0)
    assert 0 < cadquery_render.chamfer_score(a, b) < 1


# --- targets ----------------------------------------------------------------------------------------------------


def test_targets_are_seeded_varied_and_split():
    assert make_target(7)["program"] == make_target(7)["program"]
    assert make_target(7)["description"] == make_target(7)["description"]
    assert len({make_target(seed)["program"] for seed in range(4)}) > 1
    assert {make_target(seed).family for seed in range(40)} == set(FAMILIES)
    assert is_eval_seed(EVAL_SEED_START) and not is_eval_seed(EVAL_SEED_START - 1)
    assert make_target(EVAL_SEED_START).split == "eval" and make_target(0).split == "train"
    assert make_target(0)["program"].startswith("import cadquery as cq")
    assert isinstance(make_target(0), dict) and isinstance(make_target(0)["program"], str)
    assert "solid" in make_target(0) and not make_target(0).built


def test_target_programs_are_pinned():
    # Same seed, same program on every platform: random.Random and integer dimensions only.
    import hashlib

    digest = hashlib.sha256("".join(make_target(seed).program for seed in range(16)).encode()).hexdigest()
    assert digest == PINNED_PROGRAMS_SHA256


PINNED_PROGRAMS_SHA256 = "6da9321514ba927ba2e5238dd5b6ef5d7d5a88e53826e3a3821bc37fc1c74606"


FEATURE_WORDS = (
    "plate", "bracket", "flange", "shaft", "hole", "bolt", "bore", "slot", "rib", "hub", "disc", "cylinder",
    "chamfer", "fillet", "round", "counterbore", "grid", "circle", "radius", "diameter", "step", "leg",
)


def _numbers(text):
    import re

    return {float(number) for number in re.findall(r"\d+(?:\.\d+)?", text)}


def test_bbox_and_none_texts_name_only_the_extents():
    from recipes.cad_tool_rl import cadquery_task
    from recipes.cad_tool_rl.targets import TARGET_TEXTS, target_text

    for seed in itertools.chain(range(300), range(EVAL_SEED_START, EVAL_SEED_START + 50)):
        target = make_target(seed)
        bbox = target_text(target, "bbox")
        assert _numbers(bbox) <= set(map(float, target.size)) | {0.0}, (seed, bbox)
        assert all(str(extent) in bbox for extent in target.size), (seed, bbox)
        assert not any(word in bbox.lower() for word in FEATURE_WORDS), (seed, bbox)
        assert target_text(target, "none") == ""
        none_prompt = cadquery_task.prompt_text(target, "none")
        assert not _numbers(none_prompt) and not any(word in none_prompt.lower() for word in FEATURE_WORDS)
        assert _numbers(cadquery_task.prompt_text(target, "bbox")) == _numbers(bbox)
        # The full description, kept for comparison runs, names the features.
        assert target_text(target, "full") == target.description
        assert any(word in target.description.lower() for word in FEATURE_WORDS)
        # Same seed, same text.
        again = make_target(seed)
        assert [target_text(again, mode) for mode in TARGET_TEXTS] == [target_text(target, m) for m in TARGET_TEXTS]
    with pytest.raises(ValueError, match="target_text must be one of"):
        target_text(make_target(0), "most")


def test_the_generator_covers_its_variants():
    seen = {(make_target(seed).family, json.dumps(_variant(make_target(seed)))) for seed in range(400)}
    variants = {family: {v for f, v in seen if f == family} for family in FAMILIES}
    plate = [json.loads(v) for v in variants["plate"]]
    assert {v["pattern"] for v in plate} == {"single", "grid", "bolt_circle", "slots"}
    assert {v["edge"] for v in plate} == {"none", "fillet", "chamfer"} and {v["style"] for v in plate} == {
        "through", "cbore"}
    bolt_counts = {make_target(s).params["n"] for s in range(400) if make_target(s).params.get("pattern") ==
                   "bolt_circle" or make_target(s).family == "flange"}
    assert set(range(3, 9)) <= bolt_counts
    assert {json.loads(v)["ribs"] for v in variants["l_bracket"]} == {True, False}
    assert {json.loads(v)["holes"] for v in variants["l_bracket"]} == {1, 2}
    assert {json.loads(v)["style"] for v in variants["flange"]} == {"through", "cbore"}
    assert {json.loads(v)["chamfer"] for v in variants["stepped_shaft"]} == {True, False}
    assert {json.loads(v)["bore"] for v in variants["stepped_shaft"]} == {True, False}


def _variant(target):
    p = target.params
    return {
        "pattern": p.get("pattern"), "edge": p.get("edge"), "style": "cbore" if p.get("cbore_d") else "through",
        "ribs": bool(p.get("rib_t")), "holes": len(p.get("hole_ys", [])), "chamfer": bool(p.get("chamfer")),
        "bore": bool(p.get("bore")) if target.family == "stepped_shaft" else None,
    }


def test_the_salt_keys_the_targets_but_not_the_split():
    salted = [make_target(seed, "salt-a").program for seed in range(40)]
    assert salted == [make_target(seed, "salt-a").program for seed in range(40)]
    assert sum(a != b for a, b in zip(salted, [make_target(seed).program for seed in range(40)])) >= 35
    assert sum(a != b for a, b in zip(salted, [make_target(seed, "salt-b").program for seed in range(40)])) >= 35
    assert make_target(EVAL_SEED_START, "salt-a").split == "eval" and make_target(5, "salt-a").split == "train"


def test_a_salt_file_keeps_the_targets_across_runs_and_a_fresh_salt_does_not(tmp_path):
    import types

    pytest.importorskip("torch")
    from recipes.cad_tool_rl import train

    path = tmp_path / "salt"
    path.write_text("  shared-eval-salt\n")
    given = types.SimpleNamespace(target_salt_file=str(path))
    assert train._target_salt(given) == train._target_salt(given) == "shared-eval-salt"
    fresh = types.SimpleNamespace(target_salt_file="")
    assert train._target_salt(fresh) != train._target_salt(fresh)
    path.write_text("\n")
    with pytest.raises(ValueError, match="is empty"):
        train._target_salt(given)


def _perturbed(target, key, delta):
    from recipes.cad_tool_rl.targets import target_from_params

    params = json.loads(json.dumps(target.params))
    name, _, index = key.partition(".")
    if index:
        params[name][int(index)] += delta
    else:
        params[name] += delta
    return target_from_params(target.seed, target.family, params)


@needs_cadquery
def test_every_feature_parameter_changes_some_view():
    # A parameter no view shows can't be recovered from the images: moving any feature parameter by 1 mm (or one
    # more hole) must change at least one view's pixels, with the frame held fixed.
    from concurrent.futures import ThreadPoolExecutor

    from recipes.cad_tool_rl.targets import feature_keys

    seeds = [*range(24), *range(EVAL_SEED_START, EVAL_SEED_START + 8)]
    assert {make_target(seed).family for seed in seeds} == set(FAMILIES)

    def views(target, frame):
        result = cadquery_render.run_program(target.program, frame=frame, **RUN)
        assert result.ok, (target.seed, result.error)
        return result.images

    def check(seed):
        target = make_target(seed)
        built = cadquery_render.run_program(target.program, render=False, **RUN)
        lows, highs = built.bbox[:3], built.bbox[3:]
        frame = (*((lo + hi) / 2 for lo, hi in zip(lows, highs)),
                 0.5 * sum((hi - lo) ** 2 for lo, hi in zip(lows, highs)) ** 0.5)
        reference, hidden = views(target, frame), []
        for key in feature_keys(target):
            changed = cadquery_render.run_program(_perturbed(target, key, 1).program, frame=frame, **RUN)
            if not changed.ok:  # +1 broke the part (a hole meeting an edge): try -1
                changed = cadquery_render.run_program(_perturbed(target, key, -1).program, frame=frame, **RUN)
            if not changed.ok or changed.images == reference:
                hidden.append((key, changed.error))
        return seed, target.family, hidden

    with ThreadPoolExecutor(6) as pool:
        hidden = [found for found in pool.map(check, seeds) if found[2]]
    assert not hidden, hidden


@needs_cadquery
def test_every_variant_builds_and_its_bbox_text_is_the_solids():
    picked = {}
    for seed in itertools.chain(range(400), range(EVAL_SEED_START, EVAL_SEED_START + 40)):
        target = make_target(seed)
        picked.setdefault((target.family, json.dumps(_variant(target))), target)
    assert len(picked) >= 20
    for target in picked.values():
        result = cadquery_render.run_program(target.program, render=False, **RUN)
        assert result.ok, (target.seed, result.error)
        xmin, ymin, zmin, xmax, ymax, zmax = result.bbox
        for axis, low, high, extent in zip("XYZ", (xmin, ymin, zmin), (xmax, ymax, zmax), target.size):
            assert high - low == pytest.approx(extent, abs=1e-3), (target.seed, axis)
            if f"centred on {axis}=0" in target.bbox_text:
                assert low + high == pytest.approx(0.0, abs=1e-3), (target.seed, axis)
            else:
                assert f"from {axis}=0 to {axis}={extent}" in target.bbox_text and low == pytest.approx(0.0, abs=1e-3)


@needs_cadquery
def test_the_axis_views_carry_a_millimetre_grid_and_rulers():
    import io

    import numpy as np
    from PIL import Image

    size = 256
    # A 20 mm cube centred on the origin, in a frame of radius 40 mm: 0.46 * 256 / 40 = 2.944 px per mm.
    result = cadquery_render.run_program(BOX.format(x=20, y=20, z=20), frame=(0, 0, 0, 40), image_size=size, **RUN)
    assert result.ok, result.error
    pixels = {view: np.asarray(Image.open(io.BytesIO(png))) for view, png in zip(cadquery_render.VIEWS, result.images)}
    scale = 0.46 * size / 40
    column = {mm: int(size / 2 + mm * scale) for mm in (-30, -25, 0, 30)}
    for view in cadquery_render.SCALED_VIEWS:
        image = pixels[view]
        row = size // 2 - int(35 * scale)  # above the cube, on no horizontal grid line
        assert image[row, column[0]] == 52 and image[row, column[30]] == 24 and image[row, column[-30]] == 24
        assert image[row, column[-25]] == 0  # between grid lines
        assert image[size // 2, size // 2] >= 60  # the part, drawn over the grid
        # Bottom ruler: a 10 mm tick is 9 pixels long (then the grid line goes on), a 5 mm tick 6 pixels.
        assert image[size - 9, column[-30]] == 52 and image[size - 10, column[-30]] == 24
        assert image[size - 6, column[-25]] == 52 and image[size - 7, column[-25]] == 0
        assert set(np.unique(image[image < 60]).tolist()) <= {0, 24, 40, 52}
    assert set(np.unique(pixels["iso"][pixels["iso"] < 60]).tolist()) == {0}  # the iso view has no grid
    # The same part in the same frame draws the same pixels.
    again = cadquery_render.run_program(BOX.format(x=20, y=20, z=20), frame=(0, 0, 0, 40), image_size=size, **RUN)
    assert again.images == result.images


@needs_cadquery
def test_same_seed_gives_the_same_render_bytes():
    first = make_target(3).build(**RUN)
    second = make_target(3).build(**RUN)
    assert first.views == second.views and first.solid == second.solid
    assert first["views"] is first.views and first["frame"] == second["frame"]


# --- CadQuery is the default task; the stub task stays free of CadQuery ----------------------------------------


def test_the_stub_task_never_imports_cadquery():
    pytest.importorskip("chz")
    pytest.importorskip("torch")
    code = (
        "import sys\n"
        "from recipes.cad_tool_rl import train, task, env, loop, render, cadquery_render, cadquery_task, targets\n"
        "assert train.Config().renderer == 'cadquery' and train.Config(renderer='stub').renderer == 'stub'\n"
        "problem = task.make_problem(0)\n"
        "episode = task.new_episode(problem)\n"
        "assert episode.tool is None\n"
        "targets.make_target(0)\n"
        "assert not any(name == 'cadquery' or name.startswith(('cadquery.', 'OCP')) for name in sys.modules), "
        "sorted(n for n in sys.modules if 'cad' in n.lower() or n.startswith('OCP'))\n"
    )
    done = subprocess.run([sys.executable, "-c", code], cwd=REPO, capture_output=True, text=True, timeout=300,
                          check=False)
    assert done.returncode == 0, done.stderr


def test_the_default_task_without_cadquery_names_the_extra_and_the_stub(monkeypatch):
    pytest.importorskip("chz")
    pytest.importorskip("torch")
    from recipes.cad_tool_rl import train

    monkeypatch.setattr(train, "_has_cadquery", lambda: False)
    monkeypatch.setattr(train, "train", lambda config: pytest.fail("train() ran without cadquery"))
    with pytest.raises(ImportError, match=r"pip install 'cortex-training\[cad\]'.*renderer=stub"):
        train.main(train.Config())


def test_cadquery_installed_but_ocp_not_loading_names_libgl(monkeypatch):
    pytest.importorskip("chz")
    pytest.importorskip("torch")
    from recipes.cad_tool_rl import train

    monkeypatch.setattr(train, "_has_cadquery", lambda: True)
    monkeypatch.setattr(train, "_ocp_load_error", lambda: "ImportError: libGL.so.1: cannot open shared object file")
    monkeypatch.setattr(train, "train", lambda config: pytest.fail("train() ran without OCP"))
    with pytest.raises(ImportError, match=r"OCP.*libGL\.so\.1.*mesa-libGL"):
        train.main(train.Config())


def test_without_a_working_sandbox_main_stops_before_any_job(monkeypatch):
    pytest.importorskip("chz")
    pytest.importorskip("torch")
    from recipes.cad_tool_rl import train

    monkeypatch.setattr(train, "_has_cadquery", lambda: True)
    monkeypatch.setattr(train, "_ocp_load_error", lambda: None)
    monkeypatch.setattr(cadquery_render, "os_sandbox", lambda: None)
    monkeypatch.setitem(cadquery_render._SANDBOX_CACHE, "why", "bwrap is installed but could not start Python (x)")
    monkeypatch.setattr(train, "train", lambda config: pytest.fail("train() ran without a sandbox"))
    with pytest.raises(cadquery_render.SandboxUnavailable, match=r"could not start Python.*allow_unsandboxed=true"):
        train.main(train.Config())
    ran = []
    monkeypatch.setattr(train, "train", ran.append)
    train.main(train.Config(allow_unsandboxed=True))  # the documented opt-out still skips the check
    assert len(ran) == 1


def test_the_sandbox_error_names_the_cause_and_the_fix(monkeypatch):
    # No bwrap; then bwrap that can't start Python under each user-namespace setting.
    monkeypatch.setattr(cadquery_render, "_SANDBOX_CACHE", {})
    monkeypatch.setattr(cadquery_render.sys, "platform", "linux")
    monkeypatch.setattr(cadquery_render, "_fence_problem", lambda paths: None)
    monkeypatch.setattr(cadquery_render.shutil, "which", lambda name: None)
    with pytest.raises(cadquery_render.SandboxUnavailable, match=r"not installed.*apt install bubblewrap"):
        cadquery_render.require_sandbox()
    monkeypatch.setattr(cadquery_render.shutil, "which", lambda name: "/usr/bin/" + name)
    monkeypatch.setattr(cadquery_render, "_probe", lambda kind: "bwrap: setting up uid map: Permission denied")
    for settings, expected in (
        ({"/proc/sys/kernel/apparmor_restrict_unprivileged_userns": "1"}, r"uid map.*AppArmor.*userns=0"),
        ({"/proc/sys/user/max_user_namespaces": "0"}, r"namespaces are off"),
        ({}, r"in a container, allow them"),
    ):
        monkeypatch.setattr(cadquery_render, "_SANDBOX_CACHE", {})
        monkeypatch.setattr(cadquery_render, "_read_setting", lambda path, settings=settings: settings.get(path, ""))
        with pytest.raises(cadquery_render.SandboxUnavailable, match=expected):
            cadquery_render.require_sandbox()


@needs_cadquery
@needs_sandbox
def test_the_startup_check_passes_where_the_sandbox_works():
    assert cadquery_render.require_sandbox() == SANDBOX_TOOL


def test_the_startup_check_runs_a_program_through_the_policy_path(monkeypatch):
    # Review 9: bwrap can start Python while a policy child can't make its own namespaces (they don't nest deep
    # enough); the startup check then stops with the program's error, not "bwrap" and every program failing later.
    monkeypatch.setattr(cadquery_render, "os_sandbox", lambda: "bwrap")
    monkeypatch.setattr(cadquery_render.sys, "platform", "linux")
    monkeypatch.setattr(cadquery_render, "_read_setting", lambda path: "")
    ran = []

    def failing(code, **kwargs):
        ran.append((code, kwargs))
        return cadquery_render.RenderResult(ok=False, error="sandbox_failed: could not make the PID namespace",
                                            error_kind="sandbox_failed")

    monkeypatch.setattr(cadquery_render, "run_program", failing)
    with pytest.raises(cadquery_render.SandboxUnavailable,
                       match=r"bwrap sandbox starts.*sandbox_failed.*PID namespace.*in a container.*allow_unsandboxed"):
        cadquery_render.require_sandbox()
    with pytest.raises(cadquery_render.SandboxUnavailable) as refused:
        cadquery_render.require_sandbox()
    assert str(refused.value).count("sandbox_failed") == 1, refused.value  # the kind is named once
    assert ran and ran[0][1].get("allow_unsandboxed", False) is False  # through the sandbox, never around it
    monkeypatch.setattr(cadquery_render, "run_program",
                        lambda code, **kwargs: cadquery_render.RenderResult(ok=True, iou=None))
    assert cadquery_render.require_sandbox() == "bwrap"


def test_a_killed_trainers_runtime_directory_is_removed_at_the_next_start(tmp_path, monkeypatch):
    gone = 2**30  # above pid_max on Linux and macOS, so never a live process (a reaped pid could be reused)
    monkeypatch.setattr(cadquery_render.tempfile, "gettempdir", lambda: str(tmp_path))
    stale, young, alive, other = (tmp_path / f"cadq-run-{gone}-ab", tmp_path / f"cadq-run-{gone}-ef",
                                  tmp_path / f"cadq-run-{os.getppid()}-cd", tmp_path / "cadq-run-abc")
    old = time.time() - 2 * cadquery_render._STALE_DIR_AGE_S
    for path in (stale, young, alive, other):
        path.mkdir()
        (path / "cadquery_render.py").write_text("x")
        (path / "cadquery_render.py").chmod(0o444)
        if path is not young:
            os.utime(path, (old, old))
        path.chmod(0o555)
    try:
        cadquery_render._remove_stale_runtime_dirs()
        assert not stale.exists()  # its trainer is gone and it is old
        assert young.exists() and alive.exists() and other.exists()  # too young, trainer alive, not a runtime dir
    finally:
        for path in (young, alive, other):
            path.chmod(0o755)


@needs_cadquery
def test_the_ocp_load_check_passes_where_cadquery_works():
    pytest.importorskip("chz")
    pytest.importorskip("torch")
    from recipes.cad_tool_rl import train

    assert train._ocp_load_error() is None


# Runs only in an environment with chz and torch but without cadquery (neither of the usual test venvs); the
# monkeypatched test above covers the same error everywhere.
@pytest.mark.skipif(HAS_CADQUERY, reason="cadquery is installed")
def test_without_the_cad_extra_the_default_fails_at_startup_and_the_stub_still_builds():
    pytest.importorskip("chz")
    pytest.importorskip("torch")
    from recipes.cad_tool_rl import train

    with pytest.raises(ImportError, match="cortex-training"):
        train.main(train.Config())
    assert train._problem(train.Config(renderer="stub"), 0)["program"]


def test_unknown_renderer_is_refused():
    pytest.importorskip("chz")
    pytest.importorskip("torch")
    from recipes.cad_tool_rl import train

    with pytest.raises(ValueError, match="renderer must be one of"):
        train.main(train.Config(renderer="vtk"))


def test_the_config_file_records_the_renderer(tmp_path):
    pytest.importorskip("chz")
    pytest.importorskip("torch")
    ml_log = pytest.importorskip("tinker_cookbook.utils.ml_log")
    from recipes.cad_tool_rl import train

    logger = ml_log.setup_logging(log_dir=str(tmp_path), config=train.Config(renderer="cadquery"))
    logger.close()
    dumped = json.loads((tmp_path / "config.json").read_text())
    assert dumped["renderer"] == "cadquery" and dumped["renderer_name"] is None
    assert dumped["target_text"] == "bbox"


def test_an_unknown_target_text_is_refused():
    pytest.importorskip("chz")
    pytest.importorskip("torch")
    from recipes.cad_tool_rl import train

    with pytest.raises(ValueError, match="target_text must be one of"):
        train.main(train.Config(renderer="cadquery", target_text="some"))


def test_a_negative_program_log_cap_is_refused():
    pytest.importorskip("chz")
    pytest.importorskip("torch")
    from recipes.cad_tool_rl import train

    with pytest.raises(ValueError, match="cadquery_program_log_max_mb must be 0"):
        train.main(train.Config(renderer="cadquery", cadquery_program_log_max_mb=-1))


# --- train.main on the CadQuery task against a fake client ------------------------------------------------------


@needs_cadquery
def test_train_main_runs_the_cadquery_task_and_logs_its_metrics(monkeypatch, tmp_path):
    from recipes.cad_tool_rl import train
    from tests import test_cad_tool_rl as stub_tests

    salt = "fixed-test-salt-4d2e"
    reference = make_target(0, salt).program

    first_chunks = []

    class _Client(stub_tests._TrainClient):

        def generate(self, job_id, *, prompts, sampling_params):
            results = []
            for prompt in prompts:
                ids = []
                for chunk in prompt.chunks:
                    ids += [1, 1] if isinstance(chunk, self._image) else list(chunk.tokens)
                # Turn 0 (a fresh prompt) writes a broken program, later turns (extended prompts that keep the
                # first chunk) the seed-0 reference, so some programs fail and some run.
                first = not any(chunk is prompt.chunks[0] for chunk in first_chunks)
                first_chunks.append(prompt.chunks[0])
                program = "result = (" if first else reference
                text = f"<program>\n```python\n{program}\n```\n</program>"
                self.replies += 1
                results.append({"prompt_token_ids": ids, "token_ids": [ord(c) for c in text + "<e>"], "text": text})
            return self._queue("generate", {"results": results})

    monkeypatch.setattr(train, "_CADQUERY_PROBLEMS", {})
    client, logged = _Client(), []
    train = stub_tests._patched_train(monkeypatch, client, logged)
    monkeypatch.setattr(train, "_new_target_salt", lambda: salt)
    config = stub_tests._config(
        train, tmp_path, renderer="cadquery", max_turns=2, n_train=1, n_test=1, use_sampler_logprobs=False,
        allow_unsandboxed=UNSANDBOXED,
    )
    train.main(config)
    # The salt stays in memory: no file the run wrote (config.json, logs) and no logged metric holds it.
    assert not any(salt in path.read_text(errors="ignore") for path in tmp_path.rglob("*") if path.is_file())
    assert salt not in json.dumps(logged)
    (step0, metrics), (step_end, final) = logged
    assert step0 == 0 and step_end == 1
    assert metrics["task/renderer_cadquery"] == 1.0 and final["task/renderer_cadquery"] == 1.0
    assert metrics["task/target_text_bbox"] == 1.0 and final["task/target_text_bbox"] == 1.0
    # The final line is eval-only: no training keys, so it doesn't read as an extra training step.
    assert all(key.startswith(("eval/", "task/")) for key in final), sorted(final)
    assert "progress/batch" not in final and "reward/mean" not in final and "eval/reward_mean" in final
    # Each episode's turn 0 fails (syntax error) and turn 1 runs the seed-0 reference.
    assert metrics["cadquery/programs"] == 4 and metrics["cadquery/program_ok_rate"] == 0.5
    assert metrics["cadquery/iou_mean_ok"] == pytest.approx(1.0, abs=1e-6)
    assert metrics["reward/mean"] == pytest.approx(1.0, abs=1e-6)
    assert "eval/reward_mean" in metrics and "eval/cadquery/program_ok_rate" in final
    # Every program that ran is in the program log, with its text, result kind and reward.
    records = [json.loads(line) for line in (tmp_path / train.PROGRAM_LOG).read_text().splitlines()]
    trained = [record for record in records if record["split"] == "train"]
    assert len(trained) == 4 and {record["step"] for record in trained} == {0}
    expected = sorted(["result = ("] * 2 + [reference.strip()] * 2)
    assert sorted(record["program"].strip() for record in trained) == expected
    for record in trained:
        broken = record["program"].strip() == "result = ("
        assert record["ok"] is not broken and (record["error_kind"] == "syntax_error") is broken, record
        assert record["reward"] == (0.0 if broken else pytest.approx(1.0, abs=1e-6)), record
    assert {record["step"] for record in records if record["split"] == "eval"} == {0, 1}
    # Every turn's prompt carried the target's four views plus the renders shown so far.
    kwargs = client.payload["kwargs"]
    assert len(kwargs["image_bytes"]) == kwargs["image_row_ids"].numel() > 0


def test_the_program_log_can_be_turned_off(tmp_path):
    pytest.importorskip("chz")
    pytest.importorskip("torch")
    import types

    from recipes.cad_tool_rl import cadquery_task, train

    tool = cadquery_task.CadQueryTool(target={"solid": None, "frame": None})
    tool.programs.append("result = 1\n")
    tool.results.append(cadquery_render.RenderResult(ok=False, error="missing_result: x", error_kind="missing_result"))
    episodes = [types.SimpleNamespace(tool=tool, problem={"seed": 7}), types.SimpleNamespace(tool=None, problem={})]
    on = train.Config(renderer="cadquery", log_path=str(tmp_path / "on"))
    off = train.Config(renderer="cadquery", log_path=str(tmp_path / "off"), cadquery_program_log=False)
    assert on.cadquery_program_log  # on by default
    for config in (on, off):
        os.makedirs(config.log_path)
        train._log_programs(config, episodes, 3, "train")
    (record,) = [json.loads(line) for line in (tmp_path / "on" / train.PROGRAM_LOG).read_text().splitlines()]
    assert record == {"step": 3, "split": "train", "seed": 7, "episode": 0, "call": 0, "program": "result = 1\n",
                      "ok": False, "error_kind": "missing_result", "reward": 0.0, "error": "missing_result: x",
                      "seconds": 0.0}
    assert not (tmp_path / "off" / train.PROGRAM_LOG).exists()


def test_the_program_log_stops_at_its_cap(tmp_path, caplog):
    pytest.importorskip("chz")
    pytest.importorskip("torch")
    import types

    from recipes.cad_tool_rl import cadquery_task, train

    tool = cadquery_task.CadQueryTool(target={"solid": None, "frame": None})
    for _ in range(10):
        tool.programs.append("x" * 1000 + "\n")
        tool.results.append(cadquery_render.RenderResult(ok=False, error="e", error_kind="missing_result"))
    episodes = [types.SimpleNamespace(tool=tool, problem={"seed": 7})]
    config = train.Config(renderer="cadquery", log_path=str(tmp_path), cadquery_program_log_max_mb=5000 / 2**20)
    assert train.Config().cadquery_program_log_max_mb == 256.0  # capped by default
    with caplog.at_level("WARNING"):
        for step in range(3):
            train._log_programs(config, episodes, step, "train")
    log = tmp_path / train.PROGRAM_LOG
    records = [json.loads(line) for line in log.read_text().splitlines()]
    assert 0 < len(records) < 10 and log.stat().st_size <= 5000  # whole lines only, never past the cap
    assert sum("cadquery_program_log_max_mb" in message for message in caplog.messages) == 1  # warned once
    uncapped = train.Config(renderer="cadquery", log_path=str(tmp_path / "all"), cadquery_program_log_max_mb=0)
    os.makedirs(uncapped.log_path)
    train._log_programs(uncapped, episodes, 0, "train")
    assert len((tmp_path / "all" / train.PROGRAM_LOG).read_text().splitlines()) == 10
