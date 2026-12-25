"""Run a policy-written CadQuery program in a sandbox, then score and render its solid in a separate process.

The real task of this recipe and its default (``renderer="cadquery"``). A program is Python that builds a part with CadQuery and
assigns the final solid to ``result`` (a ``cq.Workplane`` or a ``cq.Shape``). :func:`run_program` checks it, runs it,
and returns a :class:`RenderResult`: whether it ran, a short named error for the next turn's text when it did not,
shaded PNG views of the solid, the solid as a BREP string, its volume and bounding box, and, when a target solid is
given, the volume IoU with it. :func:`run_program` never raises.

Three long-lived worker processes import CadQuery once each and fork a fresh child per request (at most one per
CPU at a time), so no state carries from one program to the next and a call costs no import. Each worker is a fork
server that never holds a request: the trainer sends it a request's id and deadline with two pipes attached
(``SCM_RIGHTS`` on a datagram socket), and the forked child reads its request from one and writes its result to the
other, with the trainer at both ends. So every child starts from a process image that has held no program, target
or result. The design assumes a program can run any Python inside the sandbox (the source check has bypasses).

- The **program worker** forks a child per policy program. The child runs the program and sends back only a BREP
  string (or an error). Nothing it sends is trusted: the trainer checks the types, caps the size, and passes the
  BREP on.
- The **reference worker** does the same for the targets' reference programs (``_reference=True``, from
  ``Target.build``), so no process that runs policy code ever holds a target's program.
- The **scorer worker** never runs policy code. Its child loads the BREP, checks that it is a valid solid, measures
  it, computes the IoU with the target, and renders the views. A program that patches CadQuery (``cq.Shape.Volume =
  ...``) changes only its own forked child. The scorer runs every code path once before it forks, so its children
  import nothing from disk; with the OS sandbox below, a program can't write the files they would import either.

Results travel over pipes only, and no process can write a file. A worker that dies is started again, and the
requests it had in flight are sent once more.

Sandbox, in layers (the OS sandbox and the process limits are the boundary; the source check is a speed bump):

- OS sandbox around each worker and every child it forks. Each worker starts from a read-only copy of this module in
  a fresh runtime directory, with an allow-listed environment (``PATH``, ``HOME``/``TMPDIR`` pointing at that
  directory, locale and thread counts; nothing of the trainer's). macOS: ``sandbox-exec`` with a deny-default
  profile: reads only of the Python prefix, the venv's site-packages (and the packages CadQuery imports, where they
  sit elsewhere), the system paths the interpreter needs (of ``/dev`` only ``null``, ``zero``, ``random`` and
  ``urandom``: no terminal or ``/dev/ptmx``) and the runtime directory; no file writes at all (only
  ``/dev/null``); no network, no ``shm_open``/``sem_open``, ``shmat`` or ``msgsnd``, signals only to the process
  itself and its children, and no ``setpriority`` on any process (tested). Linux (tested with bubblewrap 0.13 on
  aarch64 and x86_64): ``bwrap`` binding read-only only those paths, with new user, PID, network, IPC and UTS namespaces, its
  own root, ``/dev`` and ``/dev/shm`` remounted read-only (so no path is writable), an empty read-only ``/dev/pts``
  (so no pty can be opened, whatever the access mode), killed when the trainer process
  exits (``--die-with-parent``, which follows the starting thread: each worker is started by its own reader thread,
  which lives as long as the worker; on both systems each worker also exits within a second once its parent
  changes, since macOS has no die-with-parent). Each policy program's child then gets a user, PID and IPC namespace
  of its own, where it is pid 2 under an init that holds nothing, so no pid it can pass to a system call names the
  worker, another worker or a sibling, and no IPC object outlives it. It drops its capabilities, may hold at most
  :data:`POLICY_MAX_FILES` open files, and runs under a seccomp allow-list (:data:`_POLICY_SYSCALLS`; ``EPERM`` for
  anything else, so no sockets, pipes, IPC, keyrings, io_uring and the like; ``openat``/``open`` only read-only and
  ``futex`` only private, so no write to a ``/proc`` knob of bwrap's init and no futex shared with a sibling).
  Scorer and reference children run under a deny-list filter (:data:`_REFUSED_SYSCALLS`).
  Both refuse ``kill`` and its relatives, ``process_vm_readv``/``writev``, ``prlimit``, the ``sched_set*`` calls,
  ``setpriority`` and ``ioprio_set`` for any pid but the child's own, and SIGIO ownership (``F_SETOWN``,
  ``F_SETSIG``, ``FIOSETOWN``, ``SIOCSPGRP``) (64-bit x86_64 and aarch64). Under bwrap a child that can't make its
  namespaces, drop its capabilities or install its filter refuses to run (``sandbox_failed``). The interpreter
  path is made absolute (not resolved) first. The recipe's directory (``targets.py``), the user's files and the
  trainer's logs are not readable. Where neither works, :func:`run_program` fails with ``sandbox_unavailable``
  unless ``allow_unsandboxed=True``, and then warns once.
- macOS also denies every process-info route to another process (``process-info*`` except on itself, and the
  ``kern.proc`` sysctls, so no ``KERN_PROCARGS2`` command line or environment, process table, working directory or
  open files of another pid; tested). What macOS can't hide: the name of every file on the volume (by object id,
  ``fsgetpath``) and any path's size and times (not directory listings or contents), live pids (kqueue
  ``EVFILT_PROC`` can probe and watch them), and memory (no limit), so run untrusted or adversarial policies on
  Linux or in a container. ``fcntl(F_SETOWN)`` on another process of the user also works there, but macOS has no
  ``F_SETSIG``, so it can only send SIGIO or SIGURG, which every process ignores unless it installs a handler (the
  workers don't). And
  ``shmget``, ``msgget`` and ``semget`` work there (no profile rule gates them): their objects outlive the run.
- Per child: its own process group, killed (``SIGKILL`` to the group) when it ends or at ``timeout_s``;
  ``RLIMIT_CPU`` of ``timeout_s``; ``RLIMIT_NPROC`` of 0, so it can't fork or spawn processes; ``RLIMIT_FSIZE`` of
  64 MB; stdin, stdout and stderr on ``/dev/null``. A child that can't set the CPU, NPROC or FSIZE limit refuses to
  run (``sandbox_failed``). At the deadline the worker kills the child itself as well as its group (a child can
  leave its group), answers at once, and reaps it from a ``SIGCHLD``-driven, non-blocking sweep; it signals only
  children it has not reaped, whose pids can't have been reused.
- ``RLIMIT_AS``: ``memory_limit_mb`` of address space beyond what the worker mapped, on Linux. macOS does not
  enforce ``RLIMIT_AS``, so there is no memory limit there.
- Source check before anything runs (:func:`check_source`): imports outside ``cadquery``, ``math`` and ``numpy``,
  ``from`` imports of modules (``from cadquery.occ_impl.exporters import os``) and star imports, dunder names and
  attributes (``__import__``), attributes named like system modules (``os``, ``sys``, ``subprocess``, ...) or
  numpy's file and pickle routes (``load``, ``memmap``, ``fromfile``, ...), the ``allow_pickle`` and ``mmap_mode``
  keywords, and calls of ``eval``, ``exec``, ``open``, ``getattr``, ``setattr`` and similar builtins are refused by
  name. It does **not** limit what a program can do: Python offers many routes around a static check.
- The scorer refuses a result of more than :data:`MAX_SOLIDS` solids or :data:`MAX_FACES` faces (``too_complex``)
  before any boolean, and the error text sent back to the policy is one line of at most :data:`MAX_ERROR_CHARS`
  characters with paths replaced by ``<path>``.
- Residual: the scorer child parses the program's BREP in OCCT's C++ code (no memory limit on macOS); a bug there
  could let a program set its own score. That child holds only this program's solid and the target's.

Rendering is a vectorised numpy z-buffer rasteriser over ``Shape.tessellate()`` (no GL, no display): four
orthographic views (iso, front, top, right) with two-sided Lambert shading, ``image_size`` pixels square, grey PNG.
The same solid gives the same bytes on the same platform; tessellation can differ in the last bits across OCCT
builds.

Reward (:func:`volume_iou`, and the ``iou`` field of a run against a target): vol(A ∩ B) / vol(A ∪ B), with the
intersection from an OCCT boolean and the union as vol(A) + vol(B) - vol(A ∩ B), after translating both solids so
their bounding-box centres meet (``align_centres=True``, the default; scale and orientation are not aligned). A
result of several solids is fused into one first (overlaps count once). Both solids must pass ``isValid()``; a
boolean that raises, returns an invalid shape or a volume outside [0, min(vol A, vol B)] counts as failed and scores
0, or, with ``chamfer_fallback=True``, a Chamfer score on sampled surface points (``metric="chamfer"``).
"""

from __future__ import annotations

import array
import ast
import atexit
import base64
import errno
import itertools
import json
import logging
import os
import re
import shutil
import signal
import socket
import struct
import subprocess
import sys
import tempfile
import threading
import time
import warnings
from concurrent.futures import Future
from concurrent.futures import TimeoutError as FutureTimeout
from dataclasses import dataclass, field

logger = logging.getLogger(__name__)

ALLOWED_MODULES = ("cadquery", "math", "numpy")
VIEWS = ("iso", "front", "top", "right")
# The axis views carry scale, drawn on the background only (below the part's darkest grey, 60), in world
# millimetres from the origin, so the target's and the policy's views (drawn in the same frame) share it: a grid
# line every GRID_MM (grey 24), a brighter one every GRID_MAJOR_MM (40), the lines through the origin brightest
# (52), and rulers on the bottom and left edges with a tick every 1 mm (every 5 mm where 1 mm is under 3 pixels),
# longer every 5 mm and longest every 10 mm (grey 52).
SCALED_VIEWS = ("front", "top", "right")
GRID_MM = 10.0
GRID_MAJOR_MM = 50.0
GRID_GREY = (24.0, 40.0, 52.0)
DEFAULT_IMAGE_SIZE = 256
DEFAULT_TIMEOUT_S = 20.0
DEFAULT_SCORE_TIMEOUT_S = 120.0
DEFAULT_IMPORT_TIMEOUT_S = 180.0
DEFAULT_MEMORY_LIMIT_MB = 4096
# Builtins a program may not call: they read files, evaluate strings or reach attributes by name.
_REFUSED_CALLS = frozenset(
    {
        "eval", "exec", "compile", "open", "input", "breakpoint", "help",
        "getattr", "setattr", "delattr", "globals", "locals", "vars", "memoryview",
    }
)
# Attribute names that are system modules reachable through other modules (``cq.occ_impl.exporters.os``).
_REFUSED_ATTRIBUTES = frozenset(
    {
        "os", "sys", "subprocess", "tempfile", "io", "pathlib", "ctypes", "shutil", "socket", "importlib",
        "builtins", "signal", "multiprocessing", "threading", "gc", "inspect", "resource", "posix", "nt",
    }
)
# Attribute names that read or write files or unpickle (``np.load(..., allow_pickle=True)``, ``np.memmap``,
# ``np.lib.format.read_array(BytesIO(...), True)``).
_REFUSED_IO_ATTRIBUTES = frozenset(
    {
        "load", "loads", "memmap", "save", "savez", "savez_compressed", "savetxt", "loadtxt", "genfromtxt",
        "fromfile", "tofile", "fromregex", "DataSource", "ctypeslib", "importers", "open_memmap", "lib",
        "read_array", "read_array_header_1_0", "read_array_header_2_0", "BytesIO", "StringIO", "pickle",
        "unpickler", "Unpickler",
    }
)
# Keyword arguments a program may not pass.
_REFUSED_KEYWORDS = frozenset({"allow_pickle", "fix_imports", "mmap_mode"})
# The error text sent back to the policy: its first line, paths replaced by <path>, at most this long.
MAX_ERROR_CHARS = 300
# The most a worker child may send back (a BREP or the rendered views), and the most a file it writes may hold.
MAX_OUTPUT_BYTES = 64 * 1024 * 1024
MAX_FILE_BYTES = 64 * 1024 * 1024
# The largest solid a program may return (a BREP string), and the most solids and faces the scorer takes from it
# before any boolean operation.
MAX_BREP_CHARS = 8 * 1024 * 1024
# The most the trainer reads back from a program or reference child: a BREP, doubled for JSON escaping, plus room for
# the rest of the result (the scorer, which runs no policy code, may send up to MAX_OUTPUT_BYTES for its images).
MAX_PROGRAM_RESULT_BYTES = 2 * MAX_BREP_CHARS + (1 << 16)
# A result is one flat JSON object (a BREP holds no brackets); a payload with more ``{``/``[`` bytes than this is
# refused before it is parsed, so a child can't make the trainer build millions of objects.
MAX_RESULT_BRACKETS = 512
MAX_SOLIDS = 256
MAX_FACES = 20000
# Error kinds a program child may report; anything else it reports becomes ``runtime_error``.
_PROGRAM_KINDS = frozenset(
    {
        "syntax_error", "disallowed_import", "runtime_error", "memory_limit", "missing_result", "bad_result_type",
        "empty_result", "sandbox_failed",
    }
)
# Error kinds the scorer's child may report about a solid.
_SCORER_KINDS = frozenset({"no_solid", "invalid_solid", "no_volume", "too_complex", "sandbox_failed"})
_METRICS = frozenset({"volume_iou", "chamfer", "failed"})



@dataclass
class RenderResult:
    """What one program run gave back.

    ``ok`` is True when the program ran and ``result`` held a valid solid with volume. Otherwise ``error`` is a short
    message starting with a named kind (``kind: detail``; the kind is also in ``error_kind``), meant for the next
    turn's text. ``images`` holds one PNG per name in :data:`VIEWS`; ``brep`` the solid as a BREP string; ``volume``
    and ``bbox`` its volume and bounding box. ``iou`` and ``metric`` are set when the run was given a target
    (``metric`` is ``"volume_iou"``, ``"chamfer"`` or ``"failed"``); a failed program scores 0. Every field except
    ``brep`` comes from the scorer worker, which never runs policy code.
    """

    ok: bool
    error: str | None = None
    error_kind: str | None = None
    images: list[bytes] = field(default_factory=list)
    brep: str | None = None
    volume: float | None = None
    bbox: tuple[float, float, float, float, float, float] | None = None
    iou: float | None = None
    metric: str | None = None
    seconds: float = 0.0

    @property
    def reward(self) -> float:
        """The score against the target: ``iou`` when the program ran and was scored, else 0."""
        return float(self.iou) if self.ok and self.iou is not None else 0.0


class SandboxUnavailable(RuntimeError):
    """No OS sandbox works on this host, and ``allow_unsandboxed`` was not set."""


class _Malformed(Exception):
    """A worker child sent something that is not a well-formed result."""


# An absolute path (not preceded by a word character, so `1/0` and `a/b` stay).
_PATH = re.compile(r"(?<![\w.~-])(?:/[^\s'\"()\[\]{},:;]+)+")


def _short(text: str) -> str:
    """The text as sent to the policy: its first non-empty line, absolute paths as ``<path>``, capped in length."""
    lines = [line for line in str(text).splitlines() if line.strip()]
    text = _PATH.sub("<path>", " ".join(lines[0].split()) if lines else "")
    return text if len(text) <= MAX_ERROR_CHARS else text[: MAX_ERROR_CHARS - 3] + "..."


def _failed(kind: str, detail: str = "", *, scored: bool = False) -> RenderResult:
    message = _short(f"{kind}: {detail}") if detail else kind
    metric = ("scorer_timeout" if kind == "scorer_timeout" else "failed") if scored else None
    return RenderResult(ok=False, error=message, error_kind=kind, iou=0.0 if scored else None, metric=metric)


# ---------------------------------------------------------------------------------------------------------------
# Source check (a speed bump, not a security boundary)


class SourceRefused(ValueError):
    """The program uses a construct the source check refuses; ``kind`` names which."""

    def __init__(self, kind: str, detail: str):
        """A refusal of ``kind`` with a one-line ``detail``."""
        super().__init__(f"{kind}: {detail}")
        self.kind = kind
        self.detail = detail


def check_source(code: str) -> None:
    """Refuse a program before it runs: syntax errors, imports outside the allow-list, dunders, refused names.

    This is not a security boundary; the child's process limits and the network sandbox are.

    Raises:
        SourceRefused: ``kind`` is ``syntax_error``, ``disallowed_import``, ``dunder_access``,
            ``disallowed_attribute`` or ``disallowed_call``.
    """
    try:
        tree = ast.parse(code, filename="<program>", mode="exec")
    except SyntaxError as exc:
        raise SourceRefused("syntax_error", f"line {exc.lineno}: {exc.msg}") from None
    except ValueError as exc:  # null bytes in the source
        raise SourceRefused("syntax_error", str(exc)) from None
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                _check_module(alias.name, node.lineno)
        elif isinstance(node, ast.ImportFrom):
            if node.level:
                raise SourceRefused("disallowed_import", f"line {node.lineno}: relative imports are not allowed")
            _check_module(node.module or "", node.lineno)
            for alias in node.names:
                _check_imported_name(node.module or "", alias.name, node.lineno)
        elif isinstance(node, ast.Attribute) and node.attr.startswith("__"):
            raise SourceRefused("dunder_access", f"line {node.lineno}: attribute {node.attr!r}")
        elif isinstance(node, ast.Attribute) and node.attr in _REFUSED_ATTRIBUTES | _REFUSED_IO_ATTRIBUTES:
            raise SourceRefused("disallowed_attribute", f"line {node.lineno}: attribute {node.attr!r}")
        elif isinstance(node, ast.keyword) and node.arg in _REFUSED_KEYWORDS:
            raise SourceRefused("disallowed_call", f"line {node.value.lineno}: keyword {node.arg!r}")
        elif isinstance(node, ast.Name) and node.id.startswith("__"):
            raise SourceRefused("dunder_access", f"line {node.lineno}: name {node.id!r}")
        elif isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in _REFUSED_CALLS:
            raise SourceRefused("disallowed_call", f"line {node.lineno}: {node.func.id}() is not allowed")


def _check_imported_name(module: str, name: str, lineno: int) -> None:
    # `from cadquery.occ_impl.exporters import os` names an allowed module but imports a system one.
    if name == "*":
        raise SourceRefused("disallowed_import", f"line {lineno}: `from {module} import *` is not allowed")
    refused = _REFUSED_ATTRIBUTES | _REFUSED_IO_ATTRIBUTES | _REFUSED_CALLS
    if name in refused or name.startswith("__"):
        raise SourceRefused("disallowed_import", f"line {lineno}: importing {name!r} from {module!r} is not allowed")
    if _is_submodule(module, name):
        raise SourceRefused("disallowed_import", f"line {lineno}: {name!r} from {module!r} is a module")


def _is_submodule(module: str, name: str) -> bool:
    """Whether ``module.name`` is a module or package on disk (found without importing anything)."""
    import importlib.util

    top, *rest = module.split(".")
    try:
        spec = importlib.util.find_spec(top)
    except (ImportError, ValueError):
        return False
    if spec is None or not spec.submodule_search_locations:
        return False
    for base in spec.submodule_search_locations:
        folder = os.path.join(base, *rest)
        try:
            entries = os.listdir(folder)
        except OSError:
            continue
        for entry in entries:
            stem = entry.split(".", 1)[0]
            module_file = entry.endswith((".py", ".pyc", ".so", ".pyd"))
            if stem == name and (module_file or os.path.isdir(os.path.join(folder, entry))):
                return True
    return False


def _check_module(name: str, lineno: int) -> None:
    if name.split(".")[0] not in ALLOWED_MODULES:
        allowed = ", ".join(ALLOWED_MODULES)
        raise SourceRefused("disallowed_import", f"line {lineno}: {name!r} (allowed: {allowed})")


# ---------------------------------------------------------------------------------------------------------------
# OS sandbox selection

_SANDBOX_CACHE: dict[str, str | None] = {}
_WARNED_UNSANDBOXED = False


def _sbpl_string(text: str) -> str:
    return '"' + text.replace("\\", "\\\\").replace('"', '\\"') + '"'


# What a worker may read besides the Python installation (macOS: dyld's shared cache and the system libraries).
# Of /dev only the four nodes the interpreter reads, not the user's terminals (/dev/ttys*) or /dev/ptmx; of /usr only
# the system's libraries and data, not /usr/local (Homebrew on Intel, device-management tools and their settings).
# The rest are sealed system directories. read_paths() adds the Python installation wherever it lives.
_MACOS_READS = (
    "/System", "/usr/lib", "/usr/share", "/private/var/db/dyld", "/dev/null", "/dev/zero", "/dev/random", "/dev/urandom",
)
# Linux: bound read-only into the sandbox when present (the dynamic loader, libc and their configuration).
_LINUX_READS = (
    "/usr", "/lib", "/lib64", "/lib32", "/bin", "/sbin", "/etc/ld.so.cache", "/etc/ld.so.conf",
    "/etc/ld.so.conf.d", "/etc/localtime",
)
_RUNTIME: dict[str, str] = {}
_RUNTIME_LOCK = threading.Lock()


def runtime_dir() -> str:
    """A read-only directory holding a copy of this module, from which the workers run (made once per process).

    The workers start from here rather than from the recipe directory, so the OS sandbox can keep the recipe (the
    target generator), the repository and the run's logs unreadable.

    Returns:
        The directory's real path.
    """
    with _RUNTIME_LOCK:
        if "dir" not in _RUNTIME:
            _remove_stale_runtime_dirs()
            path = os.path.realpath(tempfile.mkdtemp(prefix=f"cadq-run-{os.getpid()}-"))
            script = os.path.join(path, "cadquery_render.py")
            shutil.copyfile(os.path.abspath(__file__), script)
            os.chmod(script, 0o444)
            os.chmod(path, 0o555)
            _RUNTIME["dir"] = path
        return _RUNTIME["dir"]


_STALE_DIR_AGE_S = 300.0  # a runtime directory younger than this is never removed by another trainer


def _remove_stale_runtime_dirs() -> None:
    """Remove the runtime directories of this user's trainers that are gone (killed before their exit handler ran).

    A directory is named for its trainer's pid; one whose pid is still alive (or was reused) is left alone, and so
    is one younger than ``_STALE_DIR_AGE_S`` seconds: a trainer in another PID namespace that shares this ``/tmp``
    shows a pid that means nothing here, and the age check keeps its directory while it starts.
    """
    root = tempfile.gettempdir()
    try:
        names = os.listdir(root)
    except OSError:
        return
    for name in names:
        match = re.fullmatch(r"cadq-run-(\d+)-[^/]+", name)
        if not match or int(match.group(1)) == os.getpid():
            continue
        path = os.path.join(root, name)
        try:
            info = os.lstat(path)
            if info.st_uid != os.getuid() or not os.path.isdir(path) or os.path.islink(path):
                continue
            if time.time() - info.st_mtime < _STALE_DIR_AGE_S:
                continue  # too young to judge
            os.kill(int(match.group(1)), 0)
            continue  # its trainer is alive
        except ProcessLookupError:
            pass
        except OSError:  # not ours to judge (another user's pid) or unreadable
            continue
        try:
            os.chmod(path, 0o755)
        except OSError:
            continue
        shutil.rmtree(path, ignore_errors=True)


def _remove_runtime_dir() -> None:
    path = _RUNTIME.pop("dir", None)
    if path:
        try:
            os.chmod(path, 0o755)
        except OSError:
            pass
        shutil.rmtree(path, ignore_errors=True)


def read_paths() -> list[str]:
    """What a worker may read in the OS sandbox, besides the system paths: the Python installation and packages.

    The interpreter's prefixes (the virtual environment and the base installation) and the directories of the
    packages the workers import (when one lies outside the prefixes). Real paths, de-duplicated.

    Returns:
        The paths.
    """
    import importlib.util

    paths = {os.path.realpath(p) for p in (sys.prefix, sys.base_prefix, sys.exec_prefix, sys.base_exec_prefix)}
    for name in ("cadquery", "OCP", "numpy", "PIL", "scipy"):
        try:
            spec = importlib.util.find_spec(name)
        except (ImportError, ValueError):
            continue
        if spec is None:
            continue
        locations = list(spec.submodule_search_locations or []) or ([os.path.dirname(spec.origin)] if spec.origin else [])
        for location in locations:
            real = os.path.realpath(location)
            if not any(real == p or real.startswith(p + os.sep) for p in paths):
                paths.add(real)
    return sorted(paths)


def _fence_problem(paths: list[str]) -> str | None:
    """Why the read fence would not hide the recipe directory or the user's home, or None."""
    recipe = os.path.realpath(os.path.dirname(os.path.abspath(__file__)))
    home = os.path.realpath(os.path.expanduser("~"))
    for path in paths:
        if path in ("/", home) or recipe == path or recipe.startswith(path + os.sep):
            return f"the Python installation at {path} contains the recipe directory or the home directory"
    return None


def _python() -> str:
    """The interpreter the workers run: ``sys.executable`` made absolute, not resolved.

    A relative path (``../venv/bin/python``) would pass through directories the sandbox does not mount, and resolving
    the venv's symlink would leave the venv (and its site-packages) behind.
    """
    return os.path.abspath(sys.executable)


def _profile(run_dir: str) -> str:
    # Everything denied unless allowed: no network, no writes (but /dev/null), reads only of the system libraries,
    # the Python installation and the worker's own read-only copy of this module, signals only to the process itself
    # and its children, no POSIX shared memory, no Mach services (Launch Services, preferences, other daemons).
    reads = " ".join(f"(subpath {_sbpl_string(path)})" for path in (*_MACOS_READS, *read_paths(), run_dir))
    executables = " ".join(
        f"(literal {_sbpl_string(path)})" for path in sorted({_python(), os.path.realpath(_python())})
    )
    return (
        "(version 1)(deny default)"
        "(allow process-fork)"
        f"(allow process-exec {executables})"
        "(allow file-read-metadata)"
        f'(allow file-read-data (literal "/") {reads})'
        "(allow file-map-executable)"
        '(allow file-write-data (literal "/dev/null"))(allow file-ioctl (literal "/dev/null"))'
        "(allow sysctl-read)"
        # Under (deny default) the process-info operations are not denied unless named, and kern.proc.* sysctls
        # (KERN_PROCARGS2: another process's command line and environment; KERN_PROC_ALL: the process table) need
        # both rules below: on macOS 27 neither alone stops the KERN_PROCARGS2 read (a live test checks both).
        "(deny process-info*)(allow process-info* (target self))"
        '(deny sysctl-read (sysctl-name-prefix "kern.proc"))'
        "(allow signal (target self))(allow signal (target children))"
    )


def sandbox_command(kind: str | None, run_dir: str | None = None) -> list[str]:
    """The command prefix that runs a worker in the OS sandbox ``kind``, with nothing writable.

    ``run_dir`` (default :func:`runtime_dir`) is the read-only directory the worker starts from.

    Returns:
        The prefix (empty for ``kind=None``).
    """
    run_dir = os.path.realpath(run_dir or runtime_dir())
    if kind == "sandbox-exec":
        return [shutil.which("sandbox-exec") or "sandbox-exec", "-p", _profile(run_dir)]
    if kind == "bwrap":
        # Only the system libraries, the Python installation and the run directory, all read-only; a private /dev
        # (its /dev/shm read-only) and /proc; new user, PID, network, IPC, UTS and cgroup namespaces; the whole tree
        # killed when the thread that starts bwrap exits (see _Worker._reader) or the trainer does. After the binds,
        # bwrap's own root (a tmpfs, so /tmp and every path not bound would be writable and could fill memory) and
        # /dev are remounted read-only: nothing is writable.
        command = [shutil.which("bwrap") or "bwrap", "--unshare-all", "--die-with-parent", "--new-session"]
        for path in _LINUX_READS:
            command += ["--ro-bind-try", path, path]
        for path in read_paths():
            command += ["--ro-bind", path, path]
        command += ["--ro-bind", run_dir, run_dir, "--dev", "/dev", "--proc", "/proc",
                    "--tmpfs", "/dev/shm", "--remount-ro", "/dev/shm",
                    # an empty /dev/pts over bwrap's devpts: no /dev/pts/ptmx, and /dev/ptmx (its symlink) dangles,
                    # so no program can take a pty from the host-wide pool
                    "--tmpfs", "/dev/pts", "--remount-ro", "/dev/pts", "--remount-ro", "/dev", "--remount-ro", "/",
                    "--chdir", run_dir]
        return [*command, "--"]
    return []


def _probe(kind: str) -> str | None:
    """Why the sandbox ``kind`` can't start Python on this host (its stderr, or the error), or None when it can."""
    run_dir = runtime_dir()
    try:
        done = subprocess.run(
            [*sandbox_command(kind, run_dir), _python(), "-I", "-c", "import encodings"],
            check=False, capture_output=True, timeout=30, cwd=run_dir, env=_worker_env(run_dir),
        )
    except (OSError, subprocess.SubprocessError) as exc:
        return f"{type(exc).__name__}: {exc}"
    if done.returncode == 0:
        return None
    return done.stderr.decode(errors="replace").strip()[-500:] or f"exit status {done.returncode}"


def os_sandbox() -> str | None:
    """The OS sandbox that works on this host (``"sandbox-exec"`` or ``"bwrap"``), or None.

    Probed once and cached. None also when the Python installation contains the recipe or the home directory, so
    the read fence could not hide them.

    Returns:
        The sandbox kind, or None when none works.
    """
    if "kind" in _SANDBOX_CACHE:
        return _SANDBOX_CACHE["kind"]
    candidates: tuple[str, ...] = ()
    if sys.platform == "darwin" and shutil.which("sandbox-exec"):
        candidates = ("sandbox-exec",)
    elif sys.platform.startswith("linux") and shutil.which("bwrap"):
        candidates = ("bwrap",)
    problem = _fence_problem(read_paths())
    if problem:
        logger.warning("CadQuery sandbox unavailable: %s", problem)
        candidates = ()
    kind = None
    why = problem or (
        "bubblewrap (`bwrap`) is not installed: install it (`dnf install bubblewrap` or `apt install bubblewrap`)"
        if sys.platform.startswith("linux") else "no OS sandbox for this platform (Linux bwrap, macOS sandbox-exec)"
    )
    for candidate in candidates:
        failure = _probe(candidate)
        if failure is None:
            kind = candidate
            break
        logger.warning("CadQuery sandbox %s is installed but could not start Python: %s", candidate, failure)
        why = f"{candidate} is installed but could not start Python ({failure}){_userns_hint()}"
    _SANDBOX_CACHE["kind"] = kind
    _SANDBOX_CACHE["why"] = None if kind else why
    return kind


def _read_setting(path: str) -> str:
    try:
        with open(path, encoding="ascii") as file:
            return file.read().strip()
    except OSError:
        return ""


def _userns_hint() -> str:
    """Linux: why unprivileged user namespaces (which bwrap needs) may be off on this host, and the fix."""
    if not sys.platform.startswith("linux"):
        return ""
    read = _read_setting
    if read("/proc/sys/kernel/apparmor_restrict_unprivileged_userns") == "1":
        return ("; AppArmor restricts unprivileged user namespaces here (Ubuntu 23.10 and later): add an AppArmor "
                "profile that lets bwrap use them, or set sysctl kernel.apparmor_restrict_unprivileged_userns=0")
    if read("/proc/sys/user/max_user_namespaces") == "0" or read("/proc/sys/kernel/unprivileged_userns_clone") == "0":
        return ("; unprivileged user namespaces are off on this host (sysctl user.max_user_namespaces or "
                "kernel.unprivileged_userns_clone): turn them on")
    return ("; bwrap needs unprivileged user namespaces: in a container, allow them (Docker's default seccomp "
            "profile refuses the unshare and clone calls that make them)")


_STARTUP_PROGRAM = "import cadquery as cq\nresult = cq.Workplane('XY').box(1, 2, 3)\n"
_OPT_OUT = ("Or pass allow_unsandboxed=true to run programs without one (with network, file and signal access), "
            "or renderer=stub for the toy task")


def require_sandbox() -> str:
    """The working OS sandbox's kind; raises :class:`SandboxUnavailable` naming the cause and the fix when none works.

    For a trainer to call before it starts anything costly (``allow_unsandboxed`` skips the call). Beyond starting
    Python in the sandbox, it runs one trivial program through the real policy path (the program worker's child
    with its own namespaces, seccomp filter and capability drop, then the scorer), so a host where that fails
    (namespaces that don't nest, for one) stops here with the cause instead of after the job starts. That costs the
    workers' imports, which the first eval pays anyway.
    """
    kind = os_sandbox()
    if kind is None:
        raise SandboxUnavailable(
            f"the CadQuery task needs an OS sandbox and none works on this host: {_SANDBOX_CACHE.get('why')}. "
            + _OPT_OUT
        )
    result = run_program(_STARTUP_PROGRAM, timeout_s=60.0, render=False)
    if not result.ok:
        raise SandboxUnavailable(
            f"the {kind} sandbox starts, but a trivial program can't run in it ({result.error})"
            f"{_userns_hint()}. " + _OPT_OUT
        )
    return kind


_WARNED_MACOS = False


def _sandbox_kind(allow_unsandboxed: bool) -> str | None:
    global _WARNED_UNSANDBOXED, _WARNED_MACOS
    kind = os_sandbox()
    if kind == "sandbox-exec" and not _WARNED_MACOS:
        _WARNED_MACOS = True
        logger.warning(
            "CadQuery programs run under the macOS sandbox, where a program has no memory limit (it can swap the "
            "machine and starve its siblings), can list the name of every file on the volume and read its metadata "
            "(not its contents), can probe and watch live pids and can make SysV IPC objects; for untrusted or "
            "adversarial policies run on Linux (bubblewrap) or in a container"
        )
    if kind is not None:
        return kind
    if not allow_unsandboxed:
        raise SandboxUnavailable(
            "no OS sandbox on this host (Linux needs bubblewrap (`bwrap`) with unprivileged user namespaces, macOS "
            "needs sandbox-exec); pass allow_unsandboxed=True to run programs without one (with network and file "
            "system access), or run in a container without network"
        )
    if not _WARNED_UNSANDBOXED:
        _WARNED_UNSANDBOXED = True
        warnings.warn(
            "running CadQuery programs WITHOUT an OS sandbox (allow_unsandboxed=True): they can use the network, "
            "write the user's files and signal the user's processes",
            RuntimeWarning,
            stacklevel=4,
        )
    return None


# ---------------------------------------------------------------------------------------------------------------
# Framing: an 8-byte big-endian length, then that many bytes.


def _frame(payload: bytes) -> bytes:
    return struct.pack(">Q", len(payload)) + payload


def _read_exact(fd: int, count: int) -> bytes | None:
    chunks = []
    while count:
        chunk = os.read(fd, min(count, 1 << 20))
        if not chunk:
            return None
        chunks.append(chunk)
        count -= len(chunk)
    return b"".join(chunks)


def _read_frame(fd: int, cap: int = MAX_OUTPUT_BYTES + (1 << 20)) -> bytes | None:
    head = _read_exact(fd, 8)
    if head is None:
        return None
    (size,) = struct.unpack(">Q", head)
    if size > cap:
        raise _Malformed(f"frame of {size} bytes")
    return _read_exact(fd, size)


def _write_all(fd: int, data: bytes) -> None:
    view = memoryview(data)
    while view:
        written = os.write(fd, view)
        view = view[written:]


# ---------------------------------------------------------------------------------------------------------------
# Parent side: the two worker processes.


class _WorkerDied(RuntimeError):
    """The worker exited (or stopped answering) with this request in flight."""


def _worker_env(run_dir: str) -> dict[str, str]:
    """The workers' whole environment: an explicit allow-list (no tokens, credentials or anything inherited).

    Home, cache and temp all point at the read-only run directory, so nothing can be cached or written.
    """
    return {
        "PATH": "/usr/bin:/bin",
        "HOME": run_dir,
        "TMPDIR": run_dir,
        "XDG_CACHE_HOME": run_dir,
        "LANG": "C.UTF-8",
        "PYTHONHASHSEED": "0",
        "PYTHONDONTWRITEBYTECODE": "1",
        "PYTHONNOUSERSITE": "1",
        "OMP_NUM_THREADS": "1",
        "OPENBLAS_NUM_THREADS": "1",
        "MPLBACKEND": "Agg",
    }


class _Worker:
    """A long-lived worker (``--worker program``, ``reference`` or ``scorer``) and the requests in flight to it.

    The worker is a fork server: it imports CadQuery once and forks a blank child per request, and it never holds a
    request's data. The trainer sends it only a request's id and deadline, over a datagram socket, with two pipes
    attached (``SCM_RIGHTS``); the forked child reads the request from the first and writes its result to the
    second, and the trainer is at the other end of both. So no child inherits another request's program, target or
    result, and the worker's memory holds none of them.
    """

    def __init__(self, role: str, kind: str | None, import_timeout_s: float):
        self.role = role
        self.kind = kind
        run_dir = runtime_dir()
        script = os.path.join(run_dir, "cadquery_render.py")
        command = [*sandbox_command(kind, run_dir), _python(), "-I", script, "--worker", role, kind or "none"]
        self.control, theirs = socket.socketpair(socket.AF_UNIX, socket.SOCK_DGRAM)
        # `lock` guards the pending table only; `write_lock` serialises sends on the control socket.
        self.lock = threading.Lock()
        self.write_lock = threading.Lock()
        self.pending: dict[int, Future] = {}
        # Child pids the worker reported and has not reported finished (in a PID namespace they mean nothing
        # outside it, and the namespace dies with the worker instead).
        self.children: dict[int, int] = {}
        self.ids = itertools.count(1)
        self.ready = threading.Event()
        self.dead = False
        # bwrap's --die-with-parent (PR_SET_PDEATHSIG) kills the worker when the *thread* that started it exits, so
        # the worker is started by its own reader thread, which lives exactly as long as the worker's stdout: not
        # by the caller's thread, which may be a short-lived pool thread with other requests still in flight.
        spawned: Future = Future()
        reader = threading.Thread(
            target=self._reader, args=(command, run_dir, theirs, spawned), name=f"cadq-{role}-reader", daemon=True
        )
        try:
            reader.start()
        except BaseException:  # e.g. "can't start new thread": nothing started, so close both ends here
            theirs.close()
            self.control.close()
            raise
        try:
            self.proc = spawned.result()
        except BaseException:
            # Popen failed (raised from the reader), or the caller was interrupted while it ran: in the second case
            # the worker may start anyway, outside _WORKERS, so wait for it and kill it.
            self.dead = True
            try:
                proc = spawned.result(timeout=30)
            except BaseException:  # noqa: BLE001 - Popen failed or never finished: nothing to kill
                proc = None
            if proc is not None:
                self.proc = proc
                self.close()
            else:
                self.control.close()
            raise
        if not self.ready.wait(import_timeout_s) or self.dead:
            self.close()
            raise _WorkerDied(f"the {role} worker did not start within {import_timeout_s:g} s")

    def _reader(self, command: list[str], run_dir: str, theirs: socket.socket, spawned: Future) -> None:
        try:
            proc = subprocess.Popen(
                command,
                cwd=run_dir,
                env=_worker_env(run_dir),
                stdin=theirs.fileno(),
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
                start_new_session=True,
            )
        except BaseException as exc:  # noqa: BLE001 - handed to the starting thread, which raises it
            spawned.set_exception(exc)
            return
        finally:
            theirs.close()
        self.proc = proc
        spawned.set_result(proc)
        fd = proc.stdout.fileno()
        try:
            hello = _read_frame(fd)
            if hello != b"READY":
                return
            self.ready.set()
            while True:
                header = _read_frame(fd)
                if header is None:
                    return
                info = json.loads(header)
                if info.get("event") == "started":
                    with self.lock:
                        if int(info["id"]) in self.pending:
                            self.children[int(info["id"])] = int(info["pid"])
                    continue
                with self.lock:
                    future = self.pending.pop(int(info["id"]), None)
                    self.children.pop(int(info["id"]), None)
                if future is not None and not future.done():
                    future.set_result(info)
        except Exception as exc:  # noqa: BLE001 - a broken worker fails its requests, not the caller
            logger.warning("CadQuery %s worker stream failed: %s", self.role, exc)
        finally:
            self.dead = True
            self.ready.set()
            # The worker is gone, so its children may have been reaped by init and their pids reused: only a pid
            # that still leads its own process group (as each child does) is killed.
            self._kill_children(check_group=True)
            with self.lock:
                pending, self.pending = self.pending, {}
            for future in pending.values():
                if not future.done():
                    future.set_exception(_WorkerDied(f"the {self.role} worker exited"))

    def request(self, body: dict, deadline_s: float) -> tuple[dict, bytes | None]:
        future: Future = Future()
        with self.lock:
            if self.dead:
                raise _WorkerDied(f"the {self.role} worker exited")
            request_id = next(self.ids)
            self.pending[request_id] = future
        data = json.dumps(body).encode()
        stall_s = deadline_s * 4 + 120.0  # guards only against a stuck worker; the worker enforces the deadline
        req_r, req_w = os.pipe()
        res_r, res_w = os.pipe()
        try:
            control = json.dumps({"id": request_id, "deadline_s": float(deadline_s)}).encode()
            fds = array.array("i", [req_r, res_w])
            with self.write_lock:
                self.control.sendmsg([control], [(socket.SOL_SOCKET, socket.SCM_RIGHTS, fds)])
        except OSError:
            for fd in (req_w, res_r):
                os.close(fd)
            self.close()
            raise _WorkerDied(f"the {self.role} worker exited") from None
        finally:
            os.close(req_r)
            os.close(res_w)
        started = time.monotonic()
        cap = MAX_OUTPUT_BYTES if self.role == "scorer" else MAX_PROGRAM_RESULT_BYTES
        result, overflow = _exchange(req_w, data, res_r, cap + 8, stall_s)
        try:
            info = future.result(timeout=max(1.0, stall_s - (time.monotonic() - started)))
        except FutureTimeout:
            self.close()
            raise _WorkerDied(f"the {self.role} worker stopped answering") from None
        if overflow:
            return {**info, "status": "too_large"}, None
        payload = None
        if info.get("status") == "exited" and result is not None and len(result) >= 8:
            (size,) = struct.unpack(">Q", result[:8])
            if size == len(result) - 8:
                payload = result[8:]
        return info, payload

    def _kill_children(self, *, check_group: bool = False) -> None:
        if self.kind == "bwrap":
            return
        with self.lock:
            pids = list(self.children.values())
            self.children.clear()
        for pid in pids:
            if pid <= 1:
                continue
            try:
                if check_group and os.getpgid(pid) != pid:
                    continue
                os.killpg(pid, signal.SIGKILL)
            except (ProcessLookupError, PermissionError):
                pass

    def close(self) -> None:
        self.dead = True
        # While the worker lives its children are its own (alive or not yet reaped), so their pids can't have been
        # reused; kill them first, then the worker.
        self._kill_children()
        try:
            os.killpg(self.proc.pid, signal.SIGKILL)
        except (ProcessLookupError, PermissionError):
            pass
        try:
            self.proc.kill()
            self.proc.wait(timeout=10)
        except (OSError, subprocess.SubprocessError):
            pass
        self.control.close()


def _exchange(write_fd: int, data: bytes, read_fd: int, cap: int, timeout_s: float) -> tuple[bytes | None, bool]:
    """Write ``data`` to ``write_fd`` (then close it) while reading ``read_fd`` to its end; both fds are closed.

    Returns:
        ``(what was read, whether it passed cap)``; ``(None, False)`` when the reader saw no end within
        ``timeout_s``.
    """
    import selectors

    os.set_blocking(write_fd, False)
    os.set_blocking(read_fd, False)
    selector = selectors.DefaultSelector()
    selector.register(read_fd, selectors.EVENT_READ)
    if data:
        selector.register(write_fd, selectors.EVENT_WRITE)
    else:
        os.close(write_fd)
        write_fd = -1
    out, sent, ended = bytearray(), 0, time.monotonic() + timeout_s
    try:
        while True:
            left = ended - time.monotonic()
            if left <= 0:
                return None, False
            for key, _ in selector.select(timeout=left):
                if key.fd == write_fd:
                    try:
                        sent += os.write(write_fd, memoryview(data)[sent:sent + (1 << 16)])
                    except (BlockingIOError, InterruptedError):
                        continue
                    except OSError:  # the child is gone before reading it all; its status says why
                        sent = len(data)
                    if sent >= len(data):
                        selector.unregister(write_fd)
                        os.close(write_fd)
                        write_fd = -1
                    continue
                try:
                    chunk = os.read(read_fd, 1 << 20)
                except (BlockingIOError, InterruptedError):
                    continue
                if not chunk:
                    return bytes(out), False
                out.extend(chunk)
                if len(out) > cap:
                    return None, True
    finally:
        selector.close()
        for fd in (write_fd, read_fd):
            if fd >= 0:
                os.close(fd)


_WORKERS: dict[tuple, _Worker] = {}
_WORKERS_LOCK = threading.Lock()


def _worker(role: str, kind: str | None, import_timeout_s: float) -> _Worker:
    key = (role, kind)
    with _WORKERS_LOCK:
        worker = _WORKERS.get(key)
        if worker is None or worker.dead or worker.proc.poll() is not None:
            if worker is not None:
                worker.close()
            worker = _WORKERS[key] = _Worker(role, kind, import_timeout_s)
        return worker


def _request(role: str, kind: str | None, import_timeout_s: float, body: dict, deadline_s: float):
    """Send ``body`` to the ``role`` worker; a worker that died is restarted and the request sent once more."""
    for attempt in range(2):
        try:
            return _worker(role, kind, import_timeout_s).request(body, deadline_s)
        except _WorkerDied:
            if attempt:
                raise
    raise AssertionError("unreachable")


def shutdown_workers() -> None:
    """Stop the worker processes (they start again on the next call)."""
    with _WORKERS_LOCK:
        workers = list(_WORKERS.values())
        _WORKERS.clear()
    for worker in workers:
        worker.close()


atexit.register(_remove_runtime_dir)
atexit.register(shutdown_workers)  # runs first (atexit is last-in, first-out)


def _status_failure(info: dict, timeout_s: float) -> tuple[str, str] | None:
    """A named failure for a child that did not finish normally, or None."""
    status = info.get("status")
    if status == "timeout":
        return "timeout", f"did not finish within {timeout_s:g} s and was killed"
    if status == "too_large":
        return "output_too_large", "sent more bytes than its result may hold"
    if status == "exited":
        code = info.get("returncode")
        if code == -signal.SIGXCPU:
            return "cpu_limit", f"used more than {timeout_s:g} CPU seconds"
        if code == -signal.SIGXFSZ:
            return "file_size_limit", f"wrote a file over {MAX_FILE_BYTES} bytes"
        if code == -signal.SIGKILL:
            return "killed", "the process was killed (out of memory or a limit)"
        if isinstance(code, int) and code < 0:
            return "crashed", f"killed by signal {-code}"
        return None
    return "child_failed", "the worker gave no status"


def _decode_json(payload: bytes | None) -> dict:
    if payload is None:
        raise _Malformed("no result")
    # Checked at C speed before parsing: every result is one JSON object written with its status first.
    if not payload.startswith(b'{"status": '):
        raise _Malformed("not a result object")
    if payload.count(b"{") + payload.count(b"[") > MAX_RESULT_BRACKETS:
        raise _Malformed("nested too deep or too wide")
    try:
        data = json.loads(payload)
    except (ValueError, UnicodeDecodeError):
        raise _Malformed("not JSON") from None
    if not isinstance(data, dict):
        raise _Malformed("not an object")
    return data


def _program_brep(info: dict, payload: bytes | None, timeout_s: float) -> str:
    """The BREP the program child sent, or ``_ProgramError`` naming why there is none (nothing in it is trusted)."""
    failure = _status_failure(info, timeout_s)
    if failure is not None and payload is None:
        raise _ProgramError(*failure)
    try:
        data = _decode_json(payload)
    except _Malformed as exc:
        if failure is not None:
            raise _ProgramError(*failure) from None
        raise _ProgramError(
            "child_failed", f"the program's process exited without a well-formed result ({exc})"
        ) from None
    status = data.get("status")
    if status == "error":
        kind = data.get("kind")
        detail = data.get("detail")
        kind = kind if isinstance(kind, str) and kind in _PROGRAM_KINDS else "runtime_error"
        raise _ProgramError(kind, detail if isinstance(detail, str) else "")
    brep = data.get("brep")
    if status != "ok" or not isinstance(brep, str) or not brep:
        raise _ProgramError("child_failed", "the program's process sent a malformed result")
    if len(brep) > MAX_BREP_CHARS:
        raise _ProgramError("output_too_large", f"the solid's BREP is over {MAX_BREP_CHARS} characters")
    return brep


def _float(value, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise _Malformed(f"{name} is not a number")
    return float(value)


def _scored(info: dict, payload: bytes | None, timeout_s: float, *, render: bool, scored: bool) -> dict:
    failure = _status_failure(info, timeout_s)
    if failure is not None:
        kind = "scorer_timeout" if failure[0] == "timeout" else "scorer_failed"
        raise _ProgramError(kind, "scoring the solid " + failure[1])
    data = _decode_json(payload)
    if data.get("status") == "error":
        kind, detail = data.get("kind"), data.get("detail")
        raise _ProgramError(kind if kind in _SCORER_KINDS else "scorer_failed", str(detail))
    if data.get("status") != "ok":
        raise _Malformed("bad status")
    out = {"volume": _float(data.get("volume"), "volume")}
    bbox = data.get("bbox")
    if not isinstance(bbox, list) or len(bbox) != 6:
        raise _Malformed("bad bbox")
    out["bbox"] = tuple(_float(value, "bbox") for value in bbox)
    images = data.get("images")
    if not isinstance(images, list) or len(images) != (len(VIEWS) if render else 0):
        raise _Malformed("bad images")
    decoded = []
    for image in images:
        if not isinstance(image, str):
            raise _Malformed("bad image")
        png = base64.b64decode(image, validate=True)
        if not png.startswith(b"\x89PNG\r\n\x1a\n"):
            raise _Malformed("an image is not a PNG")
        decoded.append(png)
    out["images"] = decoded
    if scored:
        iou, metric = _float(data.get("iou"), "iou"), data.get("metric")
        if not 0.0 <= iou <= 1.0 or metric not in _METRICS:
            raise _Malformed("bad score")
        out["iou"], out["metric"] = iou, metric
    return out


def run_program(
    code: str,
    timeout_s: float = DEFAULT_TIMEOUT_S,
    *,
    target_brep: str | None = None,
    frame: tuple[float, float, float, float] | None = None,
    image_size: int = DEFAULT_IMAGE_SIZE,
    render: bool = True,
    align_centres: bool = True,
    chamfer_fallback: bool = False,
    allow_unsandboxed: bool = False,
    import_timeout_s: float = DEFAULT_IMPORT_TIMEOUT_S,
    memory_limit_mb: int = DEFAULT_MEMORY_LIMIT_MB,
    score_timeout_s: float = DEFAULT_SCORE_TIMEOUT_S,
    _skip_source_check: bool = False,
    _reference: bool = False,
) -> RenderResult:
    """Run ``code`` in a sandboxed child and score and render its solid in a process that runs no policy code.

    Never raises: every failure, including a malformed result from the program's process or an error in this
    process, is ``ok=False`` with a named ``error``. A failed program scores 0 when a target is given. Safe to call
    from several threads at once; the calls run in parallel.

    Args:
        code: The CadQuery program; it must assign the final solid to ``result``.
        timeout_s: Wall-clock seconds the program may run (from its fork; the worker imported CadQuery already),
            and its CPU-second limit.
        target_brep: A target solid (BREP string); when given, the result carries ``iou`` and ``metric``.
        frame: ``(cx, cy, cz, radius)`` the views are framed on; default the solid's own bounding sphere. Pass the
            target's frame so renders of an attempt and of the target share one scale.
        image_size: Pixels per side of each view.
        render: Draw the views (off: only the solid and the score).
        align_centres: Centre both solids on their bounding-box centres before scoring.
        chamfer_fallback: Score a failed boolean by Chamfer distance instead of 0.
        allow_unsandboxed: Run without the OS sandbox where none is available (warns once).
        import_timeout_s: Seconds a worker may take to start (import CadQuery), the first time it is needed.
        memory_limit_mb: Address space a child may map beyond the worker's, on Linux.
        score_timeout_s: Wall-clock seconds for scoring and rendering the solid (from its fork; a request waits
            for a free CPU first). A timeout here is ``scorer_timeout``, not the program's failure.
        _skip_source_check: Tests only: skip :func:`check_source` to exercise the process sandbox.
        _reference: For :meth:`targets.Target.build` only: the program is a trusted reference program, run by
            its own worker (``reference``), so no policy program's process ever holds a target's source.

    Returns:
        The :class:`RenderResult`.
    """
    started = time.monotonic()
    scored = target_brep is not None
    try:
        result = _run_program(
            code, timeout_s, target_brep, frame, image_size, render, align_centres, chamfer_fallback,
            allow_unsandboxed, import_timeout_s, memory_limit_mb, score_timeout_s, _skip_source_check, _reference,
        )
    except SourceRefused as exc:
        result = _failed(exc.kind, exc.detail, scored=scored)
    except SandboxUnavailable as exc:
        result = _failed("sandbox_unavailable", str(exc), scored=scored)
    except _ProgramError as exc:
        result = _failed(exc.kind, exc.detail, scored=scored)
    except _Malformed as exc:
        result = _failed("child_failed", f"malformed result ({exc})", scored=scored)
    except Exception as exc:  # noqa: BLE001 - run_program never raises
        logger.warning("run_program failed: %s: %s", type(exc).__name__, exc)
        result = _failed("child_failed", f"{type(exc).__name__}: {exc}", scored=scored)
    result.seconds = time.monotonic() - started
    return result


def _run_program(
    code, timeout_s, target_brep, frame, image_size, render, align_centres, chamfer_fallback,
    allow_unsandboxed, import_timeout_s, memory_limit_mb, score_timeout_s, skip_source_check, reference,
) -> RenderResult:
    if not isinstance(code, str):
        raise _ProgramError("bad_program", "the program must be a string")
    if not skip_source_check:
        check_source(code)
    kind = _sandbox_kind(allow_unsandboxed)
    info, payload = _request(
        "reference" if reference else "program", kind, import_timeout_s,
        {"code": code, "timeout_s": float(timeout_s), "memory_limit_mb": int(memory_limit_mb)}, float(timeout_s),
    )
    brep = _program_brep(info, payload, float(timeout_s))
    out = _score(
        kind, brep, target_brep, frame, image_size, render, align_centres, chamfer_fallback, import_timeout_s,
        memory_limit_mb, score_timeout_s,
    )
    return RenderResult(ok=True, brep=brep, **out)


def _score(
    kind, brep, target_brep, frame, image_size, render, align_centres, chamfer_fallback, import_timeout_s,
    memory_limit_mb, score_timeout_s,
) -> dict:
    body = {
        "brep": brep,
        "target_brep": target_brep,
        "frame": [float(value) for value in frame] if frame is not None else None,
        "image_size": int(image_size),
        "render": bool(render),
        "align_centres": bool(align_centres),
        "chamfer_fallback": bool(chamfer_fallback),
        "timeout_s": float(score_timeout_s),
        "memory_limit_mb": int(memory_limit_mb),
    }
    info, payload = _request("scorer", kind, import_timeout_s, body, float(score_timeout_s))
    return _scored(info, payload, float(score_timeout_s), render=bool(render), scored=target_brep is not None)


def volume_iou(
    brep_a: str,
    brep_b: str,
    *,
    align_centres: bool = True,
    chamfer_fallback: bool = False,
    timeout_s: float = DEFAULT_SCORE_TIMEOUT_S,
    allow_unsandboxed: bool = False,
    import_timeout_s: float = DEFAULT_IMPORT_TIMEOUT_S,
) -> tuple[float, str]:
    """``(score, metric)`` for two BREP solids, computed by the scorer worker under a timeout.

    ``metric`` is ``"volume_iou"``, ``"chamfer"`` (a failed boolean with ``chamfer_fallback``),
    ``"scorer_timeout"`` (score 0: scoring took longer than ``timeout_s``) or ``"failed"`` (score 0, also when
    either input is not a valid solid).

    Returns:
        The score in [0, 1] and the metric that produced it.
    """
    try:
        kind = _sandbox_kind(allow_unsandboxed)
        out = _score(
            kind, brep_a, brep_b, None, DEFAULT_IMAGE_SIZE, False, align_centres, chamfer_fallback,
            import_timeout_s, DEFAULT_MEMORY_LIMIT_MB, timeout_s,
        )
        return float(out["iou"]), str(out["metric"])
    except _ProgramError as exc:
        return 0.0, "scorer_timeout" if exc.kind == "scorer_timeout" else "failed"
    except Exception:  # noqa: BLE001 - any failure scores 0
        return 0.0, "failed"


# ---------------------------------------------------------------------------------------------------------------
# Worker side: everything below runs in the worker processes and their forked children.


class _ProgramError(Exception):
    def __init__(self, kind: str, detail: str):
        super().__init__(detail)
        self.kind = kind
        self.detail = detail


# Open files for a policy program's child: fds 0-4 and the few CadQuery opens (fonts), and a bound on the kernel
# memory open files can hold.
POLICY_MAX_FILES = 64


def _set_child_limits(timeout_s: float, memory_limit_mb: int, max_files: int | None = None) -> None:
    import resource

    used = resource.getrusage(resource.RUSAGE_SELF)
    cpu = int(used.ru_utime + used.ru_stime) + int(timeout_s) + 1
    limits = [
        (resource.RLIMIT_CPU, (cpu, cpu + 1)),
        # No new processes: nothing the program starts can outlive it.
        (resource.RLIMIT_NPROC, (0, 0)),
        (resource.RLIMIT_FSIZE, (MAX_FILE_BYTES, MAX_FILE_BYTES)),
        (resource.RLIMIT_CORE, (0, 0)),
    ]
    if max_files is not None:  # a policy program: also no locked (unswappable) memory, e.g. by mmap(MAP_LOCKED)
        limits.append((resource.RLIMIT_NOFILE, (max_files, max_files)))
        limits.append((resource.RLIMIT_MEMLOCK, (0, 0)))
    if sys.platform.startswith("linux"):
        # Address space beyond what the worker mapped (OCCT maps large ranges, so a fixed cap would be too low).
        try:
            with open("/proc/self/status", encoding="ascii") as status:
                size_kb = next(int(line.split()[1]) for line in status if line.startswith("VmSize:"))
            limit = size_kb * 1024 + int(memory_limit_mb) * 1024 * 1024
            limits.append((resource.RLIMIT_AS, (limit, limit)))
        except (ValueError, OSError, StopIteration):
            pass
    # The sandbox relies on CPU, NPROC and FSIZE: a child that can't set them refuses to run.
    required = {resource.RLIMIT_CPU: "RLIMIT_CPU", resource.RLIMIT_NPROC: "RLIMIT_NPROC",
                resource.RLIMIT_FSIZE: "RLIMIT_FSIZE", resource.RLIMIT_NOFILE: "RLIMIT_NOFILE"}
    for which, value in limits:
        try:
            resource.setrlimit(which, value)
        except (ValueError, OSError) as exc:
            if which in required:
                raise _ProgramError("sandbox_failed", f"could not set {required[which]}: {exc}") from None
            continue
        if which in required and resource.getrlimit(which)[0] > value[0]:
            raise _ProgramError("sandbox_failed", f"{required[which]} did not take effect")


def _restricted_import(name, globals=None, locals=None, fromlist=(), level=0):
    if level or name.split(".")[0] not in ALLOWED_MODULES:
        raise ImportError(f"disallowed import {name!r}")
    return __import__(name, globals, locals, fromlist, level)


def _program_child(cq, request: dict) -> dict:
    """Run the program (in a forked child) and return its BREP, or an error; the parent trusts none of it."""
    import builtins
    import io
    import math

    import numpy

    safe_builtins = {
        name: getattr(builtins, name)
        for name in dir(builtins)
        if not name.startswith("_") and name not in _REFUSED_CALLS
    }
    safe_builtins["__import__"] = _restricted_import
    namespace = {"__builtins__": safe_builtins, "__name__": "__program__", "cq": cq, "math": math, "np": numpy}
    try:
        compiled = compile(request["code"], "<program>", "exec")
    except SyntaxError as exc:
        raise _ProgramError("syntax_error", f"line {exc.lineno}: {exc.msg}") from None
    try:
        exec(compiled, namespace)  # noqa: S102 - the sandboxed child exists to run this program
    except ImportError as exc:
        raise _ProgramError("disallowed_import", str(exc)) from None
    except MemoryError:
        raise _ProgramError("memory_limit", "the program ran out of memory") from None
    except Exception as exc:  # noqa: BLE001 - the program's own error goes back to the policy
        line = ""
        tb = exc.__traceback__
        while tb is not None:
            if tb.tb_frame.f_code.co_filename == "<program>":
                line = f"line {tb.tb_lineno}: "
            tb = tb.tb_next
        raise _ProgramError("runtime_error", f"{line}{type(exc).__name__}: {exc}") from None
    if "result" not in namespace:
        raise _ProgramError("missing_result", "the program must assign the final solid to `result`")
    value = namespace["result"]
    if isinstance(value, cq.Workplane):
        shapes = [item for item in value.vals() if isinstance(item, cq.Shape)]
        if not shapes:
            raise _ProgramError("empty_result", "`result` is a Workplane holding no shape")
        shape = shapes[0] if len(shapes) == 1 else cq.Compound.makeCompound(shapes)
    elif isinstance(value, cq.Shape):
        shape = value
    else:
        got = type(value).__name__
        raise _ProgramError("bad_result_type", f"`result` must be a cq.Workplane or cq.Shape, got {got}")
    buffer = io.BytesIO()
    shape.exportBrep(buffer)
    return {"status": "ok", "brep": buffer.getvalue().decode("utf-8", errors="replace")}


def _solid(cq, brep: str):
    """The single solid a BREP holds (several solids are fused), or ``_ProgramError`` naming what is wrong."""
    import io

    try:
        shape = cq.Shape.importBrep(io.BytesIO(brep.encode("utf-8")))
    except Exception:  # noqa: BLE001 - a malformed BREP is the program's failure
        raise _ProgramError("invalid_solid", "the result could not be read back as a solid") from None
    solids = shape.Solids()
    if not solids:
        raise _ProgramError("no_solid", f"`result` holds no solid (a {shape.ShapeType().lower()}, not a solid)")
    # Bounded work before any boolean: a result of very many solids or faces is refused by name.
    if len(solids) > MAX_SOLIDS:
        raise _ProgramError("too_complex", f"`result` holds {len(solids)} solids (at most {MAX_SOLIDS})")
    faces = len(shape.Faces())
    if faces > MAX_FACES:
        raise _ProgramError("too_complex", f"`result` has {faces} faces (at most {MAX_FACES})")
    if len(solids) > 1:
        try:
            fused = solids[0].fuse(*solids[1:]).clean()
        except Exception:  # noqa: BLE001
            raise _ProgramError("invalid_solid", "the result's solids could not be fused into one") from None
        solids = fused.Solids()
        if not solids:
            raise _ProgramError("invalid_solid", "the result's solids could not be fused into one")
        shape = solids[0] if len(solids) == 1 else cq.Compound.makeCompound(solids)
    else:
        shape = solids[0]
    if not shape.isValid():
        raise _ProgramError("invalid_solid", "`result` is not a valid solid")
    if not shape.Volume() > 1e-9:
        raise _ProgramError("no_volume", "`result` is a solid with no volume")
    return shape


def _scorer_child(cq, request: dict) -> dict:
    """Load, measure, score and render a candidate solid (in a forked child of a worker that runs no policy code)."""
    before = set(sys.modules) if request.get("probe_modules") else None
    shape = _solid(cq, request["brep"])
    out: dict = {"status": "ok", "volume": shape.Volume(), "bbox": list(_bbox(shape)), "images": []}
    if request.get("target_brep") is not None:
        try:
            target = _solid(cq, request["target_brep"])
        except _ProgramError:
            out["iou"], out["metric"] = 0.0, "failed"
        else:
            out["iou"], out["metric"] = iou_of_shapes(
                cq, shape, target, align_centres=request["align_centres"], chamfer_fallback=request["chamfer_fallback"]
            )
    if request.get("render"):
        out["images"] = [
            base64.b64encode(png).decode("ascii")
            for png in render_views(shape, request.get("frame"), request["image_size"])
        ]
    if before is not None:
        out["new_modules"] = sorted(set(sys.modules) - before)
    return out


def _warm_scorer(cq) -> None:
    """Run every code path the scorer's children use, so they import nothing from disk after the fork.

    Files a program could have written are then never read by a scorer child (the program's sandbox also keeps it
    out of the installed packages; this is a second layer).
    """
    import io

    import PIL.Image
    import PIL.PngImagePlugin
    import scipy.spatial  # noqa: F401

    PIL.Image.init()
    box = cq.Workplane("XY").box(2, 2, 2).faces(">Z").workplane().hole(0.5).val()
    pair = cq.Compound.makeCompound([cq.Workplane("XY").box(1, 1, 1).val(),
                                     cq.Workplane("XY").box(1, 1, 1).translate((0.5, 0, 0)).val()])
    for shape in (box, pair):
        buffer = io.BytesIO()
        shape.exportBrep(buffer)
        _scorer_child(cq, {"brep": buffer.getvalue().decode(), "target_brep": buffer.getvalue().decode(),
                           "frame": None, "image_size": 16, "render": True, "align_centres": True,
                           "chamfer_fallback": False})
    iou_of_shapes(cq, box, cq.Workplane("XY").box(2, 2, 3).val(), chamfer_fallback=True)
    chamfer_score(box, box, samples=32)
    try:
        _solid(cq, "not a brep")
    except _ProgramError:
        pass
    base64.b64encode(json.dumps({"ok": 1.5}).encode())


def _bbox(shape) -> tuple[float, ...]:
    # The exact box of the geometry. Shape.BoundingBox() uses a triangulation when the shape has one, so after
    # rendering it moves by up to the mesh tolerance, which would shift the centring the IoU relies on.
    from OCP.Bnd import Bnd_Box
    from OCP.BRepBndLib import BRepBndLib

    box = Bnd_Box()
    BRepBndLib.AddOptimal_s(shape.wrapped, box, False, False)
    xmin, ymin, zmin, xmax, ymax, zmax = box.Get()
    return (xmin, ymin, zmin, xmax, ymax, zmax)


def _bbox_frame(shape) -> tuple[float, float, float, float]:
    xmin, ymin, zmin, xmax, ymax, zmax = _bbox(shape)
    radius = 0.5 * ((xmax - xmin) ** 2 + (ymax - ymin) ** 2 + (zmax - zmin) ** 2) ** 0.5
    return ((xmin + xmax) / 2, (ymin + ymax) / 2, (zmin + zmax) / 2, max(radius, 1e-6))


def _mesh(shape, radius: float):
    import numpy as np

    vertices, triangles = shape.tessellate(max(radius * 2e-3, 1e-4), 0.2)
    points = np.array([vertex.toTuple() for vertex in vertices], dtype=np.float64).reshape(-1, 3)
    faces = np.array(triangles, dtype=np.int64).reshape(-1, 3)
    return points, faces


def _view_axes(name: str):
    import numpy as np

    # (direction the camera looks along, screen up)
    looks = {
        "iso": ((-1.0, 1.0, -1.0), (0.0, 0.0, 1.0)),
        "front": ((0.0, 1.0, 0.0), (0.0, 0.0, 1.0)),
        "top": ((0.0, 0.0, -1.0), (0.0, 1.0, 0.0)),
        "right": ((-1.0, 0.0, 0.0), (0.0, 0.0, 1.0)),
    }
    look, up = (np.array(v) for v in looks[name])
    look = look / np.linalg.norm(look)
    right = np.cross(look, up)
    right = right / np.linalg.norm(right)
    screen_up = np.cross(right, look)
    return look, right, screen_up


# Pixel samples per rasterisation batch (triangles are batched by bounding-box size).
_BATCH_SAMPLES = 1 << 21


def _near(coord, step: float, half_pixel: float):
    import numpy as np

    return np.abs(coord - np.round(coord / step) * step) <= half_pixel


def _draw_scale(image, u0: float, v0: float, scale: float) -> None:
    """Draw the millimetre grid and the edge rulers onto the background (value 0) of a square axis view, in place.

    ``u0`` and ``v0`` are the world coordinates (along the screen's right and up axes) of the image centre, and
    ``scale`` is pixels per millimetre. See :data:`SCALED_VIEWS` for what is drawn.
    """
    import numpy as np

    size = image.shape[0]
    half = 0.5 / scale
    index = np.arange(size) + 0.5 - size / 2.0
    u = u0 + index / scale  # world coordinate of each column
    v = v0 - index / scale  # world coordinate of each row

    def grid(coord):
        level = np.where(_near(coord, GRID_MM, half), GRID_GREY[0], 0.0)
        level = np.where(_near(coord, GRID_MAJOR_MM, half), GRID_GREY[1], level)
        return np.where(np.abs(coord) <= half, GRID_GREY[2], level)

    def ticks(coord):
        fine = 1.0 if scale >= 3.0 else 5.0
        length = np.where(_near(coord, fine, half), 3, 0)
        length = np.where(_near(coord, 5.0, half), 6, length)
        return np.where(_near(coord, GRID_MM, half), 9, length)

    marks = np.maximum(grid(u)[None, :], grid(v)[:, None])
    from_edge = np.arange(size)
    ruler = (from_edge[::-1][:, None] < ticks(u)[None, :]) | (from_edge[None, :] < ticks(v)[:, None])
    marks = np.where(ruler, GRID_GREY[2], marks)
    background = image == 0
    image[background] = marks[background]


def rasterize(points, faces, view: str, frame, size: int = DEFAULT_IMAGE_SIZE) -> bytes:
    """A PNG of the mesh ``(points, faces)`` seen orthographically from ``view``, framed on ``frame``.

    A vectorised numpy z-buffer with two-sided Lambert shading; the background is black, the part 60-255 grey. The
    axis views (:data:`SCALED_VIEWS`) carry a millimetre grid and rulers on the background.

    Returns:
        The PNG bytes.
    """
    import io

    import numpy as np
    from PIL import Image

    look, right, up = _view_axes(view)
    centre = np.array(frame[:3], dtype=np.float64)
    scale = 0.46 * size / float(frame[3])
    rel = points - centre
    sx = size / 2.0 + rel @ right * scale
    sy = size / 2.0 - rel @ up * scale
    depth = rel @ look
    light = -look + 0.45 * up + 0.25 * right
    light = light / np.linalg.norm(light)
    image = np.zeros(size * size, dtype=np.float64)
    if len(faces):
        tri_world = points[faces]
        normals = np.cross(tri_world[:, 1] - tri_world[:, 0], tri_world[:, 2] - tri_world[:, 0])
        lengths = np.linalg.norm(normals, axis=1)
        shade = np.zeros(len(faces))
        nonzero = lengths > 0
        shade[nonzero] = np.abs(normals[nonzero] @ light) / lengths[nonzero]
        shade = 60.0 + 195.0 * shade
        x, y, z = sx[faces], sy[faces], depth[faces]
        area = (x[:, 1] - x[:, 0]) * (y[:, 2] - y[:, 0]) - (x[:, 2] - x[:, 0]) * (y[:, 1] - y[:, 0])
        left = np.clip(np.floor(x.min(axis=1)), 0, size - 1).astype(np.int64)
        right_px = np.clip(np.ceil(x.max(axis=1)), 0, size - 1).astype(np.int64)
        top = np.clip(np.floor(y.min(axis=1)), 0, size - 1).astype(np.int64)
        bottom = np.clip(np.ceil(y.max(axis=1)), 0, size - 1).astype(np.int64)
        onscreen = (x.max(axis=1) >= 0) & (x.min(axis=1) <= size) & (y.max(axis=1) >= 0) & (y.min(axis=1) <= size)
        keep = np.nonzero((np.abs(area) > 1e-12) & onscreen)[0]
        extent = np.maximum(right_px - left, bottom - top)[keep] + 1
        keep = keep[np.argsort(extent, kind="stable")]
        extent = np.sort(extent, kind="stable")
        pixels, depths, shades = [], [], []
        start = 0
        while start < len(keep):
            k = int(extent[start])
            stop = start + 1
            while stop < len(keep) and (stop - start + 1) * int(extent[stop]) ** 2 <= _BATCH_SAMPLES:
                stop += 1
            k = int(extent[stop - 1])
            ids = keep[start:stop]
            offsets = np.arange(k)
            px = left[ids][:, None, None] + offsets[None, None, :]
            py = top[ids][:, None, None] + offsets[None, :, None]
            cx, cy = px + 0.5, py + 0.5
            x0, x1, x2 = (x[ids, i][:, None, None] for i in range(3))
            y0, y1, y2 = (y[ids, i][:, None, None] for i in range(3))
            a = area[ids][:, None, None]
            w0 = ((x1 - cx) * (y2 - cy) - (x2 - cx) * (y1 - cy)) / a
            w1 = ((x2 - cx) * (y0 - cy) - (x0 - cx) * (y2 - cy)) / a
            w2 = 1.0 - w0 - w1
            inside = (
                (w0 >= -1e-9) & (w1 >= -1e-9) & (w2 >= -1e-9)
                & (px <= right_px[ids][:, None, None]) & (py <= bottom[ids][:, None, None])
            )
            zs = w0 * z[ids, 0][:, None, None] + w1 * z[ids, 1][:, None, None] + w2 * z[ids, 2][:, None, None]
            pixels.append((py * size + px)[inside])
            depths.append(zs[inside])
            shades.append(np.broadcast_to(shade[ids][:, None, None], inside.shape)[inside])
            start = stop
        if pixels:
            pixel = np.concatenate(pixels)
            zval = np.concatenate(depths)
            sval = np.concatenate(shades)
            order = np.lexsort((zval, pixel))
            first = np.ones(len(order), dtype=bool)
            first[1:] = pixel[order][1:] != pixel[order][:-1]
            nearest = order[first]
            image[pixel[nearest]] = sval[nearest]
    if view in SCALED_VIEWS:
        _draw_scale(image.reshape(size, size), centre @ right, centre @ up, scale)
    pixels_out = np.clip(np.rint(image), 0, 255).astype(np.uint8).reshape(size, size)
    buffer = io.BytesIO()
    Image.fromarray(pixels_out, mode="L").save(buffer, format="PNG", optimize=False)
    return buffer.getvalue()


def render_views(shape, frame=None, size: int = DEFAULT_IMAGE_SIZE) -> list[bytes]:
    """PNG bytes of ``shape`` from each view in :data:`VIEWS` (CadQuery must be importable; used in the scorer).

    Returns:
        One PNG per view, in :data:`VIEWS` order.
    """
    frame = tuple(frame) if frame is not None else _bbox_frame(shape)
    points, faces = _mesh(shape, frame[3])
    return [rasterize(points, faces, view, frame, size) for view in VIEWS]


def _centred(cq, shape):
    xmin, ymin, zmin, xmax, ymax, zmax = _bbox(shape)
    return shape.translate(cq.Vector(-(xmin + xmax) / 2, -(ymin + ymax) / 2, -(zmin + zmax) / 2))


def _strict_volume_iou(cq, a, b, align_centres: bool) -> float:
    if not (a.Solids() and b.Solids()):
        raise ValueError("an input is not a solid")
    if not (a.isValid() and b.isValid()):
        raise ValueError("an input solid is not valid")
    if align_centres:
        a, b = _centred(cq, a), _centred(cq, b)
    va, vb = a.Volume(), b.Volume()
    if not (va > 0 and vb > 0):
        raise ValueError("an input solid has no volume")
    inter_shape = a.intersect(b)
    inter = inter_shape.Volume() if inter_shape.isValid() else float("nan")
    tolerance = 1e-6 * max(va, vb)
    if not (-tolerance <= inter <= min(va, vb) + tolerance):
        raise ValueError(f"the intersection volume {inter} is outside [0, {min(va, vb)}]")
    inter = min(max(inter, 0.0), min(va, vb))
    union = va + vb - inter
    return float(inter / union)


def iou_of_shapes(cq, a, b, *, align_centres: bool = True, chamfer_fallback: bool = False) -> tuple[float, str]:
    """``(score, metric)`` for two CadQuery shapes in this process (used by the scorer).

    Returns:
        The volume IoU and ``"volume_iou"``; on a failed boolean 0 and ``"failed"``, or the Chamfer score and
        ``"chamfer"`` with ``chamfer_fallback``.
    """
    try:
        return _strict_volume_iou(cq, a, b, align_centres), "volume_iou"
    except Exception:  # noqa: BLE001 - any OCCT failure scores 0 or falls back
        if not chamfer_fallback:
            return 0.0, "failed"
        try:
            return chamfer_score(a, b, align_centres=align_centres), "chamfer"
        except Exception:  # noqa: BLE001
            return 0.0, "failed"


def _surface_samples(shape, count: int, seed: int):
    import numpy as np

    radius = _bbox_frame(shape)[3]
    points, faces = _mesh(shape, radius)
    tri = points[faces]
    areas = 0.5 * np.linalg.norm(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1)
    rng = np.random.default_rng(seed)
    chosen = rng.choice(len(tri), size=count, p=areas / areas.sum())
    u, v = rng.random(count), rng.random(count)
    flip = u + v > 1
    u[flip], v[flip] = 1 - u[flip], 1 - v[flip]
    t = tri[chosen]
    return t[:, 0] + u[:, None] * (t[:, 1] - t[:, 0]) + v[:, None] * (t[:, 2] - t[:, 0])


def chamfer_score(a, b, *, align_centres: bool = True, samples: int = 2048) -> float:
    """``exp(-CD / (0.1 * d))`` for symmetric Chamfer distance CD between surface samples, d the larger diagonal.

    CD is the sum of the two mean nearest-neighbour distances.

    Returns:
        A score in (0, 1]; 1 for identical surfaces.
    """
    import numpy as np
    from scipy.spatial import cKDTree

    # One seed for both, so a solid against itself (same tessellation) samples the same points and scores 1.
    pa, pb = _surface_samples(a, samples, 0), _surface_samples(b, samples, 0)
    if align_centres:
        fa, fb = _bbox_frame(a), _bbox_frame(b)
        pa, pb = pa - np.array(fa[:3]), pb - np.array(fb[:3])
    diag = 2 * max(_bbox_frame(a)[3], _bbox_frame(b)[3])
    distance = cKDTree(pb).query(pa)[0].mean() + cKDTree(pa).query(pb)[0].mean()
    return float(np.exp(-distance / (0.1 * diag)))


# ---------------------------------------------------------------------------------------------------------------
# The worker loop: control messages (a request's id and deadline, with its two pipes) arrive on the datagram socket
# on stdin; each is forked into a child (at most one per CPU at a time) that reads its request and writes its result
# on those pipes. The worker never reads either. It learns of each child's exit from SIGCHLD, reaps without blocking,
# and at a child's deadline kills the child itself and its process group.

MAX_REQUEST_BYTES = 64 * 1024 * 1024


def _fork_child(
    role_fn, cq, request_fd: int, result_fd: int, kind: str | None = None, pid_namespace: bool = False,
    policy: bool = False,
) -> int:
    """Fork the child for one request; returns its pid (the worker tracks and kills only this pid and its group).

    ``policy``: the request is a policy program (see :func:`_serve_request`). With ``pid_namespace`` (policy
    programs under bwrap) the child (A) makes a new user, PID and IPC namespace and forks its init (B, pid 1 there),
    which forks the process that reads the request and runs it (C, pid 2). So C can name no process but B and
    itself: not the worker, not the other workers, not a sibling. B and A hold no request and only pass C's exit
    status back up. A that can't make the namespaces answers ``sandbox_failed``.
    """
    import fcntl

    pid = os.fork()
    if pid == 0:  # the child
        try:
            os.setpgid(0, 0)
            signal.set_wakeup_fd(-1)
            signal.signal(signal.SIGCHLD, signal.SIG_DFL)
            # Lift both above 4 first: either may already be 3 or 4, and the first dup2 would clobber the other.
            result_fd, request_fd = (fcntl.fcntl(fd, fcntl.F_DUPFD, 16) for fd in (result_fd, request_fd))
            os.dup2(result_fd, 3)
            os.dup2(request_fd, 4)
            null = os.open(os.devnull, os.O_RDWR)
            for fd in (0, 1, 2):
                os.dup2(null, fd)
            # Everything else goes, the other requests' pipes and the control socket included.
            os.closerange(5, 1 << 16)
            try:
                isolated = _enter_pid_namespace(required=pid_namespace)
            except _ProgramError as exc:
                _write_all(3, _frame(json.dumps(_error_out(exc)).encode()))
                os._exit(0)
            if isolated:
                _run_in_pid_namespace(role_fn, cq, kind, policy)
            _serve_request(role_fn, cq, kind, policy)
        finally:
            os._exit(0)
    try:
        os.setpgid(pid, pid)
    except OSError:
        pass
    return pid


def _error_out(exc: _ProgramError) -> dict:
    return {"status": "error", "kind": exc.kind, "detail": _short(exc.detail)}


def _serve_request(role_fn, cq, kind: str | None, policy: bool = False) -> None:
    """Read the request on fd 4, run it under the child limits and the filter, and write the result on fd 3.

    ``policy`` (a policy program): at most :data:`POLICY_MAX_FILES` open files and the allow-list filter.
    """
    data = bytearray()
    while len(data) <= MAX_REQUEST_BYTES:
        chunk = os.read(4, 1 << 20)
        if not chunk:
            break
        data.extend(chunk)
    os.close(4)
    request = json.loads(bytes(data))
    del data
    try:
        _set_child_limits(request["timeout_s"], request["memory_limit_mb"], POLICY_MAX_FILES if policy else None)
        _drop_capabilities(required=kind == "bwrap")
        _no_signals(required=kind == "bwrap", allow_list=policy)
        out = role_fn(cq, request)
    except _ProgramError as exc:
        out = _error_out(exc)
    _write_all(3, _frame(json.dumps(out).encode()))


_PR_SET_PDEATHSIG = 1


def _enter_pid_namespace(required: bool) -> bool:
    """Under bwrap (``required``): make the next child pid 1 of a new user, PID and IPC namespace, or refuse.

    Unprivileged (the new user namespace grants what the others need). The IPC namespace (and any SysV or POSIX IPC
    object in it) dies with the program, so nothing it makes outlives it or reaches the next one. Returns whether it
    did; a child that must and can't fails with ``sandbox_failed``.
    """
    if not required:
        return False
    unshare = getattr(os, "unshare", None)
    if unshare is None or not sys.platform.startswith("linux"):
        raise _ProgramError("sandbox_failed", "no PID namespaces on this platform")
    try:
        unshare(os.CLONE_NEWUSER | os.CLONE_NEWPID | os.CLONE_NEWIPC)
    except OSError as exc:
        raise _ProgramError("sandbox_failed", f"could not make a PID namespace: {exc}") from None
    _no_ptrace()  # unchanged by the new credentials, but cheap to make sure
    return True


def _run_in_pid_namespace(role_fn, cq, kind: str | None, policy: bool = False) -> None:
    """A: fork B (pid 1 of the new namespace), which forks C to serve the request; exit as C did. Never returns.

    B sends C's wait status to A on a pipe (an init can't re-raise a signal on itself, and an exit code can't tell
    ``exit(137)`` from ``SIGKILL``): A exits with C's code, or dies of C's signal.
    """
    import ctypes
    import resource
    import select

    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))  # A may re-raise C's signal on itself below
    alive_r, alive_w = os.pipe()
    status_r, status_w = os.pipe()
    init = os.fork()
    if init == 0:  # B
        os.close(alive_w)
        os.close(status_r)
        # B dies with A (the worker kills A at the deadline), and the namespace, C included, dies with B.
        ctypes.CDLL(None, use_errno=True).prctl(_PR_SET_PDEATHSIG, signal.SIGKILL, 0, 0, 0)
        if select.select([alive_r], [], [], 0)[0]:  # A was already gone
            os._exit(1)
        program = os.fork()
        if program == 0:  # C
            os.close(alive_r)
            os.close(status_w)
            _serve_request(role_fn, cq, kind, policy)
            os._exit(0)
        for fd in (3, 4, alive_r):
            os.close(fd)
        while True:  # as init, B also reaps anything reparented to it (C can't fork, but be sure)
            pid, status = os.waitpid(-1, 0)
            if pid == program:
                break
        code = os.waitstatus_to_exitcode(status)  # the exit code, or minus the signal number
        os.write(status_w, struct.pack("=i", code))
        os._exit(0)
    for fd in (3, 4, alive_r, status_w):
        os.close(fd)
    data = b""
    while len(data) < 4:
        chunk = os.read(status_r, 4 - len(data))
        if not chunk:
            break
        data += chunk
    os.waitpid(init, 0)
    if len(data) < 4:  # B died before C finished (it is killed only with A, so this is not expected)
        os._exit(1)
    (code,) = struct.unpack("=i", data)
    if code >= 0:
        os._exit(code)
    number = -code
    if number not in (signal.SIGKILL, signal.SIGSTOP):
        signal.signal(number, signal.SIG_DFL)
    os.kill(os.getpid(), number)
    os._exit(128 + number)


def _drop_capabilities(required: bool) -> None:
    """Linux: clear every capability (C holds the full set in its new user namespace until here)."""
    if not sys.platform.startswith("linux"):
        return
    import ctypes

    libc = ctypes.CDLL(None, use_errno=True)
    header = (ctypes.c_uint32 * 2)(0x20080522, 0)  # _LINUX_CAPABILITY_VERSION_3, this process
    data = (ctypes.c_uint32 * 6)()  # effective, permitted, inheritable, twice: all zero
    pr_cap_ambient, pr_cap_ambient_clear_all = 47, 4
    libc.prctl(pr_cap_ambient, pr_cap_ambient_clear_all, 0, 0, 0)
    if libc.capset(header, data) != 0 and required:
        raise _ProgramError("sandbox_failed", f"could not drop capabilities: errno {ctypes.get_errno()}")


def _kill(pid: int) -> None:
    # The child itself (it may have left its process group) and its group. Safe from pid reuse: the worker kills
    # only children it has not reaped yet, whose pids (and so their group ids) are still theirs.
    for kill in (os.kill, os.killpg):
        try:
            kill(pid, signal.SIGKILL)
        except (ProcessLookupError, PermissionError):
            pass


def _no_ptrace() -> None:
    # Linux: a non-dumpable process can't be read or traced through /proc by another process of the same user, so
    # one program can't reach the worker's memory or its siblings'. Forked children inherit the flag.
    if not sys.platform.startswith("linux"):
        return
    import ctypes

    pr_set_dumpable = 4
    ctypes.CDLL(None, use_errno=True).prctl(pr_set_dumpable, 0, 0, 0, 0)


# Linux seccomp filters. System call numbers by name, (x86_64, aarch64); None where the architecture lacks the call.
# From the kernel's arch/x86/entry/syscalls/syscall_64.tbl and include/uapi/asm-generic/unistd.h (v6.12).
_NR = {
    # Calls that act on a pid: allowed only on the child's own pid ("own"), or on 0 or its own pid ("own_or_0").
    "kill": (62, 129), "tkill": (200, 130), "tgkill": (234, 131), "rt_sigqueueinfo": (129, 138),
    "rt_tgsigqueueinfo": (297, 240), "process_vm_readv": (310, 270), "process_vm_writev": (311, 271),
    "prlimit64": (302, 261), "sched_setaffinity": (203, 122), "sched_setscheduler": (144, 119),
    "sched_setparam": (142, 118), "sched_setattr": (314, 274), "setpriority": (141, 140), "ioprio_set": (251, 30),
    "fcntl": (72, 25), "ioctl": (16, 29),
    # A policy program's allow-list (see _POLICY_SYSCALLS).
    "read": (0, 63), "pread64": (17, 67), "readv": (19, 65), "write": (1, 64), "writev": (20, 66),
    "openat": (257, 56), "close": (3, 57), "lseek": (8, 62), "fstat": (5, 80), "newfstatat": (262, 79),
    "statx": (332, 291), "faccessat": (269, 48), "faccessat2": (439, 439), "readlinkat": (267, 78),
    "getdents64": (217, 61), "dup": (32, 23), "dup3": (292, 24), "mmap": (9, 222), "munmap": (11, 215),
    "mremap": (25, 216), "mprotect": (10, 226), "madvise": (28, 233), "brk": (12, 214), "exit": (60, 93),
    "exit_group": (231, 94), "rt_sigreturn": (15, 139), "rt_sigaction": (13, 134), "rt_sigprocmask": (14, 135),
    "sigaltstack": (131, 132), "futex": (202, 98), "sched_yield": (24, 124), "getpid": (39, 172),
    "gettid": (186, 178), "getppid": (110, 173), "getuid": (102, 174), "geteuid": (107, 175), "getgid": (104, 176),
    "getegid": (108, 177), "getcwd": (79, 17), "uname": (63, 160), "sysinfo": (99, 179), "getrusage": (98, 165),
    "clock_gettime": (228, 113), "clock_getres": (229, 114), "gettimeofday": (96, 169), "nanosleep": (35, 101),
    "clock_nanosleep": (230, 115), "sched_getaffinity": (204, 123), "restart_syscall": (219, 128),
    "getrandom": (318, 278), "getpriority": (140, 141), "fstatfs": (138, 44), "statfs": (137, 43),
    "getcpu": (309, 168),
    # x86_64's older forms of the calls above (glibc and OCCT may use them there; ``time`` without the vDSO).
    "open": (2, None), "stat": (4, None), "lstat": (6, None), "access": (21, None), "readlink": (89, None),
    "getdents": (78, None), "dup2": (33, None), "time": (201, None), "poll": (7, None),
    # Refused for every child (scorer and reference children use the deny-list filter).
    "pidfd_send_signal": (424, 424), "ptrace": (101, 117), "unshare": (272, 97), "setns": (308, 268),
    "mount": (165, 40), "umount2": (166, 39), "pivot_root": (155, 41), "open_tree": (428, 428),
    "move_mount": (429, 429), "fsopen": (430, 430), "fsconfig": (431, 431), "fsmount": (432, 432),
    "fspick": (433, 433), "mount_setattr": (442, 442),
    "shmget": (29, 194), "shmat": (30, 196), "shmctl": (31, 195), "shmdt": (67, 197), "semget": (64, 190),
    "semop": (65, 193), "semctl": (66, 191), "semtimedop": (220, 192), "msgget": (68, 186), "msgsnd": (69, 189),
    "msgrcv": (70, 188), "msgctl": (71, 187), "mq_open": (240, 180), "mq_unlink": (241, 181),
    "mq_timedsend": (242, 182), "mq_timedreceive": (243, 183), "mq_notify": (244, 184), "mq_getsetattr": (245, 185),
    "add_key": (248, 217), "request_key": (249, 218), "keyctl": (250, 219), "io_uring_setup": (425, 425),
    "io_uring_enter": (426, 426), "io_uring_register": (427, 427), "bpf": (321, 280), "userfaultfd": (323, 282),
    "perf_event_open": (298, 241),
}
_OWN_SYSCALLS = ("kill", "tkill", "tgkill", "rt_sigqueueinfo", "rt_tgsigqueueinfo", "process_vm_readv",
              "process_vm_writev")
_OWN_OR_0_SYSCALLS = (
    "prlimit64", "sched_setaffinity", "sched_setscheduler", "sched_setparam", "sched_setattr",
)
# A policy program's child allows only these (plus the pid-checked calls above), and refuses everything else with
# EPERM: no sockets, pipes, eventfds, memfds, SysV or POSIX IPC, keyrings, io_uring, bpf, userfaultfd,
# perf_event_open, timers, new namespaces or mounts. Derived on aarch64 (bwrap) by recording, with a
# SECCOMP_RET_USER_NOTIF listener in the program's init, every call made after the filter's place in the child by
# honest programs: the reference programs of every generator family (train and held-out seeds), render on and
# off, a target to score against, and programs that fillet, shell, loft, sweep, revolve, mirror, write text (font
# files), use numpy and math, print, raise, fail an OCCT operation, recurse too deep, run out of memory or return
# no or a wrong result. They used read-only file calls (openat, fstat, newfstatat, faccessat, getdents64, close,
# fcntl F_SETFD), memory calls (mmap, munmap, brk), getrandom, write and exit_group. The rest is margin for the
# same kinds of work (reads, memory, signals to itself, time, ids) with no effect outside the child; the x86_64
# list maps the same names, plus x86_64's older forms and the calls glibc falls back to there without the vDSO or
# rseq (time, getcpu) or may use for reads (statfs, fstatfs, poll); it was checked against the kernel's table and
# glibc's wrappers, not traced or run there.
# tests/test_cad_tool_rl_cadquery.py runs a broad set of honest programs under it, so a missing call fails there.
_POLICY_SYSCALLS = (
    "read", "pread64", "readv", "write", "writev", "close", "lseek", "fstat", "newfstatat", "statx",
    "faccessat", "faccessat2", "readlinkat", "getdents64", "dup", "dup3", "mmap", "munmap", "mremap", "mprotect",
    "madvise", "brk", "exit", "exit_group", "rt_sigreturn", "rt_sigaction", "rt_sigprocmask", "sigaltstack",
    "sched_yield", "getpid", "gettid", "getppid", "getuid", "geteuid", "getgid", "getegid", "getcwd",
    "uname", "sysinfo", "getrusage", "clock_gettime", "clock_getres", "gettimeofday", "nanosleep",
    "clock_nanosleep", "sched_getaffinity", "restart_syscall", "getrandom", "getpriority", "fstatfs", "statfs",
    "getcpu", "stat", "lstat", "access", "readlink", "getdents", "dup2", "time", "poll",
)
# Allowed for a policy program only with these flags (see _seccomp_program): ``openat`` / ``open`` read-only
# (O_WRONLY, O_RDWR, O_CREAT and O_TRUNC refused, so no write to a /proc knob of bwrap's init or /proc/self; a pty
# is allocated by any open of /dev/ptmx, so bwrap's /dev/pts is empty instead, see sandbox_command),
# ``futex`` private only (FUTEX_PRIVATE_FLAG, so no wait or wake on a page shared with a sibling).
_O_WRITE_FLAGS = 0o3 | 0o100 | 0o1000  # O_ACCMODE | O_CREAT | O_TRUNC (the same on x86_64 and aarch64)
_FUTEX_PRIVATE_FLAG = 128
# Scorer and reference children (no policy code) allow everything else but these.
_REFUSED_SYSCALLS = (
    "pidfd_send_signal", "ptrace", "unshare", "setns", "mount", "umount2", "pivot_root", "open_tree", "move_mount",
    "fsopen", "fsconfig", "fsmount", "fspick", "mount_setattr", "shmget", "shmat", "shmctl", "shmdt", "semget",
    "semop", "semctl", "semtimedop", "msgget", "msgsnd", "msgrcv", "msgctl", "mq_open", "mq_unlink", "mq_timedsend",
    "mq_timedreceive", "mq_notify", "mq_getsetattr", "add_key", "request_key", "keyctl", "io_uring_setup",
    "io_uring_enter", "io_uring_register", "bpf", "userfaultfd", "perf_event_open",
)


def _numbers(names: tuple, index: int) -> tuple:
    return tuple(_NR[name][index] for name in names if _NR[name][index] is not None)


# Per architecture: "own" and "own_or_0" as above; "setpriority" / "ioprio_set" only PRIO_PROCESS /
# IOPRIO_WHO_PROCESS with who the own pid or 0; "fcntl" never F_SETOWN, F_SETOWN_EX or F_SETSIG, and for a policy
# program only F_DUPFD, F_GETFD, F_SETFD, F_GETFL, F_SETFL and F_DUPFD_CLOEXEC; "ioctl" never FIOSETOWN or
# SIOCSPGRP, and for a policy program only TCGETS; "open" (openat, open) and "futex" for a policy program only
# read-only and private (_O_WRITE_FLAGS, _FUTEX_PRIVATE_FLAG); "allowed" the policy allow-list; "refused" the
# deny-list.
_SECCOMP_ARCHES = {
    machine: {
        "arch": arch,
        "own": _numbers(_OWN_SYSCALLS, index),
        "own_or_0": _numbers(_OWN_OR_0_SYSCALLS, index),
        "setpriority": _NR["setpriority"][index],
        "ioprio_set": _NR["ioprio_set"][index],
        "fcntl": _NR["fcntl"][index],
        "ioctl": _NR["ioctl"][index],
        "open": _numbers(("openat", "open"), index),
        "futex": _NR["futex"][index],
        "allowed": _numbers(_POLICY_SYSCALLS, index),
        "refused": _numbers(_REFUSED_SYSCALLS, index),
    }
    for machine, arch, index in (("x86_64", 0xC000003E, 0), ("aarch64", 0xC00000B7, 1))
}
_POLICY_FCNTL = (0, 1, 2, 3, 4, 1030)  # F_DUPFD, F_GETFD, F_SETFD, F_GETFL, F_SETFL, F_DUPFD_CLOEXEC
_POLICY_IOCTL = (0x5401,)  # TCGETS (isatty)
_F_SETOWN, _F_SETSIG, _F_SETOWN_EX = 8, 10, 15
_FIOSETOWN, _SIOCSPGRP = 0x8901, 0x8902
_PRIO_PROCESS, _IOPRIO_WHO_PROCESS = 0, 1
_SECCOMP_ALLOW, _SECCOMP_DENY = 0x7FFF0000, 0x00050000 | errno.EPERM  # SECCOMP_RET_ALLOW, SECCOMP_RET_ERRNO(EPERM)


def _seccomp_program(machine: str, pid: int, allow_list: bool = False) -> bytes:
    """The classic-BPF program of :func:`_no_signals` for ``machine``, as ``struct sock_filter`` bytes.

    ``allow_list`` (policy programs): refuse every call not in ``allowed`` or the pid-checked groups.
    """
    table = _SECCOMP_ARCHES[machine]
    ld_abs, jeq, jge, ret, and_k = 0x20, 0x15, 0x35, 0x06, 0x54

    def arg(index: int) -> tuple:  # the low 32 bits of args[index] (little-endian): the kernel's int argument
        return (ld_abs, None, None, 16 + 8 * index)

    # (code, jump-if-true label, jump-if-false label, k); labels resolve to forward offsets below.
    code: list[tuple[int, str | None, str | None, int]] = [
        (ld_abs, None, None, 4),  # seccomp_data.arch
        (jeq, None, "deny", table["arch"]),  # another ABI (i386, x32 via its own arch): refuse everything
        (ld_abs, None, None, 0),  # seccomp_data.nr
    ]
    if machine == "x86_64":
        code.append((jge, "deny", None, 0x40000000))  # x32 system calls
    code += [(jeq, "own", None, number) for number in table["own"]]
    code += [(jeq, "own_or_0", None, number) for number in table["own_or_0"]]
    code += [
        (jeq, "setpriority", None, table["setpriority"]),
        (jeq, "ioprio_set", None, table["ioprio_set"]),
        (jeq, "fcntl", None, table["fcntl"]),
        (jeq, "ioctl", None, table["ioctl"]),
    ]
    if allow_list:
        open_labels = dict(zip(table["open"], ("openat", "open"), strict=False))
        code += [(jeq, label, None, number) for number, label in open_labels.items()]
        code.append((jeq, "futex", None, table["futex"]))
        code += [(jeq, "allow", None, number) for number in table["allowed"]]
        code.append((ret, None, None, _SECCOMP_DENY))
    else:
        code += [(jeq, "deny", None, number) for number in table["refused"]]
        code.append((ret, None, None, _SECCOMP_ALLOW))
    labels: dict[str, int] = {}

    def block(label: str, *instructions: tuple) -> None:
        labels[label] = len(code)
        code.extend(instructions)

    block("own", arg(0), (jeq, "allow", "deny", pid))
    block("own_or_0", arg(0), (jeq, "allow", None, 0), (jeq, "allow", "deny", pid))
    block("setpriority", arg(0), (jeq, None, "deny", _PRIO_PROCESS), arg(1), (jeq, "allow", None, 0),
          (jeq, "allow", "deny", pid))
    block("ioprio_set", arg(0), (jeq, None, "deny", _IOPRIO_WHO_PROCESS), arg(1), (jeq, "allow", None, 0),
          (jeq, "allow", "deny", pid))
    if allow_list:
        for label, commands in (("fcntl", _POLICY_FCNTL), ("ioctl", _POLICY_IOCTL)):
            checks = [(jeq, "allow", None, command) for command in commands]
            block(label, arg(1), *checks, (ret, None, None, _SECCOMP_DENY))
        # openat(dirfd, path, flags) and open(path, flags): read-only; futex(addr, op, ...): private only.
        for label, index in (("openat", 2), ("open", 1)):
            if label in open_labels.values():
                block(label, arg(index), (and_k, None, None, _O_WRITE_FLAGS), (jeq, "allow", "deny", 0))
        block("futex", arg(1), (and_k, None, None, _FUTEX_PRIVATE_FLAG),
              (jeq, "allow", "deny", _FUTEX_PRIVATE_FLAG))
    else:
        block("fcntl", arg(1), (jeq, "deny", None, _F_SETOWN), (jeq, "deny", None, _F_SETOWN_EX),
              (jeq, "deny", "allow", _F_SETSIG))
        block("ioctl", arg(1), (jeq, "deny", None, _FIOSETOWN), (jeq, "deny", "allow", _SIOCSPGRP))
    block("allow", (ret, None, None, _SECCOMP_ALLOW))
    block("deny", (ret, None, None, _SECCOMP_DENY))
    out = bytearray()
    for index, (op, if_true, if_false, k) in enumerate(code):
        jt = labels[if_true] - index - 1 if if_true else 0
        jf = labels[if_false] - index - 1 if if_false else 0
        if not (0 <= jt <= 255 and 0 <= jf <= 255):
            raise ValueError("seccomp jump out of range")
        out += struct.pack("=HBBI", op, jt, jf, k & 0xFFFFFFFF)
    return bytes(out)


def _no_signals(required: bool, allow_list: bool = False) -> None:
    """Linux: from here on the child can signal, trace, limit or reschedule no process but itself.

    A seccomp filter (with ``no_new_privs``) refuses with ``EPERM`` the calls that act on another pid (see
    :data:`_SECCOMP_ARCHES`) and SIGIO ownership. With ``allow_list`` (a policy program) it refuses every call but
    :data:`_POLICY_SYSCALLS`; otherwise (scorer and reference children) it refuses :data:`_REFUSED_SYSCALLS`: IPC,
    keyrings, io_uring, bpf, userfaultfd, perf_event_open, ptrace, new namespaces and mounts. ``required`` (under
    bwrap): a child that can't install it refuses to run (``sandbox_failed``), as on another architecture or a
    32-bit Python.
    """
    if not sys.platform.startswith("linux"):
        return
    import ctypes

    machine = os.uname().machine
    if machine not in _SECCOMP_ARCHES or sys.maxsize < 2**32:
        if required:
            raise _ProgramError(
                "sandbox_failed",
                f"no signal filter for {machine} with a {64 if sys.maxsize >= 2**32 else 32}-bit Python "
                "(64-bit x86_64 and aarch64 only)",
            )
        return
    program = _seccomp_program(machine, os.getpid(), allow_list=allow_list)
    buffer = ctypes.create_string_buffer(program, len(program))
    # struct sock_fprog: an unsigned short count, then (natively aligned) a pointer to the instructions.
    fprog = struct.pack("@HP", len(program) // 8, ctypes.addressof(buffer))
    libc = ctypes.CDLL(None, use_errno=True)
    pr_set_no_new_privs, pr_set_seccomp, seccomp_mode_filter = 38, 22, 2
    installed = libc.prctl(pr_set_no_new_privs, 1, 0, 0, 0) == 0 and libc.prctl(
        pr_set_seccomp, seccomp_mode_filter, ctypes.c_char_p(fprog), 0, 0
    ) == 0
    if not installed and required:
        raise _ProgramError("sandbox_failed", f"could not install the signal filter: errno {ctypes.get_errno()}")


def _worker_main(role: str, kind: str = "none") -> int:
    import collections
    import selectors

    # Control messages come on the datagram socket the trainer gave as stdin; replies go on a private copy of
    # stdout, and anything a library prints goes to /dev/null.
    # bwrap sets PWD after its own environment options; the allow-list holds without it.
    os.environ.pop("PWD", None)
    control = socket.socket(fileno=os.dup(0))
    stdout = os.dup(sys.stdout.buffer.fileno())
    null = os.open(os.devnull, os.O_RDWR)
    for fd in (0, 1):
        os.dup2(null, fd)
    os.close(null)

    import resource  # noqa: F401 - used by every child; imported here so no child imports from disk
    import select  # noqa: F401

    import cadquery as cq  # imported once; every request runs in a fresh fork of this state
    from OCP.OSD import OSD_ThreadPool

    # OCCT's default thread pool would start worker threads at the first boolean; a process with threads is not
    # safe to fork, so OCCT runs single-threaded here and in every child (which also suits RLIMIT_NPROC on Linux).
    OSD_ThreadPool.DefaultPool_s(1)
    _no_ptrace()
    if role == "scorer":
        _warm_scorer(cq)
    role_fn = _scorer_child if role == "scorer" else _program_child
    # Policy programs get a user, PID and IPC namespace each under bwrap (about 21 ms more per program on a 16-core
    # aarch64 host: two more forks of the worker), at most POLICY_MAX_FILES open files and the allow-list filter.
    # Scorer children (which parse a program's BREP but run none of its code) and reference children (our own
    # target programs) get the deny-list filter and the other limits only.
    policy = role == "program"
    isolate = kind == "bwrap" and policy
    max_live = max(1, os.cpu_count() or 1)
    wake_r, wake_w = os.pipe()
    os.set_blocking(wake_r, False)
    os.set_blocking(wake_w, False)
    signal.signal(signal.SIGCHLD, lambda *_: None)
    signal.set_wakeup_fd(wake_w, warn_on_full_buffer=False)
    _write_all(stdout, _frame(b"READY"))
    selector = selectors.DefaultSelector()
    selector.register(control.fileno(), selectors.EVENT_READ)
    selector.register(wake_r, selectors.EVENT_READ)
    live: dict[int, dict] = {}  # pid -> {id, deadline}
    dying: set[int] = set()  # killed at their deadline, not reaped yet
    waiting: collections.deque = collections.deque()  # (id, deadline_s, request fd, result fd), waiting for a CPU
    fd_size = array.array("i").itemsize

    def send(message: dict) -> None:
        _write_all(stdout, _frame(json.dumps(message).encode()))

    def start(item) -> None:
        request_id, deadline_s, request_fd, result_fd = item
        try:
            pid = _fork_child(role_fn, cq, request_fd, result_fd, None if kind == "none" else kind,
                              pid_namespace=isolate, policy=policy)
        finally:
            os.close(request_fd)
            os.close(result_fd)
        # The deadline runs from the fork, so time spent waiting for a CPU doesn't count against the request.
        live[pid] = {"id": request_id, "deadline": time.monotonic() + deadline_s}
        send({"event": "started", "id": request_id, "pid": pid})

    def reap() -> None:
        while True:
            try:
                pid, status = os.waitpid(-1, os.WNOHANG)
            except ChildProcessError:
                return
            if pid == 0:
                return
            dying.discard(pid)
            entry = live.pop(pid, None)
            if entry is not None:
                send({"id": entry["id"], "status": "exited", "returncode": os.waitstatus_to_exitcode(status)})

    def receive() -> bool:
        try:
            message, ancillary, _, _ = control.recvmsg(4096, socket.CMSG_SPACE(2 * fd_size))
        except (BlockingIOError, InterruptedError):
            return True
        except ConnectionResetError:
            message, ancillary = b"", []
        fds = array.array("i")
        for level, message_type, payload in ancillary:
            if level == socket.SOL_SOCKET and message_type == socket.SCM_RIGHTS:
                fds.frombytes(payload[: len(payload) - len(payload) % fd_size])
        if not message:
            for fd in fds:
                os.close(fd)
            return False
        info = json.loads(message)
        if len(fds) != 2:
            for fd in fds:
                os.close(fd)
            send({"id": info["id"], "status": "child_failed", "returncode": None})
            return True
        waiting.append((info["id"], float(info["deadline_s"]), fds[0], fds[1]))
        return True

    # A datagram socket gives no EOF when the trainer dies, so the worker also watches its parent: when the trainer
    # is gone (macOS: SIGKILL, os._exit or a crash, where nothing like bwrap's --die-with-parent exists) the worker
    # is reparented and exits within a second. Under bwrap its parent is bwrap's init, which doesn't change.
    parent = os.getppid()
    try:
        while True:
            if os.getppid() != parent:
                return 0
            while waiting and len(live) < max_live:
                start(waiting.popleft())
            now = time.monotonic()
            wake = min([entry["deadline"] for entry in live.values()] + [now + 1.0])
            for key, _ in selector.select(timeout=max(0.0, wake - now)):
                if key.fd == wake_r:
                    try:
                        while os.read(wake_r, 4096):
                            pass
                    except (BlockingIOError, InterruptedError):
                        pass
                elif not receive():
                    return 0
            reap()
            now = time.monotonic()
            for pid in [pid for pid, entry in live.items() if entry["deadline"] <= now]:
                # Answer at once and never wait on the child: it may have left its group or ignore everything but
                # SIGKILL; it is reaped by a later sweep.
                _kill(pid)
                dying.add(pid)
                send({"id": live.pop(pid)["id"], "status": "timeout", "returncode": None})
    finally:
        # However the loop ends (the trainer gone, a broken pipe), no child outlives the worker.
        for _, _, request_fd, result_fd in waiting:
            os.close(request_fd)
            os.close(result_fd)
        for pid in [*live, *dying]:
            _kill(pid)
        ended = time.monotonic() + 5.0
        while (live or dying) and time.monotonic() < ended:
            reap()
            time.sleep(0.01)

if __name__ == "__main__" and len(sys.argv) == 4 and sys.argv[1] == "--worker":
    sys.exit(_worker_main(sys.argv[2], sys.argv[3]))
