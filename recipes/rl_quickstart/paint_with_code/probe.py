# Copyright 2025 Snowflake Inc.
# SPDX-License-Identifier: Apache-2.0

"""The CPU HPSv3 aesthetic probe (tests use ``task.StubProbe``).

hpsv3 1.0.0 pins transformers 4.45.2, older than tinker-cookbook needs, so the
probe runs in a separate Python: ``$PAINT_PROBE_PYTHON`` (a venv with
``hpsv3==1.0.0``, ``matplotlib`` and ``tensorboard``) runs ``probe_server.py``
and the two talk JSON lines over stdin/stdout. The published checkpoint is the
one ``hpsv3`` downloads; the prompt is Modal's.
"""

from __future__ import annotations

import base64
import json
import logging
import os
import subprocess
import sys
import threading
from pathlib import Path

logger = logging.getLogger(__name__)

HPSV3_PROMPT = "a loose watercolour flower"
PYTHON_ENV = "PAINT_PROBE_PYTHON"
THREADS_ENV = "PAINT_PROBE_THREADS"
SERVER = Path(__file__).resolve().parent / "probe_server.py"


class HPSv3Probe:
    """Callable ``png -> mu`` (None when the probe is down), plus batched ``score_many``.

    The server starts on first use and is restarted after a failure.
    """

    def __init__(self, *, python: str | None = None, threads: int | None = None, prompt: str = HPSV3_PROMPT) -> None:
        self.python = python or os.environ.get(PYTHON_ENV) or sys.executable
        self.threads = threads
        self.prompt = prompt
        self._proc: subprocess.Popen | None = None
        self._lock = threading.Lock()

    def _start(self) -> subprocess.Popen:
        env = dict(os.environ)
        if self.threads:
            env[THREADS_ENV] = str(self.threads)
        proc = subprocess.Popen(
            [self.python, "-I", str(SERVER)],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            text=True,
            env=env,
        )
        ready = proc.stdout.readline()
        if not ready or not json.loads(ready).get("ready"):
            proc.kill()
            raise RuntimeError(f"the HPSv3 probe server did not start with {self.python}")
        return proc

    def score_many(self, pngs: list[bytes]) -> list[float | None]:
        if not pngs:
            return []
        with self._lock:
            try:
                if self._proc is None or self._proc.poll() is not None:
                    self._proc = self._start()
                request = {"images": [base64.b64encode(png).decode() for png in pngs], "prompt": self.prompt}
                self._proc.stdin.write(json.dumps(request) + "\n")
                self._proc.stdin.flush()
                answer = json.loads(self._proc.stdout.readline() or "{}")
                mus = answer.get("mu")
                if not isinstance(mus, list) or len(mus) != len(pngs):
                    raise RuntimeError(answer.get("error") or "the HPSv3 probe server gave no answer")
                return [float(mu) for mu in mus]
            except Exception:  # noqa: BLE001 - any probe failure is an infrastructure drop
                logger.warning("HPSv3 probe failed; these samples are dropped", exc_info=True)
                self.close()
                return [None] * len(pngs)

    def __call__(self, png: bytes) -> float | None:
        return self.score_many([png])[0]

    def close(self) -> None:
        proc, self._proc = self._proc, None
        if proc is not None and proc.poll() is None:
            proc.kill()
            proc.wait()
