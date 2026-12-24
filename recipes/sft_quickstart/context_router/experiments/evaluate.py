# Copyright 2025 Snowflake Inc.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Generate on a test set from finished sweep runs (``<slug>-lora`` or ``<slug>-full``) or untrained models (``<slug>-base``).

Reads the checkpoint ids each training log printed, serves LoRA checkpoints with the same attention-only
adapter they trained with, and appends each run's metrics to ``scores-<tag>.jsonl``.

  CR_RUNS=runs/sweep CR_TEST=test.jsonl CR_TAG=heldout CR_CONNECTION=PROFILE \\
    python -m recipes.sft_quickstart.context_router.experiments.evaluate qwen3.5-9b-lora qwen3.5-9b-base

CR_WAIT=1 runs them one at a time; a CPU machine with little memory can't host a dozen clients at once.
"""

from __future__ import annotations

import os
import re
import shlex
import subprocess
import sys
from pathlib import Path

from recipes.sft_quickstart.context_router.experiments.sweep import LOGS
from recipes.sft_quickstart.context_router.experiments.sweep import MODELS
from recipes.sft_quickstart.context_router.experiments.sweep import PY
from recipes.sft_quickstart.context_router.experiments.sweep import REPO
from recipes.sft_quickstart.context_router.experiments.sweep import RUNS
from recipes.sft_quickstart.context_router.experiments.sweep import connection_args
from recipes.sft_quickstart.context_router.experiments.sweep import lora_job_config

TEST = Path(os.environ.get("CR_TEST", "test.jsonl")).resolve()
TAG = os.environ.get("CR_TAG", "heldout")


def checkpoint_ids(run: str) -> tuple[str, str]:
    text = (LOGS / f"{run}.log").read_text(errors="ignore")
    jobs = re.findall(r"source_job_id=([0-9a-f-]{36})", text)
    checkpoints = re.findall(r"checkpoint_id=(cp_[0-9a-f-]{36})", text)
    if not jobs or not checkpoints:
        raise SystemExit(f"{run}: no checkpoint in {LOGS / run}.log; did training finish?")
    return jobs[-1], checkpoints[-1]


def evaluate(run: str) -> subprocess.Popen:
    slug, mode = run.rsplit("-", 1)
    model, renderer = MODELS[slug]
    out = RUNS / run / f"completions_{TAG}.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    source = []
    if mode != "base":
        job_id, checkpoint_id = checkpoint_ids(run)
        source = [f"source_job_id={job_id}", f"checkpoint_id={checkpoint_id}"]
    cmd = [
        PY, "-m", "recipes.inference.generate", *connection_args(), f"model={model}",
        "context=standard", "hardware=h200", f"lora={'true' if mode == 'lora' else 'false'}",
        *source, f"prompts_file={TEST}", f"out={out}", "temperature=0", "max_tokens=8", "poll_timeout=7200",
    ]
    if renderer:
        cmd.append(f"renderer_name={renderer}")
    if mode == "lora":
        cmd.append(f"job_config={lora_job_config(slug, 'inference')}")
    score = [PY, "-m", "recipes.sft_quickstart.context_router.score", f"labels={TEST}", f"completions={out}"]
    log = LOGS / f"{run}-eval-{TAG}.log"
    scores = RUNS / f"scores-{TAG}.jsonl"
    shell = (
        f"{shlex.join(cmd)} > {shlex.quote(str(log))} 2>&1 && "
        f"{shlex.join(score)} 2>&1 | tail -n 1 >> {shlex.quote(str(scores))}"
    )
    return subprocess.Popen(["bash", "-c", shell], cwd=REPO, stdin=subprocess.DEVNULL,
                            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True)


if __name__ == "__main__":
    for name in sys.argv[1:]:
        proc = evaluate(name)
        print(name, "eval pid", proc.pid, flush=True)
        if os.environ.get("CR_WAIT"):
            proc.wait()
