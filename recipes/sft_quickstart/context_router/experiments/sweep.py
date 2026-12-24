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

"""Launch the results/ sweep: per model, optional untrained baselines plus full-parameter and LoRA SFT.

Every run uses the same settings per mode; each is its own background process with its own log.

  CR_TRAIN=rows.jsonl CR_TEST=test.jsonl CR_RUNS=runs/sweep CR_CONNECTION=PROFILE \\
    python -m recipes.sft_quickstart.context_router.experiments.sweep [--dry-run]

CR_MODES (default "full,lora"), CR_BASELINES ("1" or "0") and CR_STEPS (default 215) select what runs.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[4]
PY = sys.executable
CONN = os.environ.get("CR_CONNECTION")
TRAIN = Path(os.environ.get("CR_TRAIN", "train.jsonl"))
TEST = Path(os.environ.get("CR_TEST", "test.jsonl"))
RUNS = Path(os.environ.get("CR_RUNS", "runs/context-router-sweep")).resolve()
LOGS = RUNS / "logs"
MODES = os.environ.get("CR_MODES", "full,lora").split(",")
BASELINES = os.environ.get("CR_BASELINES", "1") == "1"

MODELS = {
    "qwen3-4b": ("Qwen/Qwen3-4B-Instruct-2507", "qwen3_instruct"),
    "qwen3-8b": ("Qwen/Qwen3-8B", None),
    "qwen3.5-9b": ("Qwen/Qwen3.5-9B", None),
    "qwen3-30b-a3b": ("Qwen/Qwen3-30B-A3B", None),
}
# One adapter for all four models; routed MoE experts don't take LoRA.
ATTN = ["q_proj", "k_proj", "v_proj", "o_proj"]
COMMON = {"max_seq_len": 32768, "train_batch_size": 32, "max_steps": int(os.environ.get("CR_STEPS", 215))}
LR = {"full": 2e-5, "lora": 1e-4}


def connection_args() -> list[str]:
    return [f"connection={CONN}"] if CONN else []


def lora_job_config(slug: str, kind: str) -> Path:
    """The catalog's LoRA file for ``kind`` (training or inference) with attention-only targets."""
    catalog_dir = REPO / "model-catalog/models" / MODELS[slug][0].split("/")[1].lower() / "standard"
    job = json.loads((catalog_dir / f"h200-{kind}-lora.json").read_text())

    def retarget(node):
        if isinstance(node, dict):
            if "peft_config" in node:
                node["peft_config"]["target_modules"] = ATTN
            for value in node.values():
                retarget(value)
        elif isinstance(node, list):
            for value in node:
                retarget(value)

    retarget(job)
    path = RUNS / "jobs" / f"{slug}-{kind}-lora-attn.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(job, indent=2))
    return path


def commands() -> dict[str, list[str]]:
    cmds = {}
    for slug, (model, renderer) in MODELS.items():
        extra = [f"renderer_name={renderer}"] if renderer else []
        if BASELINES:
            cmds[f"{slug}-base"] = [
                PY, "-m", "recipes.inference.generate", *connection_args(), f"model={model}",
                "context=standard", "hardware=h200", "lora=false", f"prompts_file={TEST.resolve()}",
                f"out={RUNS}/{slug}-base/completions.jsonl", "temperature=0", "max_tokens=8",
                "poll_timeout=7200", *extra,
            ]
        for mode in MODES:
            args = [
                PY, "-m", "recipes.sft_quickstart.conversational.train", *connection_args(),
                f"model={model}", f"lora={'true' if mode == 'lora' else 'false'}", f"dataset={TRAIN.resolve()}",
                f"lr={LR[mode]}", f"log_path={RUNS}/{slug}-{mode}", "poll_timeout=7200", *extra,
                *(f"{k}={v}" for k, v in COMMON.items()),
            ]
            if mode == "lora":
                args.append(f"job_config={lora_job_config(slug, 'training')}")
            cmds[f"{slug}-{mode}"] = args
    return cmds


def main() -> None:
    dry_run = "--dry-run" in sys.argv
    LOGS.mkdir(parents=True, exist_ok=True)
    manifest = {}
    for name, cmd in commands().items():
        (RUNS / name).mkdir(exist_ok=True)
        manifest[name] = {"cmd": cmd, "log": str(LOGS / f"{name}.log"), "started": time.time()}
        if dry_run:
            print(name, " ".join(cmd[3:]))
            continue
        with open(LOGS / f"{name}.log", "w") as log:
            # Detached, with every stream redirected, so closing the launching shell can't stop it.
            proc = subprocess.Popen(cmd, cwd=REPO, stdin=subprocess.DEVNULL, stdout=log,
                                    stderr=subprocess.STDOUT, start_new_session=True)
        manifest[name]["pid"] = proc.pid
    if not dry_run:
        (RUNS / "manifest.json").write_text(json.dumps(manifest, indent=2))
        print(f"launched {len(manifest)} runs; manifest at {RUNS}/manifest.json")


if __name__ == "__main__":
    main()
