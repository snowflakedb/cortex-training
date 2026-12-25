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

"""Build an import directory whose tokenizer loads without remote code, and check its token ids against training.

Some base models (``Qwen/Qwen4-35B-A3B``) ship a custom-code tokenizer at the
repository root (``auto_map`` plus Python files) and a plain fast tokenizer
with a Jinja chat template under ``tokenizer-compat/``. A downloaded checkpoint
carries the root tokenizer, which needs ``trust_remote_code`` and extra
packages to load. This script writes ``out_dir`` with the checkpoint's weights
and model config (symlinked), the base repository's ``tokenizer-compat/``
files, and the processor configs with ``auto_map`` removed. Upload ``out_dir``
as described in docs/guides/training/external-weights.md.

With ``rows=``, it also checks that the compat tokenizer gives the same token
ids as the training renderer for prompt + answer key + end of turn, on the
first ``check_rows`` rows.
"""

from __future__ import annotations

import json
import logging
import os
import shutil
from pathlib import Path
from typing import Any

import chz

logger = logging.getLogger(__name__)

WEIGHT_FILES = ("model.safetensors.index.json", "config.json", "generation_config.json")
PROCESSOR_FILES = ("preprocessor_config.json", "processor_config.json", "video_preprocessor_config.json")
TOKENIZER_FILES = ("tokenizer.json", "tokenizer_config.json", "chat_template.jinja", "vocab.json", "merges.txt")


@chz.chz
class Config:
    # A downloaded checkpoint directory (Hugging Face safetensors).
    checkpoint_dir: str
    out_dir: str
    base_model: str = "Qwen/Qwen4-35B-A3B"
    tokenizer_subfolder: str = "tokenizer-compat"
    # Rows from prepare.py to compare token ids on; none skips the check.
    rows: str | None = None
    check_rows: int = 200
    renderer_name: str | None = None


def strip_auto_map(value: Any) -> Any:
    """``value`` with every ``auto_map`` entry removed, at any depth."""
    if isinstance(value, dict):
        return {key: strip_auto_map(item) for key, item in value.items() if key != "auto_map"}
    if isinstance(value, list):
        return [strip_auto_map(item) for item in value]
    return value


def build_import_dir(checkpoint_dir: Path, out_dir: Path, tokenizer_files: dict[str, Path]) -> list[str]:
    """Write the import directory; returns its file names. Raises if any JSON file still has ``auto_map``."""
    out_dir.mkdir(parents=True, exist_ok=True)
    for name in os.listdir(checkpoint_dir):
        if name.endswith(".safetensors") or name in WEIGHT_FILES:
            target = out_dir / name
            if target.is_symlink() or target.exists():
                target.unlink()
            target.symlink_to((checkpoint_dir / name).resolve())
    for name in PROCESSOR_FILES:
        source = checkpoint_dir / name
        if source.exists():
            (out_dir / name).write_text(json.dumps(strip_auto_map(json.loads(source.read_text())), indent=2))
    for name, source in tokenizer_files.items():
        shutil.copyfile(source, out_dir / name)
    for path in out_dir.glob("*.json"):
        if not path.name.endswith(".index.json") and "auto_map" in path.read_text():
            raise ValueError(f"{path.name} still has auto_map; the tokenizer would need remote code")
    return sorted(os.listdir(out_dir))


def parity(rows: list[dict[str, Any]], renderer: Any, tokenizer: Any) -> dict[str, int]:
    """How many rows the compat tokenizer encodes exactly like the training renderer (prompt + key + end)."""
    from recipes.sft_quickstart.decision_model.task import key_items

    end = tokenizer.convert_tokens_to_ids("<|im_end|>")
    same = 0
    for row in rows:
        ((ids, _),) = key_items(row["messages"], [row["gold"]], renderer, tokenizer)
        prompt = tokenizer.apply_chat_template(
            row["messages"][:-1], tokenize=False, add_generation_prompt=True, enable_thinking=False
        )
        compat = tokenizer(prompt, add_special_tokens=False)["input_ids"]
        compat += tokenizer(row["gold"], add_special_tokens=False)["input_ids"] + [end]
        same += compat == ids
    return {"rows": len(rows), "same_ids": same}


def main(config: Config) -> dict[str, Any]:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    from huggingface_hub import hf_hub_download

    tokenizer_files = {}
    for name in TOKENIZER_FILES:
        try:
            tokenizer_files[name] = Path(hf_hub_download(config.base_model, f"{config.tokenizer_subfolder}/{name}"))
        except Exception as exc:  # noqa: BLE001 - not every tokenizer has every file (vocab.json, merges.txt)
            logger.info("%s has no %s/%s (%s)", config.base_model, config.tokenizer_subfolder, name, type(exc).__name__)
    if "tokenizer.json" not in tokenizer_files:
        raise ValueError(f"{config.base_model} has no {config.tokenizer_subfolder}/tokenizer.json")
    files = build_import_dir(Path(config.checkpoint_dir).expanduser(), Path(config.out_dir).expanduser(), tokenizer_files)
    report: dict[str, Any] = {"out_dir": config.out_dir, "files": len(files)}
    if config.rows:
        from transformers import AutoTokenizer

        from recipes.sft_quickstart.decision_model.prepare import read_jsonl
        from recipes.utils import build_renderer

        compat = AutoTokenizer.from_pretrained(config.out_dir)
        _, renderer, _ = build_renderer(config.base_model, renderer_name=config.renderer_name, enable_thinking=False)
        report["parity"] = parity(read_jsonl(config.rows)[: config.check_rows], renderer, compat)
        if report["parity"]["same_ids"] != report["parity"]["rows"]:
            logger.warning("The compat tokenizer differs from the training renderer on some rows: %s", report["parity"])
    logger.info("%s", json.dumps(report))
    return report


if __name__ == "__main__":
    chz.nested_entrypoint(main)
