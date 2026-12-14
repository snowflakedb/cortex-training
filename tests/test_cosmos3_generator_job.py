"""The Cosmos3-Nano generation SFT example resolves both of its jobs without the data packages installed."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]

RESOLVE = """
import json, sys
sys.modules["datasets"] = None  # any `import datasets` raises ImportError
from recipes.sft_quickstart.cosmos3_generator import train
from recipes.sft_quickstart.runner import job_body
jobs = {}
for lora in (False, True):
    # A train_data file is read only when the rows are loaded, not to resolve the job.
    config = train.resolved(train.Config(lora=lora, train_data="missing/rows.jsonl"))
    task = train.Cosmos3GenerationTask(
        config.model, num_rows=config.num_rows, cache_dir=config.cache_dir, train_data=config.train_data
    )
    jobs[str(lora)] = job_body(config, task)

# main() builds and submits the same jobs from a rows file, still without datasets. It checks the rows and loads
# the tokenizer first; the tokenizer is a stand-in, so the check needs no download.
import contextlib, tempfile, pathlib
from recipes import utils
from recipes.sft_quickstart.cosmos3_generator import task as generator_task
generator_task.load_media_tokens = lambda model: utils.MediaTokens(
    encode=lambda text: [1] * len(text), placeholder_ids={"image": 1, "video": 2}, pad_token_id=0
)
rows = pathlib.Path(tempfile.mkdtemp()) / "rows.jsonl"
(rows.parent / "still.png").write_bytes(b"\\x89PNG\\r\\n\\x1a\\n")
rows.write_text('{"image": "still.png", "caption": "a cup"}\\n')
submitted = []
@contextlib.contextmanager
def running_job(client, body, job_id=None):
    submitted.append(body)
    raise KeyboardInterrupt
    yield
utils.make_client = lambda *args, **kwargs: object()
utils.running_job = running_job
for lora in (False, True):
    try:
        train.main(train.Config(train_data=str(rows), lora=lora, config="unused"))
    except KeyboardInterrupt:
        pass
assert submitted == [jobs["False"], jobs["True"]], submitted
print(json.dumps(jobs))
"""


def test_both_jobs_resolve_without_the_datasets_package():
    pytest.importorskip("chz")
    pytest.importorskip("torch")
    result = subprocess.run(
        [sys.executable, "-c", RESOLVE], cwd=ROOT, capture_output=True, text=True, check=False
    )
    assert result.returncode == 0, result.stderr
    jobs = json.loads(result.stdout.splitlines()[-1])
    full = jobs["False"]["sub_job_configs"][0]["training_config"]
    lora = jobs["True"]["sub_job_configs"][0]["training_config"]
    assert full["cosmos3_generator"] == {"trainable_keys": ["moe_gen", "time_embedder", "vae2llm", "llm2vae"]}
    assert (full["optimizer"]["lr"], full["gradient_clipping"]) == (1e-4, 0.1)
    assert (lora["peft_config"]["r"], lora["peft_config"]["lora_alpha"], lora["optimizer"]["lr"]) == (32, 64, 5e-4)
