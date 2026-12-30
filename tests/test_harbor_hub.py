"""`train` and `train-report`: Harbor Hub training from one JSON file, on Arctic Platform's loop."""

from __future__ import annotations

import io
import json
import os
import sys
import types
from pathlib import Path

import pydantic
import pytest

from cortex_training._harbor_hub import catalog_job
from cortex_training._job_config import CATALOG_DIR
from cortex_training.cli import commands as cli

PROFILES = """\
[train]
account = "my_acct"
host = "my_acct.us-west-2.snowflakecomputing.com"
user = "ME"
authenticator = "PROGRAMMATIC_ACCESS_TOKEN"
token = "tok-123"
database = "TRAIN_DB"
schema = "RUNS"

[browser]
account = "ACME"
user = "ME"
authenticator = "externalbrowser"
"""


@pytest.fixture
def home(monkeypatch, tmp_path):
    for name in ("CORTEX_TRAINING_CONFIG", "CORTEX_TRAINING_CONNECTION", "CORTEX_TRAINING_HOST", "CORTEX_TRAINING_PAT",
                 "CORTEX_TRAINING_DATABASE", "CORTEX_TRAINING_SCHEMA", "CORTEX_TRAINING_BASE_URL"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("CORTEX_TRAINING_LOGIN_FILE", str(tmp_path / "no-login.json"))
    snowflake = Path(os.environ["SNOWFLAKE_HOME"])
    (snowflake / "connections.toml").write_text(PROFILES)
    (snowflake / "cortex-training").mkdir(exist_ok=True)
    (snowflake / "cortex-training" / "config.json").write_text(json.dumps({"profile": "train"}))
    return snowflake


class _Config(pydantic.BaseModel):
    """The settings of Arctic Platform's ``HubTrainingConfig`` that decide the Cortex job."""

    model_name: str = "Qwen/Qwen3.5-4B"
    hardware: str | None = None
    training_gpus: int = 2
    sampling_gpus: int = 4
    max_seq_len: int = 32768
    lora_rank: int = 32
    lora_target_modules: str = "all-linear"
    learning_rate: float = 5e-5
    seed: int = 42
    max_steps: int = 20
    start_from: str | None = None

    @property
    def lora(self):
        targets = self.lora_target_modules  # Module names, or one pattern.
        return self.lora_rank, targets.split(",") if targets.replace(",", "").isidentifier() else targets


class _Backend:
    def __init__(self, **fields):
        self.fields = fields


@pytest.fixture
def platform(monkeypatch):
    """Arctic Platform's Harbor Hub modules, recording what the commands hand them."""
    calls = []

    def run(dataset, config, backend, run_dir=None, *, check=False, resume=False, job=None):
        calls.append(
            dict(
                dataset=dataset, config=config, backend=backend.fields, run_dir=run_dir, check=check, resume=resume,
                job=job,
            )
        )
        return dict(dataset=dataset, train_tasks=3, eval_tasks=1)

    training = types.SimpleNamespace(
        load_config=lambda path: _Config(**json.loads(Path(path).read_text())),
        run=run,
        default_run_dir=lambda dataset: Path("/runs") / dataset.replace("/", "-"),
    )
    report = types.SimpleNamespace(
        summarize=lambda run_dir: dict(run_dir=str(run_dir), step=2),
        compare=lambda run_dir, other: dict(other=str(other)),
        format_report=lambda summary: f"Step {summary['step']}",
    )
    modules = {
        "arctic_platform": types.ModuleType("arctic_platform"),
        "arctic_platform.client": types.SimpleNamespace(CortexConfig=_Backend),
        "arctic_platform.integrations": types.ModuleType("arctic_platform.integrations"),
        "arctic_platform.integrations.harbor": types.SimpleNamespace(training=training, report=report),
    }
    for name, module in modules.items():
        monkeypatch.setitem(sys.modules, name, module)
    return calls


def _main(argv):
    stdout, stderr = io.StringIO(), io.StringIO()
    code = cli.main(argv, stdout=stdout, stderr=stderr)
    return code, stdout.getvalue(), stderr.getvalue()


def test_the_training_config_is_not_the_connection_config():
    args = cli.parse_args(["--config", "conn.json", "train", "--harbor-hub-dataset", "org/tasks", "--config", "t.json"])
    assert (args.config, args.train_config, args.harbor_hub_dataset) == ("conn.json", "t.json", "org/tasks")


def test_check_hands_the_profile_s_pat_connection_to_the_loop(home, platform, tmp_path):
    config = tmp_path / "config.json"
    config.write_text(json.dumps({"max_steps": 2}))
    code, out, err = _main(["train", "--harbor-hub-dataset", "org/tasks", "--config", str(config), "--check"])
    assert code == 0, err
    assert json.loads(out) == dict(dataset="org/tasks", train_tasks=3, eval_tasks=1)
    (call,) = platform
    assert call["config"].max_steps == 2 and call["check"] is True
    assert {sub["job_type"] for sub in call["job"]["sub_job_configs"]} == {"training", "sampling"}
    assert call["backend"] == dict(
        host="my-acct.us-west-2.snowflakecomputing.com", pat="tok-123", database="TRAIN_DB", schema="RUNS",
        job_comment=None,
    )
    assert "tok-123" not in out + err


TRAINABLE = [
    json.loads(path.read_text())["model_id"]
    for path in sorted(CATALOG_DIR.glob("*/model.json"))
    if list(path.parent.glob("*/*-training-*.json"))
]


def _sub_jobs(job):
    by_type = {sub["job_type"]: sub for sub in job["sub_job_configs"]}
    return by_type["training"]["training_config"], by_type["sampling"]["inference_config"]


def test_the_catalog_has_models_to_train():
    assert len(TRAINABLE) >= 21


@pytest.mark.parametrize("model", TRAINABLE)
def test_every_trainable_catalog_model_gets_its_catalog_job(model):
    config, job = catalog_job(_Config(model_name=model))
    training, sampling = _sub_jobs(job)
    assert job["hardware"] and {sub["model_name"] for sub in job["sub_job_configs"]} == {model}
    # What the run reports and checks is what the job will do.
    assert (config.training_gpus, config.sampling_gpus) == (training["n_gpus"], sampling["n_gpus"])
    assert config.max_seq_len == training["max_seq_len"] <= sampling["max_seq_len"]
    assert (config.lora_rank > 0) == bool(training.get("peft_config"))
    if not config.lora_rank:
        assert config.learning_rate == 5e-6


def test_settings_in_the_file_change_only_their_part_of_the_job():
    config, job = catalog_job(_Config(training_gpus=2, sampling_gpus=4, lora_rank=16, seed=7, max_seq_len=40_000))
    training, sampling = _sub_jobs(job)
    assert (training["n_gpus"], training["train_batch_size"], sampling["n_gpus"]) == (2, 2, 4)
    assert training["peft_config"]["r"] == sampling["peft_config"]["r"] == config.lora_rank == 16
    assert {sub["seed"] for sub in job["sub_job_configs"]} == {7}
    assert training["max_seq_len"] == sampling["max_seq_len"] == config.max_seq_len == 40_000


@pytest.mark.parametrize("model", ["Qwen/Qwen3.5-4B", "openai/gpt-oss-120b", "deepseek-ai/DeepSeek-V4.1-Flash-1017"])
def test_a_run_that_only_evaluates_asks_for_no_training_gpus(model):
    config, job = catalog_job(_Config(model_name=model, max_steps=0))
    (sampling,) = job["sub_job_configs"]
    assert sampling["job_type"] == "sampling" and "peft_config" not in sampling["inference_config"]
    assert (config.training_gpus, config.sampling_gpus) == (0, sampling["inference_config"]["n_gpus"])


def test_a_run_can_choose_its_gpu_type():
    config, job = catalog_job(_Config(model_name="Qwen/Qwen3.6-35B-A3B", hardware="b300"))
    assert (config.hardware, job["hardware"]) == ("b300", "B300")


def test_the_settings_a_run_records_make_the_same_job():
    # A resumed run reads them back, so nothing may depend on which ones were given at first.
    for model in TRAINABLE:
        config, job = catalog_job(_Config(model_name=model))
        assert catalog_job(_Config(**config.model_dump())) == (config, job)


@pytest.mark.parametrize(
    "fields, problem",
    [
        (dict(model_name="openai/gpt-oss-120b"), "no job that trains openai/gpt-oss-120b"),
        (dict(model_name="Qwen/nope"), "Qwen/nope"),
        (dict(model_name="Qwen/Qwen3-8B", max_seq_len=100_000), "up to 32768 tokens"),
        (dict(model_name="Qwen/Qwen4-35B-A3B", lora_rank=32), "no job that trains .* with a LoRA adapter"),
        (dict(model_name="google/gemma-4-31B-it", hardware="b300"), "no job that trains .* on b300"),
        (dict(hardware="a100"), "hardware must be one of"),
        (dict(model_name="Qwen/Qwen3.8-27B", training_gpus=2), "split over 8 GPUs"),
        # Contexts past the standard one split the model over more GPUs.
        (dict(training_gpus=2, max_seq_len=100_000), "split over 8 GPUs"),
    ],
)
def test_a_job_the_catalog_can_t_make_is_refused(fields, problem):
    with pytest.raises(ValueError, match=problem):
        catalog_job(_Config(**fields))


def test_a_profile_without_a_pat_is_refused_before_anything_starts(home, platform, tmp_path):
    config = tmp_path / "config.json"
    config.write_text("{}")
    code, _, err = _main(["--connection", "browser", "train", "--harbor-hub-dataset", "org/tasks", "--config", str(config)])
    assert code == 1 and "programmatic access token" in err
    assert platform == []


def test_connection_flags_a_run_would_not_use_are_refused(home, platform, tmp_path):
    config = tmp_path / "config.json"
    config.write_text("{}")
    code, _, err = _main(["--database", "OTHER", "train", "--harbor-hub-dataset", "org/tasks", "--config", str(config)])
    assert code == 1 and "not --database; pass --connection instead" in err
    assert platform == []


def test_detach_checks_then_starts_the_same_command_in_its_own_session(home, platform, tmp_path, monkeypatch):
    started = []

    class _Popen:
        def __init__(self, command, **kwargs):
            started.append((command, kwargs))
            self.pid = 4321

    monkeypatch.setattr("cortex_training._harbor_hub.subprocess.Popen", _Popen)
    config = tmp_path / "config.json"
    config.write_text("{}")
    run_dir = tmp_path / "run"
    argv = ["train", "--harbor-hub-dataset", "org/tasks", "--config", str(config), "--run-dir", str(run_dir)]
    code, out, err = _main([*argv, "--comment", "me testing", "--resume", "--detach"])
    assert code == 0, err
    assert json.loads(out)["pid"] == 4321 and json.loads(out)["run_dir"] == str(run_dir)
    assert platform[0]["check"] is platform[0]["resume"] is True
    assert platform[0]["backend"]["job_comment"] == "me testing"
    ((command, kwargs),) = started
    assert command[1:4] == ["-m", "cortex_training", "train"] and "--detach" not in command and "--resume" in command
    assert command[command.index("--comment") + 1] == "me testing"
    assert kwargs["start_new_session"] is True and (run_dir / "output.log").exists()
    assert f"train-report {run_dir}" in err


def test_without_arctic_platform_the_error_says_what_to_install(home, monkeypatch, tmp_path):
    monkeypatch.setitem(sys.modules, "arctic_platform", None)
    config = tmp_path / "config.json"
    config.write_text("{}")
    code, _, err = _main(["train", "--harbor-hub-dataset", "org/tasks", "--config", str(config)])
    assert code == 1 and 'pip install "cortex-training[harbor-hub]"' in err


def test_report_prints_json_and_a_table_without_a_connection(platform, tmp_path):
    code, out, err = _main(["train-report", str(tmp_path)])
    assert code == 0, err
    assert json.loads(out) == dict(run_dir=str(tmp_path), step=2)
    assert err.strip() == "Step 2"
    code, out, err = _main(["train-report", str(tmp_path), "--compare", "/runs/other"])
    assert code == 0 and json.loads(out)["comparison"] == dict(other="/runs/other")
