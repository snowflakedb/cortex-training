"""`train` and `train-report`: Harbor Hub training from one JSON file, on Arctic Platform's loop."""

from __future__ import annotations

import io
import json
import os
import sys
import types
from pathlib import Path

import pytest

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


class _Backend:
    def __init__(self, **fields):
        self.fields = fields


@pytest.fixture
def platform(monkeypatch):
    """Arctic Platform's Harbor Hub modules, recording what the commands hand them."""
    calls = []

    def run(dataset, config, backend, run_dir=None, *, check=False):
        calls.append(dict(dataset=dataset, config=config, backend=backend.fields, run_dir=run_dir, check=check))
        return dict(dataset=dataset, train_tasks=3, eval_tasks=1)

    training = types.SimpleNamespace(
        load_config=lambda path: json.loads(Path(path).read_text()),
        run=run,
        default_run_dir=lambda dataset: Path("/runs") / dataset.replace("/", "-"),
    )
    report = types.SimpleNamespace(
        summarize=lambda run_dir: dict(run_dir=str(run_dir), step=2),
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
    assert call["config"] == {"max_steps": 2} and call["check"] is True
    assert call["backend"] == dict(
        host="my-acct.us-west-2.snowflakecomputing.com", pat="tok-123", database="TRAIN_DB", schema="RUNS",
        job_comment=None,
    )
    assert "tok-123" not in out + err


def test_a_profile_without_a_pat_is_refused_before_anything_starts(home, platform, tmp_path):
    config = tmp_path / "config.json"
    config.write_text("{}")
    code, _, err = _main(["--connection", "browser", "train", "--harbor-hub-dataset", "org/tasks", "--config", str(config)])
    assert code == 1 and "programmatic access token" in err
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
    code, out, err = _main([*argv, "--comment", "me testing", "--detach"])
    assert code == 0, err
    assert json.loads(out)["pid"] == 4321 and json.loads(out)["run_dir"] == str(run_dir)
    assert platform[0]["check"] is True and platform[0]["backend"]["job_comment"] == "me testing"
    ((command, kwargs),) = started
    assert command[1:4] == ["-m", "cortex_training", "train"] and "--detach" not in command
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
