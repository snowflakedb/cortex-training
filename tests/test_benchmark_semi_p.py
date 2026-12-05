import copy
import json
from pathlib import Path
import subprocess
import sys
from unittest.mock import Mock

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import benchmark_semi_p as benchmark  # noqa: E402


@pytest.fixture
def body():
    return {
        "debug": {"job": {"image_tag": "IMAGE_TAG"}},
        "sub_job_configs": [
            {
                "job_type": "sampling",
                "model_name": "original-model",
                "seed": 42,
                "inference_config": {
                    "semi_p": False,
                    "n_gpus": 1,
                    "extra_env": {"TOP_LEVEL": "1"},
                    "vllm_config": {
                        "tensor_parallel_size": 1,
                        "extra_env": {"SEMIP_UNPRIVILEGED": "1"},
                    },
                },
            }
        ],
    }


def test_variants_preserve_input_and_only_change_requested_fields(body):
    before = copy.deepcopy(body)
    variants = benchmark.build_variants(body, "Qwen/Qwen3.8-27B")
    assert body == before
    enabled = copy.deepcopy(body)
    enabled["sub_job_configs"][0]["model_name"] = "Qwen/Qwen3.8-27B"
    enabled["sub_job_configs"][0]["inference_config"]["semi_p"] = True
    assert variants[benchmark.VARIANT_SEMI_P] == enabled

    disabled = copy.deepcopy(enabled)
    disabled["sub_job_configs"][0]["inference_config"]["semi_p"] = False
    del disabled["sub_job_configs"][0]["inference_config"]["extra_env"]
    del disabled["sub_job_configs"][0]["inference_config"]["vllm_config"]["extra_env"]
    assert variants[benchmark.VARIANT_SAME_IMAGE] == disabled

    default_image = copy.deepcopy(disabled)
    del default_image["debug"]
    del default_image["sub_job_configs"][0]["inference_config"]["semi_p"]
    assert variants[benchmark.VARIANT_DEFAULT_IMAGE] == default_image


@pytest.mark.parametrize(
    "change",
    [
        lambda body: body.update(job_id="job-id"),
        lambda body: body.update(sub_job_configs=[]),
        lambda body: body["sub_job_configs"][0].update(job_type="training"),
        lambda body: body["sub_job_configs"][0].update(inference_config=None),
        lambda body: body["sub_job_configs"][0]["inference_config"].update(
            vllm_config=None
        ),
    ],
)
def test_reject_invalid_template(body, change):
    change(body)
    with pytest.raises(ValueError):
        benchmark.build_variants(body, "model")


def test_command_uses_explicit_connection_debug_gate_and_same_python(
    tmp_path, monkeypatch
):
    run = Mock(
        return_value=subprocess.CompletedProcess([], 0, '{"job_id":"job-id"}', "")
    )
    monkeypatch.setattr(benchmark.subprocess, "run", run)
    result, _ = benchmark.run_command(
        ["--config", str(tmp_path / "connection.json")],
        tmp_path,
        benchmark.VARIANT_SEMI_P,
        "submit",
        ["submit", "job.json"],
    )
    assert result == {"job_id": "job-id"}
    assert run.call_args.args[0] == [
        sys.executable,
        "-m",
        "cortex_training.cli",
        "--config",
        str(tmp_path / "connection.json"),
        "submit",
        "job.json",
    ]
    assert run.call_args.kwargs["env"]["CORTEX_TRAINING_ENABLE_DEBUG_OPTIONS"] == "1"


def test_trial_records_ordered_timings_and_serializes_tensors(tmp_path, monkeypatch):
    commands = Mock(
        side_effect=[
            ({"job_id": "job-id"}, 1.0),
            ({}, 2.0),
            ({"request_id": "request-id"}, 0.5),
        ]
    )
    monkeypatch.setattr(benchmark, "run_command", commands)
    monkeypatch.setattr(benchmark.time, "monotonic", iter(range(100)).__next__)
    client = Mock()
    client.poll_request.return_value = {
        "results": [{"text": "4", "token_ids": torch.tensor([4])}]
    }
    record = benchmark.run_variant(
        ["--connection", "test"],
        tmp_path,
        benchmark.VARIANT_SEMI_P,
        client,
        cancel_jobs=False,
    )
    assert record["submit_seconds"] == 1.0
    assert (
        record["create_to_running_seconds"]
        < record["create_to_sample_accepted_seconds"]
    )
    assert (
        record["create_to_sample_accepted_seconds"]
        < record["create_to_sample_completed_seconds"]
    )
    assert record["sample_completed"]
    assert record["first_generate_seconds"] > 0
    assert [call.args[3] for call in commands.call_args_list] == [
        "submit",
        "wait",
        "generate",
    ]
    client.poll_request.assert_called_once_with("job-id", "request-id")
    client.cancel_job.assert_not_called()
    result = json.loads(
        (tmp_path / f"{benchmark.VARIANT_SEMI_P}-sample-result.json").read_text()
    )
    assert result["results"][0]["token_ids"] == [4]


@pytest.mark.parametrize("error", [RuntimeError("failed startup"), KeyboardInterrupt()])
def test_failure_preserves_job_and_requests_optional_cleanup(
    tmp_path, monkeypatch, error
):
    monkeypatch.setattr(
        benchmark,
        "run_command",
        Mock(
            side_effect=[
                ({"job_id": "job-id"}, 1.0),
                error,
            ]
        ),
    )
    client = Mock()
    record = benchmark.run_variant(
        ["--config", str(tmp_path / "connection.json")],
        tmp_path,
        benchmark.VARIANT_SAME_IMAGE,
        client,
        cancel_jobs=True,
    )
    assert record["error"]
    assert record["job_id"] == "job-id"
    assert record["cancel_requested"]
    client.cancel_job.assert_called_once_with("job-id")
    assert (
        json.loads(
            (tmp_path / f"{benchmark.VARIANT_SAME_IMAGE}-timings.json").read_text()
        )
        == record
    )


@pytest.mark.parametrize("override", [False, True])
def test_dry_run_never_submits_or_copies_connection(
    tmp_path, monkeypatch, body, capsys, override
):
    monkeypatch.chdir(tmp_path)
    connection = tmp_path / "connection.json"
    connection.write_text('{"pat": "TEST_SECRET"}')
    extra_args = []
    expected_body = copy.deepcopy(benchmark.DEFAULT_JOB_CONFIG)
    if override:
        job = tmp_path / "job.json"
        job.write_text(json.dumps(body))
        extra_args = ["--job-config", str(job)]
        expected_body = body
    output = tmp_path / "results"
    run = Mock(side_effect=AssertionError("must not submit"))
    monkeypatch.setattr(benchmark.subprocess, "run", run)
    assert (
        benchmark.main(
            [
                "--config",
                str(connection),
                *extra_args,
                "--output-dir",
                str(output),
                "--dry-run",
            ]
        )
        == 0
    )
    run.assert_not_called()
    assert json.loads(capsys.readouterr().out)["dry_run"]
    assert output.stat().st_mode & 0o777 == 0o700
    assert all("TEST_SECRET" not in path.read_text() for path in output.iterdir())
    for label, expected in benchmark.build_variants(
        expected_body
    ).items():
        assert json.loads((output / f"{label}.json").read_text()) == expected
    if not override:
        assert benchmark.DEFAULT_JOB_CONFIG == expected_body


def test_dry_run_supports_default_connection_and_three_variants(
    tmp_path, monkeypatch, capsys
):
    monkeypatch.chdir(tmp_path)
    output = tmp_path / "results"
    run = Mock(side_effect=AssertionError("must not submit"))
    monkeypatch.setattr(benchmark.subprocess, "run", run)
    assert benchmark.main(["--output-dir", str(output), "--dry-run"]) == 0
    run.assert_not_called()
    report = json.loads(capsys.readouterr().out)
    assert report["model_name"] == "Qwen/Qwen3.6-35B-A3B"
    assert set(path.stem for path in output.glob("*.json")) == {
        benchmark.VARIANT_SEMI_P,
        benchmark.VARIANT_SAME_IMAGE,
        benchmark.VARIANT_DEFAULT_IMAGE,
        "sample",
    }
    default_image = json.loads(
        (output / f"{benchmark.VARIANT_DEFAULT_IMAGE}.json").read_text()
    )
    assert "debug" not in default_image
    assert (
        "semi_p"
        not in default_image["sub_job_configs"][0]["inference_config"]
    )
