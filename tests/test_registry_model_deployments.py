"""Tests for deployments from registered models and production checkpoints."""

from __future__ import annotations

import io
import json
from pathlib import Path
from unittest.mock import MagicMock

import pytest
import requests

import cortex_training.cli.commands as cli
from cortex_training import model_registry as registry
from cortex_training.client import CortexTrainingClient
from cortex_training.client import core as client_module
from cortex_training.model_deployment import ModelDeploymentSpec

JOB_ID = "12345678-1234-4234-8234-123456789abc"
OPERATION = "01c88339-0186-e087-0001-492a11f8505a"
DEPLOYMENT_JOB_ID = "87654321-4321-4321-8321-cba987654321"


def client() -> CortexTrainingClient:
    return CortexTrainingClient(
        base_url="http://test.local",
        database="DB",
        schema="SCH",
        poll_interval=0.001,
        poll_timeout=0.05,
    )



def http_response(status_code: int, body) -> MagicMock:
    response = MagicMock()
    response.status_code = status_code
    response.json.return_value = body
    response.content = json.dumps(body).encode() if body is not None else b""
    response.raise_for_status.return_value = None
    return response



def run_cli(fake, *arguments):
    stdout, stderr = io.StringIO(), io.StringIO()
    code = cli.main(
        ["--base-url", "http://test.local", "--database", "DB", "--schema", "SCH", *arguments],
        client_factory=lambda _args: fake,
        stdout=stdout,
        stderr=stderr,
    )
    return code, stdout.getvalue(), stderr.getvalue()



class DeploymentClient:
    model_deployment_base_url = "http://test.local/api/v2/databases/DB/schemas/SCH/cortex-training/inference/v1"

    def __init__(self):
        self.calls = []

    def create_model_deployment(self, spec, *, _progress=None, **registration):
        assert callable(_progress)
        self.calls.append(("create", spec, registration))
        return {"deployment": "sf-ct-x", "status": "PENDING", "base_url": self.model_deployment_base_url}


def registry_spec(gpus: int = 1) -> dict:
    return {
        "deployment": {"class": "EVALUATION", "min_replicas": 2, "gpus_per_replica": gpus, "gpu_type": "h200"},
        "source": {"type": "registry_model", "model": "DB.SCH.M", "version": "V1"},
        "inference": {"max_seq_len": 4096},
    }



def test_registry_spec_round_trips_and_builds_the_deployments_body():
    spec = ModelDeploymentSpec.from_dict(registry_spec())
    assert spec.to_public_spec()["source"] == {"type": "registry_model", "model": "DB.SCH.M", "version": "V1"}
    assert spec._to_deployments_body() == {
        "deployment": {"class": "EVALUATION", "min_replicas": 2, "gpu_type": "H200"},
        "source": {"type": "registry_model", "registry_model": {"name": "DB.SCH.M", "version": "V1"}},
        "inference": {"max_seq_len": 4096},
    }



def test_registry_spec_needs_model_and_version_and_one_gpu_per_replica():
    missing = registry_spec()
    del missing["source"]["version"]
    with pytest.raises(ValueError, match="missing required field"):
        ModelDeploymentSpec.from_dict(missing)
    with pytest.raises(ValueError, match="must be 1 for a 'registry_model' source"):
        ModelDeploymentSpec.from_dict(registry_spec(gpus=2))



def test_create_from_a_registered_version_posts_to_the_deployments_route():
    instance = client()
    instance._session = MagicMock()
    instance._session.post.return_value = http_response(
        200, {"job_id": DEPLOYMENT_JOB_ID, "model_id": f"sf-ct-{DEPLOYMENT_JOB_ID}"}
    )
    instance.get_job = MagicMock()

    metadata_out = instance.create_model_deployment(registry_spec())

    assert instance._session.post.call_args.args[0].endswith("/cortex-training/deployments")
    sent = instance._session.post.call_args.kwargs["json"]["source"]["registry_model"]
    assert sent == {"name": "DB.SCH.M", "version": "V1"}
    assert metadata_out["deployment"] == f"sf-ct-{DEPLOYMENT_JOB_ID}"
    assert metadata_out["model_source"]["type"] == "registry_model"
    instance.get_job.assert_not_called()



def test_a_deployments_route_job_can_be_listed_and_described():
    """A deployment made through the deployments route stores no vllm_config."""
    job = {
        "job_id": DEPLOYMENT_JOB_ID,
        "status": "JOB_STATE_RUNNING",
        "hardware": "H200",
        "sub_jobs": [
            {
                "sub_job_id": f"{DEPLOYMENT_JOB_ID}:sampling:0",
                "job_type": "SAMPLING",
                "model_name": "Qwen/Qwen3-0.6B",
                "inference_config": {
                    "deployment_class": "EVALUATION",
                    "max_seq_len": 2048.0,
                    "n_gpus": 1.0,
                    "num_replicas": 1.0,
                },
                "source_checkpoint_info": {"model_registry": {"full": {"weights_path": "weights/"}}},
            }
        ],
    }
    out = client_module._model_deployment_metadata(job, f"sf-ct-{DEPLOYMENT_JOB_ID}")
    assert out["gpus_per_replica"] == 1
    assert out["model_source"] == {"type": "registry_model", "model": "Qwen/Qwen3-0.6B"}



def checkpoint_spec_file(tmp_path: Path, deployment_class: str = "EVALUATION") -> Path:
    path = tmp_path / "spec.json"
    deployment = {"class": deployment_class, "min_replicas": 1, "gpus_per_replica": 1, "gpu_type": "H200"}
    if deployment_class == "PRODUCTION":
        deployment["name"] = "SUPPORT_BOT"
    path.write_text(
        json.dumps(
            {
                "deployment": deployment,
                "source": {"type": "checkpoint", "job_id": JOB_ID, "checkpoint_id": "cp-1"},
                "inference": {"max_seq_len": 2048},
            }
        )
    )
    return path



def test_cli_deployment_create_passes_register_and_names(tmp_path):
    fake = DeploymentClient()
    code, _, _ = run_cli(
        fake, "model-deployment", "create", "--spec", str(checkpoint_spec_file(tmp_path)),
        "--register", "--model", "SUPPORT_BOT", "--version", "V3",
    )
    assert code == 0
    assert fake.calls[-1][2] == {"register": True, "model": "SUPPORT_BOT", "version": "V3"}



def test_cli_deployment_create_production_needs_no_flag(tmp_path):
    fake = DeploymentClient()
    code, _, _ = run_cli(
        fake, "model-deployment", "create", "--spec", str(checkpoint_spec_file(tmp_path, "PRODUCTION"))
    )
    assert code == 0
    spec, registration = fake.calls[-1][1], fake.calls[-1][2]
    assert spec["deployment"]["class"] == "PRODUCTION" and registration == {}



def production_checkpoint_spec(**deployment) -> dict:
    return {
        "deployment": {
            "class": "PRODUCTION",
            "name": "SUPPORT_BOT",
            "min_replicas": 2,
            "gpus_per_replica": 1,
            "gpu_type": "H200",
            **deployment,
        },
        "source": {"type": "checkpoint", "job_id": JOB_ID, "checkpoint_id": "cp-1"},
        "inference": {"max_seq_len": 8192},
    }



def test_production_checkpoint_is_registered_then_deployed_from_the_version():
    instance = client()
    instance.register_checkpoint_for_deployment = MagicMock(return_value=("DB.SCH.JOB_X", "CP_1"))
    instance.create_job_from_body = MagicMock()
    instance._session = MagicMock()
    instance._session.post.return_value = http_response(200, {"job_id": DEPLOYMENT_JOB_ID})

    out = instance.create_model_deployment(production_checkpoint_spec(), model="M", version="V3")

    instance.register_checkpoint_for_deployment.assert_called_once_with(
        JOB_ID, "cp-1", model="M", version="V3", _progress=None
    )
    instance.create_job_from_body.assert_not_called()
    body = instance._session.post.call_args.kwargs["json"]
    assert instance._session.post.call_args.args[0].endswith("/deployments")
    assert body["deployment"] == {"class": "PRODUCTION", "min_replicas": 2, "gpu_type": "H200", "name": "SUPPORT_BOT"}
    assert body["source"]["registry_model"] == {"name": "DB.SCH.JOB_X", "version": "CP_1"}
    assert out["deployment_class"] == "PRODUCTION"



GATEWAY_URL = "http://test.local/api/v2/aigateways/<your AI Gateway>/v1"


def production_registry_spec(name: str = "SUPPORT_BOT") -> dict:
    spec = registry_spec()
    spec["deployment"].update({"class": "PRODUCTION", "name": name})
    return spec


@pytest.mark.parametrize(
    ("response", "name"),
    [({"name": "SUPPORT_BOT"}, "support_bot"), ({}, "support_bot"), ({}, "SUPPORT_BOT")],
)
def test_a_production_create_returns_the_ai_gateway_model_and_address(response, name):
    instance = client()
    instance._session = MagicMock()
    instance._session.post.return_value = http_response(200, {"job_id": DEPLOYMENT_JOB_ID, **response})

    out = instance.create_model_deployment(production_registry_spec(name))

    assert out["model"] == "DB.SCH.SUPPORT_BOT"
    assert out["base_url"] == GATEWAY_URL
    assert "SHOW AI GATEWAYS" in out["note"]
    assert out["deployment"] == f"sf-ct-{DEPLOYMENT_JOB_ID}"


SHOWN_GATEWAY_URL = "https://org-acct.snowflakecomputing.com/api/v2/aigateways/my_gw"


def gateway_row(name: str = "MY_GW", base_url: str = SHOWN_GATEWAY_URL) -> dict:
    return {"name": name, "base_url": base_url, "privatelink_base_url": "https://pl.example/x"}


@pytest.mark.parametrize("gateway", ["my_gw", "MY_GW"])
def test_a_production_create_with_a_gateway_returns_its_address(gateway):
    instance = client()
    instance._session = MagicMock()
    instance._session.post.return_value = http_response(200, {"job_id": DEPLOYMENT_JOB_ID, "name": "SUPPORT_BOT"})
    instance._sql_rows = MagicMock(return_value=[gateway_row("OTHER", "https://x/other"), gateway_row()])

    out = instance.create_model_deployment(production_registry_spec(), gateway=gateway)

    instance._sql_rows.assert_called_once_with("SHOW AI GATEWAYS")
    assert out["model"] == "DB.SCH.SUPPORT_BOT"
    assert out["base_url"] == f"{SHOWN_GATEWAY_URL}/v1"
    assert gateway in out["note"]


def test_a_quoted_gateway_name_matches_as_stored():
    instance = client()
    instance._session = MagicMock()
    instance._session.post.return_value = http_response(200, {"job_id": DEPLOYMENT_JOB_ID})
    instance._sql_rows = MagicMock(return_value=[gateway_row("MY_GW", "https://x/upper"), gateway_row("my_gw")])

    out = instance.create_model_deployment(production_registry_spec(), gateway='"my_gw"')

    assert out["base_url"] == f"{SHOWN_GATEWAY_URL}/v1"


@pytest.mark.parametrize("rows", [[], [gateway_row("OTHER")]])
def test_an_unknown_gateway_fails_before_anything_is_created(rows):
    instance = client()
    instance._session = MagicMock()
    instance._sql_rows = MagicMock(return_value=rows)
    instance.register_checkpoint_for_deployment = MagicMock()

    with pytest.raises(ValueError, match="AI Gateway my_gw not found, or not visible to the current role") as raised:
        instance.create_model_deployment(production_checkpoint_spec(), gateway="my_gw")

    assert "Run SHOW AI GATEWAYS" in str(raised.value)
    instance.register_checkpoint_for_deployment.assert_not_called()
    instance._session.post.assert_not_called()


def test_a_gateway_is_only_for_production():
    instance = client()
    instance._session = MagicMock()
    instance._sql_rows = MagicMock()

    with pytest.raises(ValueError, match="gateway is only for PRODUCTION deployments"):
        instance.create_model_deployment(registry_spec(), gateway="my_gw")

    instance._sql_rows.assert_not_called()
    instance._session.post.assert_not_called()


def test_a_gateway_name_that_is_not_an_identifier_is_refused():
    instance = client()
    instance._sql_rows = MagicMock()

    with pytest.raises(ValueError):
        instance.create_model_deployment(production_registry_spec(), gateway="my gw; drop")

    instance._sql_rows.assert_not_called()


def test_cli_create_passes_the_gateway(tmp_path):
    instance = client()
    instance._session = MagicMock()
    instance._session.post.return_value = http_response(200, {"job_id": DEPLOYMENT_JOB_ID, "name": "SUPPORT_BOT"})
    instance._sql_rows = MagicMock(return_value=[gateway_row()])
    path = tmp_path / "production.json"
    path.write_text(json.dumps(production_registry_spec()))

    code, stdout, _ = run_cli(instance, "model-deployment", "create", "--spec", str(path), "--gateway", "my_gw")

    assert code == 0
    assert json.loads(stdout)["base_url"] == f"{SHOWN_GATEWAY_URL}/v1"


def test_an_evaluation_create_output_is_unchanged():
    instance = client()
    instance._session = MagicMock()
    instance._session.post.return_value = http_response(200, {"job_id": DEPLOYMENT_JOB_ID})

    out = instance.create_model_deployment(registry_spec())

    assert set(out) == {
        "deployment", "deployment_class", "status", "model_source", "max_seq_len",
        "gpus_per_replica", "replicas", "gpu_type", "base_url",
    }
    assert out["base_url"] == instance.model_deployment_base_url


def test_cli_create_wait_keeps_the_production_gateway_endpoint(tmp_path):
    instance = client()
    instance._session = MagicMock()
    instance._session.post.return_value = http_response(200, {"job_id": DEPLOYMENT_JOB_ID, "name": "SUPPORT_BOT"})
    instance.wait_for_model_deployment = MagicMock(
        return_value={
            "deployment": f"sf-ct-{DEPLOYMENT_JOB_ID}",
            "status": "READY",
            "base_url": instance.model_deployment_base_url,
        }
    )
    path = tmp_path / "production.json"
    path.write_text(json.dumps(production_registry_spec()))

    code, stdout, _ = run_cli(instance, "model-deployment", "create", "--spec", str(path), "--wait")

    assert code == 0
    printed = json.loads(stdout)
    assert printed["status"] == "READY"
    assert printed["model"] == "DB.SCH.SUPPORT_BOT"
    assert printed["base_url"] == GATEWAY_URL
    assert "SHOW AI GATEWAYS" in printed["note"]


def test_cli_create_wait_prints_an_evaluation_summary_unchanged(tmp_path):
    instance = client()
    instance._session = MagicMock()
    instance._session.post.return_value = http_response(200, {"job_id": DEPLOYMENT_JOB_ID})
    ready = {"deployment": f"sf-ct-{DEPLOYMENT_JOB_ID}", "status": "READY", "base_url": instance.model_deployment_base_url}
    instance.wait_for_model_deployment = MagicMock(return_value=ready)
    path = tmp_path / "evaluation.json"
    path.write_text(json.dumps(registry_spec()))

    code, stdout, _ = run_cli(instance, "model-deployment", "create", "--spec", str(path), "--wait")

    assert code == 0
    assert json.loads(stdout) == ready


def test_evaluation_checkpoint_still_deploys_straight_from_the_checkpoint():
    instance = client()
    instance.register_checkpoint_for_deployment = MagicMock()
    instance.get_job = MagicMock(
        return_value={"sub_jobs": [{"job_type": "JOB_TYPE_TRAINING", "model_name": "Qwen/Qwen3-1.7B"}]}
    )
    instance.create_job_from_body = MagicMock(return_value={"job_id": DEPLOYMENT_JOB_ID})
    spec = production_checkpoint_spec()
    spec["deployment"]["class"] = "EVALUATION"
    del spec["deployment"]["name"]

    instance.create_model_deployment(spec)

    instance.register_checkpoint_for_deployment.assert_not_called()
    sub_job = instance.create_job_from_body.call_args.args[0]["sub_job_configs"][0]
    assert sub_job["source_checkpoint_info"] == {"source_job_id": JOB_ID, "checkpoint_id": "cp-1"}



def test_production_spec_rules():
    with pytest.raises(ValueError, match="needs a 'checkpoint' or 'registry_model' source"):
        ModelDeploymentSpec.from_dict({**production_checkpoint_spec(), "source": {"type": "base_model", "model": "Q"}})
    with pytest.raises(ValueError, match="must be 1"):
        ModelDeploymentSpec.from_dict(production_checkpoint_spec(gpus_per_replica=2))
    evaluation = production_checkpoint_spec(name="X")
    evaluation["deployment"]["class"] = "EVALUATION"
    with pytest.raises(ValueError, match="name is only for PRODUCTION"):
        ModelDeploymentSpec.from_dict(evaluation)
    assert ModelDeploymentSpec.from_dict(production_checkpoint_spec(name="SUPPORT_BOT")).to_public_spec()[
        "deployment"
    ]["name"] == "SUPPORT_BOT"


@pytest.mark.parametrize("name", ["SUPPORT_BOT", "_bot", "bot$2", "B" * 255])
def test_a_production_name_is_an_unquoted_identifier(name):
    spec = ModelDeploymentSpec.from_dict(production_checkpoint_spec(name=name))
    assert spec.deployment_name == name


def test_a_production_deployment_needs_a_name():
    spec = production_checkpoint_spec()
    del spec["deployment"]["name"]
    with pytest.raises(ValueError, match="deployment.name is required for PRODUCTION"):
        ModelDeploymentSpec.from_dict(spec)


@pytest.mark.parametrize(
    "name", ["support-bot", '"Support Bot"', "2bot", "", " BOT", "B" * 256, 7]
)
def test_a_production_name_must_be_an_unquoted_identifier(name):
    with pytest.raises(ValueError, match="deployment.name must be an unquoted identifier"):
        ModelDeploymentSpec.from_dict(production_checkpoint_spec(name=name))


@pytest.mark.parametrize("name", [None, "support-bot", "B" * 256])
def test_a_bad_production_name_fails_before_registration(name):
    instance = client()
    instance._session = MagicMock()
    instance.register_checkpoint = MagicMock()
    spec = production_checkpoint_spec(name=name)
    if name is None:
        del spec["deployment"]["name"]

    with pytest.raises(ValueError, match="deployment.name"):
        instance.create_model_deployment(spec)

    instance.register_checkpoint.assert_not_called()
    instance._session.post.assert_not_called()


def test_cli_dry_run_refuses_a_production_spec_without_a_name(tmp_path):
    path = tmp_path / "spec.json"
    spec = production_checkpoint_spec()
    del spec["deployment"]["name"]
    path.write_text(json.dumps(spec))
    code, _, stderr = run_cli(None, "model-deployment", "create", "--spec", str(path), "--dry-run")
    assert code == 1
    assert "deployment.name is required for PRODUCTION" in stderr



def test_register_for_deployment_waits_then_finds_the_version():
    instance = client()
    instance.register_checkpoint = MagicMock(return_value={"operation": OPERATION, "status": "RUNNING"})
    instance.wait_for_registration = MagicMock(return_value={"operation": OPERATION, "status": "SUCCEEDED"})
    instance.find_registered_version = MagicMock(return_value="CP_1")

    assert instance.register_checkpoint_for_deployment(JOB_ID, "cp-1") == (
        f"DB.SCH.{registry.default_model_name(JOB_ID)}",
        "CP_1",
    )



def version_row(name: str, checkpoint: str = "cp-1") -> dict:
    return {"name": name, "metadata": json.dumps({"source_job": JOB_ID, "source_checkpoint": checkpoint})}


def test_register_for_deployment_deploys_the_version_asked_for():
    """The checkpoint already made CP_1; --version v2 makes V2, and V2 is what gets deployed."""
    instance = client()
    instance.register_checkpoint = MagicMock(return_value={"operation": OPERATION, "status": "RUNNING"})
    instance.wait_for_registration = MagicMock(return_value={"operation": OPERATION, "status": "SUCCEEDED"})
    instance._sql_rows = MagicMock(return_value=[version_row("CP_1"), version_row("V2")])

    assert instance.register_checkpoint_for_deployment(JOB_ID, "cp-1", model="M", version="v2") == (
        "DB.SCH.M",
        "V2",
    )
    instance._sql_rows.assert_called_once_with("SHOW VERSIONS IN MODEL DB.SCH.M")


def test_register_for_deployment_refuses_a_named_version_from_another_checkpoint():
    instance = client()
    instance.register_checkpoint = MagicMock(return_value={"status": "ALREADY_REGISTERED"})
    instance._sql_rows = MagicMock(return_value=[version_row("CP_1"), version_row("V2", checkpoint="cp-0")])

    with pytest.raises(RuntimeError, match="version V2 of DB.SCH.M was not found, or was not registered from checkpoint cp-1"):
        instance.register_checkpoint_for_deployment(JOB_ID, "cp-1", model="M", version="V2")


def registering_client() -> CortexTrainingClient:
    """A client whose checkpoint registration starts and, once waited for, succeeds as V2 of M."""
    instance = client()
    instance.register_checkpoint = MagicMock(return_value={"operation": OPERATION, "status": "RUNNING"})
    instance.wait_for_registration = MagicMock(return_value={"operation": OPERATION, "status": "SUCCEEDED"})
    instance._sql_rows = MagicMock(return_value=[version_row("V2")])
    return instance


def test_register_for_deployment_names_the_operation_before_it_waits():
    instance = registering_client()
    lines = []
    instance.wait_for_registration.side_effect = lambda operation: (
        lines.append("<wait>") or {"operation": operation, "status": "SUCCEEDED"}
    )

    instance.register_checkpoint_for_deployment(JOB_ID, "cp-1", model="M", version="V2", _progress=lines.append)

    assert lines == [
        f"registering checkpoint cp-1 into version V2 of DB.SCH.M; operation {OPERATION}\n",
        "<wait>",
        "checkpoint cp-1 is registered as version V2 of DB.SCH.M\n",
    ]


def production_spec_file(tmp_path: Path) -> Path:
    path = tmp_path / "production.json"
    path.write_text(json.dumps(production_checkpoint_spec()))
    return path


def test_cli_create_names_the_registration_on_stderr_and_keeps_stdout_json(tmp_path):
    instance = registering_client()
    instance._session = MagicMock()
    instance._session.post.return_value = http_response(200, {"job_id": DEPLOYMENT_JOB_ID})

    code, stdout, stderr = run_cli(
        instance, "model-deployment", "create", "--spec", str(production_spec_file(tmp_path)),
        "--model", "M", "--version", "V2",
    )

    assert code == 0
    assert f"registering checkpoint cp-1 into version V2 of DB.SCH.M; operation {OPERATION}" in stderr
    assert "checkpoint cp-1 is registered as version V2 of DB.SCH.M" in stderr
    assert json.loads(stdout)["deployment"] == f"sf-ct-{DEPLOYMENT_JOB_ID}"


def test_cli_ctrl_c_during_registration_names_the_operation(tmp_path):
    instance = registering_client()
    instance.wait_for_registration.side_effect = KeyboardInterrupt
    instance._session = MagicMock()

    code, stdout, stderr = run_cli(
        instance, "model-deployment", "create", "--spec", str(production_spec_file(tmp_path)),
        "--model", "M", "--version", "V2",
    )

    assert code == 130
    assert json.loads(stdout) == {"operation": OPERATION, "status": "RUNNING", "model": "DB.SCH.M", "version": "V2"}
    assert f"registration {OPERATION} keeps running" in stderr
    assert f"`cortex-training model wait {OPERATION}`" in stderr
    assert f"`cortex-training model cancel {OPERATION}`" in stderr
    assert "run this command again to deploy the registered version" in stderr
    instance._session.post.assert_not_called()


def test_a_failed_deploy_after_registration_names_the_registered_version():
    instance = registering_client()
    response = requests.Response()
    response.status_code = 409
    response.headers["Content-Type"] = "application/json"
    response._content = json.dumps({"code": "510200", "message": "Model deployment SUPPORT_BOT already exists"}).encode()
    instance._send = MagicMock(side_effect=requests.exceptions.HTTPError(response=response))

    with pytest.raises(RuntimeError) as raised:
        instance.create_model_deployment(production_checkpoint_spec(), model="M", version="V2")

    message = str(raised.value)
    assert "HTTP 409" in message and "already exists" in message
    assert "checkpoint cp-1 is registered as version V2 of DB.SCH.M; creating the deployment again reuses it" in message


def test_register_for_deployment_stops_on_a_failed_registration():
    instance = client()
    instance.register_checkpoint = MagicMock(return_value={"operation": OPERATION, "status": "RUNNING"})
    instance.wait_for_registration = MagicMock(
        return_value={"operation": OPERATION, "status": "FAILED", "error": "517614: copied 5 of 6"}
    )
    instance.find_registered_version = MagicMock(return_value=None)
    with pytest.raises(RuntimeError, match="failed: 517614"):
        instance.register_checkpoint_for_deployment(JOB_ID, "cp-1")


def test_register_for_deployment_accepts_an_already_registered_wait():
    instance = registering_client()
    instance.wait_for_registration.return_value = {"operation": OPERATION, "status": "ALREADY_REGISTERED"}

    assert instance.register_checkpoint_for_deployment(JOB_ID, "cp-1", model="M", version="V2") == (
        "DB.SCH.M",
        "V2",
    )


LOST_RACE = {"operation": OPERATION, "status": "FAILED", "error": "002002 (42710): Object 'V2' already exists."}


def test_register_for_deployment_deploys_the_version_a_lost_race_left():
    """A rerun's registration loses to the first one, which made V2 from this checkpoint."""
    instance = registering_client()
    instance.wait_for_registration.return_value = LOST_RACE
    instance._sql_rows.return_value = [version_row("CP_1"), version_row("V2")]

    assert instance.register_checkpoint_for_deployment(JOB_ID, "cp-1", model="M", version="V2") == (
        "DB.SCH.M",
        "V2",
    )


def test_register_for_deployment_deploys_the_checkpoints_version_after_a_lost_race_without_a_name():
    instance = registering_client()
    instance.wait_for_registration.return_value = LOST_RACE
    instance.find_registered_version = MagicMock(return_value="CP_1")

    assert instance.register_checkpoint_for_deployment(JOB_ID, "cp-1", model="M") == ("DB.SCH.M", "CP_1")
    instance.find_registered_version.assert_called_once_with("DB.SCH.M", JOB_ID, "cp-1", version=None)


def test_register_for_deployment_raises_a_failure_whose_version_is_from_another_checkpoint():
    instance = registering_client()
    instance.wait_for_registration.return_value = LOST_RACE
    instance._sql_rows.return_value = [version_row("V2", checkpoint="cp-0")]

    with pytest.raises(RuntimeError, match="registering checkpoint cp-1 failed: 002002"):
        instance.register_checkpoint_for_deployment(JOB_ID, "cp-1", model="M", version="V2")


def test_register_for_deployment_keeps_the_failure_when_the_lookup_fails():
    instance = registering_client()
    instance.wait_for_registration.return_value = LOST_RACE
    instance._sql_rows.side_effect = RuntimeError("SHOW VERSIONS refused")

    with pytest.raises(RuntimeError, match="registering checkpoint cp-1 failed: 002002"):
        instance.register_checkpoint_for_deployment(JOB_ID, "cp-1", model="M", version="V2")


def test_register_for_deployment_does_not_look_up_a_cancelled_registration():
    instance = registering_client()
    instance.wait_for_registration.return_value = {"operation": OPERATION, "status": "CANCELLED"}

    with pytest.raises(RuntimeError, match="registering checkpoint cp-1 cancelled"):
        instance.register_checkpoint_for_deployment(JOB_ID, "cp-1", model="M", version="V2")
    instance._sql_rows.assert_not_called()



def test_dropping_a_production_deployment_uses_the_deployments_route():
    instance = client()
    job = {
        "job_id": DEPLOYMENT_JOB_ID,
        "status": "JOB_STATE_RUNNING",
        "sub_jobs": [
            {
                "job_type": "sampling",
                "model_name": "Qwen/Qwen3-0.6B",
                "inference_config": {"deployment_class": "PRODUCTION", "num_replicas": 1.0, "n_gpus": 1.0, "max_seq_len": 2048.0},
            }
        ],
    }
    instance.get_job = MagicMock(return_value=job)
    instance.cancel_job = MagicMock()
    instance._session = MagicMock()
    instance._session.delete.return_value = http_response(200, {"message": "deleted"})

    assert instance.drop_model_deployment(f"sf-ct-{DEPLOYMENT_JOB_ID}")["dropped"] is True
    instance.cancel_job.assert_not_called()
    assert instance._session.delete.call_args.args[0].endswith(f"/deployments/sf-ct-{DEPLOYMENT_JOB_ID}")



def production_job() -> dict:
    return {
        "job_id": DEPLOYMENT_JOB_ID,
        "status": "JOB_STATE_RUNNING",
        "sub_jobs": [
            {
                "job_type": "sampling",
                "model_name": "Qwen/Qwen3-0.6B",
                "inference_config": {"deployment_class": "PRODUCTION", "num_replicas": 1.0, "n_gpus": 1.0, "max_seq_len": 2048.0},
            }
        ],
    }


@pytest.mark.parametrize(
    "body",
    [
        {"code": "517601", "message": f"Deployment sf-ct-{DEPLOYMENT_JOB_ID} is not found or not authorized in SCH"},
        {"code": "002003", "message": "SQL compilation error: Model deployment 'BOT' does not exist or not authorized."},
    ],
)
def test_dropping_a_production_deployment_the_role_does_not_own_says_so(body, monkeypatch):
    monkeypatch.setattr(client_module.time, "sleep", lambda *_: None)
    instance = client()
    instance.get_job = MagicMock(return_value=production_job())
    instance.cancel_job = MagicMock()
    instance._session = MagicMock()
    response = requests.Response()
    response.status_code = 404
    response.headers["Content-Type"] = "application/json"
    response._content = json.dumps(body).encode()
    instance._session.delete.return_value = response

    with pytest.raises(RuntimeError) as raised:
        instance.drop_model_deployment(f"sf-ct-{DEPLOYMENT_JOB_ID}")

    assert str(raised.value) == (
        f"model deployment sf-ct-{DEPLOYMENT_JOB_ID} was not found in DB.SCH, or the current role "
        "does not own it: dropping a PRODUCTION deployment needs OWNERSHIP of its MODEL DEPLOYMENT"
    )
    instance.cancel_job.assert_not_called()


def test_an_external_stage_deployment_can_be_listed():
    job = {
        "job_id": DEPLOYMENT_JOB_ID,
        "status": "JOB_STATE_CANCELLED",
        "sub_jobs": [
            {
                "job_type": "sampling",
                "model_name": "Qwen/Qwen3-1.7B",
                "inference_config": {
                    "deployment_class": "EVALUATION",
                    "num_replicas": 1.0,
                    "n_gpus": 1.0,
                    "max_seq_len": 4096.0,
                    "vllm_config": {"tensor_parallel_size": 1.0, "max_model_len": 4096.0},
                },
                "source_checkpoint_info": {"is_external": True},
            }
        ],
    }
    out = client_module._model_deployment_metadata(job, f"sf-ct-{DEPLOYMENT_JOB_ID}")
    assert out["model_source"] == {"type": "external", "model": "Qwen/Qwen3-1.7B"}



@pytest.mark.parametrize("status", ["JOB_STATE_FAILED", "JOB_STATE_TERMINATED", "JOB_STATE_CANCELLED"])
def test_dropping_an_ended_production_deployment_still_deletes_its_record(status):
    instance = client()
    instance.get_job = MagicMock(
        return_value={
            "job_id": DEPLOYMENT_JOB_ID,
            "status": status,
            "sub_jobs": [
                {
                    "job_type": "sampling",
                    "model_name": "Qwen/Qwen3-0.6B",
                    "inference_config": {"deployment_class": "PRODUCTION", "num_replicas": 1.0, "n_gpus": 1.0, "max_seq_len": 2048.0},
                }
            ],
        }
    )
    instance.cancel_job = MagicMock()
    instance._session = MagicMock()
    instance._session.delete.return_value = http_response(200, {"message": "Deployment has already been deleted"})

    assert instance.drop_model_deployment(f"sf-ct-{DEPLOYMENT_JOB_ID}")["dropped"] is True
    instance._session.delete.assert_called_once()
    instance.cancel_job.assert_not_called()
