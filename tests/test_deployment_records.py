"""Deployment-record reads must not depend on permission to read the backing job."""

from __future__ import annotations

import io
import json
import logging
from unittest.mock import MagicMock

import pytest
import requests

import cortex_training.cli.commands as cli
import cortex_training.client.core as client_module
from cortex_training.client import (
    CortexTrainingClient,
    ModelDeploymentWaitError,
    ModelDeploymentWaitTimeout,
)
from tests.test_registry_model_deployments import deployment_record, evaluation_job

JOB_ID = "87654321-4321-4321-8321-cba987654321"
DEPLOYMENT_ID = f"sf-ct-{JOB_ID}"
NAME = "SUPPORT_BOT"
PREFIX = "http://test.local/api/v2/databases/DB/schemas/SCH/cortex-training"


def response(body, status=200):
    result = requests.Response()
    result.status_code = status
    result.headers["Content-Type"] = "application/json"
    result._content = json.dumps(body).encode()
    return result


def api_client(*pages, **options):
    instance = CortexTrainingClient(
        base_url="http://test.local",
        database="DB",
        schema="SCH",
        poll_interval=0.001,
        poll_timeout=1.0,
        max_retries=0,
        **options,
    )
    instance._session = MagicMock()
    instance._session.get.side_effect = list(pages)
    instance.get_job = MagicMock(side_effect=AssertionError("backing-job read was attempted"))
    instance.list_jobs = MagicMock(side_effect=AssertionError("job-list read was attempted"))
    instance.cancel_job = MagicMock(side_effect=AssertionError("job cancel was attempted"))
    return instance


def disabled():
    return response(
        {"code": "517600", "message": "Model deployments are not enabled for this account"}, 403
    )


def evaluation_record():
    return {**evaluation_job(), "model_id": DEPLOYMENT_ID, "class": "EVALUATION"}


def assert_no_job_access(instance):
    instance.get_job.assert_not_called()
    instance.list_jobs.assert_not_called()
    instance.cancel_job.assert_not_called()


def test_list_reads_all_pages_including_an_empty_page_and_filters_locally():
    pending = deployment_record("WAITING_BOT")
    pending["job_id"] = "22345678-1234-4234-8234-123456789abc"
    pending["model_id"] = f"sf-ct-{pending['job_id']}"
    pending["status"] = "JOB_STATE_PENDING"
    instance = api_client(
        response({"deployments": [pending], "next_page_token": "page-2"}),
        response({"deployments": [], "next_page_token": "page-3"}),
        response({"deployments": [deployment_record()]}),
    )

    [record] = instance.list_model_deployments(status="ready")

    assert (record["deployment"], record["deployment_class"], record["name"], record["model"]) == (
        DEPLOYMENT_ID,
        "PRODUCTION",
        NAME,
        "DB.SCH.SUPPORT_BOT",
    )
    assert "base_url" not in record
    assert [c.args[0] for c in instance._session.get.call_args_list] == [
        f"{PREFIX}/deployments"
    ] * 3
    assert [c.kwargs["params"] for c in instance._session.get.call_args_list] == [
        {},
        {"page_token": "page-2"},
        {"page_token": "page-3"},
    ]
    assert_no_job_access(instance)


@pytest.mark.parametrize(
    "method", ["get_model_deployment", "describe_model_deployment", "wait_for_model_deployment"]
)
@pytest.mark.parametrize("reference", [NAME, DEPLOYMENT_ID])
def test_owner_can_read_or_wait_by_name_or_id_without_job_access(method, reference):
    instance = api_client(response(deployment_record()))

    out = getattr(instance, method)(reference)

    assert out["deployment"] == DEPLOYMENT_ID
    assert out["status"] == "READY"
    assert out["model"] == "DB.SCH.SUPPORT_BOT"
    assert "base_url" not in out
    if method == "describe_model_deployment":
        assert out["spec"]["deployment"]["name"] == NAME
    else:
        assert out["name"] == NAME
    instance._session.get.assert_called_once()
    assert instance._session.get.call_args.args[0] == f"{PREFIX}/deployments/{reference}"
    assert_no_job_access(instance)


def test_wait_by_name_keeps_the_first_identifier_instead_of_following_a_reused_name():
    pending = deployment_record()
    pending["status"] = "JOB_STATE_PENDING"
    instance = api_client(response(pending), response(deployment_record()))

    assert instance.wait_for_model_deployment(NAME)["deployment"] == DEPLOYMENT_ID

    assert [c.args[0] for c in instance._session.get.call_args_list] == [
        f"{PREFIX}/deployments/{NAME}",
        f"{PREFIX}/deployments/{DEPLOYMENT_ID}",
    ]
    assert_no_job_access(instance)


@pytest.mark.parametrize(
    "status",
    ["JOB_STATE_RUNNING", "JOB_STATE_FAILED", "JOB_STATE_TERMINATED", "JOB_STATE_CANCELLED"],
)
def test_production_drop_by_id_uses_only_deployment_routes_even_for_ended_records(status):
    record = deployment_record()
    record["status"] = status
    instance = api_client(response(record))
    instance._session.delete.return_value = response({})

    assert instance.drop_model_deployment(DEPLOYMENT_ID) == {
        "deployment": DEPLOYMENT_ID,
        "dropped": True,
    }

    instance._session.get.assert_not_called()
    assert instance._session.delete.call_args.args[0] == f"{PREFIX}/deployments/{DEPLOYMENT_ID}"
    assert_no_job_access(instance)


def test_drop_does_not_replace_an_id_with_a_name_and_explains_the_server_limit():
    instance = api_client()
    instance._session.delete.return_value = response(
        {"code": "517601", "message": "Deployment not found or not authorized"}, 404
    )
    # The role owns the MODEL DEPLOYMENT but can't see the backing job.
    instance.get_job.side_effect = requests.exceptions.HTTPError(
        response=response({"code": "517601", "message": "Training job not found"}, 404)
    )

    with pytest.raises(RuntimeError, match="drop the deployment by its name instead"):
        instance.drop_model_deployment(DEPLOYMENT_ID)

    instance._session.delete.assert_called_once()
    assert instance._session.delete.call_args.args[0].endswith(DEPLOYMENT_ID)
    instance.cancel_job.assert_not_called()


def test_drop_by_name_still_needs_only_the_delete():
    instance = api_client()
    instance._session.delete.return_value = response({})

    assert instance.drop_model_deployment(NAME) == {"deployment": NAME, "dropped": True}

    instance._session.get.assert_not_called()
    assert instance._session.delete.call_args.args[0] == f"{PREFIX}/deployments/{NAME}"
    assert_no_job_access(instance)


def test_list_skips_a_record_with_an_unreadable_deployment_configuration(caplog):
    other_id = "sf-ct-32345678-1234-4234-8234-123456789abc"
    unreadable = {
        **deployment_record(),
        "model_id": other_id,
        "sub_jobs": [
            {
                "job_type": "SOME_FUTURE_TYPE",
                "deployment_config": {"system": {"deployment_class": "PRODUCTION"}},
            }
        ],
    }
    instance = api_client(response({"deployments": [unreadable, deployment_record()]}))

    with caplog.at_level(logging.WARNING, logger="cortex_training"):
        [record] = instance.list_model_deployments()

    assert record["deployment"] == DEPLOYMENT_ID
    assert f"skipping deployment {other_id!r}" in caplog.text
    assert_no_job_access(instance)


def test_explicitly_disabled_list_falls_back_to_the_legacy_job_list():
    instance = api_client(disabled())
    instance.list_jobs.side_effect = None
    instance.list_jobs.return_value = [evaluation_job()]

    [record] = instance.list_model_deployments()

    assert record["deployment"] == DEPLOYMENT_ID
    assert record["deployment_class"] == "EVALUATION"
    instance.list_jobs.assert_called_once_with()
    assert instance._session.get.call_count == 1


@pytest.mark.parametrize(
    "method", ["get_model_deployment", "describe_model_deployment", "wait_for_model_deployment"]
)
def test_explicitly_disabled_id_reads_fall_back_to_the_legacy_job(method):
    instance = api_client(disabled())
    instance.get_job.side_effect = None
    instance.get_job.return_value = evaluation_job()

    out = getattr(instance, method)(DEPLOYMENT_ID)

    assert out["deployment"] == DEPLOYMENT_ID
    assert out["status"] == "READY"
    assert "base_url" in out
    instance.get_job.assert_called_once()


@pytest.mark.parametrize("method", ["describe_model_deployment", "wait_for_model_deployment"])
def test_disabled_name_reads_preserve_the_service_error_without_a_job_fallback(method):
    instance = api_client(disabled())

    with pytest.raises(RuntimeError, match="517600"):
        getattr(instance, method)(NAME)

    assert_no_job_access(instance)


@pytest.mark.parametrize("status,code", [(403, "42501"), (404, "517601"), (503, "517604")])
@pytest.mark.parametrize("method", ["list_model_deployments", "get_model_deployment"])
def test_other_errors_never_fall_back_to_jobs(status, code, method):
    instance = api_client(
        response({"code": code, "message": "not authorized or unavailable"}, status)
    )
    error = requests.HTTPError if method == "list_model_deployments" else RuntimeError

    with pytest.raises(error):
        getattr(instance, method)(*(() if method == "list_model_deployments" else (DEPLOYMENT_ID,)))

    assert instance._session.get.call_count == 1
    assert_no_job_access(instance)


def test_a_later_page_failure_is_raised_instead_of_returning_a_partial_or_legacy_list():
    instance = api_client(
        response({"deployments": [deployment_record()], "next_page_token": "page-2"}), disabled()
    )

    with pytest.raises(requests.HTTPError):
        instance.list_model_deployments()

    assert instance._session.get.call_count == 2
    assert_no_job_access(instance)


@pytest.mark.parametrize("token", [42, "repeated"])
def test_list_rejects_invalid_or_repeated_page_tokens(token):
    page = {"deployments": [], "next_page_token": token}
    instance = api_client(response(page), response(page))

    with pytest.raises(ValueError, match="invalid deployment page token"):
        instance.list_model_deployments()

    assert_no_job_access(instance)


@pytest.mark.parametrize("method", ["describe_model_deployment", "wait_for_model_deployment"])
@pytest.mark.parametrize("reference", ["support-bot", '"Support Bot"', "../../jobs", "sf-ct-BAD"])
def test_invalid_references_fail_before_any_request(method, reference):
    instance = api_client()

    with pytest.raises(ValueError):
        getattr(instance, method)(reference)

    instance._session.get.assert_not_called()
    assert_no_job_access(instance)


@pytest.mark.parametrize(
    "status,expected",
    [
        ("JOB_STATE_FAILED", "FAILED"),
        ("JOB_STATE_TERMINATED", "TERMINATED"),
        ("JOB_STATE_CANCELLED", "DROPPED"),
    ],
)
def test_wait_failures_keep_the_last_deployment_metadata(status, expected):
    record = deployment_record()
    record["status"] = status
    record["reason_details"] = f"worker {JOB_ID}:sampling:0 stopped"
    instance = api_client(response(record))

    with pytest.raises(ModelDeploymentWaitError) as raised:
        instance.wait_for_model_deployment(NAME)

    metadata = raised.value.deployment
    assert metadata["deployment"] == DEPLOYMENT_ID
    assert metadata["status"] == expected
    assert metadata["model"] == "DB.SCH.SUPPORT_BOT"
    assert "base_url" not in metadata
    assert "note" not in metadata
    if "failure" in metadata:
        assert JOB_ID not in metadata["failure"]["message"].replace(DEPLOYMENT_ID, "")
    assert_no_job_access(instance)


def test_wait_timeout_keeps_the_last_record_and_does_not_drop_the_deployment():
    record = deployment_record()
    record["status"] = "JOB_STATE_PENDING"
    instance = api_client()
    instance.poll_timeout = 0.01
    instance._session.get.side_effect = None
    instance._session.get.return_value = response(record)

    with pytest.raises(ModelDeploymentWaitTimeout) as raised:
        instance.wait_for_model_deployment(NAME)

    assert raised.value.deployment["deployment"] == DEPLOYMENT_ID
    assert raised.value.deployment["model"] == "DB.SCH.SUPPORT_BOT"
    assert raised.value.deployment["status"] == "PENDING"
    instance._session.delete.assert_not_called()
    assert_no_job_access(instance)


@pytest.mark.parametrize(
    "database,schema,model",
    [
        ("my_db", "my_schema", "MY_DB.MY_SCHEMA.SUPPORT_BOT"),
        ('"MixedDb"', '"MixedSchema"', '"MixedDb"."MixedSchema".SUPPORT_BOT'),
        ("my-db", "schema", '"my-db".SCHEMA.SUPPORT_BOT'),
    ],
)
def test_list_uses_the_same_stored_model_spelling_as_create(database, schema, model):
    instance = api_client(response({"deployments": [deployment_record()]}))
    instance.database, instance.schema = database, schema

    [record] = instance.list_model_deployments()

    assert record["model"] == model
    assert_no_job_access(instance)


def test_named_request_errors_and_debug_logs_hide_backing_job_identifiers(caplog):
    instance = api_client(
        response({"code": "517604", "message": f"worker {JOB_ID}:sampling:0 unavailable"}, 503)
    )

    with caplog.at_level(logging.DEBUG, logger="cortex_training"):
        with pytest.raises(RuntimeError) as raised:
            instance.get_model_deployment(NAME)

    assert "517604" in str(raised.value)
    assert JOB_ID not in str(raised.value)
    assert JOB_ID not in (getattr(raised.value, "server_message", "") or "")
    assert JOB_ID not in caplog.text
    assert_no_job_access(instance)


def test_enabled_evaluation_reads_keep_the_existing_endpoint_and_source():
    instance = api_client(response(evaluation_record()))

    out = instance.describe_model_deployment(DEPLOYMENT_ID)

    assert out["spec"]["deployment"]["class"] == "EVALUATION"
    assert out["base_url"] == instance.model_deployment_base_url
    assert "model" not in out
    assert_no_job_access(instance)


def test_enabled_evaluation_drop_uses_only_the_delete():
    instance = api_client()
    instance._session.delete.return_value = response({})

    assert instance.drop_model_deployment(DEPLOYMENT_ID)["dropped"] is True

    assert instance._session.delete.call_args.args[0] == f"{PREFIX}/deployments/{DEPLOYMENT_ID}"
    instance._session.get.assert_not_called()
    assert_no_job_access(instance)


def test_cli_list_prints_the_production_class_name_and_callable_model():
    production = deployment_record()
    production["created_at"] = "2026-12-01T12:00:00Z"
    evaluation = evaluation_record()
    evaluation["created_at"] = "2026-12-02T12:00:00Z"
    evaluation["job_id"] = "22345678-1234-4234-8234-123456789abc"
    evaluation["model_id"] = f"sf-ct-{evaluation['job_id']}"
    instance = api_client(response({"deployments": [evaluation, production]}))
    stdout, stderr = io.StringIO(), io.StringIO()

    result = cli.main(
        [
            "--base-url",
            "http://test.local",
            "--database",
            "DB",
            "--schema",
            "SCH",
            "model-deployment",
            "list",
        ],
        client_factory=lambda _: instance,
        stdout=stdout,
        stderr=stderr,
    )

    assert result == 0, stderr.getvalue()
    assert json.loads(stdout.getvalue()) == {
        "deployments": [
            {
                "deployment": DEPLOYMENT_ID,
                "status": "READY",
                "class": "PRODUCTION",
                "name": NAME,
                "model": "DB.SCH.SUPPORT_BOT",
            },
            {"deployment": evaluation["model_id"], "status": "READY"},
        ]
    }
    assert_no_job_access(instance)


@pytest.mark.parametrize(
    "changes", [{"model_id": "invalid"}, {"class": "EVALUATION"}, {"name": "invalid/name"}]
)
def test_malformed_deployment_records_are_rejected_without_a_job_fallback(changes):
    instance = api_client(response({**deployment_record(), **changes}))

    with pytest.raises(ValueError):
        instance.get_model_deployment(DEPLOYMENT_ID)

    assert_no_job_access(instance)


def test_a_record_without_a_name_does_not_invent_a_callable_model():
    instance = api_client(response(deployment_record(name=None)))

    out = instance.describe_model_deployment(DEPLOYMENT_ID)

    assert "model" not in out and "note" not in out and "base_url" not in out
    assert "name" not in out["spec"]["deployment"]
    assert_no_job_access(instance)


def test_an_invalid_status_filter_fails_before_reading_deployments():
    instance = api_client()

    with pytest.raises(ValueError, match="unknown deployment status"):
        instance.list_model_deployments(status="running")

    instance._session.get.assert_not_called()
    assert_no_job_access(instance)


# ─── Deployment scaling ──────────────────────────────────────────────────


def llm_d_sub_job(min_replicas=3) -> dict:
    """A PRODUCTION sub-job as a backend that keeps the request's settings stores it."""
    return {
        "job_type": "INFERENCE_DEPLOYMENT",
        "model_name": "Qwen/Qwen3-0.6B",
        "deployment_config": {
            "version": 1.0,
            "system": {
                "deployment_class": "PRODUCTION",
                "min_replicas": float(min_replicas),
                "backend": "inference_zone_v0",
            },
            "inference": {
                "max_seq_len": 2048.0,
                "vllm_config": {"tensor_parallel_size": 2.0, "max_model_len": 2048.0},
            },
        },
    }


# Fields a flattened record no longer has: the client must not need any of them.
REMOVED_FLATTENED_FIELDS = (
    "job_id",
    "job_type",
    "updated_at",
    "state_changed_at",
    "expires_at",
    "pending_timeout_seconds",
    "idle_timeout_seconds",
    "image_tag",
)


def flattened(sub_job: dict) -> dict:
    """A sub-job's fields as a flattened record has them: without its job_type."""
    return {key: value for key, value in sub_job.items() if key not in REMOVED_FLATTENED_FIELDS}


def scaling_record() -> dict:
    """GET /deployments/{name} where the account has deployment scaling: no sub_jobs, job_id, or job_type."""
    return {
        "model_id": DEPLOYMENT_ID,
        "status": "SCALING",
        "created_at": "2026-12-09T22:40:00Z",
        "hardware": "H200",
        "owner_role": "ML_ENGINEER",
        **flattened(llm_d_sub_job()),
        "class": "PRODUCTION",
        "name": NAME,
        "desired_replicas": 3,
        "ready_replicas": 2,
        "replicas": [
            {"pod_status": "Running", "last_ready_at": "2026-12-09T22:45:00Z"},
            {"pod_status": "Running", "last_ready_at": "2026-12-09T22:45:00Z"},
            {"pod_status": "ContainerCreating", "last_ready_at": None},
        ],
    }


REPLICA_DETAILS = [
    {"pod_status": "Running", "last_ready_at": "2026-12-09T22:45:00Z"},
    {"pod_status": "Running", "last_ready_at": "2026-12-09T22:45:00Z"},
    {"pod_status": "ContainerCreating", "last_ready_at": None},
]


def empty(status):
    result = requests.Response()
    result.status_code = status
    result._content = b""
    return result


def test_a_record_with_replicas_shows_one_status_and_each_replica():
    instance = api_client(response(scaling_record()))

    out = instance.get_model_deployment(NAME)

    assert out["deployment"] == DEPLOYMENT_ID
    assert out["status"] == "SCALING"
    assert (out["replicas"], out["gpus_per_replica"], out["max_seq_len"]) == (3, 2, 2048)
    assert (out["target_replicas"], out["ready_replicas"]) == (3, 2)
    assert out["replica_details"] == REPLICA_DETAILS
    assert (out["name"], out["model"]) == (NAME, "DB.SCH.SUPPORT_BOT")
    assert_no_job_access(instance)


def test_describe_shows_the_replica_fields_beside_the_status():
    instance = api_client(response(scaling_record()))

    out = instance.describe_model_deployment(NAME)

    assert (out["status"], out["target_replicas"], out["ready_replicas"]) == ("SCALING", 3, 2)
    assert out["replica_details"] == REPLICA_DETAILS
    assert out["spec"]["deployment"] == {
        "class": "PRODUCTION",
        "min_replicas": 3,
        "gpus_per_replica": 2,
        "gpu_type": "H200",
        "name": NAME,
    }
    assert out["spec"]["inference"] == {"max_seq_len": 2048}


def test_a_record_with_its_sub_job_listed_reads_the_same_settings_without_replica_fields():
    record = {
        **deployment_record(),
        "sub_jobs": [{**llm_d_sub_job(min_replicas=2), "sub_job_id": f"{JOB_ID}:sampling:0"}],
    }
    instance = api_client(response(record))

    out = instance.get_model_deployment(DEPLOYMENT_ID)

    assert out["status"] == "READY"
    assert (out["replicas"], out["gpus_per_replica"], out["max_seq_len"]) == (2, 2, 2048)
    assert not {"target_replicas", "ready_replicas", "replica_details"} & out.keys()


def test_an_evaluation_record_with_replicas_keeps_its_id_and_an_unknown_ready_count():
    [sub_job] = evaluation_job()["sub_jobs"]
    record = {
        "status": "RUNNING",
        **flattened(sub_job),
        "model_id": DEPLOYMENT_ID,
        "class": "EVALUATION",
        "desired_replicas": 1,
        "ready_replicas": None,
        "replicas": [],
    }
    instance = api_client(response(record))

    out = instance.get_model_deployment(DEPLOYMENT_ID)

    assert (out["deployment"], out["status"], out["replicas"]) == (DEPLOYMENT_ID, "READY", 1)
    assert (out["target_replicas"], out["ready_replicas"], out["replica_details"]) == (1, None, [])
    assert out["base_url"] == instance.model_deployment_base_url


def test_a_flattened_record_has_none_of_the_removed_fields():
    assert not set(REMOVED_FLATTENED_FIELDS) & scaling_record().keys()


@pytest.mark.parametrize(
    "sub_job, deployment_class, capacity",
    [
        # llm-d: the settings are in deployment_config.
        (llm_d_sub_job(min_replicas=2), "PRODUCTION", (2, 2, 2048)),
        # sampling: the settings are in inference_config.
        (evaluation_job()["sub_jobs"][0], "EVALUATION", (1, 1, 2048)),
    ],
    ids=["llm-d", "sampling"],
)
def test_a_flattened_record_without_a_job_type_is_read_by_its_settings_object(
    sub_job, deployment_class, capacity
):
    record = {
        "model_id": DEPLOYMENT_ID,
        "status": "RUNNING",
        **flattened(sub_job),
        "class": deployment_class,
        "desired_replicas": capacity[0],
    }
    assert "job_type" not in record
    instance = api_client(response(record))

    out = instance.get_model_deployment(DEPLOYMENT_ID)

    assert (out["deployment"], out["deployment_class"]) == (DEPLOYMENT_ID, deployment_class)
    assert (out["replicas"], out["gpus_per_replica"], out["max_seq_len"]) == capacity
    assert_no_job_access(instance)


def test_a_flattened_record_with_both_settings_objects_is_read_as_llm_d():
    record = {
        **scaling_record(),
        "inference_config": {"deployment_class": "EVALUATION", "num_replicas": 1.0,
                             "n_gpus": 1.0, "max_seq_len": 4096.0},
    }
    instance = api_client(response(record))

    out = instance.get_model_deployment(NAME)

    assert (out["deployment_class"], out["replicas"], out["max_seq_len"]) == ("PRODUCTION", 3, 2048)


def test_a_flattened_record_with_no_settings_object_is_not_a_deployment():
    unreadable = {
        key: value for key, value in scaling_record().items() if key != "deployment_config"
    }
    instance = api_client(response(unreadable))

    with pytest.raises(ValueError, match="not a model deployment"):
        instance.get_model_deployment(NAME)
    assert_no_job_access(instance)


def test_a_sub_job_listed_without_a_job_type_is_still_not_a_deployment():
    # Only a flattened record is read by its settings object; a listed sub-job needs its type.
    record = {**deployment_record(), "sub_jobs": [flattened(llm_d_sub_job())]}
    instance = api_client(response(record))

    with pytest.raises(ValueError, match="not a model deployment"):
        instance.get_model_deployment(DEPLOYMENT_ID)


def test_reason_details_hide_the_job_id_of_a_flattened_record():
    record = {
        **scaling_record(),
        "status": "FAILED",
        "reason": "sub_job_failed",
        "reason_details": f"job {JOB_ID} failed; see job {JOB_ID.upper()}",
    }
    instance = api_client(response(record))

    out = instance.get_model_deployment(NAME)

    assert out["failure"] == {
        "code": "sub_job_failed",
        "message": f"job {DEPLOYMENT_ID} failed; see job {DEPLOYMENT_ID}",
    }


REGISTRY_SOURCE = {
    "type": "registry_model",
    "registry_model": {"name": "MY_DB.MY_SCHEMA.MY_MODEL", "version": "V1"},
}
SOURCE_JOB_ID = "12345678-1234-4234-8234-123456789abc"


@pytest.mark.parametrize(
    "source, expected",
    [
        (
            REGISTRY_SOURCE,
            {"type": "registry_model", "model": "MY_DB.MY_SCHEMA.MY_MODEL", "version": "V1"},
        ),
        # The service doesn't know the version's name: the base model is shown, as before.
        ({"type": "registry_model"}, {"type": "registry_model", "model": "Qwen/Qwen3-0.6B"}),
    ],
    ids=["name-and-version", "no-name"],
)
def test_a_flattened_registry_record_reads_its_source(source, expected):
    record = {**scaling_record(), "source": source}
    instance = api_client(response(record), response(record))

    assert instance.get_model_deployment(NAME)["model_source"] == expected
    assert instance.describe_model_deployment(NAME)["spec"]["source"] == expected


def test_a_flattened_checkpoint_record_still_reads_source_checkpoint_info():
    record = {
        **scaling_record(),
        "source_checkpoint_info": {"source_job_id": SOURCE_JOB_ID, "checkpoint_id": "step_100"},
    }
    instance = api_client(response(record))

    assert instance.get_model_deployment(NAME)["model_source"] == {
        "type": "checkpoint",
        "job_id": SOURCE_JOB_ID,
        "checkpoint_id": "step_100",
    }


def test_a_source_beside_listed_sub_jobs_is_ignored():
    # Only a flattened record has the source object; other records read as before.
    record = {**deployment_record(), "source": REGISTRY_SOURCE}
    instance = api_client(response(record), response({"deployments": [record]}))

    expected = {"type": "base_model", "model": "Qwen/Qwen3-0.6B"}
    assert instance.get_model_deployment(DEPLOYMENT_ID)["model_source"] == expected
    assert instance.list_model_deployments()[0]["model_source"] == expected


def test_a_record_without_a_live_state_leaves_out_the_ready_count_and_replicas():
    record = {
        key: value
        for key, value in scaling_record().items()
        if key not in {"ready_replicas", "replicas"}
    }
    instance = api_client(response(record), response(record))

    out = instance.get_model_deployment(NAME)
    described = instance.describe_model_deployment(NAME)

    assert out["target_replicas"] == 3
    assert not {"ready_replicas", "replica_details"} & (out.keys() | described.keys())
    assert out.get("ready_replicas") is None
    assert (out["replicas"], out["status"]) == (3, "SCALING")


@pytest.mark.parametrize(
    "changes",
    [
        {"desired_replicas": 0},
        {"ready_replicas": -1},
        {"ready_replicas": "2"},
        {"replicas": {"pod_status": "Running"}},
        {"replicas": ["Running"]},
    ],
)
def test_malformed_replica_fields_are_rejected(changes):
    instance = api_client(response({**scaling_record(), **changes}))

    with pytest.raises(ValueError):
        instance.get_model_deployment(NAME)


def list_row(**changes) -> dict:
    """A GET /deployments row, the same job-record shape as without deployment scaling."""
    return {**deployment_record(), "job_id": JOB_ID, "status": "JOB_STATE_RUNNING", **changes}


def llm_d_list_row() -> dict:
    return list_row(sub_jobs=[{**llm_d_sub_job(), "sub_job_id": f"{JOB_ID}:sampling:0"}])


def run_list(instance, *args):
    stdout, stderr = io.StringIO(), io.StringIO()
    result = cli.main(
        ["--base-url", "http://test.local", "--database", "DB", "--schema", "SCH",
         "model-deployment", "list", *args],
        client_factory=lambda _: instance,
        stdout=stdout,
        stderr=stderr,
    )
    assert result == 0, stderr.getvalue()
    return json.loads(stdout.getvalue())


def test_list_reads_job_record_rows_with_the_job_status_and_no_replica_fields():
    other = list_row(model_id="sf-ct-22345678-1234-4234-8234-123456789abc", name="OTHER_BOT",
                     status="JOB_STATE_PENDING")
    instance = api_client(*[response({"deployments": [other, list_row()]})] * 2)

    [ready] = instance.list_model_deployments(status="ready")

    assert (ready["deployment"], ready["status"], ready["replicas"]) == (DEPLOYMENT_ID, "READY", 1)
    assert not {"target_replicas", "ready_replicas", "replica_details"} & ready.keys()
    assert run_list(instance, "--status", "ready") == {
        "deployments": [
            {
                "deployment": DEPLOYMENT_ID,
                "status": "READY",
                "class": "PRODUCTION",
                "name": NAME,
                "model": "DB.SCH.SUPPORT_BOT",
            }
        ]
    }
    assert_no_job_access(instance)


def test_list_reads_an_llm_d_row_as_get_does_and_skips_an_unreadable_row_with_a_warning(caplog):
    other_id = "sf-ct-32345678-1234-4234-8234-123456789abc"
    unreadable = list_row(
        model_id=other_id,
        sub_jobs=[
            {
                "job_type": "SOME_FUTURE_TYPE",
                "deployment_config": {"system": {"deployment_class": "PRODUCTION"}},
            }
        ],
    )
    page = response({"deployments": [unreadable, llm_d_list_row()]})
    instance = api_client(page, response(llm_d_list_row()), page)

    with caplog.at_level(logging.WARNING, logger="cortex_training"):
        [listed] = instance.list_model_deployments()

    assert (listed["deployment"], listed["deployment_class"], listed["status"]) == (
        DEPLOYMENT_ID, "PRODUCTION", "READY"
    )
    assert (listed["replicas"], listed["gpus_per_replica"], listed["max_seq_len"]) == (3, 2, 2048)
    assert not {"target_replicas", "ready_replicas", "replica_details"} & listed.keys()
    assert listed == instance.get_model_deployment(DEPLOYMENT_ID)
    assert (
        f"skipping deployment {other_id!r}: this cortex-training version can't read its "
        "configuration; upgrade cortex-training to list it"
    ) in caplog.text
    assert f"skipping deployment {DEPLOYMENT_ID!r}" not in caplog.text
    assert run_list(instance) == {
        "deployments": [
            {
                "deployment": DEPLOYMENT_ID,
                "status": "READY",
                "class": "PRODUCTION",
                "name": NAME,
                "model": "DB.SCH.SUPPORT_BOT",
            }
        ]
    }
    assert_no_job_access(instance)


@pytest.mark.parametrize("status", ["PROVISIONING", "SCALING", "DEGRADED"])
def test_list_rejects_a_live_phase_filter_as_before(status):
    instance = api_client()

    with pytest.raises(ValueError, match="unknown deployment status"):
        instance.list_model_deployments(status=status)

    instance._session.get.assert_not_called()


@pytest.mark.parametrize("reference", [NAME, DEPLOYMENT_ID])
def test_scale_posts_the_target_count_by_name_or_id(reference):
    instance = api_client()
    instance._session.post.return_value = empty(202)

    assert instance.scale_model_deployment(reference, 3) == {
        "deployment": reference,
        "target_replicas": 3,
    }

    instance._session.post.assert_called_once()
    assert instance._session.post.call_args.args[0] == f"{PREFIX}/deployments/{reference}:scale"
    assert instance._session.post.call_args.kwargs["json"] == {"target_min_replicas": 3}
    instance._session.get.assert_not_called()
    assert_no_job_access(instance)


@pytest.mark.parametrize("replicas", [0, -1, True, 2.0, "3"])
def test_scale_refuses_a_count_below_one_before_sending(replicas):
    instance = api_client()

    with pytest.raises(ValueError, match="replicas must be a whole number of at least 1"):
        instance.scale_model_deployment(NAME, replicas)

    instance._session.post.assert_not_called()


SCALE_NOT_CONFIRMED = (
    "The scale of deployment SUPPORT_BOT to 3 replicas was not confirmed. The new count may or may "
    "not be saved. Check desired_replicas with GET on the deployment, or send the same request again."
)


@pytest.mark.parametrize(
    ("status", "body", "expected"),
    [
        (
            403,
            {"code": "517600", "message": "Neutrino deployment scaling is not enabled for this account"},
            "model deployment SUPPORT_BOT request failed with HTTP 403 (517600): Neutrino deployment "
            "scaling is not enabled for this account",
        ),
        (
            403,
            {"code": "003001", "message": "Insufficient privileges to scale model deployment 'SUPPORT_BOT'. "
             "Scaling needs the ALTER privilege on the model deployment."},
            "model deployment SUPPORT_BOT request failed with HTTP 403 (003001): Insufficient privileges "
            "to scale model deployment 'SUPPORT_BOT'. Scaling needs the ALTER privilege on the model "
            "deployment.",
        ),
        (
            404,
            {"code": "517601", "message": "Deployment SUPPORT_BOT is not found or not authorized in SCH"},
            "model deployment SUPPORT_BOT not found in DB.SCH",
        ),
        (
            409,
            {"code": "517604", "message": "Cortex training scaleDeployment failed: deployment is not RUNNING"},
            "model deployment SUPPORT_BOT request failed with HTTP 409 (517604): Cortex training "
            "scaleDeployment failed: deployment is not RUNNING",
        ),
        (
            503,
            {"code": "517604", "message": SCALE_NOT_CONFIRMED},
            f"model deployment SUPPORT_BOT request failed with HTTP 503 (517604): {SCALE_NOT_CONFIRMED}",
        ),
    ],
)
def test_scale_errors_show_the_service_message(status, body, expected):
    instance = api_client()
    instance._session.post.return_value = response(body, status)

    with pytest.raises(RuntimeError) as raised:
        instance.scale_model_deployment(NAME, 3)

    assert str(raised.value) == expected


def test_scale_errors_hide_the_backing_job_id():
    instance = api_client()
    instance._session.post.return_value = response(
        {"code": "517604", "message": f"Cortex training scaleDeployment failed: job {JOB_ID} is not RUNNING"},
        409,
    )

    with pytest.raises(RuntimeError) as raised:
        instance.scale_model_deployment(DEPLOYMENT_ID, 3)

    assert f"job {DEPLOYMENT_ID} is not RUNNING" in str(raised.value)
    assert JOB_ID not in str(raised.value).replace(DEPLOYMENT_ID, "")


@pytest.mark.parametrize("status", [500, 503, 504])
def test_scale_resends_an_unconfirmed_scale_but_not_a_refusal(monkeypatch, status):
    monkeypatch.setattr(client_module.time, "sleep", lambda *_: None)
    instance = CortexTrainingClient(
        base_url="http://test.local", database="DB", schema="SCH", max_retries=2
    )
    instance._session = MagicMock()
    not_confirmed = {"code": "517604", "message": SCALE_NOT_CONFIRMED}
    instance._session.post.side_effect = [response(not_confirmed, status), empty(202)]

    assert instance.scale_model_deployment(NAME, 3)["target_replicas"] == 3
    assert [call.kwargs["json"] for call in instance._session.post.call_args_list] == [
        {"target_min_replicas": 3},
        {"target_min_replicas": 3},
    ]

    refused = {"code": "517604", "message": "Cortex training scaleDeployment failed: over the GPU cap"}
    instance._session.post.reset_mock()
    instance._session.post.side_effect = [response(refused, 409), empty(202)]

    with pytest.raises(RuntimeError, match="HTTP 409"):
        instance.scale_model_deployment(NAME, 2)
    assert instance._session.post.call_count == 1


def test_scale_does_not_retry_while_another_scale_is_in_progress(monkeypatch):
    monkeypatch.setattr(client_module.time, "sleep", lambda *_: None)
    instance = CortexTrainingClient(
        base_url="http://test.local", database="DB", schema="SCH", max_retries=2
    )
    instance._session = MagicMock()
    in_progress = {
        "code": "517604",
        "message": "Cortex training scaleDeployment failed: A scale is still in progress. "
        "Try again when it finishes.",
    }
    instance._session.post.side_effect = [response(in_progress, 409), empty(202)]

    with pytest.raises(RuntimeError) as raised:
        instance.scale_model_deployment(NAME, 4)

    assert str(raised.value) == (
        "model deployment SUPPORT_BOT request failed with HTTP 409 (517604): Cortex training "
        "scaleDeployment failed: A scale is still in progress. Try again when it finishes."
    )
    assert instance._session.post.call_count == 1


def test_cli_scale_prints_the_new_count_and_shows_a_refusal_on_stderr():
    instance = api_client()
    instance._session.post.return_value = empty(202)
    stdout, stderr = io.StringIO(), io.StringIO()
    base = ["--base-url", "http://test.local", "--database", "DB", "--schema", "SCH"]

    result = cli.main(
        [*base, "model-deployment", "scale", NAME, "--replicas", "3"],
        client_factory=lambda _: instance,
        stdout=stdout,
        stderr=stderr,
    )

    assert result == 0, stderr.getvalue()
    assert json.loads(stdout.getvalue()) == {"deployment": NAME, "target_replicas": 3}

    instance._session.post.return_value = response(
        {"code": "517604", "message": "Cortex training scaleDeployment failed: deployment is not RUNNING"},
        409,
    )
    stdout, stderr = io.StringIO(), io.StringIO()

    result = cli.main(
        [*base, "model-deployment", "scale", NAME, "--replicas", "3"],
        client_factory=lambda _: instance,
        stdout=stdout,
        stderr=stderr,
    )

    assert result == 1
    assert stdout.getvalue() == ""
    assert stderr.getvalue().startswith(
        "error: model deployment SUPPORT_BOT request failed with HTTP 409 (517604): "
        "Cortex training scaleDeployment failed: deployment is not RUNNING"
    )


@pytest.mark.parametrize("value", ["0", "-2", "two"])
def test_cli_scale_refuses_a_count_below_one(value, capsys):
    with pytest.raises(SystemExit):
        cli.parse_args(["model-deployment", "scale", NAME, "--replicas", value])

    assert "--replicas" in capsys.readouterr().err
