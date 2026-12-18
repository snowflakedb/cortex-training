"""Tests for registered model versions: ``cortex-training model``."""

from __future__ import annotations

import io
import json
from datetime import datetime
from datetime import timedelta
from datetime import timezone
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import requests
from snowflake.connector.errors import ProgrammingError

import cortex_training.cli.commands as cli
import cortex_training.client.core as core_module
from cortex_training import model_registry as registry
from cortex_training.client import CortexTrainingClient
from cortex_training.client.auth import SnowflakeProfileAuth
from tests.test_snowflake_auth import FakeConnection as ProfileConnection
from tests.test_snowflake_auth import FakeCursor as ProfileCursor

JOB_ID = "12345678-1234-4234-8234-123456789abc"
OPERATION = "01c88339-0186-e087-0001-492a11f8505a"

FULL_SPEC_YAML = """---
version: "2.0"
model:
  type: "CORTEX_TRAINING"
  framework: "custom"
  details:
    kind: "FULL"
    base_model: "Qwen/Qwen3-0.6B"
    weights:
      path: "weights/"
---
"""
LORA_SPEC_YAML = FULL_SPEC_YAML.replace('kind: "FULL"', 'kind: "LORA"')


# ---------------------------------------------------------------- helpers


def test_split_model_and_version_honours_quotes():
    assert registry.split_model_and_version("DB.SCH.M/V1") == ("DB.SCH.M", "V1")
    assert registry.split_model_and_version("M") == ("M", None)
    assert registry.split_model_and_version('"a/b".M') == ('"a/b".M', None)
    assert registry.split_model_and_version('M/"v/2"') == ("M", '"v/2"')
    for bad in ("", "M/", "/V", '"open'):
        with pytest.raises(ValueError):
            registry.split_model_and_version(bad)


@pytest.mark.parametrize("name", ["M", "S.M", "DB.S.M", 'DB."My S".M', '"a""b"'])
def test_model_names_are_accepted(name):
    assert registry.require_model_name(name) == name


@pytest.mark.parametrize("name", ["A.B.C.D", "x;drop model y", "my-model", "", "DB..M"])
def test_model_names_that_are_not_identifiers_are_refused(name):
    with pytest.raises(ValueError, match="not a model name"):
        registry.require_model_name(name)


def test_parse_model_spec_reads_kind_and_base_model():
    assert registry.parse_model_spec(LORA_SPEC_YAML) == {"kind": "LORA", "base_model": "Qwen/Qwen3-0.6B"}
    assert registry.parse_model_spec("") == {"kind": None, "base_model": None}


@pytest.mark.parametrize(
    "status,state",
    [
        ("SUCCESS", "SUCCEEDED"),
        ("RUNNING", "RUNNING"),
        ("QUEUED", "RUNNING"),
        ("FAILED_WITH_ERROR", "FAILED"),
        ("ABORTED", "CANCELLED"),
    ],
)
def test_operation_state_maps_connector_statuses(status, state):
    assert registry.operation_state(status) == state


def test_default_model_name_drops_hyphens_and_upper_cases():
    assert registry.default_model_name(JOB_ID) == "JOB_12345678123442348234123456789ABC"


# ---------------------------------------------------------------- client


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


def sql_result(columns, rows) -> dict:
    return {"resultSetMetaData": {"rowType": [{"name": c} for c in columns]}, "data": rows}


def test_register_posts_the_names_and_returns_the_operation():
    instance = client()
    instance._session = MagicMock()
    instance._session.post.return_value = http_response(
        202, {"code": "392604", "job_id": OPERATION, "result_handler": OPERATION + "0"}
    )

    result = instance.register_checkpoint(JOB_ID, "cp-1", model="DB.SCH.M", version="V1", comment="c")

    assert result == {"operation": OPERATION, "status": "RUNNING"}
    url = instance._session.post.call_args.args[0]
    assert url.endswith(f"/{JOB_ID}/checkpoints/cp-1:register")
    assert instance._session.post.call_args.kwargs["json"] == {
        "model": "DB.SCH.M",
        "version": "V1",
        "comment": "c",
    }


def test_register_sends_an_empty_body_for_the_default_names():
    instance = client()
    instance._session = MagicMock()
    instance._session.post.return_value = http_response(202, {"job_id": OPERATION})

    instance.register_checkpoint(JOB_ID, "cp-1")

    assert instance._session.post.call_args.kwargs["json"] == {}


def test_register_200_means_already_registered():
    instance = client()
    instance._session = MagicMock()
    instance._session.post.return_value = http_response(
        200, {"status": "Version V1 of model DB.SCH.M is already registered from this checkpoint"}
    )

    result = instance.register_checkpoint(JOB_ID, "cp-1")

    assert result["status"] == "ALREADY_REGISTERED"
    assert "already registered" in result["message"]


class FakeConnection:
    def __init__(self, statuses, error=None):
        self.statuses = list(statuses)
        self.error = error
        self.closed = False

    def get_query_status(self, operation):
        name = self.statuses.pop(0) if len(self.statuses) > 1 else self.statuses[0]
        return SimpleNamespace(name=name)

    def get_query_status_throw_if_error(self, operation):
        if self.error:
            raise RuntimeError(self.error)

    def close(self):
        self.closed = True


def test_wait_polls_until_the_registration_ends():
    instance = client()
    connection = FakeConnection(["RUNNING", "RUNNING", "SUCCESS"])
    instance._open_experiment_artifact_connection = lambda: connection

    assert instance.wait_for_registration(OPERATION) == {"operation": OPERATION, "status": "SUCCEEDED"}
    assert connection.closed


def test_wait_returns_a_failure_with_the_server_error():
    instance = client()
    connection = FakeConnection(["FAILED_WITH_ERROR"], error="517614: copied 5 of 6 checkpoint files")
    instance._open_experiment_artifact_connection = lambda: connection

    result = instance.wait_for_registration(OPERATION)

    assert result["status"] == "FAILED"
    assert "517614" in result["error"]


def test_wait_times_out_while_the_registration_keeps_running():
    instance = client()
    instance._open_experiment_artifact_connection = lambda: FakeConnection(["RUNNING"])

    with pytest.raises(TimeoutError, match="keeps running"):
        instance.wait_for_registration(OPERATION, timeout=0.05)


def test_wait_defaults_to_the_registration_timeout_plus_margin(monkeypatch):
    """The statement may run for 90 minutes, so the wait lasts 95, not poll_timeout."""
    instance = client()  # poll_timeout=0.05 does not apply to registrations
    instance._open_experiment_artifact_connection = lambda: FakeConnection(["RUNNING"])
    clock = iter([0.0, 0.0, 95 * 60.0])
    monkeypatch.setattr(core_module.time, "monotonic", lambda: next(clock))
    monkeypatch.setattr(core_module.time, "sleep", lambda _seconds: None)

    with pytest.raises(TimeoutError, match="within 5700.0s"):
        instance.wait_for_registration(OPERATION)


def test_a_wrong_operation_id_fails_after_a_minute(monkeypatch):
    """Snowflake answers NO_DATA for an ID it doesn't know."""
    instance = client()
    instance._open_experiment_artifact_connection = lambda: FakeConnection(["NO_DATA"])
    clock = iter([0.0, 0.0, 61.0])
    monkeypatch.setattr(core_module.time, "monotonic", lambda: next(clock))
    monkeypatch.setattr(core_module.time, "sleep", lambda _seconds: None)

    with pytest.raises(ValueError, match="no registration .* was found"):
        instance.wait_for_registration(OPERATION)


def test_a_new_statement_may_show_no_data_at_first():
    instance = client()
    instance._open_experiment_artifact_connection = lambda: FakeConnection(["NO_DATA", "RUNNING", "SUCCESS"])

    assert instance.wait_for_registration(OPERATION)["status"] == "SUCCEEDED"


def test_aborting_is_still_running_until_aborted():
    instance = client()
    connection = FakeConnection(["ABORTING", "ABORTING", "ABORTED"], error="000604: SQL execution canceled")
    instance._open_experiment_artifact_connection = lambda: connection

    assert instance.wait_for_registration(OPERATION)["status"] == "CANCELLED"
    assert connection.statuses == ["ABORTED"]  # both ABORTING answers were read past


def test_get_registration_reports_an_unknown_id_as_not_found():
    instance = client()
    instance._open_experiment_artifact_connection = lambda: FakeConnection(["NO_DATA"])

    assert instance.get_registration(OPERATION)["status"] == "NOT_FOUND"


@pytest.mark.parametrize(
    "error,status",
    [
        ("517614: checkpoint step_000604 is not complete", "FAILED"),  # 000604 is in a name, not the code
        ("000604 (57014): SQL execution canceled", "CANCELLED"),
    ],
)
def test_only_the_error_code_itself_means_cancelled(error, status):
    instance = client()
    instance._open_experiment_artifact_connection = lambda: FakeConnection(["FAILED_WITH_ERROR"], error=error)

    result = instance.wait_for_registration(OPERATION)

    assert result["status"] == status
    assert result["error_code"] == error[:6]


def test_the_connectors_errno_is_the_error_code():
    """The connector's errno wins over anything in the message."""
    class ConnectorError(Exception):
        errno = 604

    class Connection(FakeConnection):
        def get_query_status_throw_if_error(self, operation):
            raise ConnectorError("SQL execution canceled for ckpt_002002")

    instance = client()
    instance._open_experiment_artifact_connection = lambda: Connection(["FAILED_WITH_ERROR"])

    result = instance.wait_for_registration(OPERATION)

    assert (result["status"], result["error_code"]) == ("CANCELLED", "000604")
    assert "message" not in result  # 002002 in the text is not a lost race


def test_a_race_code_inside_a_name_is_not_a_lost_race():
    instance = client()
    instance._open_experiment_artifact_connection = lambda: FakeConnection(
        ["FAILED_WITH_ERROR"], error="517614: checkpoint ckpt_002002 is not complete"
    )

    result = instance.wait_for_registration(OPERATION)

    assert result["status"] == "FAILED" and "message" not in result


def test_the_spec_path_quotes_a_database_sql_does_not_take_bare():
    instance = CortexTrainingClient(base_url="http://test.local", database="my-db", schema="SCH")
    connection = SpecConnection({"V1": FULL_SPEC_YAML})

    instance._model_version_spec(connection, "M", "V1")

    assert """snow://model/"my-db".SCH.M/versions/V1/""" in connection.gets[0]


def test_a_lost_race_says_how_to_check_the_version():
    instance = client()
    instance._open_experiment_artifact_connection = lambda: FakeConnection(
        ["FAILED_WITH_ERROR"], error="092917: Version CP_1 already exists"
    )

    result = instance.wait_for_registration(OPERATION)

    assert result["status"] == "FAILED"
    assert "run the same `model register` command again" in result["message"]


def test_register_refusal_raises_before_anything_runs():
    instance = client()
    instance._session = MagicMock()
    refused = http_response(409, {"code": "517611", "message": "Version V1 of model M already exists"})
    refused.raise_for_status.side_effect = requests.HTTPError(response=refused)
    instance._session.post.return_value = refused

    with pytest.raises(requests.HTTPError):
        instance.register_checkpoint(JOB_ID, "cp-1", model="M", version="V1")


@pytest.mark.parametrize("operation", ["not-an-id", "../statements", ""])
def test_operation_ids_are_checked_before_any_request(operation):
    instance = client()
    instance._session = MagicMock()
    with pytest.raises(ValueError, match="not a registration operation ID"):
        instance.cancel_registration(operation)
    instance._session.post.assert_not_called()


def test_cancel_cancels_the_statement_then_reports_its_status():
    instance = client()
    instance._session = MagicMock()
    instance._session.post.return_value = http_response(200, {"code": "000604", "message": "SQL execution canceled"})
    instance._open_experiment_artifact_connection = lambda: FakeConnection(["ABORTED"], error="000604: canceled")

    result = instance.cancel_registration(OPERATION)

    assert instance._session.post.call_args.args[0] == f"http://test.local/api/v2/statements/{OPERATION}/cancel"
    assert result["status"] == "CANCELLED"


def sql_router(responses):
    """A session whose POST to /api/v2/statements answers by statement prefix.

    A body that is an ``http_response`` is returned as it is.
    """
    statements = []

    def post(url, **kwargs):
        statement = kwargs["json"]["statement"]
        statements.append(statement)
        for prefix, body in responses.items():
            if statement.startswith(prefix):
                return body if isinstance(body, MagicMock) else http_response(200, body)
        raise AssertionError(f"unexpected statement {statement}")

    session = MagicMock()
    session.post.side_effect = post
    return session, statements


def versions_result(rows):
    return sql_result(["name", "created_on", "comment", "metadata"], rows)


def metadata(job=JOB_ID, checkpoint="cp-1", query=OPERATION):
    return json.dumps(
        {"source_job": job, "source_checkpoint": checkpoint, "registration_query_id": query}
    )


class SpecConnection:
    """A connector session whose GET writes a model.yaml chosen by version name."""

    def __init__(self, specs):
        self.specs = specs
        self.gets = []

    def cursor(self):
        outer = self

        class Cursor:
            def execute(self, statement):
                outer.gets.append(statement)
                version = statement.split("/versions/")[1].split("/")[0]
                folder = statement.split("'file://")[1].rstrip("/'")
                if outer.specs[version] is not None:
                    Path(folder, "model.yaml").write_text(outer.specs[version])

            def close(self):
                pass

        return Cursor()

    def close(self):
        pass


def test_list_shows_kind_base_model_and_source_and_filters():
    instance = client()
    instance._session, statements = sql_router(
        {
            "SHOW MODELS": sql_result(
                ["name", "model_type"], [["M", "CORTEX_TRAINING"], ["OTHER", "USER_MODEL"]]
            ),
            "SHOW VERSIONS IN MODEL DB.SCH.M": versions_result(
                [
                    ["V1", "1795121757.934", None, metadata()],
                    ["V2", "1795121757.934", "lora", metadata(checkpoint="cp-2")],
                    ["V3", "1795121757.934", None, metadata(job="other-job")],
                ]
            ),
        }
    )
    connection = SpecConnection({"V1": FULL_SPEC_YAML, "V2": LORA_SPEC_YAML, "V3": FULL_SPEC_YAML})
    instance._open_experiment_artifact_connection = lambda: connection

    rows = instance.list_registered_versions(job_id=JOB_ID, kind="lora")

    assert rows == [
        {
            "model": "M",
            "version": "V2",
            "kind": "LORA",
            "base_model": "Qwen/Qwen3-0.6B",
            "source_job": JOB_ID,
            "source_checkpoint": "cp-2",
            "created_on": "2026-11-19T20:55:57.934+00:00",  # the SQL API sends seconds
            "comment": "lora",
        }
    ]
    # USER_MODEL models are not read; V3's job is filtered out before its spec is read.
    assert not any("OTHER" in s for s in statements)
    assert len(connection.gets) == 2


def test_list_refuses_an_unknown_kind():
    with pytest.raises(ValueError, match="kind must be one of"):
        client().list_registered_versions(kind="QLORA")


def deployments_result(rows):
    return sql_result(["name", "status", "model", "version"], rows)


def models_result(name="M", model_type="CORTEX_TRAINING"):
    return sql_result(["name", "model_type"], [[name, model_type]])


def refusal(code, message):
    """An HTTP error answer from the SQL API, as ``_send`` raises it."""
    refused = http_response(422, {"code": code, "message": message})
    refused.raise_for_status.side_effect = requests.HTTPError(response=refused)
    return refused


def test_drop_is_held_back_while_a_named_deployment_serves_the_version():
    instance = client()
    instance._session, statements = sql_router(
        {
            "SHOW MODELS": models_result(),
            "SHOW MODEL DEPLOYMENTS": deployments_result([["SUPPORT_BOT", "RUNNING", "M", "V1"]]),
        }
    )

    result = instance.drop_registered_model("M", "V1")

    assert result["dropped"] is False
    assert result["deployments"][0]["name"] == "SUPPORT_BOT"
    assert "drop those deployments first" in result["warning"]
    assert statements == [
        "SHOW MODELS LIKE 'M' IN SCHEMA DB.SCH",
        "SHOW MODEL DEPLOYMENTS IN ACCOUNT FOR MODEL DB.SCH.M VERSION V1",
    ]


def test_drop_looks_deployments_up_by_the_model_in_any_schema():
    """Snowflake matches deployments by the model's ID, so the check reads the whole account."""
    instance = client()
    instance._session, statements = sql_router(
        {
            "SHOW MODELS": models_result(),
            "SHOW MODEL DEPLOYMENTS": deployments_result([]),
            "DROP MODEL": sql_result(["status"], [["ok"]]),
        }
    )

    result = instance.drop_registered_model("S2.M")

    assert result["dropped"] is True
    assert statements == [
        "SHOW MODELS LIKE 'M' IN SCHEMA DB.S2",
        "SHOW MODEL DEPLOYMENTS IN ACCOUNT FOR MODEL DB.S2.M",
        "DROP MODEL DB.S2.M",
    ]


def test_drop_quotes_names_that_sql_does_not_take_bare():
    instance = CortexTrainingClient(
        base_url="http://test.local", database="my-db", schema="SCH", poll_interval=0.001, poll_timeout=0.05
    )
    instance._session, statements = sql_router(
        {
            "SHOW MODELS": models_result("my.m"),
            "SHOW MODEL DEPLOYMENTS": deployments_result([]),
            "ALTER MODEL": sql_result(["status"], [["ok"]]),
        }
    )

    instance.drop_registered_model('"my.m"', "V1")

    assert statements == [
        """SHOW MODELS LIKE 'my.m' IN SCHEMA "my-db".SCH""",
        """SHOW MODEL DEPLOYMENTS IN ACCOUNT FOR MODEL "my-db".SCH."my.m" VERSION V1""",
        """ALTER MODEL "my-db".SCH."my.m" DROP VERSION V1""",
    ]


def test_drop_with_force_skips_the_deployment_check():
    instance = client()
    instance._session, statements = sql_router(
        {"SHOW MODELS": models_result(), "ALTER MODEL": sql_result(["status"], [["ok"]])}
    )

    result = instance.drop_registered_model("M", "V1", force=True)

    assert result["dropped"] is True and result["deployments"] == []
    assert not any(s.startswith("SHOW MODEL DEPLOYMENTS") for s in statements)
    assert statements[-1] == "ALTER MODEL DB.SCH.M DROP VERSION V1"


def test_drop_ignores_ended_deployments_but_not_failed_ones():
    instance = client()
    instance._session, statements = sql_router(
        {
            "SHOW MODELS": models_result(),
            "SHOW MODEL DEPLOYMENTS": deployments_result(
                [["OLD", "DROPPED", "M", "V1"], ["OTHER", "FAILED", "M", "V2"]]
            ),
        }
    )

    result = instance.drop_registered_model("M")

    assert [d["name"] for d in result["deployments"]] == ["OTHER"]
    assert result["dropped"] is False  # OTHER failed, but its record still names M


@pytest.mark.parametrize(
    "models,message",
    [
        (models_result("M", "USER_MODEL"), "not a Cortex Training model"),
        (sql_result(["name", "model_type"], [["M2", "CORTEX_TRAINING"]]), "was not found"),
    ],
)
def test_drop_refuses_a_model_that_is_not_a_cortex_training_model(models, message):
    """``LIKE`` also matches other names, so only the exact name counts."""
    instance = client()
    instance._session, statements = sql_router({"SHOW MODELS": models})

    with pytest.raises(ValueError, match=message):
        instance.drop_registered_model("M", force=True)
    assert statements == ["SHOW MODELS LIKE 'M' IN SCHEMA DB.SCH"]


def test_drop_reports_snowflakes_in_use_refusal():
    """A deployment the check can't see still stops the drop."""
    instance = client()
    instance._session, statements = sql_router(
        {
            "SHOW MODELS": models_result(),
            "ALTER MODEL": refusal("402156", "Model is being used by MODEL DEPLOYMENT"),
        }
    )

    result = instance.drop_registered_model("M", "V1", force=True)

    assert result["dropped"] is False
    assert "drop those deployments first" in result["warning"]
    assert statements[-1] == "ALTER MODEL DB.SCH.M DROP VERSION V1"


def test_drop_raises_other_errors():
    instance = client()
    instance._session, _ = sql_router(
        {"SHOW MODELS": models_result(), "ALTER MODEL": refusal("092958", "cannot drop the only version")}
    )

    with pytest.raises(requests.HTTPError):
        instance.drop_registered_model("M", "V1", force=True)


def test_a_drop_is_not_sent_again_after_a_timeout():
    """A drop whose answer timed out may have worked, so it is not resent."""
    instance = client()
    instance._session, statements = sql_router({"SHOW MODELS": models_result()})
    routed = instance._session.post.side_effect

    def post(url, **kwargs):
        if kwargs["json"]["statement"].startswith("ALTER"):
            statements.append(kwargs["json"]["statement"])
            raise requests.ReadTimeout("read timed out")
        return routed(url, **kwargs)

    instance._session.post.side_effect = post

    with pytest.raises(requests.ReadTimeout):
        instance.drop_registered_model("M", "V1", force=True)
    assert statements.count("ALTER MODEL DB.SCH.M DROP VERSION V1") == 1


def test_a_still_running_statement_is_read_until_it_ends():
    """The SQL API answers 202 for a slow statement; its rows come from the status reads."""
    instance = client()
    instance._session, statements = sql_router(
        {"DROP MODEL": http_response(202, {"statementHandle": OPERATION})}
    )
    instance._session.get.side_effect = [
        http_response(202, {"statementHandle": OPERATION}),
        http_response(200, sql_result(["status"], [["M successfully dropped."]])),
    ]

    rows = instance._sql_rows("DROP MODEL M")

    assert rows == [{"status": "M successfully dropped."}]
    assert instance._session.get.call_count == 2
    assert instance._session.get.call_args.args[0] == f"http://test.local/api/v2/statements/{OPERATION}"


def test_a_statement_still_running_after_poll_timeout_raises():
    instance = client()
    instance._session, _ = sql_router({"DROP MODEL": http_response(202, {"statementHandle": OPERATION})})
    instance._session.get.return_value = http_response(202, {"statementHandle": OPERATION})

    with pytest.raises(TimeoutError, match="keeps running"):
        instance._sql_rows("DROP MODEL M")


def test_every_page_of_a_large_result_is_read():
    instance = client()
    first = {
        **sql_result(["name"], [["A"]]),
        "statementHandle": OPERATION,
    }
    first["resultSetMetaData"]["partitionInfo"] = [{"rowCount": 1}, {"rowCount": 2}, {"rowCount": 1}]
    instance._session, _ = sql_router({"SHOW MODELS": first})
    instance._session.get.side_effect = [
        http_response(200, {"data": [["B"], ["C"]]}),
        http_response(200, {"data": [["D"]]}),
    ]

    rows = instance._sql_rows("SHOW MODELS IN SCHEMA")

    assert [r["name"] for r in rows] == ["A", "B", "C", "D"]
    assert [c.kwargs["params"] for c in instance._session.get.call_args_list] == [
        {"partition": 1},
        {"partition": 2},
    ]


def test_a_paged_result_without_a_statement_handle_is_refused():
    instance = client()
    first = sql_result(["name"], [["A"]])
    first["resultSetMetaData"]["partitionInfo"] = [{"rowCount": 1}, {"rowCount": 1}]
    instance._session, _ = sql_router({"SHOW MODELS": first})

    with pytest.raises(ValueError, match="statement handle"):
        instance._sql_rows("SHOW MODELS IN SCHEMA")


def test_a_202_without_a_statement_handle_is_refused():
    instance = client()
    instance._session, _ = sql_router({"DROP MODEL": http_response(202, {})})

    with pytest.raises(ValueError, match="statement handle"):
        instance._sql_rows("DROP MODEL M")


def test_drop_refuses_a_name_that_is_not_an_identifier():
    instance = client()
    instance._session = MagicMock()
    with pytest.raises(ValueError, match="not a model name"):
        instance.drop_registered_model("M; DROP DATABASE DB")
    instance._session.post.assert_not_called()


def test_find_registered_version_matches_job_and_checkpoint():
    instance = client()
    instance._session, _ = sql_router(
        {
            "SHOW VERSIONS IN MODEL": versions_result(
                [["V1", "x", None, metadata(checkpoint="cp-0")], ["CP_1", "x", None, metadata()]]
            )
        }
    )
    assert instance.find_registered_version("JOB_X", JOB_ID, "cp-1") == "CP_1"
    assert instance.find_registered_version("JOB_X", JOB_ID, "cp-9") is None
    assert instance.find_registered_version("JOB_X", JOB_ID, "cp-1", version="CP_1") == "CP_1"
    assert instance.find_registered_version("JOB_X", JOB_ID, "cp-1", version="V1") is None  # V1 is cp-0's


# ---------------------------------------------------------------- profile clients


class SessionCursor:
    """A Connector cursor that answers by statement prefix and records what it ran."""

    def __init__(self, answers):
        self.answers = answers
        self.statements = []
        self.timeouts = []
        self.description = None

    def execute(self, statement, timeout=None):
        self.statements.append(statement)
        self.timeouts.append(timeout)
        for prefix, answer in self.answers.items():
            if statement.startswith(prefix):
                if isinstance(answer, Exception):
                    raise answer
                columns, self.rows = answer
                self.description = [(column, None) for column in columns]
                return self
        raise AssertionError(f"unexpected statement {statement}")

    def fetchall(self):
        return self.rows

    def close(self):
        pass


def profile_client(*cursors):
    """A client signed in with a profile; each sign-in's session uses the next cursor.

    The SQL API rejects its session token, as Snowflake does.
    """
    sessions = [ProfileConnection(cursor=cursor) for cursor in cursors]
    instance = client()
    instance._session = MagicMock()
    instance._session.post.return_value = refusal("390146", "Bearer token is missing in the authorization header")
    instance._auth_provider = SnowflakeProfileAuth("training-profile", connect_factory=lambda **_: sessions.pop(0))
    return instance


PACIFIC = timezone(timedelta(hours=-8))


def test_profile_clients_list_versions_on_their_connector_session():
    cursor = SessionCursor(
        {
            "SHOW MODELS": (["NAME", "MODEL_TYPE"], [("M", "CORTEX_TRAINING")]),
            "SHOW VERSIONS": (
                ["NAME", "CREATED_ON", "COMMENT", "METADATA"],
                [("V1", datetime(2026, 11, 19, 12, 55, 57, 934000, tzinfo=PACIFIC), None, metadata())],
            ),
        }
    )
    instance = profile_client(cursor)
    instance._open_experiment_artifact_connection = lambda: SpecConnection({"V1": FULL_SPEC_YAML})

    rows = instance.list_registered_versions()

    # The session's current schema may not be the client's, so the statements name it.
    assert cursor.statements == ["SHOW MODELS IN SCHEMA DB.SCH", "SHOW VERSIONS IN MODEL DB.SCH.M"]
    assert cursor.timeouts == [1, 1]  # poll_timeout, 0.05 s, in the Connector's whole seconds
    # The Connector reads created_on as a datetime; it is shown as the SQL API's is.
    assert rows[0]["created_on"] == "2026-11-19T20:55:57.934+00:00"
    assert (rows[0]["version"], rows[0]["source_checkpoint"]) == ("V1", "cp-1")
    instance._session.post.assert_not_called()


def test_a_long_poll_timeout_does_not_hold_the_session_past_60_seconds():
    cursor = SessionCursor({"SHOW MODELS": (["NAME", "MODEL_TYPE"], [])})
    instance = profile_client(cursor)
    instance.poll_timeout = 1800

    assert instance.list_registered_versions() == []
    assert cursor.timeouts == [60]


def test_a_profile_drop_cut_off_by_the_session_limit_says_it_may_have_run():
    timed_out = ProgrammingError(
        "SQL execution was cancelled by the client due to a timeout. "
        "Error message received from the server: SQL execution canceled",
        errno=604,
    )
    instance = profile_client(
        SessionCursor(
            {
                "SHOW MODELS": (["name", "model_type"], [("M", "CORTEX_TRAINING")]),
                "ALTER MODEL": timed_out,
            }
        )
    )
    instance.poll_timeout = 1800

    with pytest.raises(TimeoutError, match=r"within 60s.*may have taken effect"):
        instance.drop_registered_model("M", "V1", force=True)


def test_a_profile_statement_cancelled_elsewhere_keeps_its_connector_error():
    instance = profile_client(
        SessionCursor({"SHOW MODELS": ProgrammingError("SQL execution canceled", errno=604)})
    )

    with pytest.raises(ProgrammingError, match="canceled"):
        instance.list_registered_versions()


def test_profile_clients_drop_on_their_connector_session():
    cursor = SessionCursor(
        {
            "SHOW MODELS": (["name", "model_type"], [("M", "CORTEX_TRAINING")]),
            "SHOW MODEL DEPLOYMENTS": (["name", "status", "model", "version"], []),
            "ALTER MODEL": (["status"], [("ok",)]),
        }
    )
    instance = profile_client(cursor)

    assert instance.drop_registered_model("M", "V1")["dropped"] is True
    assert cursor.statements[-1] == "ALTER MODEL DB.SCH.M DROP VERSION V1"
    instance._session.post.assert_not_called()


def test_profile_clients_get_snowflakes_in_use_refusal_as_a_warning():
    instance = profile_client(
        SessionCursor(
            {
                "SHOW MODELS": (["name", "model_type"], [("M", "CORTEX_TRAINING")]),
                "ALTER MODEL": ProgrammingError("Model is being used by MODEL DEPLOYMENT", errno=402156),
            }
        )
    )

    result = instance.drop_registered_model("M", "V1", force=True)

    assert result["dropped"] is False
    assert "drop those deployments first" in result["warning"]


def test_profile_clients_find_versions_on_their_connector_session():
    instance = profile_client(
        SessionCursor({"SHOW VERSIONS IN MODEL DB.SCH.JOB_X": (["name", "metadata"], [("CP_1", metadata())])})
    )

    assert instance.find_registered_version("JOB_X", JOB_ID, "cp-1") == "CP_1"
    instance._session.post.assert_not_called()


def test_profile_clients_read_the_gateway_on_their_connector_session():
    instance = profile_client(
        SessionCursor({"SHOW AI GATEWAYS": (["name", "base_url"], [("SNOWFLAKE", "https://gw.example")])})
    )

    assert instance._ai_gateway_base_url("SNOWFLAKE") == "https://gw.example"
    instance._session.post.assert_not_called()


def test_profile_clients_cancel_on_their_connector_session():
    cursor = SessionCursor({"SELECT SYSTEM$CANCEL_QUERY": (["status"], [("query cancelled",)])})
    instance = profile_client(cursor)
    instance._open_experiment_artifact_connection = lambda: FakeConnection(["ABORTED"], error="000604: canceled")

    assert instance.cancel_registration(OPERATION)["status"] == "CANCELLED"
    assert cursor.statements == [f"SELECT SYSTEM$CANCEL_QUERY('{OPERATION}')"]
    instance._session.post.assert_not_called()


def test_profile_clients_raise_other_drop_refusals():
    """Only 402156 means a deployment holds the model; any other refusal is the caller's to see."""
    instance = profile_client(
        SessionCursor(
            {
                "SHOW MODELS": (["name", "model_type"], [("M", "CORTEX_TRAINING")]),
                "ALTER MODEL": ProgrammingError("Cannot drop the only version of a model", errno=92958),
            }
        )
    )

    with pytest.raises(ProgrammingError, match="only version"):
        instance.drop_registered_model("M", "V1", force=True)


def test_an_expired_profile_session_signs_in_again_and_reruns_the_statement():
    expired = ProfileCursor(error=ProgrammingError("Authentication token has expired.", errno=390114))
    cursor = SessionCursor({"SHOW VERSIONS": (["name", "metadata"], [("CP_1", metadata())])})
    instance = profile_client(expired, cursor)
    first_session = instance._auth_provider._connection

    assert instance.find_registered_version("JOB_X", JOB_ID, "cp-1") == "CP_1"
    assert cursor.statements == ["SHOW VERSIONS IN MODEL DB.SCH.JOB_X"]
    assert first_session.close_count == 1


# ---------------------------------------------------------------- CLI


class RegistryClient:

    database = "DB"
    schema = "SCH"

    def __init__(self, *, final="SUCCEEDED", deployments=None, error=None, cancelled="CANCELLED",
                 wait_raises=None, registered=None):
        self.final = final
        self.deployments = deployments or []
        self.error = error or "517614: copied 5 of 6 checkpoint files"
        self.cancelled = cancelled
        self.wait_raises = wait_raises
        self.registered = registered
        self.calls = []

    def register_checkpoint(self, job_id, checkpoint_id, **names):
        self.calls.append(("register", job_id, checkpoint_id, names))
        return {"operation": OPERATION, "status": "RUNNING"}

    def wait_for_registration(self, operation, *, timeout=None):
        self.calls.append(("wait", operation, timeout))
        if self.wait_raises is not None:
            raise self.wait_raises
        result = {"operation": operation, "status": self.final}
        if self.final != "SUCCEEDED":
            result["error"] = self.error
            result["error_code"] = registry.error_code(RuntimeError(self.error))
        return result

    def cancel_registration(self, operation, *, timeout=None):
        self.calls.append(("cancel", operation, timeout))
        return {"operation": operation, "status": self.cancelled}

    def find_registered_version(self, model, job_id, checkpoint_id, *, version=None):
        self.calls.append(("find", model, job_id, checkpoint_id, version))
        return self.registered

    def list_registered_versions(self, *, job_id=None, kind=None):
        self.calls.append(("list", job_id, kind))
        return [{"model": "M", "version": "V1", "kind": "FULL"}]

    def drop_registered_model(self, model, version=None, *, force=False):
        self.calls.append(("drop", model, version, force))
        dropped = force or not self.deployments
        return {"model": model, "version": version, "deployments": self.deployments, "dropped": dropped}


def run_cli(fake, *arguments):
    stdout, stderr = io.StringIO(), io.StringIO()
    code = cli.main(
        ["--base-url", "http://test.local", "--database", "DB", "--schema", "SCH", *arguments],
        client_factory=lambda _args: fake,
        stdout=stdout,
        stderr=stderr,
    )
    return code, stdout.getvalue(), stderr.getvalue()


def test_cli_register_wait_prints_success():
    fake = RegistryClient()
    code, out, _ = run_cli(
        fake, "model", "register", "--database", "DB", "--schema", "SCH",
        "--job", JOB_ID, "--checkpoint", "cp-1", "--model", "M", "--version", "V1", "--wait",
    )
    assert code == 0
    assert json.loads(out) == {"operation": OPERATION, "status": "SUCCEEDED"}
    assert fake.calls[0] == ("register", JOB_ID, "cp-1", {"model": "M", "version": "V1", "comment": None})


def test_cli_register_wait_exits_1_with_the_api_error():
    fake = RegistryClient(final="FAILED")
    code, out, _ = run_cli(fake, "model", "register", "--job", JOB_ID, "--checkpoint", "cp-1", "--wait")
    assert code == 1
    assert "517614" in json.loads(out)["error"]


def test_cli_register_wait_prints_the_operation_when_the_wait_fails():
    """A wait that can't start (here, a failed login) still shows the ID and how to resume."""
    fake = RegistryClient(wait_raises=RuntimeError("could not sign in"))
    code, out, err = run_cli(fake, "model", "register", "--job", JOB_ID, "--checkpoint", "cp-1", "--wait")
    assert code == 1
    assert json.loads(out) == {"operation": OPERATION, "status": "RUNNING"}
    assert "could not sign in" in err
    assert f"cortex-training model wait {OPERATION}" in err
    assert f"cortex-training model cancel {OPERATION}" in err


def test_cli_register_wait_passes_the_timeout():
    fake = RegistryClient()
    run_cli(fake, "model", "register", "--job", JOB_ID, "--checkpoint", "cp-1", "--wait", "--timeout", "60")
    run_cli(fake, "model", "wait", OPERATION)
    assert [c for c in fake.calls if c[0] == "wait"] == [("wait", OPERATION, 60.0), ("wait", OPERATION, None)]


def test_cli_register_wait_reports_a_lost_race_this_checkpoint_won():
    fake = RegistryClient(final="FAILED", error="092917: Version CP_1 already exists", registered="CP_1")
    code, out, _ = run_cli(fake, "model", "register", "--job", JOB_ID, "--checkpoint", "cp-1", "--wait")
    assert code == 0
    assert json.loads(out)["status"] == "ALREADY_REGISTERED"
    # Without --version the registration was making the server's default version.
    assert ("find", registry.default_model_name(JOB_ID), JOB_ID, "cp-1", "CP_CP1") in fake.calls  # cp-1 -> CP1 -> CP_CP1, as the server names it


@pytest.mark.parametrize(
    "error,registered,version",
    [
        ("092917: Version V1 already exists", None, "V1"),  # another checkpoint made it
        ("092917: Version CP_CP1 already exists", None, None),  # the default: another checkpoint made it
        ("517614: copied 5 of 6 checkpoint files", "V1", "V1"),  # not a race
    ],
)
def test_cli_register_wait_keeps_other_failures(error, registered, version):
    fake = RegistryClient(final="FAILED", error=error, registered=registered)
    version_args = ["--version", version] if version else []
    code, out, _ = run_cli(
        fake, "model", "register", "--job", JOB_ID, "--checkpoint", "cp-1", *version_args, "--wait"
    )
    assert code == 1 and json.loads(out)["status"] == "FAILED"


def test_cli_cancel_exits_1_unless_cancelled():
    fake = RegistryClient(cancelled="SUCCEEDED")
    code, out, _ = run_cli(fake, "model", "cancel", OPERATION)
    assert code == 1 and json.loads(out)["status"] == "SUCCEEDED"


def test_cli_wait_cancel_list():
    fake = RegistryClient()
    assert run_cli(fake, "model", "wait", OPERATION)[0] == 0
    code, out, _ = run_cli(fake, "model", "cancel", OPERATION)
    assert code == 0 and json.loads(out)["status"] == "CANCELLED"
    code, out, _ = run_cli(fake, "model", "list", "--job", JOB_ID, "--kind", "full")
    assert code == 0 and json.loads(out)["versions"][0]["kind"] == "FULL"
    assert ("list", JOB_ID, "FULL") in fake.calls


def test_cli_drop_is_held_back_without_force():
    fake = RegistryClient(deployments=[{"name": "SUPPORT_BOT", "status": "RUNNING"}])
    code, out, _ = run_cli(fake, "model", "drop", "DB.SCH.M/V1")
    assert code == 1 and json.loads(out)["dropped"] is False
    code, out, _ = run_cli(fake, "model", "drop", "DB.SCH.M/V1", "--force")
    assert code == 0 and json.loads(out)["dropped"] is True
    assert fake.calls[-1] == ("drop", "DB.SCH.M", "V1", True)


@pytest.mark.parametrize(
    "name,qualified",
    [("M", "DB.SCH.M"), ("S2.M", "DB.S2.M"), ("D2.S2.M", "D2.S2.M"), ('"my.m"', 'DB.SCH."my.m"')],
)
def test_model_names_are_fully_qualified(name, qualified):
    assert registry.qualify_model_name(name, "DB", "SCH") == qualified


def test_a_cancelled_statement_is_reported_as_cancelled():
    """A cancelled statement ends as FAILED_WITH_ERROR with error 000604."""
    instance = client()
    instance._open_experiment_artifact_connection = lambda: FakeConnection(
        ["FAILED_WITH_ERROR"], error="000604: SQL execution canceled"
    )
    assert instance.wait_for_registration(OPERATION)["status"] == "CANCELLED"


def test_list_quotes_a_mixed_case_model_in_the_spec_path():
    instance = client()
    instance._session, _ = sql_router(
        {
            "SHOW MODELS": sql_result(["name", "model_type"], [["My_Model", "CORTEX_TRAINING"]]),
            'SHOW VERSIONS IN MODEL DB.SCH."My_Model"': versions_result([["v1", "x", None, metadata()]]),
        }
    )
    connection = SpecConnection({"v1": FULL_SPEC_YAML})
    instance._open_experiment_artifact_connection = lambda: connection

    rows = instance.list_registered_versions()

    assert rows[0]["kind"] == "FULL"
    assert 'DB.SCH."My_Model"/versions/v1/' in connection.gets[0]


def test_list_keeps_going_when_one_spec_cannot_be_read():
    instance = client()
    instance._session, _ = sql_router(
        {
            "SHOW MODELS": sql_result(["name", "model_type"], [["M", "CORTEX_TRAINING"]]),
            "SHOW VERSIONS IN MODEL DB.SCH.M": versions_result([["V1", "x", None, metadata()], ["V2", "x", None, metadata()]]),
        }
    )
    connection = SpecConnection({"V2": FULL_SPEC_YAML})  # V1 has no spec: GET raises KeyError
    instance._open_experiment_artifact_connection = lambda: connection

    rows = instance.list_registered_versions()

    assert [(r["version"], r["kind"]) for r in rows] == [("V1", None), ("V2", "FULL")]
    assert "could not read model/model.yaml" in rows[0]["error"]
    assert "error" not in rows[1]


def test_a_missing_spec_is_reported_as_unreadable():
    """GET of a missing file copies nothing and raises nothing; that is not an empty spec."""
    instance = client()
    instance._session, _ = sql_router(
        {
            "SHOW MODELS": sql_result(["name", "model_type"], [["M", "CORTEX_TRAINING"]]),
            "SHOW VERSIONS IN MODEL DB.SCH.M": versions_result([["V1", "x", None, metadata()]]),
        }
    )
    connection = SpecConnection({"V1": None})  # the GET writes no file
    instance._open_experiment_artifact_connection = lambda: connection

    rows = instance.list_registered_versions(kind="LORA")

    assert [(r["version"], r["kind"]) for r in rows] == [("V1", None)]
    assert "has no model/model.yaml" in rows[0]["error"]


def test_a_kind_filter_keeps_a_version_whose_spec_cannot_be_read():
    instance = client()
    instance._session, _ = sql_router(
        {
            "SHOW MODELS": sql_result(["name", "model_type"], [["M", "CORTEX_TRAINING"]]),
            "SHOW VERSIONS IN MODEL DB.SCH.M": versions_result([["V1", "x", None, metadata()], ["V2", "x", None, metadata()]]),
        }
    )
    connection = SpecConnection({"V2": FULL_SPEC_YAML})  # V1 has no spec: GET raises KeyError
    instance._open_experiment_artifact_connection = lambda: connection

    rows = instance.list_registered_versions(kind="LORA")

    assert [(r["version"], r["kind"]) for r in rows] == [("V1", None)]
    assert "kind and base_model are unknown" in rows[0]["error"]


def test_the_spec_get_quotes_backslashes_and_the_local_folder():
    instance = client()
    connection = SpecConnection({"V1": FULL_SPEC_YAML})

    instance._model_version_spec(connection, "a\\b", "V1")

    statement = connection.gets[0]
    assert '"a\\\\b"' in statement  # the backslash is doubled inside the SQL string
    assert statement.endswith("/'") and " 'file://" in statement


@pytest.mark.parametrize(
    "checkpoint,version",
    [("cp_ep3", "CP_EP3"), ("ep3", "CP_EP3"), ("cp-1", "CP_CP1"), ("step-10", "CP_STEP10")],
)
def test_the_default_version_name_matches_the_servers(checkpoint, version):
    """Hyphens removed and upper-cased, then CP_ unless it is already there."""
    assert registry.default_version_name(checkpoint) == version


def test_sql_api_timestamps_become_iso_times():
    assert registry.readable_time("1795121757.934") == "2026-11-19T20:55:57.934+00:00"
    assert registry.readable_time("1795121757.934 1440") == "2026-11-19T20:55:57.934+00:00"
    assert registry.readable_time(None) is None


@pytest.mark.parametrize("name,quoted", [("my-db", '"my-db"'), ("MYDB", "MYDB"), ("mydb", "mydb"), ('"My DB"', '"My DB"')])
def test_name_parts_are_quoted_only_when_sql_needs_it(name, quoted):
    assert registry.sql_name_part(name) == quoted
