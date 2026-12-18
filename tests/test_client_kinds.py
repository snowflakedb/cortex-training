"""Every way a client opens its own Snowflake login works for both kinds of client.

A client signs in with a Snowflake connection profile or with a PAT. A few calls
open a separate Snowflake login on top of the REST calls: Snowpark sessions
(experiment tracking), experiment artifact connections (artifact and checkpoint
downloads), and SQL statements. Each must work for both kinds, and keep working
on a client made with ``for_job()``, so a PAT-only path fails here rather than
for a user. No account is contacted.
"""

from __future__ import annotations

import sys
import types

import pytest

import cortex_training.client.core as core
from cortex_training import _database_setup
from cortex_training.client import CortexTrainingClient
from cortex_training.client.auth import SnowflakeProfileAuth
from tests.test_database_setup import FakeResponse
from tests.test_database_setup import rows
from tests.test_snowflake_auth import FakeConnection
from tests.test_snowflake_auth import FakeCursor

JOB = {"database_name": "JOB_DB", "schema_name": "JOB_SCHEMA"}


class FakeSnowparkSession:
    def __init__(self, configs: dict) -> None:
        self.configs = configs
        self.used: list[tuple[str, str]] = []
        self.closed = False

    def use_database(self, name: str) -> None:
        self.used.append(("database", name))

    def use_schema(self, name: str) -> None:
        self.used.append(("schema", name))

    def close(self) -> None:
        self.closed = True
        connection = self.configs.get("connection")
        if connection is not None:
            connection.close()


class FakeSnowparkBuilder:
    def __init__(self) -> None:
        self.created: list[FakeSnowparkSession] = []

    def configs(self, configs: dict) -> FakeSnowparkBuilder:
        self._configs = configs
        return self

    def create(self) -> FakeSnowparkSession:
        session = FakeSnowparkSession(self._configs)
        self.created.append(session)
        return session


@pytest.fixture(autouse=True)
def fake_snowpark(monkeypatch):
    """`snowflake.snowpark` without Snowpark installed."""
    module = types.ModuleType("snowflake.snowpark")
    module.Session = types.SimpleNamespace(builder=FakeSnowparkBuilder())
    monkeypatch.setitem(sys.modules, "snowflake.snowpark", module)
    monkeypatch.setenv("CORTEX_TRAINING_DISABLE_TELEMETRY", "1")


def profile_client(monkeypatch) -> CortexTrainingClient:
    """A profile client whose Connector logins return fake connections."""

    def connect(**_kwargs):
        return FakeConnection(cursor=FakeCursor(columns=("NAME",), rows=[("MY_DB",)]))

    monkeypatch.setattr(core, "SnowflakeProfileAuth", lambda name: SnowflakeProfileAuth(name, connect_factory=connect))
    return CortexTrainingClient._from_profile("training-profile", database="MY_DB", schema="PUBLIC")


def pat_client(monkeypatch) -> CortexTrainingClient:
    """A PAT client whose SQL API and Connector logins are fake."""
    client = CortexTrainingClient._from_pat(
        host="acme-main.snowflakecomputing.com", pat="tok", database="MY_DB", schema="PUBLIC"
    )
    client._query_sql_row = lambda statement: ("ME", "TRAINER")
    client._send = lambda method, url, **kwargs: FakeResponse(rows("MY_DB"))
    import snowflake.connector

    monkeypatch.setattr(snowflake.connector, "connect", lambda **_kwargs: FakeConnection())
    return client


@pytest.fixture(params=["profile", "pat"])
def client(request, monkeypatch) -> CortexTrainingClient:
    built = profile_client(monkeypatch) if request.param == "profile" else pat_client(monkeypatch)
    built.kind = request.param
    yield built
    built.close()


@pytest.fixture(params=["client", "for_job"])
def each_client(request, client) -> CortexTrainingClient:
    """The client itself, and one made from it with ``for_job()``."""
    if request.param == "client":
        return client
    job_client = client.for_job(JOB)
    job_client.kind = client.kind
    if client.kind == "pat":  # the borrowed fakes are per instance
        job_client._query_sql_row = client._query_sql_row
        job_client._send = client._send
    return job_client


def test_a_snowpark_session_opens_for_each_kind(each_client):
    session = each_client.create_snowpark_session()
    if each_client.kind == "profile":
        # The profile's own connection, moved to this client's database and schema.
        assert isinstance(session.configs["connection"], FakeConnection)
        assert session.used == [("database", each_client.database), ("schema", each_client.schema)]
    else:
        assert session.configs["authenticator"] == "PROGRAMMATIC_ACCESS_TOKEN"
        assert (session.configs["database"], session.configs["schema"]) == (each_client.database, each_client.schema)


def test_an_experiment_artifact_connection_opens_for_each_kind(each_client):
    assert isinstance(each_client._open_experiment_artifact_connection(), FakeConnection)


def test_a_sql_statement_runs_for_each_kind(each_client):
    assert _database_setup.run_statement(each_client, "SHOW DATABASES LIKE 'MY_DB'") == [{"name": "MY_DB"}]


def test_a_base_url_client_gets_a_clear_snowpark_error():
    client = CortexTrainingClient(base_url="http://localhost:8000", database="MY_DB", schema="PUBLIC")
    with pytest.raises(RuntimeError, match="connection profile .* or a PAT, not a direct base_url"):
        client.create_snowpark_session()


def test_a_failed_snowpark_setup_closes_the_session_and_profile_connection(monkeypatch):
    client = profile_client(monkeypatch)
    opened = []

    def factory():
        opened.append(FakeConnection())
        return opened[-1]

    client._artifact_connection_factory = factory
    monkeypatch.setattr(FakeSnowparkSession, "use_database", lambda self, name: (_ for _ in ()).throw(ValueError("no")))
    with pytest.raises(ValueError):
        client.create_snowpark_session()
    from snowflake.snowpark import Session

    assert Session.builder.created[0].closed is True
    assert opened[0].close_count == 1


def test_a_failed_snowpark_create_closes_the_profile_connection(monkeypatch):
    client = profile_client(monkeypatch)
    opened = []

    def factory():
        opened.append(FakeConnection())
        return opened[-1]

    client._artifact_connection_factory = factory
    monkeypatch.setattr(FakeSnowparkBuilder, "create", lambda self: (_ for _ in ()).throw(ValueError("boom")))
    with pytest.raises(ValueError, match="boom"):
        client.create_snowpark_session()
    assert opened[0].close_count == 1


def test_a_profile_session_keeps_the_profiles_schema_when_the_client_names_none(monkeypatch):
    client = profile_client(monkeypatch)
    client.schema = ""
    assert client.create_snowpark_session().used == [("database", "MY_DB")]
