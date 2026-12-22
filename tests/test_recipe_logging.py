"""Tests for ``recipes.logging`` Snowpark session reuse, lifetime, and experiment naming."""

from __future__ import annotations

import contextlib
import sys
import types
from types import SimpleNamespace
from typing import Any

import pytest

from recipes.logging import SnowflakeExperimentLogger
from recipes.logging import _CompositeLogger
from recipes.logging import _parse_experiment_name
from recipes.logging import setup_logging


class FakeSnowparkSessionException(Exception):
    def __init__(self, message: str, *, error_code: str) -> None:
        super().__init__(f"({error_code}): {message}")
        self.message = message
        self.error_code = error_code


class FakeSnowparkSession:
    def __init__(
        self,
        registry: list[FakeSnowparkSession],
        *,
        name: str = "session",
        database: str | None = "DEFAULT_DB",
        schema: str | None = "PUBLIC",
    ) -> None:
        self._registry = registry
        self.name = name
        self.database = database
        self.schema = schema
        self.close_count = 0
        self._registry.append(self)

    @property
    def closed(self) -> bool:
        return self.close_count > 0

    def get_current_database(self) -> str | None:
        return self.database

    def get_current_schema(self) -> str | None:
        return self.schema

    def close(self) -> None:
        self.close_count += 1
        if self in self._registry:
            self._registry.remove(self)


class FakeMlLogger:
    def __init__(self, *, fail_close: Exception | None = None) -> None:
        self.metrics: list[tuple[dict[str, float], int]] = []
        self.close_count = 0
        self._fail_close = fail_close

    def log_metrics(self, metrics: dict[str, float], step: int = 0, **kwargs: Any) -> None:
        self.metrics.append((dict(metrics), step))

    def get_logger_url(self) -> str:
        return "https://example.invalid/run"

    def close(self) -> None:
        self.close_count += 1
        if self._fail_close is not None:
            raise self._fail_close


def _make_config(*, sf_tracking: bool = True) -> SimpleNamespace:
    return SimpleNamespace(
        log_path="/tmp/test-recipe-logging",
        wandb_project=None,
        wandb_name=None,
        sf_tracking=sf_tracking,
        lr=1e-4,
    )


@pytest.fixture
def fake_tracking_env(monkeypatch):
    """Install fake Snowpark, Snowflake ML ExperimentTracking, and ml_log modules."""
    active_sessions: list[FakeSnowparkSession] = []

    def get_active_session() -> FakeSnowparkSession:
        if len(active_sessions) == 1:
            return active_sessions[0]
        if len(active_sessions) > 1:
            raise FakeSnowparkSessionException(
                "More than one active session is detected.",
                error_code="1409",
            )
        raise FakeSnowparkSessionException(
            "No default Session is found.",
            error_code="1403",
        )

    class _FakeBuilder:
        def configs(self, _configs: dict[str, Any]) -> _FakeBuilder:
            return self

        def create(self) -> FakeSnowparkSession:
            return FakeSnowparkSession(active_sessions, name=f"builder-{len(active_sessions)}")

        def getOrCreate(self) -> FakeSnowparkSession:
            try:
                return get_active_session()
            except FakeSnowparkSessionException as exc:
                if exc.error_code == "1403":
                    return self.create()
                raise

    snowpark_mod = types.ModuleType("snowflake.snowpark")
    snowpark_mod.Session = types.SimpleNamespace(builder=_FakeBuilder())
    snowpark_context_mod = types.ModuleType("snowflake.snowpark.context")
    snowpark_context_mod.get_active_session = get_active_session
    snowpark_exceptions_mod = types.ModuleType("snowflake.snowpark.exceptions")
    snowpark_exceptions_mod.SnowparkSessionException = FakeSnowparkSessionException
    snowpark_mod.context = snowpark_context_mod
    snowpark_mod.exceptions = snowpark_exceptions_mod

    events: list[tuple[str, Any]] = []
    failures: dict[str, Exception] = {}

    class FakeExperimentTracking:
        """Mirrors snowflake.ml.experiment.ExperimentTracking's singleton semantics."""

        _instance: FakeExperimentTracking | None = None

        def __new__(cls, *args: Any, **kwargs: Any) -> FakeExperimentTracking:
            if cls._instance is None:
                cls._instance = super().__new__(cls)
            return cls._instance

        def __init__(
            self,
            session: FakeSnowparkSession,
            *,
            database_name: str | None = None,
            schema_name: str | None = None,
        ) -> None:
            events.append(("init", (session, database_name, schema_name)))
            if hasattr(self, "_initialized"):
                return
            resolved_db = database_name or session.get_current_database()
            if not resolved_db:
                raise ValueError("You need to provide a database to use experiment tracking.")
            self._session = session
            self._database_name = resolved_db
            self._schema_name = schema_name or session.get_current_schema() or "PUBLIC"
            self._experiment: str | None = None
            self._run: str | None = None
            self._initialized = True

        def _require_open(self) -> None:
            if self._session.closed:
                raise FakeSnowparkSessionException(
                    "Cannot perform this operation because the session has been closed.",
                    error_code="1404",
                )

        def set_experiment(
            self,
            experiment_name: str,
            database_name: str | None = None,
            schema_name: str | None = None,
        ) -> None:
            self._require_open()
            if "set_experiment" in failures:
                raise failures["set_experiment"]
            if database_name is not None:
                self._database_name = database_name
                self._schema_name = schema_name or "PUBLIC"
            elif schema_name is not None:
                self._schema_name = schema_name
            self._experiment = experiment_name
            events.append(("set_experiment", (experiment_name, database_name, schema_name)))

        def start_run(self, run_name: str) -> None:
            self._require_open()
            if "start_run" in failures:
                raise failures["start_run"]
            self._run = run_name
            events.append(("start_run", run_name))

        def log_params(self, params: dict[str, Any]) -> None:
            self._require_open()
            if "log_params" in failures:
                raise failures["log_params"]
            events.append(("log_params", dict(params)))

        def log_metrics(self, metrics: dict[str, float], step: int = 0) -> None:
            self._require_open()
            events.append(("log_metrics", (dict(metrics), step)))

    ml_exp_mod = types.ModuleType("snowflake.ml.experiment")
    ml_exp_mod.ExperimentTracking = FakeExperimentTracking

    created_ml_loggers: list[FakeMlLogger] = []
    next_ml_logger_close_error: list[Exception | None] = [None]

    def fake_ml_setup_logging(**_kwargs: Any) -> FakeMlLogger:
        lg = FakeMlLogger(fail_close=next_ml_logger_close_error[0])
        created_ml_loggers.append(lg)
        return lg

    tinker_mod = types.ModuleType("tinker_cookbook")
    tinker_utils_mod = types.ModuleType("tinker_cookbook.utils")
    ml_log_mod = types.ModuleType("tinker_cookbook.utils.ml_log")
    ml_log_mod.setup_logging = fake_ml_setup_logging
    tinker_utils_mod.ml_log = ml_log_mod
    tinker_mod.utils = tinker_utils_mod

    monkeypatch.setitem(sys.modules, "snowflake.snowpark", snowpark_mod)
    monkeypatch.setitem(sys.modules, "snowflake.snowpark.context", snowpark_context_mod)
    monkeypatch.setitem(sys.modules, "snowflake.snowpark.exceptions", snowpark_exceptions_mod)
    monkeypatch.setitem(sys.modules, "snowflake.ml.experiment", ml_exp_mod)
    monkeypatch.setitem(sys.modules, "tinker_cookbook", tinker_mod)
    monkeypatch.setitem(sys.modules, "tinker_cookbook.utils", tinker_utils_mod)
    monkeypatch.setitem(sys.modules, "tinker_cookbook.utils.ml_log", ml_log_mod)

    return SimpleNamespace(
        active_sessions=active_sessions,
        Session=snowpark_mod.Session,
        SnowparkSessionException=FakeSnowparkSessionException,
        ExperimentTracking=FakeExperimentTracking,
        events=events,
        failures=failures,
        ml_loggers=created_ml_loggers,
        set_ml_close_error=lambda err: next_ml_logger_close_error.__setitem__(0, err),
    )


class FakeClient:
    def __init__(
        self,
        active_sessions: list[FakeSnowparkSession],
        *,
        experiment_name: str = "JOB_DB.JOB_SCHEMA.JOB_EXP",
        run_name: str = "RUN_123",
    ) -> None:
        self._active_sessions = active_sessions
        self.experiment_name = experiment_name
        self.run_name = run_name
        self.created_sessions: list[FakeSnowparkSession] = []

    def get_experiment_run(self, job_id: str) -> dict[str, str]:
        return {
            "experiment_name": self.experiment_name,
            "experiment_run_name": f"{self.run_name}_{job_id}",
        }

    def create_snowpark_session(self) -> FakeSnowparkSession:
        session = FakeSnowparkSession(
            self._active_sessions,
            name=f"client-{len(self.created_sessions)}",
            database="CLIENT_DB",
            schema="CLIENT_SCHEMA",
        )
        self.created_sessions.append(session)
        return session


# ── Identifier parsing ──────────────────────────────────────────────────────


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("DB.SCHEMA.EXP", ("DB", "SCHEMA", "EXP")),
        ("  DB . SCHEMA . EXP  ", ("DB", "SCHEMA", "EXP")),
        ("SCHEMA.EXP", (None, "SCHEMA", "EXP")),
        ("EXP", (None, None, "EXP")),
        ('"my.db"."my.schema"."exp.v1"', ('"my.db"', '"my.schema"', '"exp.v1"')),
        ('"my""db".PUBLIC."exp""."', ('"my""db"', "PUBLIC", '"exp""."')),
        ('"a""".b', (None, '"a"""', "b")),
    ],
)
def test_parse_experiment_name(raw, expected):
    assert _parse_experiment_name(raw) == expected


@pytest.mark.parametrize(
    "raw",
    [
        "",
        "   ",
        ".EXP",
        "DB.",
        "DB..EXP",
        "A.B.C.D",
        '"unterminated.EXP',
        '""',
        '"a"b.EXP',
        'DB.SCHEMA."bad"quote',
    ],
)
def test_parse_experiment_name_rejects_malformed_names(raw):
    with pytest.raises(ValueError):
        _parse_experiment_name(raw)


# ── Session reuse, injection, and lifetime ──────────────────────────────────


def test_reuses_active_snowpark_session_without_triggering_1409(fake_tracking_env):
    existing = FakeSnowparkSession(
        fake_tracking_env.active_sessions,
        name="notebook",
        database="NOTEBOOK_DB",
        schema="NOTEBOOK_SCHEMA",
    )
    client = FakeClient(fake_tracking_env.active_sessions)

    lg = setup_logging(_make_config(), client=client, job_id="j1")

    assert client.created_sessions == []
    assert fake_tracking_env.active_sessions == [existing]
    # Later calls to getOrCreate() still see a single active session (no 1409).
    assert fake_tracking_env.Session.builder.getOrCreate() is existing

    exp = fake_tracking_env.ExperimentTracking._instance
    assert exp._session is existing
    assert (exp._database_name, exp._schema_name, exp._experiment, exp._run) == (
        "JOB_DB",
        "JOB_SCHEMA",
        "JOB_EXP",
        "RUN_123_j1",
    )

    lg.log_metrics({"loss": 0.5}, step=1)
    assert fake_tracking_env.ml_loggers[0].metrics == [({"loss": 0.5}, 1)]
    assert ("log_metrics", ({"loss": 0.5}, 1)) in fake_tracking_env.events

    lg.close()
    assert fake_tracking_env.ml_loggers[0].close_count == 1
    assert existing.close_count == 0
    assert fake_tracking_env.Session.builder.getOrCreate() is existing


def test_injected_session_wins_even_with_multiple_active_sessions(fake_tracking_env):
    FakeSnowparkSession(fake_tracking_env.active_sessions, name="s1")
    FakeSnowparkSession(fake_tracking_env.active_sessions, name="s2")
    injected = FakeSnowparkSession(fake_tracking_env.active_sessions, name="explicit")
    client = FakeClient(fake_tracking_env.active_sessions)

    lg = setup_logging(_make_config(), client=client, job_id="j1", session=injected)

    assert client.created_sessions == []
    assert fake_tracking_env.ExperimentTracking._instance._session is injected

    lg.close()
    assert injected.close_count == 0
    assert len(fake_tracking_env.active_sessions) == 3


def test_creates_session_when_none_is_active_and_closes_it_on_close(fake_tracking_env):
    client = FakeClient(fake_tracking_env.active_sessions)

    lg = setup_logging(_make_config(), client=client, job_id="j1")

    assert len(client.created_sessions) == 1
    owned = client.created_sessions[0]
    assert fake_tracking_env.active_sessions == [owned]
    assert fake_tracking_env.Session.builder.getOrCreate() is owned

    lg.close()
    assert owned.close_count == 1
    assert fake_tracking_env.active_sessions == []

    # Repeated close is idempotent.
    lg.close()
    assert owned.close_count == 1


def test_sequential_runs_with_owned_sessions_do_not_hit_a_closed_singleton(fake_tracking_env):
    client = FakeClient(fake_tracking_env.active_sessions)

    first = setup_logging(_make_config(), client=client, job_id="j1")
    first.log_metrics({"loss": 1.0}, step=0)
    first.close()

    assert client.created_sessions[0].closed is True
    assert fake_tracking_env.active_sessions == []

    second = setup_logging(_make_config(), client=client, job_id="j2")
    second.log_metrics({"loss": 0.5}, step=1)
    assert fake_tracking_env.ExperimentTracking._instance._session is client.created_sessions[1]
    second.close()

    assert client.created_sessions[1].closed is True
    assert fake_tracking_env.active_sessions == []


def test_existing_experiment_tracking_singleton_switches_to_jobs_database_and_schema(fake_tracking_env):
    existing = FakeSnowparkSession(
        fake_tracking_env.active_sessions,
        name="notebook",
        database="OTHER_DB",
        schema="OTHER_SCHEMA",
    )
    singleton = fake_tracking_env.ExperimentTracking(
        session=existing,
        database_name="OTHER_DB",
        schema_name="OTHER_SCHEMA",
    )
    singleton.set_experiment("NOTEBOOK_EXP")

    client = FakeClient(
        fake_tracking_env.active_sessions,
        experiment_name='"job.db"."job.schema"."exp.v1"',
        run_name="RUN_Q",
    )

    lg = setup_logging(_make_config(), client=client, job_id="j1")

    assert client.created_sessions == []
    assert fake_tracking_env.active_sessions == [existing]
    assert (singleton._database_name, singleton._schema_name, singleton._experiment, singleton._run) == (
        '"job.db"',
        '"job.schema"',
        '"exp.v1"',
        "RUN_Q_j1",
    )
    lg.close()
    assert existing.close_count == 0


def test_reused_session_without_current_database_uses_experiment_location(fake_tracking_env):
    existing = FakeSnowparkSession(
        fake_tracking_env.active_sessions,
        name="no-db",
        database=None,
        schema=None,
    )
    client = FakeClient(fake_tracking_env.active_sessions)

    lg = setup_logging(_make_config(), client=client, job_id="j1")

    exp = fake_tracking_env.ExperimentTracking._instance
    assert exp._session is existing
    assert (exp._database_name, exp._schema_name, exp._experiment) == ("JOB_DB", "JOB_SCHEMA", "JOB_EXP")
    lg.close()
    assert existing.close_count == 0


def test_multiple_active_sessions_raises_1409_without_creating_another(fake_tracking_env):
    FakeSnowparkSession(fake_tracking_env.active_sessions, name="s1")
    FakeSnowparkSession(fake_tracking_env.active_sessions, name="s2")
    client = FakeClient(fake_tracking_env.active_sessions)

    with pytest.raises(fake_tracking_env.SnowparkSessionException) as exc_info:
        setup_logging(_make_config(), client=client, job_id="j1")

    assert exc_info.value.error_code == "1409"
    assert client.created_sessions == []
    assert len(fake_tracking_env.active_sessions) == 2
    assert fake_tracking_env.ml_loggers[0].close_count == 1


@pytest.mark.parametrize("stage", ["set_experiment", "start_run", "log_params"])
def test_setup_failure_closes_owned_session_and_leaves_no_leak(fake_tracking_env, stage):
    fake_tracking_env.failures[stage] = RuntimeError(f"{stage} failed")
    client = FakeClient(fake_tracking_env.active_sessions)

    with pytest.raises(RuntimeError, match=f"{stage} failed"):
        setup_logging(_make_config(), client=client, job_id="j1")

    assert len(client.created_sessions) == 1
    assert client.created_sessions[0].close_count == 1
    assert fake_tracking_env.active_sessions == []
    assert fake_tracking_env.ExperimentTracking._instance is None
    assert fake_tracking_env.ml_loggers[0].close_count == 1


@pytest.mark.parametrize("stage", ["set_experiment", "start_run", "log_params"])
def test_setup_failure_keeps_reused_active_session_open(fake_tracking_env, stage):
    existing = FakeSnowparkSession(fake_tracking_env.active_sessions, name="notebook")
    fake_tracking_env.failures[stage] = RuntimeError(f"{stage} failed")
    client = FakeClient(fake_tracking_env.active_sessions)

    with pytest.raises(RuntimeError, match=f"{stage} failed"):
        setup_logging(_make_config(), client=client, job_id="j1")

    assert client.created_sessions == []
    assert existing.close_count == 0
    assert fake_tracking_env.active_sessions == [existing]
    assert fake_tracking_env.ml_loggers[0].close_count == 1


def test_malformed_experiment_name_fails_without_creating_a_session(fake_tracking_env):
    client = FakeClient(fake_tracking_env.active_sessions, experiment_name="A.B.C.D")

    with pytest.raises(ValueError, match="invalid experiment_name"):
        setup_logging(_make_config(), client=client, job_id="j1")

    assert client.created_sessions == []
    assert fake_tracking_env.active_sessions == []
    assert fake_tracking_env.ml_loggers[0].close_count == 1


def test_composite_close_still_closes_owned_session_when_ml_logger_close_fails(fake_tracking_env):
    fake_tracking_env.set_ml_close_error(RuntimeError("wandb flush failed"))
    client = FakeClient(fake_tracking_env.active_sessions)

    lg = setup_logging(_make_config(), client=client, job_id="j1")
    with pytest.raises(RuntimeError, match="wandb flush failed"):
        lg.close()

    assert client.created_sessions[0].close_count == 1
    assert fake_tracking_env.active_sessions == []


@pytest.mark.parametrize(
    ("sf_tracking", "pass_client", "job_id"),
    [
        (False, True, "j1"),
        (True, False, "j1"),
        (True, True, None),
    ],
)
def test_sf_tracking_off_or_incomplete_returns_ml_logger_only(
    fake_tracking_env, sf_tracking, pass_client, job_id
):
    client = FakeClient(fake_tracking_env.active_sessions) if pass_client else None
    with setup_logging(_make_config(sf_tracking=sf_tracking), client=client, job_id=job_id) as lg:
        assert isinstance(lg, _CompositeLogger)
        assert lg.get_logger_url() == "https://example.invalid/run"
        lg.log_metrics({"loss": 0.25}, step=0)

    assert fake_tracking_env.ml_loggers[0].metrics == [({"loss": 0.25}, 0)]
    assert fake_tracking_env.ml_loggers[0].close_count == 1
    assert fake_tracking_env.active_sessions == []
    assert fake_tracking_env.events == []


def test_snowflake_experiment_logger_context_manager_respects_ownership(fake_tracking_env):
    owned = FakeSnowparkSession(fake_tracking_env.active_sessions, name="owned")
    with SnowflakeExperimentLogger(owned, "DB.SCHEMA.EXP", "RUN_1", owns_session=True) as lg:
        lg.log_metrics({"acc": 0.9}, step=2)
    assert owned.close_count == 1
    assert fake_tracking_env.active_sessions == []

    borrowed = FakeSnowparkSession(fake_tracking_env.active_sessions, name="borrowed")
    with SnowflakeExperimentLogger(borrowed, "DB.SCHEMA.EXP", "RUN_2") as lg:
        lg.log_metrics({"acc": 0.95}, step=3)
    assert borrowed.close_count == 0
    assert fake_tracking_env.active_sessions == [borrowed]


def test_setup_logging_context_manager_cleans_up_owned_session_on_training_error(fake_tracking_env):
    client = FakeClient(fake_tracking_env.active_sessions)

    with pytest.raises(RuntimeError, match="step boom"):
        with setup_logging(_make_config(), client=client, job_id="j1") as lg:
            assert isinstance(lg, _CompositeLogger)
            raise RuntimeError("step boom")

    assert client.created_sessions[0].close_count == 1
    assert fake_tracking_env.ml_loggers[0].close_count == 1
    assert fake_tracking_env.active_sessions == []


@pytest.mark.parametrize(
    ("experiment_name", "expected_set_experiment"),
    [
        ("BARE_EXP", ("BARE_EXP", None, None)),
        ("JOB_SCHEMA.SCOPED_EXP", ("SCOPED_EXP", None, "JOB_SCHEMA")),
        ("JOB_DB.JOB_SCHEMA.FULL_EXP", ("FULL_EXP", "JOB_DB", "JOB_SCHEMA")),
    ],
)
def test_set_experiment_receives_parsed_location_parts(
    fake_tracking_env, experiment_name, expected_set_experiment
):
    existing = FakeSnowparkSession(
        fake_tracking_env.active_sessions,
        name="notebook",
        database="SESSION_DB",
        schema="SESSION_SCHEMA",
    )
    client = FakeClient(fake_tracking_env.active_sessions, experiment_name=experiment_name)

    with setup_logging(_make_config(), client=client, job_id="j1"):
        assert ("set_experiment", expected_set_experiment) in fake_tracking_env.events
    assert existing.close_count == 0


def test_missing_experiment_run_name_fails_without_creating_a_session(fake_tracking_env):
    client = FakeClient(fake_tracking_env.active_sessions)
    client.get_experiment_run = lambda _job_id: {"experiment_name": "JOB_DB.JOB_SCHEMA.EXP"}

    with pytest.raises(KeyError, match="experiment_run_name"):
        setup_logging(_make_config(), client=client, job_id="j1")

    assert client.created_sessions == []
    assert fake_tracking_env.active_sessions == []
    assert fake_tracking_env.ml_loggers[0].close_count == 1


def test_sft_runner_closes_logger_when_training_loop_raises(monkeypatch, tmp_path):
    from recipes.sft_quickstart import runner

    closed: list[bool] = []
    class _FakeLogger:
        def __enter__(self):
            return self

        def __exit__(self, *_exc):
            self.close()

        def log_metrics(self, *args, **kwargs):
            pass

        def close(self):
            closed.append(True)

    fake_logger = _FakeLogger()

    @contextlib.contextmanager
    def fake_running_job(client, body, job_id=None):
        yield "job-1"

    class _FakeDataset:
        def __init__(self, n: int) -> None:
            self._n = n

        def __len__(self) -> int:
            return self._n

        def select(self, indices):
            return list(indices)

    class _FailingTask:
        name = "failing"

        def load_dataset(self, *, n_train: int):
            return _FakeDataset(n_train)

        def build_sequence(self, row, renderer, *, max_seq_len: int):
            raise RuntimeError("training failed")

        def sample_prompt(self):
            return None

    monkeypatch.setattr(
        runner,
        "job_body",
        lambda config: {
            "sub_job_configs": [
                {
                    "job_type": "training",
                    "model_name": "Qwen/Qwen3-8B",
                    "training_config": {
                        "train_batch_size": 1,
                        "max_seq_len": 128,
                        "optimizer": {"lr": 1e-4},
                    },
                }
            ]
        },
    )
    monkeypatch.setattr(
        runner,
        "build_renderer",
        lambda *args, **kwargs: (SimpleNamespace(pad_token_id=0, eos_token_id=0), None, "fake"),
    )
    monkeypatch.setattr(runner, "make_client", lambda *args, **kwargs: object())
    monkeypatch.setattr(runner, "running_job", fake_running_job)
    monkeypatch.setattr(runner, "setup_logging", lambda *args, **kwargs: fake_logger)

    config = SimpleNamespace(
        config=None,
        connection=None,
        job_id=None,
        model="Qwen/Qwen3-8B",
        context="standard",
        hardware="h200",
        lora=True,
        job_config=None,
        lr=None,
        train_batch_size=None,
        max_seq_len=None,
        pad_to_max_length=False,
        max_steps=1,
        debug_image_tag=None,
        enable_thinking=False,
        renderer_name=None,
        log_path=str(tmp_path),
        wandb_project=None,
        wandb_name=None,
        sf_tracking=True,
    )

    with pytest.raises(RuntimeError, match="training failed"):
        runner.train(config, _FailingTask())

    assert closed == [True]

