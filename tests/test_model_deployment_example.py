from __future__ import annotations

import json
from pathlib import Path

import pytest

from cortex_training.connection import ResolvedConnection
from cortex_training.model_deployment import ModelDeploymentSpec
from recipes.model_deployment import streaming

REPO_ROOT = Path(__file__).resolve().parents[1]
EXAMPLE_DIR = REPO_ROOT / "recipes/model_deployment"
DEPLOYMENT_ID = "sf-ct-00000000-0000-4000-8000-000000000000"
PAT_AUTH = streaming.pat_headers("PAT")
SESSION_AUTH = {"Authorization": 'Snowflake Token="SESSION-1"'}
BASE_URL = "https://ACCOUNT.snowflakecomputing.com/api/v2/databases/DB/schemas/PUBLIC/cortex-training/inference/v1"
GATEWAY_URL = "https://ACCOUNT.snowflakecomputing.com/api/v2/aigateways/snowflake/v1"


def sse(*chunks: dict, done: bool = True) -> list[str]:
    lines = [": keep-alive", ""]
    for chunk in chunks:
        lines += [f"data: {json.dumps(chunk)}", ""]
    if done:
        lines.append("data: [DONE]")
    return lines


def delta(text: str | None, finish_reason: str | None = None) -> dict:
    return {
        "object": "chat.completion.chunk",
        "choices": [{"index": 0, "delta": {"content": text} if text is not None else {}, "finish_reason": finish_reason}],
    }


class FakeResponse:
    def __init__(self, status_code=200, lines=(), body=None, text=""):
        self.status_code = status_code
        self.ok = status_code < 400
        self._lines = list(lines)
        self._body = body
        self.text = text

    def iter_lines(self, decode_unicode=False):
        return iter(self._lines)

    def json(self):
        return self._body

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


class FakeSession:
    """Answers each post with the next response (the last one repeats)."""

    def __init__(self, *responses):
        self.responses = list(responses)
        self.calls = []

    def post(self, url, **kwargs):
        self.calls.append((url, kwargs))
        return self.responses[min(len(self.calls), len(self.responses)) - 1]


@pytest.mark.parametrize("name", sorted(p.name for p in (EXAMPLE_DIR / "configs").glob("*.json")))
def test_shipped_specs_are_valid(name):
    spec = json.loads((EXAMPLE_DIR / "configs" / name).read_text())
    assert ModelDeploymentSpec.from_dict(spec).to_public_spec() == spec


def test_iter_sse_chunks_skips_comments_and_stops_at_done():
    lines = sse(delta("a"), delta("b")) + [f"data: {json.dumps(delta('after'))}"]
    texts = [streaming.chunk_text(chunk) for chunk in streaming.iter_sse_chunks(lines)]
    assert texts == ["a", "b"]


def test_iter_sse_chunks_decodes_bytes():
    lines = [line.encode() for line in sse(delta("x"))]
    assert [streaming.chunk_text(c) for c in streaming.iter_sse_chunks(lines)] == ["x"]


@pytest.mark.parametrize(
    ("lines", "message"),
    [
        (sse(delta("a"), {"error": {"message": "engine died"}}), "returned an error: engine died"),
        (sse(delta("a"), done=False) + ['data: {"choices": [', ""], "not JSON"),
        (sse(delta("a"), delta("b"), done=False), "ended without \\[DONE\\]"),
    ],
    ids=["error-chunk", "malformed-chunk", "truncated"],
)
def test_iter_sse_chunks_raises_on_failures_after_the_200(lines, message):
    with pytest.raises(streaming.DeploymentCallError, match=message):
        list(streaming.iter_sse_chunks(lines))


def test_stream_chat_does_not_report_a_truncated_stream_as_a_reply():
    session = FakeSession(FakeResponse(lines=sse(delta("partial"), done=False)))
    seen = []
    with pytest.raises(streaming.DeploymentCallError, match="without"):
        streaming.stream_chat(
            BASE_URL,
            PAT_AUTH,
            model=DEPLOYMENT_ID,
            messages=streaming.chat_messages("Hi"),
            max_completion_tokens=16,
            temperature=0.0,
            on_delta=seen.append,
            session=session,
        )
    assert seen == ["partial"]


def test_complete_chat_raises_on_an_error_body():
    session = FakeSession(FakeResponse(body={"error": {"message": "overloaded"}}))
    with pytest.raises(streaming.DeploymentCallError, match="overloaded"):
        streaming.complete_chat(
            BASE_URL,
            PAT_AUTH,
            model=DEPLOYMENT_ID,
            messages=streaming.chat_messages("Hi"),
            max_completion_tokens=16,
            temperature=0.0,
            session=session,
        )


def test_chunk_text_handles_empty_choices_and_role_only_delta():
    assert streaming.chunk_text({"choices": []}) == ""
    assert streaming.chunk_text({"choices": [{"delta": {"role": "assistant"}}]}) == ""


def test_stream_chat_sends_stream_request_and_collects_deltas():
    usage = {"prompt_tokens": 5, "completion_tokens": 2}
    session = FakeSession(
        FakeResponse(
            lines=sse(delta(None), delta("Hel"), delta("lo", "stop"), {"choices": [], "usage": usage})
        )
    )
    seen = []

    result = streaming.stream_chat(
        BASE_URL + "/",
        PAT_AUTH,
        model=DEPLOYMENT_ID,
        messages=streaming.chat_messages("Hi", system="Be brief."),
        max_completion_tokens=16,
        temperature=0.0,
        on_delta=seen.append,
        session=session,
    )

    assert seen == ["Hel", "lo"]
    assert result.text == "Hello"
    assert result.chunks == 4
    assert result.finish_reason == "stop"
    assert result.usage == usage
    assert result.time_to_first_token is not None
    url, kwargs = session.calls[0]
    assert url == f"{BASE_URL}/chat/completions"
    assert kwargs["stream"] is True
    assert kwargs["json"] == {
        "model": DEPLOYMENT_ID,
        "messages": [
            {"role": "system", "content": "Be brief."},
            {"role": "user", "content": "Hi"},
        ],
        "max_completion_tokens": 16,
        "temperature": 0.0,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    assert kwargs["headers"]["Authorization"] == "Bearer PAT"
    assert kwargs["headers"]["X-Snowflake-Authorization-Token-Type"] == "PROGRAMMATIC_ACCESS_TOKEN"
    assert kwargs["headers"]["Accept"] == "text/event-stream"


def test_complete_chat_reads_message_content():
    body = {"choices": [{"message": {"content": "Hello"}, "finish_reason": "stop"}]}
    session = FakeSession(FakeResponse(body=body))

    result = streaming.complete_chat(
        BASE_URL,
        PAT_AUTH,
        model=DEPLOYMENT_ID,
        messages=streaming.chat_messages("Hi"),
        max_completion_tokens=16,
        temperature=0.0,
        session=session,
    )

    assert result.text == "Hello"
    assert result.time_to_first_token is None
    sent = session.calls[0][1]["json"]
    assert "stream" not in sent and "max_tokens" not in sent
    assert sent["max_completion_tokens"] == 16


@pytest.mark.parametrize(
    ("status", "message"),
    [
        (403, "may not be served here"),
        (404, "unknown, not visible to you, failed, or was dropped"),
        (405, "inference routes may not be enabled"),
        (503, "not READY yet, or is temporarily unavailable"),
        (400, "HTTP 400: bad request"),
    ],
)
def test_http_errors_raise_with_status(status, message):
    session = FakeSession(FakeResponse(status_code=status, text="bad request"))
    with pytest.raises(streaming.DeploymentCallError, match=message):
        streaming.stream_chat(
            BASE_URL,
            PAT_AUTH,
            model=DEPLOYMENT_ID,
            messages=streaming.chat_messages("Hi"),
            max_completion_tokens=16,
            temperature=0.0,
            session=session,
        )


class FakeClient:
    base_url = "https://ACCOUNT.snowflakecomputing.com"
    model_deployment_base_url = BASE_URL

    def __init__(self, wait_error=None, drop_error=None, deployment_class="EVALUATION"):
        self.wait_error = wait_error
        self.drop_error = drop_error
        self.deployment_class = deployment_class
        self.created = []
        self.waited = False
        self.dropped = []

    def create_model_deployment(self, spec):
        self.created.append(spec)
        if spec["deployment"]["class"] == "PRODUCTION":
            return {"deployment": DEPLOYMENT_ID, "status": "PENDING", "model": "DB.PUBLIC.SUPPORT_BOT"}
        return {"deployment": DEPLOYMENT_ID, "status": "PENDING"}

    def get_model_deployment(self, deployment_id):
        found = {"deployment": deployment_id, "status": "INITIALIZING", "deployment_class": self.deployment_class}
        if self.deployment_class == "PRODUCTION":
            found["model"] = "DB.PUBLIC.SUPPORT_BOT"
        return found

    def wait_for_model_deployment(self, deployment_id):
        self.waited = True
        if self.wait_error:
            raise self.wait_error
        if self.deployment_class == "PRODUCTION":
            return {"deployment": deployment_id, "status": "READY", "deployment_class": "PRODUCTION",
                    "model": "DB.PUBLIC.SUPPORT_BOT"}
        return {"deployment": deployment_id, "status": "READY", "deployment_class": "EVALUATION", "base_url": BASE_URL}

    def drop_model_deployment(self, deployment_id):
        self.dropped.append(deployment_id)
        if self.drop_error:
            raise self.drop_error
        return {"deployment": deployment_id, "dropped": True}


@pytest.fixture
def deploy(monkeypatch, tmp_path):
    pytest.importorskip("chz")
    from recipes.model_deployment import deploy as module

    connection = tmp_path / "config.json"
    connection.write_text(json.dumps({"host": "ACCOUNT.snowflakecomputing.com", "pat": "PAT"}))
    state = {"client": FakeClient(), "calls": []}

    def fake_resolve(config=None, connection=None, **overrides):
        state["resolved"] = (config, connection, overrides)
        return ResolvedConnection(
            client=state["client"],
            source=f"connection profile '{connection}'" if connection else "config file",
            host="ACCOUNT.snowflakecomputing.com",
            database="DB",
            schema="PUBLIC",
            verify_ssl=True,
            pat=state.get("pat", "PAT"),
            # The profile the client resolved (a real resolution test is below).
            profile=connection,
        )

    monkeypatch.setattr(module, "resolve_example_connection", fake_resolve)

    class FakeProvider:
        def __init__(self):
            self.closed = False
            self.header_calls = 0

        def headers(self):
            self.header_calls += 1
            if state.get("headers_error"):
                raise state["headers_error"]
            return SESSION_AUTH

        def refresh(self, sent):
            return {"Authorization": 'Snowflake Token="SESSION-2"'}

        def close(self):
            self.closed = True

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            self.close()

    def fake_provider(connection=None, *, database=None, schema=None):
        state["provider_args"] = (connection, database, schema)
        if state.get("sign_in_error"):
            raise state["sign_in_error"]
        state["provider"] = FakeProvider()
        return state["provider"]

    monkeypatch.setattr(module, "credential_provider", fake_provider)

    def fake_stream_chat(base_url, pat, **kwargs):
        state["calls"].append((base_url, pat, kwargs))
        kwargs["on_delta"]("Hello")
        return streaming.ChatResult(text="Hello", time_to_first_token=0.1, total_seconds=0.2, chunks=1)

    monkeypatch.setattr(module, "stream_chat", fake_stream_chat)
    state["config"] = lambda **kw: module.Config(config=str(connection), **kw)
    state["main"] = module.main
    state["module"] = module
    return state


def test_deploy_creates_streams_and_drops(deploy, capsys):
    deploy["main"](deploy["config"]())

    client = deploy["client"]
    assert client.created == [json.loads((EXAMPLE_DIR / "configs/base-model.json").read_text())]
    assert client.dropped == [DEPLOYMENT_ID]
    base_url, auth, kwargs = deploy["calls"][0]
    # An old JSON config sends its PAT itself, with no refresh, as before.
    assert (base_url, auth, kwargs["model"], kwargs["refresh"]) == (BASE_URL, PAT_AUTH, DEPLOYMENT_ID, None)
    assert "provider_args" not in deploy
    assert capsys.readouterr().out == "Hello\n"


def test_deploy_drops_when_wait_fails(deploy):
    deploy["client"] = FakeClient(wait_error=TimeoutError("still INITIALIZING"))
    with pytest.raises(TimeoutError):
        deploy["main"](deploy["config"]())
    assert deploy["client"].dropped == [DEPLOYMENT_ID]
    assert deploy["calls"] == []


def test_failed_drop_does_not_mask_the_wait_error(deploy, caplog):
    deploy["client"] = FakeClient(
        wait_error=TimeoutError("still INITIALIZING"), drop_error=ConnectionError("reset")
    )
    with pytest.raises(TimeoutError, match="still INITIALIZING"):
        deploy["main"](deploy["config"]())
    assert f"cortex-training model-deployment drop {DEPLOYMENT_ID}" in caplog.text


def test_failed_drop_after_a_good_reply_is_raised(deploy):
    deploy["client"] = FakeClient(drop_error=ConnectionError("reset"))
    with pytest.raises(ConnectionError):
        deploy["main"](deploy["config"]())


def test_deploy_keep_deployment_leaves_it_running(deploy):
    deploy["main"](deploy["config"](keep_deployment=True))
    assert deploy["client"].dropped == []


def test_deploy_existing_deployment_is_not_created_or_dropped(deploy):
    deploy["main"](deploy["config"](deployment=DEPLOYMENT_ID))
    assert deploy["client"].created == []
    assert deploy["client"].dropped == []
    assert deploy["calls"][0][2]["model"] == DEPLOYMENT_ID


def test_a_production_spec_streams_through_the_default_gateway(deploy):
    deploy["client"] = FakeClient(deployment_class="PRODUCTION")
    deploy["main"](deploy["config"](spec="configs/production-registry.json"))

    client = deploy["client"]
    base_url, _, kwargs = deploy["calls"][0]
    assert (base_url, kwargs["model"]) == (GATEWAY_URL, "DB.PUBLIC.SUPPORT_BOT")
    assert client.dropped == [DEPLOYMENT_ID]


def test_a_production_spec_sends_the_profiles_pat_not_its_session(deploy):
    deploy["client"] = FakeClient(deployment_class="PRODUCTION")
    deploy["main"](deploy["module"].Config(connection="prof", spec="configs/production-registry.json"))

    base_url, sent, kwargs = deploy["calls"][0]
    assert (base_url, sent, kwargs["refresh"]) == (GATEWAY_URL, PAT_AUTH, None)


def test_a_production_spec_without_a_pat_creates_nothing(deploy):
    deploy["pat"] = None
    deploy["client"] = FakeClient(deployment_class="PRODUCTION")
    with pytest.raises(ValueError, match="this profile has none"):
        deploy["main"](deploy["module"].Config(connection="prof", spec="configs/production-registry.json"))
    assert deploy["client"].created == []


def test_a_running_production_deployment_is_refused_and_not_dropped(deploy):
    deploy["client"] = FakeClient(deployment_class="PRODUCTION")
    with pytest.raises(ValueError, match="through AI Gateway with model DB.PUBLIC.SUPPORT_BOT"):
        deploy["main"](deploy["config"](deployment=DEPLOYMENT_ID))
    assert not deploy["client"].waited
    assert deploy["client"].dropped == []
    assert deploy["calls"] == []


def test_load_spec_resolves_relative_to_example(deploy, monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    spec = deploy["module"].load_spec("configs/checkpoint.json")
    assert spec["source"]["type"] == "checkpoint"


def test_deploy_is_an_entrypoint():
    source = (EXAMPLE_DIR / "deploy.py").read_text()
    assert 'if __name__ == "__main__":' in source
    assert "chz.nested_entrypoint(main)" in source


def test_an_old_json_config_without_a_pat_fails_before_creating_a_deployment(deploy):
    deploy["pat"] = None
    with pytest.raises(ValueError, match="model_deployment needs a PAT, and .*config.json has none"):
        deploy["main"](deploy["config"]())
    assert deploy["client"].created == []
    assert deploy["calls"] == []


def test_a_profile_chats_with_its_session_and_closes_it(deploy):
    module = deploy["module"]
    deploy["pat"] = None  # a key-pair or SSO profile has no PAT; that's fine now
    deploy["main"](module.Config(connection="training"))
    assert deploy["provider_args"] == ("training", "DB", "PUBLIC")
    _, auth, kwargs = deploy["calls"][0]
    assert auth == SESSION_AUTH and kwargs["refresh"] == deploy["provider"].refresh
    # Once to check it can sign in, before any GPUs are held; again, fresh, for the chat.
    assert deploy["provider"].header_calls == 2
    assert deploy["provider"].closed
    assert deploy["client"].dropped == [DEPLOYMENT_ID]


def test_a_profile_that_cant_sign_in_creates_no_deployment(deploy):
    module = deploy["module"]
    deploy["sign_in_error"] = RuntimeError("could not open Snowflake connection 'training'")
    with pytest.raises(RuntimeError, match="could not open"):
        deploy["main"](module.Config(connection="training"))
    assert deploy["client"].created == [] and deploy["calls"] == []


# ─── An expired token is refreshed once ─────────────────────────────────────


def _refresher(calls):
    def refresh(sent):
        calls.append(dict(sent))
        return {"Authorization": f'Snowflake Token="SESSION-{len(calls) + 1}"'}

    return refresh


EXPIRED = {"code": "390112", "message": "Your session has expired. Please login again."}


@pytest.mark.parametrize("stream", [True, False])
def test_an_expired_answer_is_refreshed_and_retried_once(stream):
    if stream:
        first = FakeResponse(status_code=401, text=json.dumps(EXPIRED))
        good = FakeResponse(lines=sse(delta("Hi", "stop")))
    else:
        first = FakeResponse(status_code=401, body=EXPIRED, text=json.dumps(EXPIRED))
        good = FakeResponse(body={"choices": [{"message": {"content": "Hi"}, "finish_reason": "stop"}]})
    session = FakeSession(first, good)
    refreshed = []
    call = streaming.stream_chat if stream else streaming.complete_chat
    result = call(BASE_URL, SESSION_AUTH, model=DEPLOYMENT_ID, messages=streaming.chat_messages("Hi"),
                  max_completion_tokens=16, temperature=0.0, session=session, refresh=_refresher(refreshed))
    assert result.text == "Hi"
    assert refreshed == [SESSION_AUTH]
    assert [kwargs["headers"]["Authorization"] for _, kwargs in session.calls] == [
        'Snowflake Token="SESSION-1"', 'Snowflake Token="SESSION-2"',
    ]


def test_a_200_with_an_expired_code_is_refreshed_too():
    session = FakeSession(FakeResponse(body={"error": EXPIRED, **EXPIRED}),
                          FakeResponse(body={"choices": [{"message": {"content": "Hi"}}]}))
    refreshed = []
    result = streaming.complete_chat(BASE_URL, SESSION_AUTH, model=DEPLOYMENT_ID, messages=streaming.chat_messages("Hi"),
                                     max_completion_tokens=16, temperature=0.0, session=session,
                                     refresh=_refresher(refreshed))
    assert result.text == "Hi" and len(refreshed) == 1


def test_a_stream_whose_first_chunk_says_expired_is_retried():
    session = FakeSession(FakeResponse(lines=sse({"error": EXPIRED})), FakeResponse(lines=sse(delta("Hi"))))
    refreshed = []
    seen = []
    result = streaming.stream_chat(BASE_URL, SESSION_AUTH, model=DEPLOYMENT_ID, messages=streaming.chat_messages("Hi"),
                                   max_completion_tokens=16, temperature=0.0, on_delta=seen.append, session=session,
                                   refresh=_refresher(refreshed))
    assert result.text == "Hi" and seen == ["Hi"] and len(refreshed) == 1


def test_an_expired_code_after_the_first_chunk_is_not_retried():
    session = FakeSession(FakeResponse(lines=sse(delta("par"), {"error": EXPIRED})))
    refreshed = []
    seen = []
    with pytest.raises(streaming.DeploymentCallError, match="Your session has expired"):
        streaming.stream_chat(BASE_URL, SESSION_AUTH, model=DEPLOYMENT_ID, messages=streaming.chat_messages("Hi"),
                              max_completion_tokens=16, temperature=0.0, on_delta=seen.append, session=session,
                              refresh=_refresher(refreshed))
    assert refreshed == [] and seen == ["par"] and len(session.calls) == 1


@pytest.mark.parametrize("stream", [True, False])
def test_an_answer_that_stays_expired_is_not_retried_again(stream):
    session = FakeSession(FakeResponse(status_code=401, body=EXPIRED, text=json.dumps(EXPIRED)))
    refreshed = []
    call = streaming.stream_chat if stream else streaming.complete_chat
    with pytest.raises(streaming.DeploymentCallError, match="HTTP 401"):
        call(BASE_URL, SESSION_AUTH, model=DEPLOYMENT_ID, messages=streaming.chat_messages("Hi"),
             max_completion_tokens=16, temperature=0.0, session=session, refresh=_refresher(refreshed))
    assert len(refreshed) == 1 and len(session.calls) == 2


def test_without_refresh_an_expired_answer_is_an_error():
    # An old JSON config's PAT can't be refreshed: the 401 is raised, as before.
    session = FakeSession(FakeResponse(status_code=401, text=json.dumps(EXPIRED)))
    with pytest.raises(streaming.DeploymentCallError, match="HTTP 401"):
        streaming.complete_chat(BASE_URL, PAT_AUTH, model=DEPLOYMENT_ID, messages=streaming.chat_messages("Hi"),
                                max_completion_tokens=16, temperature=0.0, session=session)
    assert len(session.calls) == 1


def test_deployment_headers_add_only_the_content_type():
    assert streaming.deployment_headers(SESSION_AUTH) == {**SESSION_AUTH, "Content-Type": "application/json"}


def test_a_provider_whose_first_headers_fail_is_still_closed(deploy):
    module = deploy["module"]
    deploy["headers_error"] = RuntimeError("could not sign in")
    with pytest.raises(RuntimeError, match="could not sign in"):
        deploy["main"](module.Config(connection="training"))
    assert deploy["provider"].closed and deploy["client"].created == []


# ─── The chat call signs in as the client does, through the real resolution ──


@pytest.fixture
def real_resolution(monkeypatch, tmp_path):
    """Profiles A (saved by login) and B in a temporary Snowflake folder, a client that never
    signs in, and a spy for the provider. Only deploying and chatting are stubbed out."""
    pytest.importorskip("chz")
    import os

    from cortex_training.client import core as client_module
    from recipes.model_deployment import deploy as module

    for name in ("CORTEX_TRAINING_CONFIG", "CORTEX_TRAINING_CONNECTION", "CORTEX_TRAINING_HOST",
                 "CORTEX_TRAINING_PAT", "CORTEX_TRAINING_BASE_URL", "CORTEX_TRAINING_DATABASE"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("CORTEX_TRAINING_DISABLE_TELEMETRY", "1")
    monkeypatch.setenv("CORTEX_TRAINING_LOGIN_FILE", str(tmp_path / "no-login.json"))
    home = Path(os.environ["SNOWFLAKE_HOME"])
    (home / "connections.toml").write_text(
        '[A]\naccount = "ACCT_A"\nuser = "ME"\n\n[B]\naccount = "ACCT_B"\nuser = "ME"\n'
    )
    (home / "cortex-training").mkdir(exist_ok=True)
    (home / "cortex-training" / "config.json").write_text(json.dumps({"profile": "A"}))

    class FakeProfileAuth:
        def __init__(self, connection_name=None, **_kwargs):
            self.connection_name = connection_name
            self.base_url, self.database, self.schema, self.role = "https://ACCOUNT", None, None, None

        def get_token(self):
            return "session-token"

        def refresh(self, observed_token=None):
            return "session-token"

        def invalidate(self):
            pass

        def open_artifact_connection(self):
            raise AssertionError("not used")

        def close(self):
            pass

    monkeypatch.setattr(client_module, "SnowflakeProfileAuth", FakeProfileAuth)
    seen = {}

    class Spy:
        def headers(self):
            return SESSION_AUTH

        def refresh(self, sent):
            return sent

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            pass

    def provider(connection=None, **_kwargs):
        seen["provider"] = connection
        return Spy()

    def deploy_and_chat(config, resolved, headers, refresh):
        seen["client_profile"] = getattr(resolved.client._auth_provider, "connection_name", None)
        seen["auth"] = headers()
        seen["refresh"] = refresh

    monkeypatch.setattr(module, "credential_provider", provider)
    monkeypatch.setattr(module, "_deploy_and_chat", deploy_and_chat)
    return module, monkeypatch, seen, tmp_path


def test_the_chat_signs_in_with_the_profile_cortex_training_connection_names(real_resolution):
    # login saved A, but CORTEX_TRAINING_CONNECTION=B: the client uses B, so the chat must too.
    module, monkeypatch, seen, _ = real_resolution
    monkeypatch.setenv("CORTEX_TRAINING_CONNECTION", "B")
    module.main(module.Config())
    assert seen["client_profile"] == "B" and seen["provider"] == "B"


def test_without_an_override_the_chat_uses_the_saved_profile(real_resolution):
    module, _, seen, _ = real_resolution
    module.main(module.Config())
    assert seen["client_profile"] == "A" and seen["provider"] == "A"


def test_an_old_json_config_from_the_environment_keeps_the_pat_path(real_resolution):
    module, monkeypatch, seen, tmp_path = real_resolution
    old = tmp_path / "old.json"
    old.write_text(json.dumps({"host": "ACCOUNT.snowflakecomputing.com", "pat": "OLD-PAT", "database": "DB"}))
    monkeypatch.setenv("CORTEX_TRAINING_CONFIG", str(old))
    module.main(module.Config())
    assert "provider" not in seen
    assert seen["auth"] == streaming.pat_headers("OLD-PAT") and seen["refresh"] is None
