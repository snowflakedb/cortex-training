"""cortex_training.credentials: auth headers for tools with their own HTTP client."""

from __future__ import annotations

import asyncio
import copy
import json
import logging
import os
import pickle
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

from cortex_training import credentials
from cortex_training.client import core
from cortex_training.client.auth import SnowflakeProfileAuth
from cortex_training.client.auth import SnowflakeProfileError

SECRET_PAT = "SECRET-PAT-VALUE"


class FakeConnector:
    """Stands in for snowflake.connector.connect: each login gets a new session token."""

    def __init__(self, server_url="https://my_acct.us-west-2.snowflakecomputing.com"):
        self.server_url = server_url
        self.logins = []
        self.fail = None
        # Seconds each sign-in takes, so concurrent refreshes overlap as real ones do.
        self.delay = 0.0

    def __call__(self, connection_name=None, **_kwargs):
        if self.fail is not None:
            raise self.fail
        time.sleep(self.delay)
        self.logins.append(connection_name)
        token = f"SESSION-TOKEN-{len(self.logins)}"
        return SimpleNamespace(
            rest=SimpleNamespace(token=token, server_url=self.server_url),
            database=None, schema=None, role=None, close=lambda: None,
        )


@pytest.fixture
def connector(monkeypatch):
    for name in ("CORTEX_TRAINING_HOST", "CORTEX_TRAINING_PAT", "CORTEX_TRAINING_DATABASE", "CORTEX_TRAINING_SCHEMA"):
        monkeypatch.delenv(name, raising=False)
    fake = FakeConnector()
    monkeypatch.setattr(credentials, "SnowflakeProfileAuth",
                        lambda name: SnowflakeProfileAuth(name, connect_factory=fake))
    return fake


def _profiles(text):
    (Path(os.environ["SNOWFLAKE_HOME"]) / "connections.toml").write_text(text)


KEY_PROFILE = '[train]\naccount = "my_acct"\nuser = "ME"\nauthenticator = "SNOWFLAKE_JWT"\nprivate_key_file = "/k.p8"\n'
PAT_PROFILE = (
    f'[patprof]\naccount = "ACME"\nuser = "ME"\nauthenticator = "PROGRAMMATIC_ACCESS_TOKEN"\ntoken = "{SECRET_PAT}"\n'
)


# ─── A profile signs in with a session ──────────────────────────────────────


def test_a_profile_sends_its_session_token_to_the_rest_host(connector):
    _profiles(KEY_PROFILE)
    with credentials.credential_provider("train") as creds:
        assert creds.kind == "session" and creds.profile == "train"
        # The REST form of the host: an underscore account label becomes a dash.
        assert creds.host == "my-acct.us-west-2.snowflakecomputing.com"
        assert creds.base_url == "https://my-acct.us-west-2.snowflakecomputing.com"
        assert (creds.database, creds.schema) == ("CORTEX_TRAINING_DB", "PUBLIC")
        assert creds.headers() == {"Authorization": 'Snowflake Token="SESSION-TOKEN-1"'}
    assert connector.logins == ["train"]


def test_a_pat_profile_signs_in_through_a_session_too(connector):
    _profiles(PAT_PROFILE)
    with credentials.credential_provider("patprof") as creds:
        assert creds.kind == "session"
        sent = creds.headers()
    assert sent == {"Authorization": 'Snowflake Token="SESSION-TOKEN-1"'}
    assert SECRET_PAT not in repr(sent)


def test_the_database_and_schema_follow_from_configs(connector, monkeypatch):
    _profiles(KEY_PROFILE)
    monkeypatch.setenv("CORTEX_TRAINING_SCHEMA", "RUNS")
    with credentials.credential_provider("train", database="MY_DB") as creds:
        assert (creds.database, creds.schema) == ("MY_DB", "RUNS")


def test_refresh_signs_in_again_once_for_callers_holding_the_same_old_token(connector):
    _profiles(KEY_PROFILE)
    with credentials.credential_provider("train") as creds:
        old = creds.headers()
        new = creds.refresh(old)
        assert new == {"Authorization": 'Snowflake Token="SESSION-TOKEN-2"'}
        # A second caller that sent the same expired token gets the new one, with no third login.
        assert creds.refresh(old) == new
        assert creds.headers() == new
    assert connector.logins == ["train", "train"]


def test_concurrent_refreshes_of_one_expired_token_sign_in_once(connector):
    _profiles(KEY_PROFILE)
    with credentials.credential_provider("train") as creds:
        old = creds.headers()
        # Each sign-in is slow and every thread starts its refresh at once, so without
        # the lock they would all sign in again.
        connector.delay = 0.05
        start = threading.Barrier(8)
        results = []

        def refresh():
            start.wait()
            results.append(creds.refresh(old))

        threads = [threading.Thread(target=refresh) for _ in range(8)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
    assert len(connector.logins) == 2
    assert results == [{"Authorization": 'Snowflake Token="SESSION-TOKEN-2"'}] * 8


def test_a_profile_that_cant_sign_in_says_why_it_was_used(connector):
    _profiles(KEY_PROFILE)
    connector.fail = RuntimeError("HTTP 403: Forbidden")
    with pytest.raises(SnowflakeProfileError, match="Profile 'train' was used because it was passed in"):
        credentials.credential_provider("train")


# ─── CI variables ───────────────────────────────────────────────────────────


def test_ci_variables_send_the_pat_and_cant_refresh(connector, monkeypatch, caplog):
    monkeypatch.setenv("CORTEX_TRAINING_HOST", "my_acct.snowflakecomputing.com")
    monkeypatch.setenv("CORTEX_TRAINING_PAT", SECRET_PAT)
    with credentials.credential_provider() as creds:
        assert (creds.kind, creds.profile, creds.host) == ("pat", None, "my-acct.snowflakecomputing.com")
        sent = creds.headers()
        assert sent == {
            "Authorization": f"Bearer {SECRET_PAT}",
            "X-Snowflake-Authorization-Token-Type": "PROGRAMMATIC_ACCESS_TOKEN",
        }
        with pytest.raises(credentials.PatRejectedError, match="rejected the programmatic access token") as rejected:
            creds.refresh(sent)
    assert SECRET_PAT not in str(rejected.value)
    assert connector.logins == []


def test_there_is_no_base_url_mode():
    # A local or mock server needs no provider: the caller sends no auth headers.
    with pytest.raises(TypeError):
        credentials.credential_provider(base_url="http://localhost:8084", database="DB")


# ─── Processes, threads, asyncio, and secrets ───────────────────────────────


def test_a_provider_cant_be_pickled_or_copied(connector):
    _profiles(KEY_PROFILE)
    with credentials.credential_provider("train") as creds:
        for duplicate in (pickle.dumps, copy.copy, copy.deepcopy):
            with pytest.raises(TypeError, match=r"call credential_provider\(\) in each process"):
                duplicate(creds)


def test_the_async_helpers_run_off_the_event_loop(connector):
    _profiles(KEY_PROFILE)
    with credentials.credential_provider("train") as creds:
        loop_thread = []

        async def main():
            loop_thread.append(threading.get_ident())
            sent = await creds.aheaders()
            return sent, await creds.arefresh(sent)

        calls = []
        real = creds._backend.auth.get_token
        creds._backend.auth.get_token = lambda: calls.append(threading.get_ident()) or real()
        sent, new = asyncio.run(main())
    assert sent["Authorization"].endswith('"SESSION-TOKEN-1"') and new["Authorization"].endswith('"SESSION-TOKEN-2"')
    assert calls and loop_thread[0] not in calls


def test_no_token_in_repr_str_or_logs(connector, monkeypatch, caplog):
    _profiles(PAT_PROFILE)
    with caplog.at_level(logging.DEBUG):
        with credentials.credential_provider("patprof") as creds:
            text = repr(creds) + str(creds)
            creds.refresh(creds.headers())
        monkeypatch.setenv("CORTEX_TRAINING_HOST", "acme.snowflakecomputing.com")
        monkeypatch.setenv("CORTEX_TRAINING_PAT", SECRET_PAT)
        (Path(os.environ["SNOWFLAKE_HOME"]) / "connections.toml").unlink()
        with credentials.credential_provider() as ci:
            text += repr(ci) + str(ci)
            ci.headers()
    assert "kind='session' profile='patprof'" in text and "kind='pat' profile=None" in text
    for secret in (SECRET_PAT, "SESSION-TOKEN"):
        assert secret not in text and secret not in caplog.text


def test_a_closed_provider_refuses_headers(connector):
    _profiles(KEY_PROFILE)
    creds = credentials.credential_provider("train")
    creds.close()
    creds.close()  # once
    with pytest.raises(SnowflakeProfileError, match="closed"):
        creds.headers()


# ─── Expired-token answers ──────────────────────────────────────────────────


@pytest.mark.parametrize(("status", "body", "expired"), [
    (401, {"code": "390112", "message": "session expired"}, True),
    # A 2xx counts only with the code at the top level, as the service sends an expiry.
    (200, {"data": None, "code": "390112", "message": "Your session has expired.", "success": False}, True),
    (200, '{"code": "390112", "success": false}', True),
    (200, {"error": {"code": "390114", "message": "expired"}}, True),
    (200, {"data": {"code": "390114"}}, False),
    (401, None, True),  # a bare 401
    (401, "", True),
    (401, '{"code": "390111"}', True),
    (401, b'{"code": "390303", "message": "Invalid OAuth access token."}', False),  # another refusal
    (403, None, False),
    (401, "<html>not json</html>", True),
])
def test_is_auth_expired(status, body, expired):
    assert credentials.is_auth_expired(status, body) is expired


def test_a_normal_reply_that_quotes_an_expired_code_is_not_an_expiry():
    # A chat reply whose text quotes the code, as an answer to "show me Snowflake's
    # session-expired error as JSON" would: retrying it would sign in again and answer twice.
    quoted = '{"code": "390112", "message": "Your session has expired. Please login again."}'
    reply = {"object": "chat.completion",
             "choices": [{"message": {"role": "assistant", "content": f"Here it is: {quoted}"}}]}
    assert credentials.is_auth_expired(200, reply) is False
    assert credentials.is_auth_expired(200, json.dumps(reply)) is False
    chunk = {"object": "chat.completion.chunk", "choices": [{"delta": {"content": quoted}}]}
    assert credentials.is_auth_expired(200, chunk) is False


def test_an_error_status_still_reads_a_service_wrapped_code():
    # As before: a refusal may carry the code inside a wrapped string body.
    wrapped = {"message": 'request failed: {"code": "390112", "message": "Your session has expired."}'}
    assert credentials.is_auth_expired(401, wrapped) is True
    assert credentials.is_auth_expired(401, json.dumps(wrapped)) is True


@pytest.mark.parametrize(("status", "body"), [
    (401, {"code": "390112"}), (401, None), (401, {"code": "390303"}), (500, {"code": "390114"}), (200, [1, 2]),
    (200, {"code": "390112"}), (200, {"choices": [{"message": {"content": '{"code": "390112"}'}}]}),
])
def test_the_client_s_check_is_the_same_rule(status, body):
    class Response:
        status_code = status

        def json(self):
            if body is None:
                raise ValueError("no JSON")
            return body

    assert core._is_session_auth_expired_response(Response()) is credentials.is_auth_expired(status, body)


# ─── Key-pair JWTs for endpoints that take an API key ───────────────────────


def _key_pair_profile(tmp_path, name="kp", *, passphrase=None, ec=False):
    """A profile with a freshly generated key; returns its public key."""
    from cryptography.hazmat.primitives import serialization
    from cryptography.hazmat.primitives.asymmetric import ec as ec_keys
    from cryptography.hazmat.primitives.asymmetric import rsa

    key = ec_keys.generate_private_key(ec_keys.SECP256R1()) if ec else rsa.generate_private_key(65537, 2048)
    encryption = (serialization.BestAvailableEncryption(passphrase.encode()) if passphrase
                  else serialization.NoEncryption())
    path = tmp_path / f"{name}.p8"
    path.write_bytes(key.private_bytes(serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8, encryption))
    pwd = f'private_key_file_pwd = "{passphrase}"\n' if passphrase else ""
    _profiles(
        f'[{name}]\naccount = "myorg-my_acct"\nuser = "me"\nauthenticator = "SNOWFLAKE_JWT"\n'
        f'private_key_file = "{path}"\n{pwd}'
        + KEY_PROFILE + PAT_PROFILE
    )
    return key.public_key()


def _claims(token, public_key):
    import jwt

    return jwt.decode(token, public_key, algorithms=["RS256", "ES256"], options={"verify_aud": False})


@pytest.mark.parametrize("ec", [False, True])
def test_a_key_pair_profile_makes_a_signed_jwt_with_the_connector_s_claims(connector, tmp_path, ec):
    import base64
    import hashlib
    import time as clock

    from cryptography.hazmat.primitives import serialization

    public_key = _key_pair_profile(tmp_path, ec=ec)
    with credentials.credential_provider("kp") as creds:
        before = int(clock.time())
        token = creds.endpoint_jwt()
    claims = _claims(token, public_key)  # verifies the signature
    der = public_key.public_bytes(serialization.Encoding.DER, serialization.PublicFormat.SubjectPublicKeyInfo)
    fingerprint = "SHA256:" + base64.b64encode(hashlib.sha256(der).digest()).decode()
    assert claims["iss"] == f"MYORG-MY_ACCT.ME.{fingerprint}"
    assert claims["sub"] == "MYORG-MY_ACCT.ME"
    assert claims["exp"] - claims["iat"] == 3000  # the default, under the 3600 s limit
    assert before - 5 <= claims["iat"] <= before + 5


def test_the_lifetime_is_bounded_and_can_be_shorter(connector, tmp_path):
    public_key = _key_pair_profile(tmp_path)
    with credentials.credential_provider("kp") as creds:
        claims = _claims(creds.endpoint_jwt(lifetime=600), public_key)
        assert claims["exp"] - claims["iat"] == 600
        for bad in (0, 3601, -1, 60.5, True):
            with pytest.raises(ValueError, match="from 1 to 3600"):
                creds.endpoint_jwt(lifetime=bad)


@pytest.mark.parametrize("seconds", ["86400", "60"])
def test_an_environment_override_can_t_change_the_lifetime(connector, tmp_path, monkeypatch, seconds):
    # Longer would be over the limit; shorter would expire under a caller that asked for more.
    _key_pair_profile(tmp_path)
    monkeypatch.setenv("JWT_LIFETIME_IN_SECONDS", seconds)
    with credentials.credential_provider("kp") as creds:
        with pytest.raises(ValueError, match=f"JWT_LIFETIME_IN_SECONDS is set and changes .* to {seconds} s"):
            creds.endpoint_jwt()


def test_an_encrypted_key_uses_its_passphrase(connector, tmp_path):
    public_key = _key_pair_profile(tmp_path, passphrase="KEY-PASSPHRASE")
    with credentials.credential_provider("kp") as creds:
        assert _claims(creds.endpoint_jwt(), public_key)["sub"] == "MYORG-MY_ACCT.ME"


def test_a_key_that_can_t_be_read_names_the_file_not_the_secret(connector, tmp_path):
    _key_pair_profile(tmp_path, passphrase="KEY-PASSPHRASE")
    text = (Path(os.environ["SNOWFLAKE_HOME"]) / "connections.toml").read_text()
    (Path(os.environ["SNOWFLAKE_HOME"]) / "connections.toml").write_text(text.replace("KEY-PASSPHRASE", "WRONG-PASS"))
    with credentials.credential_provider("kp") as creds:
        with pytest.raises(ValueError, match=r"can't read its private key file .*kp\.p8") as failure:
            creds.endpoint_jwt()
    assert "WRONG-PASS" not in str(failure.value) and "PRIVATE KEY" not in str(failure.value)


def test_other_profiles_and_the_ci_variables_need_a_key_pair_profile(connector, tmp_path, monkeypatch):
    _key_pair_profile(tmp_path)
    with credentials.credential_provider("patprof") as creds:
        with pytest.raises(ValueError, match="needs a key-pair profile"):
            creds.endpoint_jwt()
    (Path(os.environ["SNOWFLAKE_HOME"]) / "connections.toml").unlink()
    monkeypatch.setenv("CORTEX_TRAINING_HOST", "acme.snowflakecomputing.com")
    monkeypatch.setenv("CORTEX_TRAINING_PAT", SECRET_PAT)
    with credentials.credential_provider() as ci:
        with pytest.raises(ValueError, match="needs a key-pair profile"):
            ci.endpoint_jwt()


def test_no_jwt_in_repr_or_logs(connector, tmp_path, caplog):
    _key_pair_profile(tmp_path)
    with caplog.at_level(logging.DEBUG):
        with credentials.credential_provider("kp") as creds:
            token = creds.endpoint_jwt()
            text = repr(creds) + str(creds)
    assert token not in text and token not in caplog.text
    assert token.split(".")[2] not in caplog.text  # nor its signature


def test_private_key_path_is_not_a_key_setting(connector, tmp_path):
    # The Connector has no private_key_path, so a profile with only that doesn't sign in with a key pair.
    _key_pair_profile(tmp_path)
    path = Path(os.environ["SNOWFLAKE_HOME"]) / "connections.toml"
    path.write_text(path.read_text() + f'\n[pathonly]\naccount = "ACME"\nuser = "ME"\nprivate_key_path = "{tmp_path / "kp.p8"}"\n')
    from cortex_training.credentials import _key_pair_jwt

    with pytest.raises(ValueError, match="needs a key-pair profile"):
        _key_pair_jwt("pathonly")


def test_a_tilde_in_the_key_file_is_expanded_as_the_connector_does(connector, tmp_path, monkeypatch):
    public_key = _key_pair_profile(tmp_path)
    monkeypatch.setenv("HOME", str(tmp_path))
    path = Path(os.environ["SNOWFLAKE_HOME"]) / "connections.toml"
    path.write_text(path.read_text().replace(f'"{tmp_path / "kp.p8"}"', '"~/kp.p8"'))
    assert 'private_key_file = "~/kp.p8"' in path.read_text()
    with credentials.credential_provider("kp") as creds:
        assert _claims(creds.endpoint_jwt(), public_key)["sub"] == "MYORG-MY_ACCT.ME"


def test_a_signing_error_is_a_value_error_without_secrets(connector, tmp_path, monkeypatch):
    _key_pair_profile(tmp_path, passphrase="KEY-PASSPHRASE")
    from snowflake.connector.auth.keypair import AuthByKeyPair

    def broken(self, **_kwargs):
        raise TypeError("Expected bytes, got KEY-PASSPHRASE")

    monkeypatch.setattr(AuthByKeyPair, "prepare", broken)
    with credentials.credential_provider("kp") as creds:
        with pytest.raises(ValueError, match="couldn't sign a JWT with its key \\(TypeError\\)") as failure:
            creds.endpoint_jwt()
    assert "KEY-PASSPHRASE" not in str(failure.value)

# ─── selected_profile: which profile, without signing in ────────────────────


def _save_choice(profile):
    path = Path(os.environ["SNOWFLAKE_HOME"]) / "cortex-training" / "config.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(f'{{"profile": "{profile}"}}')


def test_selected_profile_follows_the_picker_without_signing_in(connector, monkeypatch):
    _profiles(KEY_PROFILE + PAT_PROFILE + '[default]\naccount = "ACME"\nuser = "ME"\n')
    assert credentials.selected_profile() == "default"          # the Snowflake default
    _save_choice("patprof")
    assert credentials.selected_profile() == "patprof"          # the one login saved
    assert credentials.selected_profile("train") == "train"     # passed in wins
    monkeypatch.setenv("SNOWFLAKE_DEFAULT_CONNECTION_NAME", "train")
    assert credentials.selected_profile() == "patprof"          # a saved choice beats the default
    assert connector.logins == []


def test_selected_profile_is_none_when_no_profile_exists(connector, monkeypatch):
    assert credentials.selected_profile() is None
    monkeypatch.setenv("CORTEX_TRAINING_HOST", "acme.snowflakecomputing.com")
    monkeypatch.setenv("CORTEX_TRAINING_PAT", SECRET_PAT)
    assert credentials.selected_profile() is None  # CI: the variables are used instead


def test_selected_profile_raises_for_a_profile_set_up_wrong(connector, monkeypatch):
    _profiles(KEY_PROFILE)
    with pytest.raises(ValueError, match="'nope' \\(passed in\\) does not exist; known profiles: train"):
        credentials.selected_profile("nope")
    _save_choice("gone")
    with pytest.raises(ValueError, match="'gone' \\(saved in .*config.json\\) does not exist"):
        credentials.selected_profile()
    (Path(os.environ["SNOWFLAKE_HOME"]) / "cortex-training" / "config.json").unlink()
    monkeypatch.setenv("SNOWFLAKE_DEFAULT_CONNECTION_NAME", "missing")
    with pytest.raises(ValueError, match="default profile 'missing'.*does not exist"):
        credentials.selected_profile()


# ─── The profile follows the client's own resolution ────────────────────────


@pytest.fixture
def client_env(connector, monkeypatch, tmp_path):
    """Profiles dev (saved by login) and prod, and none of the variables the client reads."""
    for name in ("CORTEX_TRAINING_CONFIG", "CORTEX_TRAINING_CONNECTION", "CORTEX_TRAINING_BASE_URL",
                 "SNOWFLAKE_HOST", "SNOWFLAKE_PAT"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("CORTEX_TRAINING_LOGIN_FILE", str(tmp_path / "no-login.json"))
    _profiles('[dev]\naccount = "DEV_ACCT"\nuser = "ME"\n\n[prod]\naccount = "PROD_ACCT"\nuser = "ME"\n')
    _save_choice("dev")
    return monkeypatch


def test_cortex_training_connection_names_the_profile_for_both_functions(client_env, connector, caplog):
    import cortex_training.cli.commands as cli

    client_env.setenv("CORTEX_TRAINING_CONNECTION", "prod")
    with caplog.at_level("WARNING"):
        assert credentials.selected_profile() == "prod"
    assert "CORTEX_TRAINING_CONNECTION will be deprecated" in caplog.text  # still honored, with its warning
    with credentials.credential_provider() as creds:
        assert creds.profile == "prod"
    assert connector.logins == ["prod"]
    # The CLI's client resolves the same profile.
    assert cli._picker_choice(cli.parse_args(["list"])).profile == "prod"


def test_an_old_json_config_means_no_profile_and_its_pat(client_env, tmp_path, connector):
    old = tmp_path / "old.json"
    old.write_text('{"host": "old_acct.snowflakecomputing.com", "pat": "OLD-PAT", "database": "OLD_DB"}')
    client_env.setenv("CORTEX_TRAINING_CONFIG", str(old))
    assert credentials.selected_profile() is None
    with credentials.credential_provider() as creds:
        # What the client sends: the file's PAT, to its host and database.
        assert (creds.kind, creds.profile, creds.host, creds.database) == (
            "pat", None, "old-acct.snowflakecomputing.com", "OLD_DB")
    assert connector.logins == []


def test_with_nothing_overriding_it_the_saved_profile_is_used(client_env, connector):
    assert credentials.selected_profile() == "dev"
    with credentials.credential_provider() as creds:
        assert creds.profile == "dev"
    (Path(os.environ["SNOWFLAKE_HOME"]) / "cortex-training" / "config.json").unlink()
    _profiles('[default]\naccount = "ACME"\nuser = "ME"\n')
    assert credentials.selected_profile() == "default"


def test_with_nothing_set_up_selected_profile_is_none_and_the_provider_raises(client_env):
    (Path(os.environ["SNOWFLAKE_HOME"]) / "connections.toml").unlink()
    (Path(os.environ["SNOWFLAKE_HOME"]) / "cortex-training" / "config.json").unlink()
    assert credentials.selected_profile() is None
    with pytest.raises(ValueError, match="No Snowflake connection profile is set up"):
        credentials.credential_provider()


def test_endpoint_jwt_uses_the_profile_the_client_would(connector, tmp_path, monkeypatch):
    # With no connection, the provider (and so its JWT) follows the client: CORTEX_TRAINING_CONNECTION
    # names the key-pair profile over the one login saved.
    for name in ("CORTEX_TRAINING_CONFIG", "CORTEX_TRAINING_BASE_URL"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("CORTEX_TRAINING_LOGIN_FILE", str(tmp_path / "no-login.json"))
    public_key = _key_pair_profile(tmp_path)
    _save_choice("patprof")
    monkeypatch.setenv("CORTEX_TRAINING_CONNECTION", "kp")
    with credentials.credential_provider() as creds:
        assert creds.profile == "kp"
        assert _claims(creds.endpoint_jwt(), public_key)["sub"] == "MYORG-MY_ACCT.ME"
