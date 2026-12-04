"""`python -m cortex_training.env`: export a profile's connection for tools that read ARCTIC_CORTEX_*."""

from __future__ import annotations

import io
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from cortex_training import env

PROFILES = """\
[train]
account = "my_acct"
host = "my_acct.us-west-2.snowflakecomputing.com"
user = "ME"
authenticator = "PROGRAMMATIC_ACCESS_TOKEN"
token = "tok-123"
database = "TRAIN_DB"
schema = "RUNS"

[other]
account = "OTHER"
user = "ME"
authenticator = "PROGRAMMATIC_ACCESS_TOKEN"
token = "it's-quoted"

[keyfile]
account = "ACME"
user = "ME"
authenticator = "SNOWFLAKE_JWT"
private_key_file = "/keys/me.p8"
"""


@pytest.fixture
def home(monkeypatch, tmp_path):
    for name in ("CORTEX_TRAINING_CONFIG", "CORTEX_TRAINING_CONNECTION", "CORTEX_TRAINING_HOST", "CORTEX_TRAINING_PAT",
                 "CORTEX_TRAINING_DATABASE", "CORTEX_TRAINING_SCHEMA", "SNOWFLAKE_HOST", "SNOWFLAKE_PAT",
                 "SNOWFLAKE_DATABASE", "SNOWFLAKE_SCHEMA", "CORTEX_TRAINING_BASE_URL"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("CORTEX_TRAINING_LOGIN_FILE", str(tmp_path / "no-login.json"))
    snowflake = Path(os.environ["SNOWFLAKE_HOME"])
    (snowflake / "connections.toml").write_text(PROFILES)
    (snowflake / "cortex-training").mkdir(exist_ok=True)
    (snowflake / "cortex-training" / "config.json").write_text(json.dumps({"profile": "train"}))
    return snowflake


def test_a_profile_with_a_token_file_exports_the_file_s_token(home, tmp_path):
    token_file = tmp_path / "pat.txt"
    token_file.write_text("file-tok\n")
    (home / "connections.toml").write_text(PROFILES + f"""
[filetok]
account = "ACME"
user = "ME"
authenticator = "PROGRAMMATIC_ACCESS_TOKEN"
token_file_path = "{token_file}"
""")
    code, seen, err = run(["connection=filetok", "--", "true"])
    assert code == 7, err
    assert seen["env"]["ARCTIC_CORTEX_PAT"] == "file-tok"
    assert seen["env"]["ARCTIC_CORTEX_CONNECTION"] == "filetok"
    assert "file-tok" not in err


def test_an_unreadable_token_file_is_an_error_naming_the_file(home, tmp_path):
    missing = tmp_path / "gone.txt"
    (home / "connections.toml").write_text(PROFILES + f"""
[filetok]
account = "ACME"
user = "ME"
authenticator = "PROGRAMMATIC_ACCESS_TOKEN"
token_file_path = "{missing}"
""")
    code, seen, err = run(["connection=filetok", "--", "true"])
    assert code == 1 and seen == {}
    assert f"can't read its token_file_path {missing}" in err


def run(argv):
    """Call main with a fake runner; return (code, the command and env it would run, stderr)."""
    seen = {}

    def fake_run(command, env):
        seen.update(command=list(command), env=dict(env))
        return 7

    stderr = io.StringIO()
    code = env.main(list(argv), stderr=stderr, run=fake_run)
    return code, seen, stderr.getvalue()


def test_the_command_runs_with_the_saved_profile_and_the_hyphen_host(home):
    code, seen, err = run(["--", "bash", "launch.sh", "--steps", "10"])
    assert code == 7  # the command's own exit code
    assert seen["command"] == ["bash", "launch.sh", "--steps", "10"]
    assert _arctic(seen) == {
        "ARCTIC_CORTEX_HOST": "my-acct.us-west-2.snowflakecomputing.com",
        "ARCTIC_CORTEX_DATABASE": "TRAIN_DB",
        "ARCTIC_CORTEX_SCHEMA": "RUNS",
        "ARCTIC_CORTEX_CONNECTION": "train",
        "ARCTIC_CORTEX_PAT": "tok-123",  # release 1: still passed, with a warning
    }
    assert seen["env"]["SNOWFLAKE_HOME"] == os.environ["SNOWFLAKE_HOME"]  # the rest of the environment is kept
    assert "Running bash with connection 'train' from connection profile 'train' (saved by cortex-training login).\n" in err
    assert "warning: passing your PAT to the launcher (ARCTIC_CORTEX_PAT) is deprecated" in err
    assert "add pat=no to stop passing it now" in err
    assert "the launcher then signs in with connection 'train' and no token is passed" in err
    assert "tok-123" not in err


def test_another_profile_by_name(home):
    code, seen, _ = run(["connection=other", "--", "true"])
    assert code == 7
    assert seen["env"]["ARCTIC_CORTEX_HOST"] == "OTHER.snowflakecomputing.com"
    assert seen["env"]["ARCTIC_CORTEX_DATABASE"] == "CORTEX_TRAINING_DB"  # the default, like every command
    assert seen["env"]["ARCTIC_CORTEX_PAT"] == "it's-quoted"


@pytest.mark.parametrize("argv", [[], ["connection=train"], ["--"], ["connection=train", "--"]])
def test_without_a_command_it_shows_how_to_use_it(home, argv):
    code, seen, err = run(argv)
    assert code == 2 and seen == {}
    assert "usage: python -m cortex_training.env [connection=NAME] [pat=yes|no] [openai_key=jwt] -- COMMAND" in err


def test_a_profile_without_a_pat_passes_only_its_name(home):
    # A key-pair (or SSO) profile: the launcher signs in with it, and no token is passed.
    code, seen, err = run(["connection=keyfile", "--", "true"])
    assert code == 7, err
    assert _arctic(seen) == {
        "ARCTIC_CORTEX_HOST": "ACME.snowflakecomputing.com",
        "ARCTIC_CORTEX_DATABASE": "CORTEX_TRAINING_DB",
        "ARCTIC_CORTEX_SCHEMA": "PUBLIC",
        "ARCTIC_CORTEX_CONNECTION": "keyfile",
    }
    assert err.endswith(
        "Running true with connection 'keyfile' from connection profile 'keyfile' "
        "(needs an Arctic Platform launcher that reads ARCTIC_CORTEX_CONNECTION).\n"
    )
    assert "warning" not in err


def test_pat_no_passes_a_pat_profile_s_name_only(home):
    code, seen, err = run(["pat=no", "--", "true"])
    assert code == 7, err
    assert seen["env"]["ARCTIC_CORTEX_CONNECTION"] == "train" and "ARCTIC_CORTEX_PAT" not in seen["env"]
    assert "(needs an Arctic Platform launcher that reads ARCTIC_CORTEX_CONNECTION)" in err
    assert "warning" not in err and "tok-123" not in err


@pytest.mark.parametrize("arg", ["pat=maybe", "pat=", "pat"])
def test_pat_takes_only_yes_or_no(home, arg):
    code, seen, err = run([arg, "--", "true"])
    assert code == 2 and seen == {} and f"unknown argument {arg!r}" in err


def test_inherited_arctic_variables_never_reach_the_command(home, monkeypatch):
    for name in ("HOST", "DATABASE", "SCHEMA", "PAT", "CONNECTION", "BASE_URL"):
        monkeypatch.setenv(f"ARCTIC_CORTEX_{name}", f"stale-{name.lower()}")
    code, seen, _ = run(["connection=keyfile", "--", "true"])
    assert code == 7
    assert "ARCTIC_CORTEX_PAT" not in seen["env"] and "ARCTIC_CORTEX_BASE_URL" not in seen["env"]
    assert not any(value.startswith("stale-") for value in _arctic(seen).values())


def test_a_base_url_connection_is_an_error(home, monkeypatch):
    monkeypatch.setenv("CORTEX_TRAINING_BASE_URL", "http://localhost:8084")
    monkeypatch.setenv("CORTEX_TRAINING_DATABASE", "DB")
    (home / "cortex-training" / "config.json").unlink()
    code, seen, err = run(["--", "true"])
    assert code == 1 and seen == {}
    assert "a base_url connection (a local or mock server) has no Snowflake account to export" in err


def _arctic(seen):
    return {k: v for k, v in seen["env"].items() if k.startswith("ARCTIC_CORTEX_")}


def test_ci_variables_are_used_when_no_profile_exists(home, monkeypatch):
    (home / "connections.toml").write_text("")
    (home / "cortex-training" / "config.json").unlink()
    monkeypatch.setenv("CORTEX_TRAINING_HOST", "ci_acct.snowflakecomputing.com")
    monkeypatch.setenv("CORTEX_TRAINING_PAT", "ci-tok")
    code, seen, err = run(["--", "true"])
    assert code == 7, err
    assert seen["env"]["ARCTIC_CORTEX_HOST"] == "ci-acct.snowflakecomputing.com"
    assert seen["env"]["ARCTIC_CORTEX_PAT"] == "ci-tok"
    assert "ARCTIC_CORTEX_CONNECTION" not in seen["env"]
    # CI's PAT is the only way to sign in: no deprecation warning, and pat=no doesn't drop it.
    assert "warning" not in err and "ci-tok" not in err
    code, seen, err = run(["pat=no", "--", "true"])
    assert seen["env"]["ARCTIC_CORTEX_PAT"] == "ci-tok" and "warning" not in err


def test_an_old_json_config_still_works_with_its_warning(home, monkeypatch, tmp_path):
    old = tmp_path / "old.json"
    old.write_text(json.dumps({"host": "acme.snowflakecomputing.com", "pat": "old-tok", "database": "DB"}))
    monkeypatch.setenv("CORTEX_TRAINING_CONFIG", str(old))
    code, seen, err = run(["--", "true"])
    assert code == 7, err
    assert seen["env"]["ARCTIC_CORTEX_PAT"] == "old-tok" and seen["env"]["ARCTIC_CORTEX_SCHEMA"] == "PUBLIC"
    assert "warning: Signing in with an old JSON config" in err


def test_unknown_options_are_refused(home):
    code, seen, err = run(["--connection", "train", "--", "true"])
    assert code == 2 and seen == {} and "unknown argument '--connection'" in err


def test_a_missing_command_says_so(home):
    stderr = io.StringIO()
    code = env.main(["--", "no-such-command-xyz"], stderr=stderr, run=lambda c, e: subprocess.call(c, env=e))
    assert code == 127 and "command not found: no-such-command-xyz" in stderr.getvalue()


def test_the_child_gets_the_pat_and_the_wrapper_prints_none_of_it(home):
    # End to end, as the READMEs use it: only the child's own output has the token.
    child = f"{sys.executable} -c 'import os; print(os.environ[\"ARCTIC_CORTEX_PAT\"])'"
    result = subprocess.run(
        [sys.executable, "-m", "cortex_training.env", "connection=other", "--", "sh", "-c", child],
        capture_output=True, text=True, env=os.environ.copy(), check=False,
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout == "it's-quoted\n"
    assert "it's-quoted" not in result.stderr
    # With pat=no the child gets no token, and nothing prints one.
    child = f"{sys.executable} -c 'import os; print(os.environ.get(\"ARCTIC_CORTEX_PAT\"))'"
    result = subprocess.run(
        [sys.executable, "-m", "cortex_training.env", "connection=other", "pat=no", "--", "sh", "-c", child],
        capture_output=True, text=True, env=os.environ.copy(), check=False,
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout == "None\n" and "it's-quoted" not in result.stderr


def test_the_exit_code_is_the_commands(home):
    result = subprocess.run(
        [sys.executable, "-m", "cortex_training.env", "--", "sh", "-c", "exit 3"],
        capture_output=True, text=True, env=os.environ.copy(), check=False,
    )
    assert result.returncode == 3


# ─── openai_key=jwt: an OpenAI-compatible client's key ──────────────────────


def _key_pair(home, tmp_path):
    from cryptography.hazmat.primitives import serialization
    from cryptography.hazmat.primitives.asymmetric import rsa

    key = rsa.generate_private_key(65537, 2048)
    path = tmp_path / "kp.p8"
    path.write_bytes(key.private_bytes(serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8,
                                       serialization.NoEncryption()))
    (home / "connections.toml").write_text(PROFILES + f"""
[kp]
account = "ACME"
user = "ME"
authenticator = "SNOWFLAKE_JWT"
private_key_file = "{path}"
""")
    return key.public_key()


def test_openai_key_jwt_gives_the_command_a_one_hour_key_pair_jwt(home, tmp_path):
    import jwt

    public_key = _key_pair(home, tmp_path)
    code, seen, err = run(["connection=kp", "openai_key=jwt", "--", "true"])
    assert code == 7, err
    token = seen["env"]["OPENAI_API_KEY"]
    claims = jwt.decode(token, public_key, algorithms=["RS256"])
    assert claims["sub"] == "ACME.ME" and claims["exp"] - claims["iat"] == 3600
    assert seen["env"]["ARCTIC_CORTEX_CONNECTION"] == "kp" and "ARCTIC_CORTEX_PAT" not in seen["env"]
    assert "OPENAI_API_KEY is a key-pair JWT, valid for an hour." in err
    assert token not in err and token.split(".")[2] not in err


def test_openai_key_jwt_replaces_an_inherited_key(home, tmp_path, monkeypatch):
    _key_pair(home, tmp_path)
    monkeypatch.setenv("OPENAI_API_KEY", "stale-key")
    code, seen, _ = run(["connection=kp", "openai_key=jwt", "--", "true"])
    assert code == 7 and seen["env"]["OPENAI_API_KEY"] != "stale-key"


def test_without_openai_key_an_inherited_key_is_left_alone(home, monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "my-own-key")
    code, seen, _ = run(["connection=keyfile", "--", "true"])
    assert code == 7 and seen["env"]["OPENAI_API_KEY"] == "my-own-key"


def test_openai_key_jwt_needs_a_key_pair_profile(home, monkeypatch):
    code, seen, err = run(["connection=train", "openai_key=jwt", "--", "true"])  # a PAT profile
    assert code == 1 and seen == {}
    assert "error: openai_key=jwt: profile 'train' needs a key-pair profile" in err and "tok-123" not in err
    (home / "connections.toml").write_text("")
    (home / "cortex-training" / "config.json").unlink()
    monkeypatch.setenv("CORTEX_TRAINING_HOST", "ci_acct.snowflakecomputing.com")
    monkeypatch.setenv("CORTEX_TRAINING_PAT", "ci-tok")
    code, seen, err = run(["openai_key=jwt", "--", "true"])
    assert code == 1 and seen == {}
    assert "openai_key=jwt needs a key-pair profile" in err and "ci-tok" not in err


@pytest.mark.parametrize("arg", ["openai_key=pat", "openai_key=", "openai_key"])
def test_openai_key_takes_only_jwt(home, arg):
    code, seen, err = run([arg, "--", "true"])
    assert code == 2 and seen == {} and f"unknown argument {arg!r}" in err
