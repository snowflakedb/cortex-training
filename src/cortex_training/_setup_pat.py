# Copyright 2026 Snowflake Inc.
# SPDX-License-Identifier: Apache-2.0

"""Create and select a PAT profile from an existing browser sign-in."""

from __future__ import annotations

import contextlib
import re
from pathlib import Path
from typing import Any
from typing import TextIO
from uuid import uuid4

from cortex_training import _environment
from cortex_training import _picker
from cortex_training import _profiles
from cortex_training._login import LoginCancelled
from cortex_training._login import _home
from cortex_training._login import _Prompter
from cortex_training._login import remind_environment


def _validate_expiry_days(value: str) -> str:
    if not re.fullmatch(r"[0-9]{1,3}", value) or not 1 <= int(value) <= 365:
        raise ValueError("Enter a whole number from 1 to 365.")
    return value


def _create_pat_profile(
    connection: Any,
    values: dict[str, Any],
    profile: str,
    token_name: str,
    expiry_days: int,
    stderr: TextIO,
) -> Path:
    import snowflake.connector
    from snowflake.connector.converter import SnowflakeConverter

    role = connection.role
    if not isinstance(role, str) or not role:
        raise ValueError("Snowflake did not report the active role for the PAT.")
    role_literal = SnowflakeConverter.quote(SnowflakeConverter.escape(role))
    creation_attempted = False
    try:
        with connection.cursor() as cursor:
            creation_attempted = True
            cursor.execute(
                f"ALTER USER ADD PAT {token_name} ROLE_RESTRICTION = {role_literal} DAYS_TO_EXPIRY = {expiry_days}"
            )
            row = cursor.fetchone()
        token = row[1] if row and len(row) > 1 else None
        if not isinstance(token, str) or not token.strip():
            raise RuntimeError("Snowflake did not return a PAT secret.")

        pat_values = {
            key: value for key, value in values.items()
            if not key.startswith("oauth_") and key not in {
                "client_store_temporary_credential", "password", "private_key",
                "private_key_file", "private_key_file_pwd", "token_file_path",
            }
        }
        pat_values.update(authenticator="PROGRAMMATIC_ACCESS_TOKEN", role=role, token=token)
        try:
            snowflake.connector.connect(**pat_values).close()
        except Exception:
            # Sign-in errors can contain the credential being verified.
            raise RuntimeError("Could not verify the new PAT. Check your Snowflake PAT and network policies.") from None
        return _profiles.write_profile(profile, pat_values, replace=False)
    except BaseException:
        if creation_attempted:
            try:
                with connection.cursor() as cursor:
                    cursor.execute(f"ALTER USER REMOVE PAT IF EXISTS {token_name}")
            except Exception:
                stderr.write(f"Could not remove the new PAT. Remove {token_name} in Snowflake before retrying.\n")
        raise


def run_setup_pat(source: str | None, *, stdin: TextIO, stderr: TextIO) -> int:
    """Create a PAT for the browser profile's user and save it for future calls."""
    import snowflake.connector

    if not stdin.isatty() or not stderr.isatty():
        stderr.write("error: setup-pat requires an interactive terminal.\n")
        return 2

    source = _picker.resolve(connection=source).profile
    if source is None:
        raise ValueError("setup-pat requires a browser sign-in profile. Run `cortex-training login` first.")
    profiles = _profiles.read_profiles()
    values = profiles.get(source)
    if values is None:
        raise ValueError(f"Snowflake connection profile {source!r} no longer exists.")
    authenticator = str(values.get("authenticator", "")).strip().upper()
    if authenticator not in ("OAUTH_AUTHORIZATION_CODE", "EXTERNALBROWSER"):
        raise ValueError(
            f"Profile {source!r} doesn't use browser sign-in. Pass --connection NAME before setup-pat "
            "to select a browser profile."
        )
    base = re.sub(r"[^A-Za-z0-9_-]", "-", source)
    profile = _profiles.unused_name(f"{base}-pat", profiles)
    prompt = _Prompter(stdin, stderr)
    try:
        if not prompt.confirm(
            f"Create a PAT for profile {source!r} and use it for future Cortex Training calls?", default=False
        ):
            return 0
        expiry_days = int(prompt.ask("PAT lifetime in days", default="30", validate=_validate_expiry_days))
    except LoginCancelled as exc:
        raise ValueError(str(exc)) from None

    token_name = f"CORTEX_TRAINING_{uuid4().hex.upper()}"
    with (
        contextlib.redirect_stdout(stderr),
        contextlib.closing(snowflake.connector.connect(**values)) as connection,
    ):
        path = _create_pat_profile(connection, values, profile, token_name, expiry_days, stderr)

    try:
        _picker.save_profile(profile)
    except (OSError, ValueError) as exc:
        raise RuntimeError(
            f"Saved PAT profile {profile} in {_home(path)}, but could not select it. "
            f"Run `cortex-training login {profile}` to select it. {exc}"
        ) from None
    prompt.say(f"Saved PAT {token_name} in profile {profile} at {_home(path)}.")
    prompt.say(f"Cortex Training will use profile {profile} for future calls.")
    remind_environment(prompt, _environment.find(), _environment.shell_name())
    return 0
