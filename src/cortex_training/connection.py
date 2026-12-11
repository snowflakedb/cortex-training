# Copyright 2025 Snowflake Inc.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Open a client from the same sources, in the same order, as the CLI and TUI.

Resolution order (first match wins):

1. ``connection`` (or ``CORTEX_TRAINING_CONNECTION``, deprecated): a named profile.
2. ``config`` (or ``CORTEX_TRAINING_CONFIG``): a legacy JSON file. Deprecated.
3. Complete direct credentials from the environment (``base_url``, or
   ``host`` plus ``pat``, plus ``database``). ``SNOWFLAKE_HOST``/``_PAT`` are
   deprecated.
4. ``login.json``, written by the old ``cortex-training login PATH``. Deprecated.
5. Otherwise the connection picker (as ``from_configs()``): the profile saved by
   ``cortex-training login``, then the Snowflake default profile.

The older forms still work, as a fallback, and log a warning that they will be
deprecated in a future release.

The logic lives in :func:`cortex_training.cli.commands._resolve_args`; this module only
adapts it for library callers so examples and the CLI cannot drift apart.
"""

from __future__ import annotations

import argparse
import logging
from collections.abc import Mapping
from dataclasses import dataclass
from dataclasses import field
from typing import Any
from urllib.parse import urlsplit

from cortex_training.cli import commands as _cli
from cortex_training.client import CortexTrainingClient

logger = logging.getLogger(__name__)

# Keyword overrides that take precedence over the file, profile, and environment.
_OVERRIDABLE = frozenset(
    {
        "database",
        "schema",
        "endpoint",
        "poll_interval",
        "poll_timeout",
        "max_retries",
        "request_timeout",
    }
)

_DIRECT_SOURCE = "environment variables or arguments"
_DEFAULT_PROFILE_SOURCE = "default Snowflake connection profile"


@dataclass(frozen=True)
class ResolvedConnection:
    """A client plus the facts about how it was authenticated.

    ``pat`` is set only for PAT-authenticated clients. It is secret: never log it.
    """

    client: CortexTrainingClient
    # Human-readable origin, e.g. ``connection profile 'training'``.
    source: str
    host: str
    database: str | None
    schema: str | None
    verify_ssl: bool
    pat: str | None = field(default=None, repr=False)
    # The Snowflake connection profile the client signed in with; None for a PAT
    # connection (an old JSON config, the CI variables, --host/--pat) or a base_url.
    profile: str | None = None

    def describe(self) -> str:
        """Return a log line naming the target and the source, never the token."""
        target = f"{self.host} ({self.database}.{self.schema})"
        return f"connected to {target} via {self.source}"


def resolve_connection(
    config: str | None = None,
    connection: str | None = None,
    *,
    default_database: str | None = None,
    strict_config: bool = True,
    overrides: Mapping[str, Any] | None = None,
) -> ResolvedConnection:
    """Open a client using the CLI's resolution order.

    ``config`` and ``connection`` are explicit arguments and win over their
    environment variables. ``default_database`` is used only for PAT or legacy
    JSON connections that do not name a database; it never replaces a profile's
    database. ``strict_config=False`` ignores unknown keys in the JSON file, which
    examples have always accepted. ``overrides`` takes keys listed in
    ``_OVERRIDABLE``.
    """
    args = _resolved_args(config, connection, default_database=default_database, strict_config=strict_config, overrides=overrides)
    client = _cli.build_client(args, CortexTrainingClient)
    for note in args._deprecations:
        logger.warning("%s", note)
    profile = None
    if args.use_connection_profile:
        resolution = getattr(args, "resolution", None) or _cli._picker_choice(args)
        profile = resolution.profile
        # A profile that signs in with a PAT holds the same token an old JSON file did.
        pat = profile_pat(resolution.profile) if resolution.profile else resolution.pat
    else:
        pat = None if args.base_url else args.pat
    return ResolvedConnection(
        client=client,
        source=_source_label(args),
        host=_host_of(args, client),
        database=client.database,
        schema=client.schema,
        verify_ssl=not args.no_verify_ssl,
        pat=pat,
        profile=profile,
    )


def _resolved_args(
    config: str | None,
    connection: str | None,
    *,
    default_database: str | None,
    strict_config: bool,
    overrides: Mapping[str, Any] | None,
) -> argparse.Namespace:
    """The CLI's resolution of ``config`` and ``connection``, checked, without signing in."""
    if config and connection:
        raise ValueError("pass either config= or connection=, not both")
    extra = dict(overrides or {})
    unknown = set(extra) - _OVERRIDABLE
    if unknown:
        raise TypeError(f"unsupported connection override(s): {', '.join(sorted(unknown))}")

    args = argparse.Namespace(
        config=config or _cli._env("CORTEX_TRAINING_CONFIG"),
        connection=connection or _cli._env("CORTEX_TRAINING_CONNECTION"),
        base_url=None,
        host=None,
        pat=None,
        database=None,
        schema=None,
        endpoint=None,
        poll_interval=None,
        poll_timeout=None,
        no_verify_ssl=False,
        max_retries=None,
        request_timeout=None,
        _strict_config=strict_config,
    )
    for name, value in extra.items():
        setattr(args, name, value)

    args = _cli._resolve_args(args)
    args = _cli._normalize_connection_args(args)
    if not args.use_connection_profile:
        if not args.database and default_database:
            args.database = default_database
        if not args.database:
            raise ValueError(
                "connection needs a database: set `database` in the config file, "
                "or CORTEX_TRAINING_DATABASE"
            )
        if args.base_url is None and (args.host is None or args.pat is None):
            raise ValueError(
                "connection needs `host` and `pat` (or `base_url` for local use)"
            )
    return args


@dataclass(frozen=True)
class _ClientChoice:
    """What the client would connect with, decided as :func:`resolve_connection` decides, without signing in."""

    # The Snowflake connection profile; None when the client uses no profile: an old
    # JSON config (CORTEX_TRAINING_CONFIG, config=, login.json), the CI variables or
    # --host/--pat, a base_url, or nothing set up at all.
    profile: str | None
    # For a PAT connection with no profile: where to call and the token (secret: never log it).
    host: str | None = None
    pat: str | None = field(default=None, repr=False)
    database: str | None = None
    schema: str | None = None
    base_url: str | None = None
    source: str = ""


def _client_choice(
    connection: str | None = None,
    *,
    database: str | None = None,
    schema: str | None = None,
) -> _ClientChoice:
    """The profile (or PAT) the client would use for ``connection``, by the client's own rules.

    The same resolution as :func:`resolve_connection`: ``connection``, else
    ``CORTEX_TRAINING_CONNECTION`` (deprecated, with its warning), an old JSON
    config, complete direct credentials, ``login.json``, then the profile
    ``cortex-training login`` saved and the Snowflake default profile. Reads
    only local files; nothing signs in. Logs the same deprecation warnings.
    """
    from cortex_training import _picker

    overrides = {key: value for key, value in (("database", database), ("schema", schema)) if value}
    args = _resolved_args(
        None, connection, default_database=_picker.DEFAULT_DATABASE, strict_config=False, overrides=overrides
    )
    for note in args._deprecations:
        logger.warning("%s", note)
    if args.base_url:
        return _ClientChoice(profile=None, base_url=args.base_url, source=_source_label(args))
    if args.use_connection_profile:
        # The picker's choice, but None (not an error) when no profile exists.
        return _ClientChoice(profile=_picker.choose_profile(args.connection)[0])
    return _ClientChoice(
        profile=None,
        host=args.host,
        pat=args.pat,
        database=args.database,
        schema=args.schema or "PUBLIC",
        source=_source_label(args),
    )


def profile_pat(profile: str) -> str | None:
    """The programmatic access token ``profile`` signs in with, or None if it signs in another way.

    Like the Connector, ``token_file_path`` wins over ``token``: the token is that
    file's contents (stripped here). A file that can't be read, or is empty, raises
    ValueError naming the file, never its contents.
    """
    from cortex_training import _profiles

    values = _profiles.read_profiles().get(profile) or {}
    if str(values.get("authenticator") or "").strip().lower() != "programmatic_access_token":
        return None
    token_file = values.get("token_file_path")
    if isinstance(token_file, str) and token_file.strip():
        # Opened as the Connector opens it (no ~ expansion), so both read the same file.
        try:
            with open(token_file, encoding="utf-8") as f:
                token = f.read().strip()
        except OSError as exc:
            raise ValueError(f"profile {profile!r}: can't read its token_file_path {token_file}: {exc.strerror}") from exc
        if not token:
            raise ValueError(f"profile {profile!r}: its token_file_path {token_file} is empty")
        return token
    token = values.get("token")
    return (token.strip() or None) if isinstance(token, str) else None


@dataclass(frozen=True)
class PatCredentials:
    """What a tool that sends a PAT itself needs: where to call, the token, and the database and schema."""

    # The host as HTTPS calls use it: an underscore account label becomes a dash (see rest_host).
    host: str
    pat: str = field(repr=False)
    database: str
    schema: str
    # Human-readable origin, e.g. ``connection profile 'training'``.
    source: str
    # Deprecation notes for an old connection form, for the caller to show.
    notes: tuple[str, ...] = ()


def pat_credentials(
    connection: str | None = None,
    *,
    default_database: str | None = None,
) -> PatCredentials:
    """Resolve a connection like :func:`resolve_connection`, without signing in, and return its PAT.

    Reads only local files. Raises ValueError when the connection doesn't sign in
    with a PAT (for example, a profile with a key file or browser sign-in), saying
    how to get one that does.
    """
    from cortex_training import _picker
    from cortex_training.client.auth import rest_host

    args = _resolved_args(
        None, connection, default_database=default_database or _picker.DEFAULT_DATABASE, strict_config=False, overrides=None
    )
    if args.base_url:
        raise ValueError("a base_url connection (a local or mock server) has no PAT to export")
    if args.use_connection_profile:
        resolution = args.resolution = _cli._picker_choice(args)
        if resolution.profile is None:
            host, pat = resolution.host, resolution.pat
        else:
            from cortex_training import _profiles

            values = _profiles.read_profiles().get(resolution.profile) or {}
            pat = profile_pat(resolution.profile)
            account = values.get("account")
            host = values.get("host") or (f"{account}.snowflakecomputing.com" if account else None)
        database, schema = resolution.database, resolution.schema
    else:
        host, pat, database, schema = args.host, args.pat, args.database, args.schema or "PUBLIC"
    source = _source_label(args)
    if not pat:
        raise ValueError(
            f"{source} doesn't sign in with a programmatic access token (PAT), and this needs one. "
            "Use a profile with authenticator = \"PROGRAMMATIC_ACCESS_TOKEN\" (`cortex-training login` "
            "creates one), or pass connection=NAME for one."
        )
    if not host:
        raise ValueError(f"{source} has no host or account to connect to")
    return PatCredentials(
        host=rest_host(_cli._normalize_host(str(host))),
        pat=pat,
        database=database,
        schema=schema,
        source=source,
        notes=tuple(args._deprecations),
    )


def _source_label(args: argparse.Namespace) -> str:
    if args.use_connection_profile:
        resolution = getattr(args, "resolution", None)
        chosen = getattr(resolution, "sources", {}).get("profile", "")
        if resolution is not None and resolution.profile is None:
            return f"{resolution.sources['host']} (no profile exists)"
        if chosen.startswith("saved in "):
            return f"connection profile '{resolution.profile}' (saved by cortex-training login)"
        if chosen == "passed in":
            return f"connection profile '{resolution.profile}'"
        return _DEFAULT_PROFILE_SOURCE
    if args.base_url:
        return f"base_url ({_DIRECT_SOURCE})"
    origin = getattr(args, "_config_origin", None)
    if origin == "config file":
        return "config file"
    if origin == "saved login":
        return "saved login (cortex-training login)"
    return _DIRECT_SOURCE


def _host_of(args: argparse.Namespace, client: CortexTrainingClient) -> str:
    if args.host and not args.use_connection_profile:
        return _cli._normalize_host(args.host)
    return urlsplit(client.base_url).netloc or client.base_url
