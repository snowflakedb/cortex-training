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

"""Auth headers for the Cortex Training REST API, for tools with their own HTTP client.

A tool that sends its own requests (for example the Arctic Platform launcher)
asks a provider for headers on every request, and calls :meth:`~CredentialProvider.refresh`
once when an answer says the token expired (:func:`is_auth_expired`)::

    from cortex_training.credentials import credential_provider, is_auth_expired

    with credential_provider() as creds:
        sent = creds.headers()
        response = post(f"{creds.base_url}/api/v2/...", headers=sent)
        if is_auth_expired(response.status, response.json()):
            response = post(..., headers=creds.refresh(sent))

The connection is picked as :meth:`CortexTrainingClient.from_configs` picks it.
A profile signs in through the Snowflake Connector and sends its session
token, whatever way the profile signs in (a PAT, a key pair, SSO, a password).
Only ``CORTEX_TRAINING_HOST`` + ``CORTEX_TRAINING_PAT``, used when no profile
exists (CI), send the PAT itself. A provider holds a live session, so it can't
be pickled: call :func:`credential_provider` in each process.
"""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Mapping
from typing import Any

from cortex_training.client.auth import SnowflakeProfileAuth
from cortex_training.client.auth import SnowflakeProfileError
from cortex_training.client.auth import credentials_rejected_hint
from cortex_training.client.auth import rest_host
from cortex_training.client.errors import is_auth_expired

__all__ = ["CredentialProvider", "PatRejectedError", "credential_provider", "is_auth_expired", "selected_profile"]

logger = logging.getLogger(__name__)

# What ``kind`` is: a Connector session, or a PAT sent as is.
SESSION, PAT = "session", "pat"

_SESSION_PREFIX = 'Snowflake Token="'


class PatRejectedError(SnowflakeProfileError):
    """Snowflake rejected the PAT in CORTEX_TRAINING_PAT; there is no session to sign in again with."""


class _Session:
    """A profile's Connector session: ``Authorization: Snowflake Token="..."``."""

    kind = SESSION

    def __init__(self, auth: SnowflakeProfileAuth) -> None:
        self.auth = auth

    def headers(self) -> dict[str, str]:
        return {"Authorization": f'{_SESSION_PREFIX}{self.auth.get_token()}"'}

    def refresh(self, sent: Mapping[str, str]) -> dict[str, str]:
        # Signs in again, unless another caller already did since ``sent``.
        # SnowflakeProfileAuth renews the session in place first, and signs in again only if it can't.
        self.auth.refresh(_session_token(sent))
        return self.headers()

    def close(self) -> None:
        self.auth.close()


class _Pat:
    """CORTEX_TRAINING_HOST + CORTEX_TRAINING_PAT (CI, no profile): the PAT sent as a bearer token."""

    kind = PAT

    def __init__(self, pat: str) -> None:
        self._pat = pat

    def headers(self) -> dict[str, str]:
        return {
            "Authorization": f"Bearer {self._pat}",
            "X-Snowflake-Authorization-Token-Type": "PROGRAMMATIC_ACCESS_TOKEN",
        }

    def refresh(self, sent: Mapping[str, str]) -> dict[str, str]:
        raise PatRejectedError(
            "Snowflake rejected the programmatic access token (PAT) in CORTEX_TRAINING_PAT; "
            "a PAT can't be refreshed."
            + credentials_rejected_hint("Snowflake rejected your programmatic access token (PAT).")
        )

    def close(self) -> None:
        pass


def _session_token(sent: Mapping[str, str]) -> str | None:
    """The session token in headers :meth:`CredentialProvider.headers` returned, if any."""
    value = next((v for k, v in sent.items() if k.lower() == "authorization"), None)
    if isinstance(value, str) and value.startswith(_SESSION_PREFIX) and value.endswith('"'):
        return value[len(_SESSION_PREFIX):-1]
    return None


class CredentialProvider:
    """Where Cortex Training's REST API is, and the auth headers to send it.

    Thread-safe; a forked child signs in again on first use. ``headers()`` and
    ``refresh()`` can block on a Connector login: from asyncio code, use
    :meth:`aheaders` and :meth:`arefresh`. Its repr never shows a token.
    """

    def __init__(
        self,
        backend: _Session | _Pat,
        *,
        host: str,
        base_url: str,
        database: str,
        schema: str,
        profile: str | None,
    ) -> None:
        self._backend = backend
        self._closed = False
        #: The account host as HTTPS calls use it (an underscore account label becomes a dash).
        self.host = host
        #: ``https://<host>``.
        self.base_url = base_url
        self.database = database
        self.schema = schema
        #: The Snowflake connection profile signed in with; None for the CI variables.
        self.profile = profile

    @property
    def kind(self) -> str:
        """``"session"`` (a profile) or ``"pat"`` (the CI variables, when no profile exists)."""
        return self._backend.kind

    def _require_open(self) -> None:
        if self._closed:
            raise SnowflakeProfileError("this credential provider is closed")

    def headers(self) -> dict[str, str]:
        """The auth headers to send now."""
        self._require_open()
        return self._backend.headers()

    def refresh(self, sent_headers: Mapping[str, str]) -> dict[str, str]:
        """New headers after an answer said the token in ``sent_headers`` expired (see is_auth_expired).

        Pass back the headers that request sent. If another caller already
        refreshed since then, this returns the new headers without signing in
        again. Raises :class:`PatRejectedError` for CI's PAT, which can't be refreshed.
        """
        self._require_open()
        return self._backend.refresh(sent_headers)

    async def aheaders(self) -> dict[str, str]:
        """:meth:`headers`, in a worker thread so the event loop keeps running."""
        return await asyncio.to_thread(self.headers)

    async def arefresh(self, sent_headers: Mapping[str, str]) -> dict[str, str]:
        """:meth:`refresh`, in a worker thread so the event loop keeps running."""
        return await asyncio.to_thread(self.refresh, sent_headers)

    def close(self) -> None:
        """Close the session, once. Later calls to headers() raise."""
        if self._closed:
            return
        self._closed = True
        self._backend.close()

    def __enter__(self) -> "CredentialProvider":
        return self

    def __exit__(self, *exc_info: Any) -> None:
        self.close()

    def __reduce__(self) -> Any:
        raise TypeError(
            "a CredentialProvider holds a live Snowflake session and can't be pickled; "
            "call credential_provider() in each process"
        )

    def __repr__(self) -> str:
        return (
            f"<CredentialProvider kind={self.kind!r} profile={self.profile!r} host={self.host!r} "
            f"{self.database}.{self.schema}>"
        )

    __str__ = __repr__


def selected_profile(connection: str | None = None) -> str | None:
    """The Snowflake connection profile the client would sign in with, without signing in.

    It follows the client's own resolution (as :meth:`CortexTrainingClient.from_configs`
    and the recipes resolve): ``connection``, else ``CORTEX_TRAINING_CONNECTION``
    (deprecated, with its warning), else, unless an old JSON config or complete
    direct credentials are in effect, the profile ``cortex-training login``
    saved, else the Snowflake default profile. Reads only local files.

    Args:
        connection: A profile name to check, or None to use the one the client would.

    Returns:
        The profile's name. None when the client would use no profile: the CI
        variables (``CORTEX_TRAINING_HOST`` and ``CORTEX_TRAINING_PAT``), an old
        JSON config (``CORTEX_TRAINING_CONFIG``), or nothing set up at all, where
        :func:`credential_provider` would raise.

    Raises:
        ValueError: The profile named, saved, or set as the default doesn't
            exist, or a profile file, config.json, or an old JSON config can't be read.
    """
    from cortex_training.connection import _client_choice

    return _client_choice(connection).profile


def credential_provider(
    connection: str | None = None,
    *,
    database: str | None = None,
    schema: str | None = None,
) -> CredentialProvider:
    """A provider for the connection :meth:`CortexTrainingClient.from_configs` would use.

    The connection is the one the client would use (see :func:`selected_profile`):
    ``connection``, else ``CORTEX_TRAINING_CONNECTION``, else the profile
    ``cortex-training login`` saved, else the Snowflake default profile. With no
    profile, the PAT the client would send: the CI variables, or an old JSON
    config. The database and schema follow ``from_configs()``. A profile signs
    in here, once.
    """
    from cortex_training import _picker
    from cortex_training.connection import _client_choice

    if connection is None:
        choice = _client_choice(None, database=database, schema=schema)
        if choice.base_url:
            raise ValueError(f"{choice.source} is a local or mock server, which needs no credential provider")
        if choice.profile is None and choice.pat:
            # An old JSON config, or the CI variables while a profile exists: what the client sends.
            host = rest_host(_picker.normalize_host(choice.host, choice.source))
            return CredentialProvider(
                _Pat(choice.pat), host=host, base_url=f"https://{host}",
                database=choice.database, schema=choice.schema, profile=None,
            )
        connection = choice.profile
    resolution = _picker.resolve(connection=connection, database=database, schema=schema)
    logger.info("Cortex Training target: %s", resolution.describe())
    if resolution.profile is None:
        host = rest_host(resolution.host)
        backend: _Session | _Pat = _Pat(resolution.pat)
        base = f"https://{host}"
    else:
        try:
            auth = SnowflakeProfileAuth(resolution.profile)
        except SnowflakeProfileError as exc:
            raise SnowflakeProfileError(
                f"{exc}\nProfile {resolution.profile!r} was used because it was {resolution.sources['profile']}. "
                f"{_picker._PICK_ANOTHER}"
            ) from exc
        backend = _Session(auth)
        base = auth.base_url  # The Connector's server URL, already in the form HTTPS calls use.
        host = base.split("://", 1)[1]
    return CredentialProvider(
        backend,
        host=host,
        base_url=base,
        database=resolution.database,
        schema=resolution.schema,
        profile=resolution.profile,
    )
