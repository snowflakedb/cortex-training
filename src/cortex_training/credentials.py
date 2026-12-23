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

# The longest an endpoint JWT may live; Snowflake accepts at most an hour.
MAX_JWT_LIFETIME = 3600
# The default stays under the maximum, for clock skew, until a live call shows an hour works.
DEFAULT_JWT_LIFETIME = 3000
# The key settings the Connector reads (it has no private_key_path).
_KEY_FIELDS = ("private_key_file", "private_key")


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

    def endpoint_jwt(self, lifetime: int = DEFAULT_JWT_LIFETIME) -> str:
        """A key-pair JWT for endpoints that take an API key, such as the OpenAI-compatible ones.

        It is signed with the profile's private key, as the Snowflake Connector
        signs its own, and is valid for ``lifetime`` seconds. Each call makes a
        new one; nothing is sent. A JWT can't be refreshed: a client that keeps
        one as a fixed ``api_key`` gets 401s once it expires, so call this
        again before then.

        Args:
            lifetime: Seconds the JWT is valid, from 1 to 3600; 3000 by default.

        Returns:
            The JWT, to send as ``Authorization: Bearer <JWT>``. It is a secret: never log it.

        Raises:
            ValueError: The provider's profile doesn't sign in with a key pair,
                its key can't be read, or ``lifetime`` is out of range.
        """
        self._require_open()
        if self.profile is None:
            raise ValueError("endpoint_jwt() needs a key-pair profile; the CI variables sign in with a PAT")
        return _key_pair_jwt(self.profile, lifetime)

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


def _signs_in_with_a_key_pair(values: Mapping[str, Any]) -> bool:
    authenticator = str(values.get("authenticator") or "").strip().lower()
    has_key = any(values.get(key) for key in _KEY_FIELDS)
    return authenticator == "snowflake_jwt" or (authenticator in ("", "snowflake") and has_key)


def _private_key(profile: str, values: Mapping[str, Any]) -> Any:
    """The profile's private key, loaded as the Connector loads it (a PEM file, or base64 DER inline).

    Like the Connector, ``private_key_file`` is opened with ``~`` expanded.
    """
    import base64

    from cryptography.hazmat.primitives.serialization import load_der_private_key
    from cryptography.hazmat.primitives.serialization import load_pem_private_key

    password = values.get("private_key_file_pwd")
    password = password.encode("utf-8") if isinstance(password, str) else password
    path = values.get("private_key_file")
    try:
        if path:
            from pathlib import Path

            data = Path(str(path)).expanduser().read_bytes()
            return load_pem_private_key(data, password=password)
        inline = values.get("private_key")
        if isinstance(inline, str):
            return load_der_private_key(base64.b64decode(inline), password=password)
    except (OSError, ValueError, TypeError) as exc:
        # The error names the file and the reason, never the key or its passphrase.
        where = f"its private key file {path}" if path else "its private_key"
        reason = exc.strerror if isinstance(exc, OSError) else type(exc).__name__
        raise ValueError(f"profile {profile!r}: can't read {where} ({reason}); check the file and private_key_file_pwd") from None
    raise ValueError(f"profile {profile!r} has no private_key_file or private_key")


def _key_pair_jwt(profile: str, lifetime: int = DEFAULT_JWT_LIFETIME) -> str:
    """A key-pair JWT for ``profile``, valid for ``lifetime`` seconds (see CredentialProvider.endpoint_jwt).

    Reads only local files; nothing signs in.

    Args:
        profile: A Snowflake connection profile that signs in with a key pair.
        lifetime: Seconds the JWT is valid, from 1 to 3600.

    Returns:
        The JWT. It is a secret: never log it.

    Raises:
        ValueError: The profile doesn't sign in with a key pair, its key can't
            be read or used, ``lifetime`` is out of range, or
            ``JWT_LIFETIME_IN_SECONDS`` changes it.
    """
    from cortex_training import _profiles

    if isinstance(lifetime, bool) or not isinstance(lifetime, int) or not 1 <= lifetime <= MAX_JWT_LIFETIME:
        raise ValueError(f"lifetime must be a whole number of seconds from 1 to {MAX_JWT_LIFETIME}")
    values = _profiles.read_profiles().get(profile)
    if values is None:
        raise ValueError(f"Snowflake connection profile {profile!r} does not exist")
    if not _signs_in_with_a_key_pair(values):
        raise ValueError(
            f"profile {profile!r} needs a key-pair profile (authenticator = \"SNOWFLAKE_JWT\" with "
            "private_key_file) to make an endpoint JWT; it signs in another way"
        )
    account, user = values.get("account"), values.get("user")
    if not account or not user:
        raise ValueError(f"profile {profile!r} needs an account and a user to make an endpoint JWT")
    from snowflake.connector.auth.keypair import AuthByKeyPair

    # The Connector's own claims (iss ACCOUNT.USER.SHA256:<fingerprint>, sub, iat, exp) and
    # signing; its default lifetime is 60 s, so it's set here.
    key = _private_key(profile, values)
    try:
        signer = AuthByKeyPair(private_key=key, lifetime_in_seconds=lifetime)
        token = signer.prepare(account=str(account), user=str(user))
    except Exception as exc:
        # The Connector's error type and number only: never the key, its passphrase, or a JWT.
        errno = getattr(exc, "errno", None)
        detail = f"{type(exc).__name__}{f' {errno}' if errno else ''}"
        raise ValueError(f"profile {profile!r}: the Snowflake Connector couldn't sign a JWT with its key ({detail})") from None
    # The Connector lets JWT_LIFETIME_IN_SECONDS change the lifetime: a longer JWT is over
    # the limit, and a shorter one would expire under a caller that asked for more.
    import jwt

    claims = jwt.decode(token, options={"verify_signature": False})
    if claims["exp"] - claims["iat"] != lifetime:
        raise ValueError(
            f"JWT_LIFETIME_IN_SECONDS is set and changes the JWT's lifetime to {claims['exp'] - claims['iat']} s "
            f"(asked for {lifetime} s); unset it"
        )
    return token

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
