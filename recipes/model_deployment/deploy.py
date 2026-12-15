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

"""Deploy a model and stream a chat completion from its OpenAI-compatible endpoint.

Creates a model deployment from a spec (EVALUATION: a base model, a
weights-only checkpoint, or weights imported from a stage; PRODUCTION: a
registered model version), waits until it is READY, streams one reply, and drops the deployment unless
``keep_deployment=True``. A PRODUCTION deployment is called through the
account's default AI Gateway, SNOWFLAKE. Pass ``deployment=sf-ct-<UUID>`` to call an
EVALUATION deployment that is already running instead of creating one.
"""

from __future__ import annotations

import json
import logging
import sys
from collections.abc import Callable
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import chz
from cortex_training.credentials import credential_provider
from recipes.model_deployment.streaming import chat_messages
from recipes.model_deployment.streaming import complete_chat
from recipes.model_deployment.streaming import Refresh
from recipes.model_deployment.streaming import pat_headers
from recipes.model_deployment.streaming import stream_chat
from recipes.utils import resolve_example_connection

logger = logging.getLogger(__name__)
logging.getLogger("urllib3").setLevel(logging.WARN)

_EXAMPLE_DIR = Path(__file__).resolve().parent
DEFAULT_SPEC = "configs/base-model.json"
DEFAULT_GATEWAY = "snowflake"


@chz.chz
class Config:
    # Legacy JSON connection file. Omit it to use `connection` or the default profile.
    config: str | None = None
    # Snowflake connection profile name (connections.toml). Use config or connection, not both.
    connection: str | None = None
    # A deployment spec JSON file; relative paths are also looked up in this
    # example's directory.
    spec: str = DEFAULT_SPEC
    # Call a running EVALUATION deployment instead of creating one. It is never dropped.
    deployment: str | None = None
    keep_deployment: bool = False
    # Seconds to wait for READY; defaults to the connection's poll_timeout.
    timeout: float | None = None

    prompt: str = "Explain in three sentences why streaming responses feel faster."
    system: str | None = None
    max_completion_tokens: int = 256
    temperature: float = 0.7
    stream: bool = True
    request_timeout: float = 300.0


def load_spec(path: str) -> dict[str, Any]:
    """Read a deployment spec from ``path`` or from this example's directory."""
    candidate = Path(path).expanduser()
    if not candidate.is_file() and not candidate.is_absolute():
        candidate = _EXAMPLE_DIR / path
    return json.loads(candidate.read_text(encoding="utf-8"))


def _write_delta(text: str) -> None:
    # The reply goes to stdout as it arrives; status lines go to the log.
    sys.stdout.write(text)
    sys.stdout.flush()


def main(config: Config) -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    overrides = {"poll_timeout": config.timeout} if config.timeout is not None else {}
    resolved = resolve_example_connection(config.config, config.connection, **overrides)
    # The chat call signs in as the client does: with the same profile, however the
    # client chose it (connection=, CORTEX_TRAINING_CONNECTION, the saved profile).
    if resolved.profile is None:
        # No profile: an old JSON config (config= or CORTEX_TRAINING_CONFIG), or the CI
        # variables. Their PAT is sent as is, as before; it can't be refreshed.
        if not resolved.pat:
            raise ValueError(f"model_deployment needs a PAT, and {config.config or resolved.source} has none")
        _deploy_and_chat(config, resolved, lambda: pat_headers(resolved.pat), None)
        return
    # A profile signs in with its session (a PAT, a key pair, SSO).
    with credential_provider(resolved.profile, database=resolved.database, schema=resolved.schema) as creds:
        # Sign in now, before create_model_deployment: a run that cannot authenticate
        # its chat call must not start a deployment that holds GPUs.
        creds.headers()
        _deploy_and_chat(config, resolved, creds.headers, creds.refresh)


def _deploy_and_chat(
    config: Config, resolved: Any, headers: Callable[[], Mapping[str, str]], refresh: Refresh | None
) -> None:
    """Create (or use) the deployment, wait for READY, and chat with ``headers()``, fetched after the wait."""
    client = resolved.client

    created = config.deployment is None
    endpoint: dict[str, Any] = {}
    if created:
        spec = load_spec(config.spec)
        if spec.get("deployment", {}).get("class") == "PRODUCTION":
            # AI Gateway refuses a session token (HTTP 401), so the PAT is sent as is.
            if not resolved.pat:
                raise ValueError(
                    "this example calls a PRODUCTION deployment through AI Gateway with your profile's "
                    "programmatic access token (PAT), and this profile has none: use one that signs in "
                    "with a PAT (cortex-training setup-pat)"
                )
            headers, refresh = (lambda: pat_headers(resolved.pat)), None
        endpoint = client.create_model_deployment(spec)
        deployment_id = endpoint["deployment"]
        logger.info("Created %s; waiting for READY (this pulls the model and starts vLLM)", deployment_id)
    else:
        deployment_id = config.deployment
        # Refused before the READY wait, which can take up to poll_timeout.
        found = client.get_model_deployment(deployment_id)
        if found.get("deployment_class") == "PRODUCTION":
            raise ValueError(
                f"{deployment_id} is a PRODUCTION deployment: call it through AI Gateway with model "
                f"{found.get('model') or deployment_id}, as in the model deployment guide"
            )
        logger.info("Using running deployment %s", deployment_id)

    try:
        ready = client.wait_for_model_deployment(deployment_id)
        if "model" in endpoint:
            # PRODUCTION: called by its full name through the default AI Gateway.
            base_url = f"{client.base_url}/api/v2/aigateways/{DEFAULT_GATEWAY}/v1"
            model = endpoint["model"]
        else:
            base_url = ready.get("base_url") or client.model_deployment_base_url
            model = deployment_id
        logger.info("%s is READY at %s", deployment_id, base_url)

        call = stream_chat if config.stream else complete_chat
        kwargs: dict[str, Any] = {"on_delta": _write_delta} if config.stream else {}
        result = call(
            base_url,
            # Fetched now, after the READY wait (up to half an hour), not before it.
            headers(),
            refresh=refresh,
            model=model,
            messages=chat_messages(config.prompt, config.system),
            max_completion_tokens=config.max_completion_tokens,
            temperature=config.temperature,
            verify_ssl=resolved.verify_ssl,
            timeout=config.request_timeout,
            **kwargs,
        )
        if config.stream:
            sys.stdout.write("\n")
        else:
            _write_delta(result.text + "\n")
        completion_tokens = (result.usage or {}).get("completion_tokens")
        if result.time_to_first_token is not None:
            logger.info(
                "First token after %.2fs; %s completion tokens in %.2fs (finish_reason=%s)",
                result.time_to_first_token,
                completion_tokens,
                result.total_seconds,
                result.finish_reason,
            )
        else:
            logger.info(
                "Reply in %.2fs; %s completion tokens (finish_reason=%s)",
                result.total_seconds,
                completion_tokens,
                result.finish_reason,
            )
    except BaseException:
        if created and not config.keep_deployment:
            # Never let a failed drop replace the error that got us here.
            try:
                _drop(client, deployment_id)
            except Exception:
                logger.exception(
                    "Could not drop %s; it may still hold GPUs. Drop it with: "
                    "cortex-training model-deployment drop %s",
                    deployment_id,
                    deployment_id,
                )
        raise
    if not created:
        return
    if config.keep_deployment:
        logger.info(
            "Leaving %s running; drop it with: cortex-training model-deployment drop %s",
            deployment_id,
            deployment_id,
        )
    else:
        _drop(client, deployment_id)


def _drop(client: Any, deployment_id: str) -> None:
    dropped = client.drop_model_deployment(deployment_id)
    if dropped.get("dropped"):
        logger.info("Dropped %s", deployment_id)
    else:
        # A FAILED or TERMINATED deployment the service can't end: it holds no GPUs.
        logger.info("%s is %s and holds no GPUs", deployment_id, dropped.get("status"))

if __name__ == "__main__":
    chz.nested_entrypoint(main)
