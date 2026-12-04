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

"""Run a command with a connection in the ``ARCTIC_CORTEX_*`` variables other tools read.

Tools such as the Arctic Platform launcher (used by the OpenHands, SkyRL,
Harbor and prime-rl recipes) don't use this client: they read a host,
database and schema from the environment, and sign in with the profile named in
``ARCTIC_CORTEX_CONNECTION`` or the programmatic access token (PAT) in
``ARCTIC_CORTEX_PAT``. This sets them, for the profile Cortex Training uses, in
the command it starts::

    python -m cortex_training.env -- bash run_qwen3_0.6b_gsm8k_grpo_cortex.sh
    python -m cortex_training.env connection=NAME -- <command and its arguments>
    python -m cortex_training.env pat=no -- <command>   # the profile name only, no token

For now, a profile's PAT is passed too (``pat=yes``, the default), with a
warning, for launchers that only read ``ARCTIC_CORTEX_PAT``; that will stop in a
future release. With no profile (CI), ``CORTEX_TRAINING_HOST`` and
``CORTEX_TRAINING_PAT`` are passed as the host and PAT. A PAT is only ever in
that command's environment: it isn't printed, logged, or left in your shell.
On POSIX the command replaces this process, so it gets signals such as Ctrl-C
directly. It reads only local files.
"""

from __future__ import annotations

import os
import subprocess
import sys
from collections.abc import Callable
from collections.abc import Mapping
from collections.abc import Sequence
from typing import TextIO

from cortex_training.connection import launcher_target

USAGE = (
    "usage: python -m cortex_training.env [connection=NAME] [pat=yes|no] -- COMMAND [ARG ...]\n"
    "Runs COMMAND with ARCTIC_CORTEX_HOST, _DATABASE, _SCHEMA and _CONNECTION set from the profile\n"
    "Cortex Training uses (or connection=NAME), and _PAT for a profile that signs in with one\n"
    "(pat=no leaves it out). The PAT is never printed.\n"
)

# Every variable this sets: inherited values are removed first, so none leaks into the command.
_EXPORTED = (
    "ARCTIC_CORTEX_HOST", "ARCTIC_CORTEX_DATABASE", "ARCTIC_CORTEX_SCHEMA",
    "ARCTIC_CORTEX_PAT", "ARCTIC_CORTEX_CONNECTION", "ARCTIC_CORTEX_BASE_URL",
)


def _exec(command: Sequence[str], env: Mapping[str, str]) -> int:
    """Run ``command`` with ``env``: replace this process on POSIX, else wait for it."""
    if os.name == "posix":
        os.execvpe(command[0], list(command), dict(env))  # Doesn't return.
    return subprocess.call(list(command), env=dict(env))


def main(
    argv: Sequence[str] | None = None,
    *,
    stderr: TextIO | None = None,
    run: Callable[[Sequence[str], Mapping[str, str]], int] = _exec,
) -> int:
    """Run the command after ``--`` with the connection's variables; return its exit code."""
    stderr = stderr or sys.stderr
    args = list(sys.argv[1:] if argv is None else argv)
    if "--" not in args or args.index("--") == len(args) - 1:
        stderr.write(USAGE)
        return 2
    split = args.index("--")
    options, command = args[:split], args[split + 1 :]
    connection, pass_pat = None, True
    for arg in options:
        name, _, value = arg.partition("=")
        if name == "connection" and value:
            connection = value
        elif name == "pat" and value in ("yes", "no"):
            pass_pat = value == "yes"
        else:
            stderr.write(f"error: unknown argument {arg!r}\n{USAGE}")
            return 2
    try:
        target = launcher_target(connection)
    except (ValueError, OSError) as exc:  # The picker's and profile file's errors are ValueErrors.
        stderr.write(f"error: {exc}\n")
        return 1
    # Notes for an old connection form go to stderr, like every command's.
    for note in target.notes:
        stderr.write(f"warning: {note}\n")
    env = {name: value for name, value in os.environ.items() if name not in _EXPORTED}
    env.update(
        ARCTIC_CORTEX_HOST=target.host,
        ARCTIC_CORTEX_DATABASE=target.database,
        ARCTIC_CORTEX_SCHEMA=target.schema,
    )
    if target.profile is not None:
        env["ARCTIC_CORTEX_CONNECTION"] = target.profile
    # With no profile (CI), the PAT is the only way to sign in; a profile's is passed only with pat=yes.
    passes_pat = target.pat is not None and (target.profile is None or pass_pat)
    if passes_pat:
        env["ARCTIC_CORTEX_PAT"] = target.pat
    if target.profile is None:
        stderr.write(f"Running {command[0]} with ARCTIC_CORTEX_* from {target.source}.\n")
    else:
        needs = "" if passes_pat else " (needs an Arctic Platform launcher that reads ARCTIC_CORTEX_CONNECTION)"
        stderr.write(f"Running {command[0]} with connection {target.profile!r} from {target.source}{needs}.\n")
        if passes_pat:
            stderr.write(
                "warning: passing your PAT to the launcher (ARCTIC_CORTEX_PAT) is deprecated and will stop in a "
                "future release; add pat=no to stop passing it now.\n"
                f"Update Arctic Platform (git pull); the launcher then signs in with connection {target.profile!r} "
                "and no token is passed.\n"
                "Run recipes the same way: python -m cortex_training.env -- <command>\n"
            )
    stderr.flush()
    try:
        return run(command, env)
    except FileNotFoundError:
        stderr.write(f"error: command not found: {command[0]}\n")
        return 127


if __name__ == "__main__":
    raise SystemExit(main())
