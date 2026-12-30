---
name: cortex-training-setup
description: "Check and fix a user's Cortex Training connection with the cortex-training CLI. Use when: setting up Cortex Training, checking which Snowflake profile, account, role or database cortex-training uses, a cortex-training command can't connect (403, PAT invalid, not enabled, schema not found), converting an old JSON connection config, a job is refused for USE CORTEX TRAINING or CREATE EXPERIMENT, or RL-training a model on a Harbor Hub dataset with cortex-training train. Triggers: cortex-training login, cortex-training status, connections.toml, which account, can't connect, convert old config, harbor hub, train on harbor."
---

# Cortex Training setup

Cortex Training connects with a standard Snowflake connection profile (the
`connections.toml` file the Snowflake CLI and Python Connector use). Help the
user see what it uses, confirm it works, and fix what doesn't.

## Rules

- **Never ask for, print, or store a token or password.** Don't read the
  `token`/`password` lines of `connections.toml` aloud or paste them anywhere.
- **Run only these commands yourself:** `cortex-training --version`,
  `cortex-training status`, `cortex-training account-info`, and
  `cortex-training capacity`. All are read-only. Training commands are in
  [harbor-hub-training.md](harbor-hub-training.md).
- **Hand interactive commands to the user**, to run in their own terminal:
  `cortex-training login`, `cortex-training login NAME`, and
  `cortex-training login --convert-legacy-config FILE`. They ask questions and
  can take a token as hidden input. After browser sign-in, the user can run
  `cortex-training setup-pat` to create a PAT, verify it, and switch Cortex
  Training to a new local PAT profile. The command asks for the PAT lifetime
  in days and defaults to 30 days.
  When creating a new profile, the default **Quick setup** uses browser
  sign-in (Snowflake OAuth), checks the profile, and summarizes the settings.
  **Advanced setup (custom settings / PAT auth)** lets the user customize the
  settings or use a programmatic access token.
- When creating a profile, login offers an existing Snowflake account or a
  new trial account. The user can also run `cortex-training signup` to open
  the trial signup page. If the browser can't open, use the URL the CLI
  prints. Run login again after activating the account.
- To help the user preview a catalog job, show
  `cortex-training submit --type sampling --model Qwen/Qwen3.8-27B --replicas 1 --dry-run`.
  Catalog submissions default to `standard` context and `h200` hardware.
  `--replicas` sets the replica count for catalog sampling jobs.
- For a smoke test on a running sampling job, show
  `cortex-training --job JOB_ID generate --prompt "Say hello." --max-tokens 64`.
  It prints generated text by default. Add `--raw` for the full JSON response.
- **Don't edit `connections.toml` or `config.json`** unless the user explicitly
  asks; show the change instead.
- **Don't create databases or grant privileges.** Show the SQL for an account
  admin to run.

## Step 1: Is the CLI installed?

```bash
cortex-training --version
```

If the command is missing, the user installs it:
`uv pip install git+https://github.com/snowflakedb/cortex-training.git`. If
`cortex-training status` (Step 2) is an unknown command, the installed version
is too old: reinstall the same way. If a command prints that this skill is out
of date, suggest `cortex-training skills install` to update it.

## Step 2: See what it uses (offline)

```bash
cortex-training status
```

It never signs in. It prints JSON with the same keys every time; read
`connection`, `profile`, `account`, `role`, `database`, `schema`, `usable` and
`warnings`.

| What you see | What to do |
|---|---|
| Exit code 2, "No Snowflake connection profile is set up" | Ask the user to run `cortex-training login` in their terminal. It sets up a profile, checks it, and saves it |
| `"connection": "profile"`, `"usable": true`, no `warnings` | Summarize the profile, account, role and database, then go to Step 3 |
| `"usable": false` | Explain the reason in `warnings` (for example "no user set"); suggest `cortex-training login` |
| `"connection": "config file"` or `"flags or environment"` | It uses an older connection method. Suggest the user converts it: `cortex-training login --convert-legacy-config FILE` (it keeps the old file) |
| A `warnings` entry about an environment variable | Explain which variable changes the result, and that `unset NAME` (bash/zsh) or `set -e NAME` (fish) removes it |

`--connection NAME`, `--database` and `--schema` work as with any command:
`cortex-training --connection NAME status`.

## Step 3: Confirm it connects

`cortex-training account-info` signs in with a Snowflake connection profile and
returns its `ACCOUNT_LOCATOR`, `ORGANIZATION_NAME`, and `REGION` as JSON. Use
`cortex-training --connection NAME account-info` to check a specific profile.

```bash
cortex-training capacity
```

Read-only. JSON with `capacity_by_hardware` means the profile signs in and
Cortex Training is enabled on the account. On an error, find it in
[troubleshooting.md](troubleshooting.md).

If login saves a new profile for an account awaiting enablement, ask the user
to email the account details it prints to `cortex-training@snowflake.com` to
request activation. Once enabled, they can run the displayed
`cortex-training login NAME` command. If the default database is missing, login
shows the SQL and asks before creating it. The database comes with the
`PUBLIC` schema.

## Step 4: Can the role create jobs?

That check runs in `cortex-training login`. Ask the user to run
`cortex-training login NAME` (NAME from `status`) and share what it printed:

- `✓ Role R can create training jobs`: ready.
- `! Role R can't create training jobs yet`, with GRANT statements: an
  account admin runs those GRANTs, then the user runs `login` again.
- `! Role R doesn't have USE CORTEX TRAINING yet`: jobs still start for now;
  suggest the admin runs the GRANT shown before it's enforced.
- `? Could not check …`: not an error; the job's own message will say if a
  privilege is missing.

## Train on a Harbor Hub dataset

Once setup works, the `train` command RL-trains a model on a Harbor Hub
dataset from one JSON file of settings. Follow
[harbor-hub-training.md](harbor-hub-training.md).

## More

- Harbor Hub training: [harbor-hub-training.md](harbor-hub-training.md)
- Errors and fixes: [troubleshooting.md](troubleshooting.md)
- Setup guide: <https://github.com/snowflakedb/cortex-training/blob/main/docs/getting-started/authentication.md>
- CLI reference: <https://github.com/snowflakedb/cortex-training/blob/main/docs/reference/cli.md>
