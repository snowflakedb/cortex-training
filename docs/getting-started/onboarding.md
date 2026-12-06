
# Cortex Training Onboarding

## Sign up and activate trial account

[Sign up for a Snowflake trial account](https://signup.snowflake.com/), which comes with \$400 free credits for 30 days, no credit card required. You can later choose to upgrade your account by adding a credit card.

A few important things of note that you will need later:

* During sign-up don’t change the defaults such as cloud provider (AWS).
* You will receive a Snowflake account URL via email, e.g., `https://ORG-ACCOUNT.snowflakecomputing.com`.
* Username and password info
  * If you connected your Google/Microsoft accounts directly your username will be your email username (without @gmail).

## Install cortex-training client

Prerequisites:
* [uv](https://docs.astral.sh/uv/getting-started/installation/)
* macOS / Linux / [WSL](https://learn.microsoft.com/en-us/windows/wsl/install), Windows is not currently supported
* python >= 3.11

```sh
# clone and install
git clone https://github.com/snowflakedb/cortex-training.git
cd cortex-training
uv venv
source .venv/bin/activate
uv pip install -e .

# confirm installation
ct --version
```

## Setup authentication

```sh
# setup cortex training auth
ct login
```

* Select 'use an existing Snowflake account', since you now have one.
* Paste the URL from your signup email into the `Account address or Snowsight URL` prompt.

* Provide the username you setup earlier and accept defaults from that point forward to go into quick setup.
Enter your Snowflake username, accept the **Quick setup** defaults, and sign in
when your browser opens.

* You will probably be prompted that your account needs Cortex Training enablement
  * Provide your account details via either email or onboarding form the account details
printed by `ct login` to `cortex-training@snowflake.com`.

* Once Snowflake confirms enablement, run the `ct login` command again to resume setup with your saved profile.

* You may now be prompted to create a database/scheme for your account, just accept the defaults here unless you have a preference.

## After your Cortex Training account is active

### Capacity check

```sh
# confirm that cortex-training is enabled on your account by checking available capacity
ct capacity
```

### Simple sampling-only job

```sh
# Submit a sampling-only job for Qwen3.8-27B on one H200 GPU.
ct submit --type sampling --model Qwen/Qwen3.8-27B --replicas 1
```

Copy the `job_id` from the submit output into `JOB_ID` in the same shell.

```sh
JOB_ID='paste-your-job-id-here'
```

### Job monitoring
Watch your job spin up from `PLACING` -> `INITIALIZING` -> `RUNNING`. You can click through on your job-id and sampling sub-job to see status, config, and server log details.

```sh
# interactive TUI to monitor job status
ct tui
```
### Generate and tear down
After you see via the TUI that your job is `RUNNING` you can start interacting with it.

```sh
ct --job-id "$JOB_ID" generate --prompt "Give me 3 interesting facts about Sydney, be brief." --max-tokens 128
```

Tear down the job so you stop using your free credits, if you forget to do this it will tear down automatically after 30 minutes of being idle.
```sh
ct cancel "$JOB_ID"
```

## Optional PAT-based authentication setup

For long-running workflows that need to keep making CLI or API calls, you can
set up a programmatic access token (PAT). Press Enter at the lifetime prompt to
accept the 30-day default.

```sh
ct setup-pat
```

The command verifies the PAT and automatically selects the new profile for
future Cortex Training calls. Snowflake requires a network policy (or an
authentication policy that allows PATs without one) for PAT sign-in; see
[Network policy requirement](authentication.md#network-policy-requirement) if
verification fails.

## Run your first fine-tuning job

Follow the [end-to-end supervised fine-tuning (SFT) example](first-sft-run.md)
to train a model, save a checkpoint, and verify it with inference.
