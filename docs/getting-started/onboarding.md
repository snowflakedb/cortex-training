
# Cortex Training Onboarding

## Sign up and activate trial account

[Sign up for a Snowflake trial account](https://signup.snowflake.com/), which comes with \$400 free credits for 30 days, no credit card required. You can later choose to upgrade your account by adding a credit card.

A few important things of note:

* During sign-up don’t change the defaults such as cloud provider (AWS).
* You will receive a Snowflake account URL via email, e.g., `https://ORG-ACCOUNT.snowflakecomputing.com`, you'll need this later.
* Save the username and password you set up for your account.

## Install cortex-training client

Prerequisites:
* Make sure you have `uv` installed, if you don't [follow instructions from Astral](https://docs.astral.sh/uv/getting-started/installation/).
* macOS / Linux / [WSL](https://learn.microsoft.com/en-us/windows/wsl/install) is assumed, Windows is not currently supported.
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

When creating your profile, choose **Use an existing Snowflake account** and
paste the account URL from your signup email into the
`Account address or Snowsight URL` prompt. If you still need a trial account,
choose **Create a new trial account** or run `ct signup`. Run `ct login`
again after you activate your trial account using the signup email.

Enter your Snowflake username, accept the **Quick setup** defaults, and sign in
when your browser opens.

If your account needs Cortex Training enablement, email the account details
printed by `ct login` to `cortex-training@snowflake.com`. Once Snowflake confirms
enablement, run the `ct login NAME` command printed by the CLI to resume setup
with your saved profile.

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
Watch your job spin up from `PLACING` -> `INITIALIZING` -> `RUNNING`.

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
