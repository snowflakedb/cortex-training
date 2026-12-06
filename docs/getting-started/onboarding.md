
# Cortex Training Onboarding

## Sign up and activate trial account

[Sign-up for a Snowflake trial account](https://signup.snowflake.com/), which comes with \$400 free credits for 30-days, no credit card required. You can later choose to upgrade your account by adding a credit card.

A few important things of note:

* During sign-up don’t change the defaults such as cloud provider (AWS).
* You will receive a Snowflake account URL via email, e.g., [https\://abcdef-ab12345.snowflakecomputing.com](https://abcdef-ab12345.snowflakecomputing.com), you'll need this later.
* Save your username and password you setup for your account.

## Install cortex-training client

Pre-requisite: 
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
again after you activate the account.

Provide the username you used during setup then proceed with quick setup defaults.

Your account may not be set up for cortex-training but if not the CLI will guide you on what info to send to us to activate it.

## After your Cortex Training account is active
Once you receive word that your account is active, try out the following things:

### Capacity check

```sh
# confirm that cortex-training is enabled on your account by checking available capacity
ct capacity
```

### Simple sampling-only job

Create a simple sampling-only job, you will be provided with a unique `JOB-ID` you can use later.

```sh
# submit a sampling-only job for Qwen3-0.6B using 1xH200 GPU
ct submit --type sampling --model Qwen/Qwen3.8-27B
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
ct --job-id <JOB-ID> generate --prompt "Give me 3 interesting facts about Sydney, be brief." --max-tokens 128
```

Tear down the job so you stop using your free credits, if you forget to do this it will tear down automatically after 30-min of being idle.
```sh
ct cancel <JOB-ID>
```

## Optional PAT-based authentication setup

The web browser-based authentication we setup previously is good to get you started but can expire and is not advised for long running jobs. To setup a longer persistent PAT (default 30 days) you can do this now via the CLI via: 

```sh
ct setup-pat
```

This will setup a new PAT-based connection that you can then login as your new default via:
```sh
ct login cortex-training-pat
```

## Run your first fine-tuning job

Follow the [end-to-end supervised fine-tuning (SFT) example](first-sft-run.md)
to train a model, save a checkpoint, and verify it with inference.
