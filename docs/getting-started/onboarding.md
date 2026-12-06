
# Cortex Training Onboarding

## Sign up and activate trial account

* [Option 1](https://signup.snowflake.com/): AI Data Cloud trial account which comes with \$400 free credits, no credit card required, but the account will expire after 30 days. CoCo is not available for use in this account type currently. Can optionally convert your account to credit card billing later.  
  * Note: don’t change the defaults such as cloud provider: AWS  
* [Option 2](https://signup.snowflake.com/cortex-code?utm_cta=cortex-code-custom-trial-en-www-homepage-hero): CoCo account trial, which provides \$400 free credits for both CoCo and services like Cortex Training. Requires a credit card during setup and provides a CoCo account for \$20/mo until canceled.

Things to remember during setup you’ll need later:

* Your snowflake account URL, e.g., [https\://abcdef-ab12345.snowflakecomputing.com](https://abcdef-ab12345.snowflakecomputing.com)  
* Username and password you setup for your account

## Install cortex-training client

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

Copy/paste the [https\://abcdef-ab12345.snowflakecomputing.com](https://abcdef-ab12345.snowflakecomputing.com) style URL you received in your email earlier into the `Account address or Snowsight URL` prompt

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

```sh
# submit a sampling-only job for Qwen3-0.6B using 1xH200 GPU
ct submit model-catalog/models/qwen3-0.6b/standard/h200-inference-full.json
```

### Job monitoring

```sh
# interactive TUI to monitor job status
ct tui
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
