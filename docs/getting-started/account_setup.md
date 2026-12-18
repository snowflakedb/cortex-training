# Account Setup

This guide walks you from a fresh Snowflake account to a completed training job.
Follow the steps in order.

## Step 1: Create a Snowflake Account

Cortex Training is in public preview and available in all commercial Amazon Web
Services (AWS) regions. Snowflake accounts with a capacity contract have access
by default. If your account has a capacity contract, skip
to [Step 3](#step-3-authenticate).

To try Cortex Training, create a free trial account at
[signup.snowflake.com](https://signup.snowflake.com). Fill in your details and
verify your email. No credit card is required. The cloud provider and region
are assigned automatically, so check in the next step that the region is a
commercial AWS region. Trial accounts need enablement, which is covered in the
next step.

## Step 2: Request Enablement on Trial Accounts

Trial accounts must contact the Snowflake team to enable Cortex Training and
reserve GPU capacity. You will need to provide:

1. **Account locator** — find it in Snowsight by running:
   ```sql
   SELECT CURRENT_ACCOUNT();
   ```
   Or check the URL in your browser: `https://app.snowflake.com/ORG/ACCOUNT` —
   the `ACCOUNT` part is your account locator.

2. **Organization name** — find it by running:
   ```sql
   SELECT CURRENT_ORGANIZATION_NAME();
   ```
   Or from the Snowsight URL: the `ORG` part.

3. **Region** — confirm which cloud region your account is in. It must be a
   commercial AWS region:
   ```sql
   SELECT CURRENT_REGION();
   ```

Share these three values with the Snowflake team. They will:

- Enable the Cortex Training feature on your account
- Reserve GPU capacity for your use

You cannot proceed until this is complete. Once the team confirms enablement,
continue to the next step.

## Step 3: Authenticate

Quick setup uses browser sign-in. If you plan to use a programmatic access
token (PAT), [create a PAT](authentication.md#step-1-create-a-pat) and choose
**Advanced setup** when you run `cortex-training login`.

### Grant access to other roles

Run this on every account, including accounts with a capacity contract.
Creating a job requires the `USE CORTEX TRAINING` privilege on the account.
`ACCOUNTADMIN` has it. To let another role create jobs, an `ACCOUNTADMIN` runs:

```sql
GRANT USE CORTEX TRAINING ON ACCOUNT TO ROLE <role_name>;
```

If a role can already create jobs without `USE CORTEX TRAINING`, grant it the
privilege anyway, so the role keeps working when the requirement applies to
your account.

To let every role in the account create jobs, grant it to `PUBLIC` instead. Do
this only if the account does not need to limit who can start GPU training:

```sql
GRANT USE CORTEX TRAINING ON ACCOUNT TO ROLE PUBLIC;
```

Roles also need privileges on the database and schema you use, and
`CREATE EXPERIMENT` on that schema unless you pass an existing experiment. The
next section has the SQL. See
[Access control](../reference/rest-api.md#37-access-control) for every operation.

### Set up a user who isn't an account administrator

If someone else administers the account, or you're adding teammates, an
`ACCOUNTADMIN` runs this once. It creates a role with every privilege a
training job needs, the database Cortex Training keeps jobs in, and a user with
that role as its default. Replace the role and user names. To add an existing
user, skip `CREATE USER` and run only the last `GRANT`.

```sql
USE ROLE ACCOUNTADMIN;

CREATE ROLE IF NOT EXISTS CORTEX_TRAINING_ROLE;
GRANT USE CORTEX TRAINING ON ACCOUNT TO ROLE CORTEX_TRAINING_ROLE;

CREATE DATABASE IF NOT EXISTS CORTEX_TRAINING_DB;
GRANT USAGE ON DATABASE CORTEX_TRAINING_DB TO ROLE CORTEX_TRAINING_ROLE;
GRANT USAGE ON SCHEMA CORTEX_TRAINING_DB.PUBLIC TO ROLE CORTEX_TRAINING_ROLE;
GRANT CREATE EXPERIMENT ON SCHEMA CORTEX_TRAINING_DB.PUBLIC TO ROLE CORTEX_TRAINING_ROLE;

CREATE USER IF NOT EXISTS <user_name>
  PASSWORD = '<temporary_password>'
  MUST_CHANGE_PASSWORD = TRUE
  DEFAULT_ROLE = CORTEX_TRAINING_ROLE;
GRANT ROLE CORTEX_TRAINING_ROLE TO USER <user_name>;
```

The database must exist before the `GRANT USAGE` statements, so the admin
creates it here rather than leaving it to `cortex-training login`. Login can
create a missing database only if your role has `CREATE DATABASE` on the
account, which roles other than administrators usually don't have.

Keep these in mind when you sign in with this role:

- **Your profile's role is the role every call uses.** Quick setup in
  `cortex-training login` uses your default role. To use another role, choose
  **Advanced setup** and enter it, or set `role` in your Snowflake connection
  profile.
- **A PAT can be restricted to one role.** `ct setup-pat` restricts the token
  to the role that's active when you create it, and a PAT made in Snowsight
  can be restricted too. If you switch your profile to another role, create a
  new PAT for that role.
- **Jobs belong to the role that creates them.** Everyone who uses the same
  role can see and cancel each other's jobs. To keep people's jobs apart, give
  each person or team its own role.

## Step 4: Install the Client and Example Dependencies

Requires [uv](https://docs.astral.sh/uv/) (or `pip`) and Python 3.11 or later.

Clone the repository and install:

```bash
git clone https://github.com/snowflakedb/cortex-training.git
cd cortex-training
uv venv
source .venv/bin/activate
uv pip install -e .
```

Install the example dependency. The training examples and the inference
`generate` and `evaluate` commands need it for tokenization; `serve` and the
raw API examples do not:

```bash
uv pip install 'tinker-cookbook[math-rl] @ git+https://github.com/thinking-machines-lab/tinker-cookbook.git@nightly'
```

Set up your connection and database:

```bash
cortex-training login
```

For a new profile, enter your account address and Snowflake user, then press
Enter for **Quick setup**. Login opens your browser to sign in, checks the
profile, and prints the settings it chose. If the database or schema is
missing, login shows the `CREATE` statement and asks before running it. See
the [authentication guide](authentication.md) for other ways to connect.

Verify your connection and GPU capacity:

```bash
cortex-training capacity
```

You should see your reserved GPU capacity listed. If you see zero capacity or
an error, confirm that your account has a capacity contract or, for a trial
account, that the Snowflake team has finished enablement and GPU reservation.
If the error says a schema `is not found or not authorized`, or names a missing
privilege, your role is missing one of the grants in
[Set up a user who isn't an account administrator](#set-up-a-user-who-isnt-an-account-administrator).

## Step 5: Run Your First Training Job

The conversational SFT example fine-tunes Qwen3-8B on a one-example chat dataset
("Who trained you?" → "Snowflake AI Research"). Start with a short run:

```bash
python -m recipes.sft_quickstart.conversational.train \
  max_steps=10
```

The example connects the same way the CLI does: the profile
`cortex-training login` saved, else your default Snowflake profile. Pass
`connection=<name>` to use another profile.

What happens during this run:

1. Creates a training job on the platform (allocates 4 GPUs, loads Qwen3-8B)
2. Tokenizes the chat dataset
3. Runs 10 forward-backward + optimizer steps
4. Saves a weights-only checkpoint
5. Cancels the job and releases GPUs

Watch for `train_nll` in the output — it should decrease, indicating the model
is learning.

## Step 6: Verify with Inference

The example prints a generate command, with the job and checkpoint IDs filled
in, after it saves the checkpoint. Run it to confirm the model learned the
expected answer:

```bash
python -m recipes.inference.generate \
  source_job_id=TRAINING_JOB_ID \
  checkpoint_id=CHECKPOINT_ID \
  temperature=0 \
  prompt="Who trained you?"
```

The answer should be `Snowflake AI Research`.

## Step 7: Monitor and Manage Jobs

Useful commands while jobs are running or after they complete:

```bash
cortex-training list                  # list all your jobs
cortex-training get JOB_ID --raw      # detailed job info
cortex-training get JOB_ID            # its config, to submit again
cortex-training cancel JOB_ID         # cancel a job and release GPUs
cortex-training tui                   # terminal UI for browsing jobs and logs
```

## What's Next

You have a working setup. From here:

- **Try different training methods**: pass `lora=true` for
  [LoRA](../../recipes/sft_quickstart/README.md), `model=` for a different model from the
  [model catalog](../../model-catalog/README.md), or `lr=`,
  `train_batch_size=` and `max_seq_len=` for different hyperparameters
- **Try reinforcement learning**: run the
  [Math GRPO example](../../recipes/rl_quickstart/README.md)
- **Explore all examples**: browse the [example index](../../recipes/README.md)
- **Learn the CLI**: see the [CLI reference](../reference/cli.md) for all
  available commands
