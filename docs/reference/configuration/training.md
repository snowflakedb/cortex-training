# Training Configuration

The examples take two separate things:

- `connection=` or `config=` — the Snowflake connection. Omit both to use the
  same resolution as the CLI (see [Set up the client](../../getting-started/setup.md)).
  `config=` is an older JSON connection file; it still works and will be
  deprecated in a future release (see
  [Older Connection Methods](../cli.md#older-connection-methods)).
- The job — a create-job body holding the whole training configuration. The
  example builds it from the [model catalog](../../../model-catalog/README.md),
  or takes your own file with `job_config=`; see
  [How an example builds its job](../../../recipes/README.md#how-an-example-builds-its-job).

The job holds the server-side configuration of the workers:

- Model, precision, and provider (`model_name`, `dtype`, `model_provider`)
- GPU count and parallelism (`n_gpus`, `ep_size`)
- Sequence length and batch shape (`max_seq_len`, `train_batch_size`, `ds_config`)
- Optimizer and gradient clipping (`optimizer`, `gradient_clipping`)
- LoRA or full-parameter method (presence of `peft_config`)

The `name=value` command-line arguments of the single-model examples fall into
four groups (distillation has student and teacher variants of the first two; see
its [options](../../../recipes/distillation/README.md#options)):

- Job selection: `model=`, `context=`, `hardware=` and `lora=` pick the catalog
  file, and `job_config=` replaces it with your own.
- Job-field overrides: `lr=`, `train_batch_size=` and `max_seq_len=`.
- Job lifecycle: `job_id=` attaches to a running job instead of creating one.
- Loop settings: dataset, step count, evaluation cadence, logging and
  experiment tracking.

Run an example module with `--help` to see its full list, or read its `Config`
class.

The job is posted as the create-job body with one exception: each
`peft_config` it carries is validated and rewritten into its canonical form
first, and an invalid one fails before anything is submitted. A `ds_config` with
ZeRO stage 3 also fails before submission; use stage 1 or 2. The client also
checks the [DeepSpeed batch settings](../../concepts/sizing-and-batching.md)
against `n_gpus` and `sp_size` before submission. Everything else,
`optimizer` included, is posted unchanged, so
[REST API section 8](../rest-api.md#8-create-job-schemas) is the authoritative
schema for its fields. To see a complete job with every field, write one with
`python -m recipes.utils` (see
[Create a job config from the command line](../../../recipes/README.md#create-a-job-config-from-the-command-line)).

## Learning rate precedence

When a learning rate appears in more than one place, the winning value is
decided in two stages:

1. **Job creation (lowest to highest priority):**
   1. The model catalog training file (`training_config.optimizer.lr`).
   2. The recipe's shared `overrides.json` (and `overrides-full.json` for
      full-parameter RL runs).
   3. Any task-specific `overrides.json` beside the entry point.
   4. The `lr=` command-line argument, which always wins over all files above.

   When you pass `job_config=`, that file replaces layers 1–3 (the catalog
   file, shared overrides, and any task-specific `overrides.json`), and `lr=`
   still overrides it.
2. **Runtime (`POST /{job_id}/step`):**
   - Passing `{"learning_rate": ...}` in a `/step` request overrides
     `training_config.optimizer.lr` (and any DeepSpeed LR scheduler configured on
     the job) for that step. Omitting it uses the job's configured optimizer or
     scheduler learning rate.
   - The RL quickstart runner passes the `learning_rate` read from its built job
     body on every `/step`. When attaching to an existing job with `job_id=`,
     pass matching `lr=` or `job_config=` so `/step` does not overwrite the
     attached job's learning rate with the default catalog/override value.

## Timeouts (`idle_timeout_seconds` and `poll_timeout`)

Two independent timeouts govern long-running jobs and slow steps (such as large
rollout batches or heavy client-side scoring):

- **`idle_timeout_seconds` (server-side job reclamation):** set on the
  create-job body (or `idle_timeout_seconds` in `CortexTrainingClient.create_job`).
  Defaults to `1800` seconds (30 minutes) of inactivity between API calls. Set
  to `0` to disable idle reclamation, or any integer from `300` to `604800` (7
  days). See [REST API `idle_timeout_seconds`](../rest-api.md#idle_timeout_seconds).
- **`poll_timeout` (client-side wait):** how long `CortexTrainingClient.poll_request`
  waits for a single async request (`/generate`, `/forward-backward`, `/save`,
  etc.) before raising `TimeoutError`. Defaults to `1800.0` seconds (30
  minutes); pass `poll_timeout=...` when constructing `CortexTrainingClient`.
