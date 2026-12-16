# Load Multiple Source Models (`source_models`)

Use `source_models` on a sub-job when you want to initialize more than one model
source at job creation, such as serving a fine-tuned `primary` model together
with a speculative-decoding `draft` model, or loading a `draft` from an external
Snowflake stage.

`source_models` is rolling out incrementally and must be enabled for your
Snowflake account. Accounts that do not have `source_models` enabled continue to
use `source_checkpoint_info` with no changes required.

## Choosing between `source_checkpoint_info` and `source_models`

| Scenario | Recommended field | Account availability |
|---|---|---|
| Single checkpoint or single external-weights `primary` | `source_checkpoint_info` | All accounts (external weights require external-weight import) |
| Base `model_name` + Cortex Training DFlash2 draft checkpoint | `source_checkpoint_info` + `speculative_config.from_source_checkpoint: true` | All accounts |
| Fine-tuned `primary` + speculative `draft` (checkpoints and/or external stages) | `source_models` (`role: "primary"` + `role: "draft"`) | Accounts with `source_models` enabled |
| External-stage DFlash2 `draft` on base or fine-tuned `primary` | `source_models` (`role: "draft"` + optional `role: "primary"`) | Accounts with `source_models` enabled |
| Single `primary` using the unified list format | `source_models` (`role: "primary"`) | Accounts with `source_models` enabled |

Every entry in `source_models` names a unique `role` (`"primary"` or `"draft"`)
and exactly one source:

- A Cortex Training checkpoint: `{"role": "...", "source_job_id": "...", "checkpoint_id": "..."}`
- External safetensors weights on a Snowflake stage: `{"role": "...", "external_stage_path": "@DB.SCHEMA.STAGE/path"}`

When `source_models` does not include a `"primary"` entry, the sub-job loads
base weights from `model_name`.

## Python SDK

Pass `source_models` to `SubJobConfig.sampling_job(...)` or
`SubJobConfig.training_job(...)`:

```python
from cortex_training import CortexTrainingClient, SubJobConfig

client = CortexTrainingClient.from_configs(connection="training")

sampling = SubJobConfig.sampling_job(
    model_name="Qwen/Qwen3.6-35B-A3B",
    max_seq_len=4096,
    n_gpus=8,
    extra_sampling={
        "vllm_config": {
            "speculative_config": {
                "method": "dflash",
                "num_speculative_tokens": 15,
            }
        }
    },
    source_models=[
        {
            "role": "primary",
            "source_job_id": "TRAINING_JOB_ID",
            "checkpoint_id": "cp_000100",
        },
        {
            "role": "draft",
            "external_stage_path": "@MY_DB.MY_SCHEMA.MODEL_IMPORT/dflash-draft",
        },
    ],
)
job_id = client.create_job(sub_jobs=[sampling])
client.wait_for_job(job_id)
```

For a training sub-job initialized from external weights or a checkpoint with
`source_models`, pass a single `"primary"` entry to
`SubJobConfig.training_job(..., source_models=[{"role": "primary", ...}])`.

To stay compatible with accounts that do not have `source_models` enabled,
continue passing `source_checkpoint_info={...}` instead of `source_models`.

## CLI (`cortex-training submit`)

The repository includes an example create-job body at
[`recipes/api_quickstart/source-models-sampling.json`](../../../recipes/api_quickstart/source-models-sampling.json).
Replace the checkpoint IDs and stage path, validate offline, and submit:

```bash
ct submit --dry-run recipes/api_quickstart/source-models-sampling.json
ct submit recipes/api_quickstart/source-models-sampling.json --wait
```

## Recipes

Both `recipes.inference.serve` and `recipes.dflash2.evaluate` keep the legacy
`source_checkpoint_info` wire format by default so existing commands continue to
work on all accounts, and switch to `source_models` when you supply a multi-source
combination, an external draft stage, or `use_source_models=true`.

### `recipes.inference.serve`

```bash
# Legacy path (all accounts): single primary checkpoint
python -m recipes.inference.serve \
  model=MODEL context=CONTEXT hardware=HARDWARE lora=LORA \
  source_job_id=TRAINING_JOB_ID checkpoint_id=cp_000100

# source_models path (enabled accounts): fine-tuned primary + external DFlash2 draft
python -m recipes.inference.serve \
  model=MODEL context=CONTEXT hardware=HARDWARE lora=LORA \
  source_job_id=TRAINING_JOB_ID checkpoint_id=cp_000100 \
  draft_stage_path=@MY_DB.MY_SCHEMA.MODEL_IMPORT/dflash-draft \
  num_speculative_tokens=15

# source_models path: base model + trained draft checkpoint
python -m recipes.inference.serve \
  model=MODEL context=CONTEXT hardware=HARDWARE \
  draft_job_id=DRAFT_JOB_ID draft_checkpoint_id=cp_000500 \
  num_speculative_tokens=15
```

### `recipes.dflash2.evaluate`

```bash
# Legacy path (all accounts): base target + trained draft checkpoint
python -m recipes.dflash2.evaluate prompts=heldout.jsonl \
  draft_job_id=DRAFT_JOB_ID draft_checkpoint_id=cp_000500

# source_models path (enabled accounts): fine-tuned primary + trained draft checkpoint
python -m recipes.dflash2.evaluate prompts=heldout.jsonl \
  primary_job_id=TARGET_JOB_ID primary_checkpoint_id=cp_000100 \
  draft_job_id=DRAFT_JOB_ID draft_checkpoint_id=cp_000500

# source_models path: external primary + external draft on Snowflake stages
python -m recipes.dflash2.evaluate prompts=heldout.jsonl \
  primary_stage_path=@MY_DB.MY_SCHEMA.MODEL_IMPORT/target \
  draft_stage_path=@MY_DB.MY_SCHEMA.MODEL_IMPORT/dflash-draft \
  num_speculative_tokens=15
```

## Constraints

- `source_models` and `source_checkpoint_info` are mutually exclusive on a
  sub-job.
- Do not set `vllm_config.speculative_config.from_source_checkpoint` together
  with `source_models`. The `"draft"` entry in `source_models` identifies the
  draft model directly, while `speculative_config` supplies `method` and
  `num_speculative_tokens`.
- Every entry must specify a distinct `role`.
- Training sub-jobs only accept a `"primary"` role.
- `source_models` is not yet supported on model deployments.
- Stage paths follow the same upload, encryption (`SNOWFLAKE_SSE`), and format
  rules as [Start a Job From Your Own Weights](../training/external-weights.md).
  For `source_models`, the job owner's primary role alone must have read access
  to every checkpoint and external stage; access granted only through a
  secondary role is rejected. Jobs whose source cannot be accessed or whose
  credentials cannot be minted report `source_model_unavailable` or
  `source_model_mint_failed`.
- When you relaunch a job created with `source_models` via
  `cortex-training get JOB_ID` or `create_job_body_from_job()`, external stage
  entries appear with `"external_stage_path": null` for you to fill in before
  submitting. See [REST API section 8.4](../../reference/rest-api.md#source_models).
