# Cortex Training REST API Reference

> **Status.** This page is the customer-facing REST contract: the client in this
> repository codes against it, and it is the reference for anything a caller
> can observe.
>
> **Scope.** This document describes the customer-facing Cortex Training REST
> surface used by this repository's `CortexTrainingClient`. It covers REST paths,
> request framing, asynchronous polling, client-visible schemas, checkpoints,
> generation, operations, and logs.
>
> **Important distinction.** `CortexTrainingClient` is a low-level transport client.
> ArcticTraining may put additional keys such as `context` and `processing`
> inside a forward/backward batch, but those keys are backend contracts, not
> additional REST fields.

---

## 1. Core concepts

### 1.1 Jobs and sub-jobs

A job is the top-level lifecycle object. One job owns one or more typed
sub-jobs:

- `training`: model training, optimizer steps, saves, and runtime loads.
- `sampling`: generation and sampling-side operations.
- `log_probability`: a log-probability worker configuration.

Only `training` and `sampling` sub-jobs can be submitted. Both the Python
client and the CLI reject a `log_probability` sub-job before sending the
request, with the location-prefixed message
`log_probability sub-jobs are not currently supported`; the short alias
`log_prob` is rejected the same way.

The common RL layout is one training sub-job and one sampling sub-job in the
same job.

There is no dedicated public log-probability request method in the current
client. `fwd()` and `fwd_no_grad()` are aliases for the generic `forward`
operation; they are not separate REST endpoints.

### 1.2 Sub-job identifiers

Internal sub-job ids use:

```text
{job_id}:{sub_job_type}:{index}
```

`sub_job_type` is `training`, `sampling`, or `log_prob`, and `index` is the
zero-based occurrence of that type. Examples:

```text
b1fcb345:training:0
b1fcb345:sampling:0
b1fcb345:log_prob:0
```

The create-job `job_type` is `log_probability`, while its internal id segment
is `log_prob`.

### 1.3 Control and data planes

- Control-plane calls return their result synchronously: create, get, list,
  capacity, cancel, experiment metadata, and checkpoint metadata/export.
- Data-plane calls normally return a `request_id`: forward/backward, step,
  save, load, generate, weight sync, and generic operations that schedule work.
  Poll the request until it reaches a terminal state.
- Some generic operations are synchronous and return their result directly.

### 1.4 Supported models

The machine-readable source of truth for model availability, workflow support,
context limits, and recommended configurations is the model catalog under
[`model-catalog/models/`](../../model-catalog/models/): one folder per model,
holding a job file for each supported context, hardware, training or inference
sub-job, and LoRA or full mode. See the
[catalog README](../../model-catalog/README.md).

This API reference does not duplicate the model table. Run
`python model-catalog/validate_catalog.py` after changing the catalog.

---

## 2. Connection, authentication, and headers

### 2.1 Base URL

Paths in this document are relative to:

```text
https://{account_host}/api/v2/databases/{database}/schemas/{schema}/{endpoint}
```

`{account_host}` is the host the client connects to: the Connector's server URL
for a profile, or the PAT host (`--host`, `CORTEX_TRAINING_HOST`,
`from_pat(host=...)`). For a `*.snowflakecomputing.com` or
`*.snowflakecomputing.cn` host whose first label, the account name, contains
`_`, the client sends its REST calls to the hyphen form instead
(`myorg-my_acct.snowflakecomputing.com` becomes
`myorg-my-acct.snowflakecomputing.com`). Snowflake's certificates are wildcards
(for example, `*.snowflakecomputing.com`), and a wildcard can't match a name
containing `_`. Other hosts, such as `ml_team.example.com`, are left as they
are. The Snowflake Connector's own sign-in and artifact downloads keep the host
as given.

`CortexTrainingClient` defaults `endpoint` to `cortex-training`.

```python
client = CortexTrainingClient.from_configs(connection="training")
```

The SQL statements API used by execution-log download is outside this prefix:

```text
https://{account_host}/api/v2/statements
```

So is the account-level job list
([section 5.3](#across-the-account---get-apiv2endpoint)):

```text
https://{account_host}/api/v2/{endpoint}
```

If you point the client at a server that exposes the endpoint under a
different name, pass it explicitly: `endpoint="my-endpoint-name"`.

### 2.2 Authentication

A client built from a Snowflake connection profile
(`CortexTrainingClient.from_configs(...)`) uses the Snowflake Connector's
resolved REST origin and live session token:

```http
Authorization: Snowflake Token="<session-token>"
```

The client reconnects once and replays the request when Snowflake explicitly
reports that the session token expired. The profile is `connection=` if given,
else the one `cortex-training login` saved (`"profile"` in
`<Snowflake folder>/cortex-training/config.json`), else the Snowflake Connector's
default profile. The database is `database=`, else `CORTEX_TRAINING_DATABASE`,
else the profile's, else `CORTEX_TRAINING_DB`; the schema follows the same
order and defaults to `PUBLIC`.

When no profile exists, `from_configs()` uses `CORTEX_TRAINING_HOST` and
`CORTEX_TRAINING_PAT` (for CI), and sends:

```http
Authorization: Bearer <PAT>
X-Snowflake-Authorization-Token-Type: PROGRAMMATIC_ACCESS_TOKEN
```

TLS verification is enabled unless `verify_ssl=False` is passed.

### 2.3 Content types and framing

| Call | Request content type | Body |
|---|---|---|
| Control-plane calls, `step`, `save`, `load`, `operation` | `application/json` | JSON |
| `forward-backward` | `application/octet-stream` | DSSST1 safetensors frame, optionally split into DSSST1 request chunks |
| `generate` | `application/octet-stream` | DSSST1 safetensors frame, optionally split into DSSST1 request chunks |
| `generate-stream` | `application/octet-stream` | DSSST1 safetensors frame, sent in one request and capped at 60 MiB |

Raw `torch.save`/pickle is not the current binary protocol. See
[section 9](#9-dssst1-binary-wire-protocol).

### 2.4 Snowflake request id

Responses may include `x-snowflake-request-id`. Include it when diagnosing an
HTTP failure. When the response carries it, the Python client prefixes
raised HTTP errors with `[snowflake request id: <id>]`.

---

## 3. Status, polling, retries, and errors

### 3.1 Asynchronous request model

A scheduling call usually returns:

```json
{
  "request_id": "request-id",
  "job_id": "job-id"
}
```

Poll:

```text
GET /{job_id}/requests/{request_id}
```

`CortexTrainingClient.poll_request(job_id, request_id)` handles status normalization,
backoff, DSSST1 result decoding, and cursor-addressed result chunks.

A generate can also ask the server to hold the call until its result is ready,
so a short generation needs no poll. Only a server with waiting enabled holds
the call; any other answers right away with the plain handle, and the call
keeps the narrower retries of a waiting generate all the same. See
[Waiting for the result](#waiting-for-the-result-wait_seconds).

### 3.2 Job states

Customer-facing job states are:

| State | Meaning |
|---|---|
| `pending` | Waiting for placement |
| `placing` | Infrastructure is starting (waiting for GPUs) |
| `initializing` | Placed; Cortex Training is warming up (loading the model, starting engines) |
| `running` | Ready for data-plane calls |
| `cancelled` | Cancelled by the caller |
| `terminated` | Platform teardown completed |
| `failed` | Terminal failure; inspect `reason` |

`initializing` is split out from `placing` so callers can distinguish
"waiting for GPUs" from "warming up"; it is customer-visible and not
collapsed by the server. `wait_for_job()` treats it like `placing` — neither
`running` nor terminal — so it keeps polling.

Legacy or internal responses can contain `done`, `unknown`, or enum names such
as `JOB_STATE_RUNNING`. `wait_for_job()` lowercases and removes the
`JOB_STATE_` prefix internally.

`wait_for_job()` raises as soon as the job reaches `failed`, `cancelled`, or
`terminated` (also the legacy `done`, `completed`, `succeeded`, and
`canceled`), instead of polling until its timeout.

### 3.3 Request states

| State | Class |
|---|---|
| `pending` | In flight |
| `running` | In flight |
| `streaming` | In flight on a streaming backend |
| `done`, `completed`, `succeeded` | Success |
| `failed` | Failure |
| `cancelled`, `canceled` | Cancelled |

The REST API sends raw enum names such as `REQUEST_STATE_DONE`.
`poll_request()` normalizes them internally.

### 3.4 Poll timing

Defaults:

- Initial interval: `0.5` seconds.
- Backoff multiplier: `1.25`.
- Maximum interval: `6` seconds.
- Overall timeout: `1800` seconds.

All values are configurable on `CortexTrainingClient(...)`.

### 3.5 Retries

Every HTTP request has a default 30-second connect timeout and 600-second read
timeout. Callers can configure a shorter positive scalar or a `(connect, read)`
pair with `CortexTrainingClient(request_timeout=...)`.

The general request path retries connection/time-out failures and HTTP:

```text
307, 308, 404, 409, 429, 500, 502, 503, 504
```

TLS errors count as connection failures and are retried, except certificate
verification failures (an untrusted, expired, or mismatched certificate), which
fail the same way on every attempt and are raised immediately.

Redirects are never followed; a 307 or 308 is retried on the original URL.

A 404 is retried because a job can be briefly invisible right after it is
created. Two 404s are not retried, so they fail at once:

- A 404 whose body has error code `517601` ("Training job ... not found"),
  unless this client created that job in the last 120 seconds. A mistyped job
  id therefore fails immediately instead of after the full backoff.
- A `tail-logs` 404 or 410 for a job that has ended, or for a `sub_job_id` that
  is not one of the job's sub-jobs (see [section 7.8](#78-tail-logs)).

A 404 without a service error code, such as one from a gateway, is still
retried.

Capacity is the exception: it is attempted once with the shorter bounds
documented in [section 5.4](#54-capacity---get-capacity).

The default is ten retries after the first attempt, with exponential jitter.

Create-job uses the narrower connection-establishment retry predicate so an
ambiguous response does not accidentally create a second server-assigned job.

A generate sent with `wait_seconds` above `0` is retried only on failures that
come before any generation starts: a connection that could not be opened
(refused, or the connect timed out, the same test create-job uses), or HTTP
429, 404, 409, 307 or 308. A TLS handshake failure is not retried. The
job-not-found 404 exception above still applies, and a chunk-group 409
([section 9.3](#93-request-chunking)) is not retried. A 5xx, a read timeout, or
a reset after the request was sent is raised instead, because the server may already be
generating and a resend would run the generation twice. That includes 503 and
504: a gateway can return them after the backend already accepted the call. A
generate whose `wait_seconds` is `None` or `0` sends no wait and keeps the
retries above. See
[Waiting for the result](#waiting-for-the-result-wait_seconds).

### 3.6 Errors

Non-2xx responses are raised through `requests.Response.raise_for_status()`.
Because that call ignores 3xx, any 3xx response is raised first as an
`Unexpected redirect <status> for url: <url>` HTTP error. An error body
usually has this shape, where `code` and `error_code` hold the same value:

```json
{"code": "517602", "error_code": "517602", "message": "description", "request_id": "<id>"}
```

A failure relayed from the service's training backend, such as an unsupported
hardware type, has code `517604` and a message that starts
`Cortex training <operation> failed:`. A body may instead hold validation
details:

```json
{
  "detail": [
    {"loc": ["body", "field"], "msg": "description", "type": "value_error"}
  ]
}
```

When a 4xx or 5xx body is a JSON error with a `code` or a `message`, the Python
client adds them to the end of the `requests.HTTPError` message that
`raise_for_status()` gives. The first object in the body with a `code` or a
`message` gives them, even when it is nested under another field. A string
`error`, as some gateways send, counts as the message, together with any
`error_description`, when that object has no `message`, or when no object in the
body has a `code` or a `message`. For the refusals the client recognizes, an
explanation with next steps follows on the lines under it:

```text
[snowflake request id: <id>] 400 Client Error: Bad Request for url: <url> (<code>): <message>
<explanation>
```

| Refusal | Explanation |
|---|---|
| 400, code `517602`, `Schema <database>.<schema> is not found or not authorized`, for the client's own database and schema | Which role can't find the database or schema, the statements that create them, and the grants that give the role access. The error is a `DatabaseAccessError`. From a client made by `for_job()`, and on the account-level job list, the path's database is not the client's: the error is a plain `HTTPError` with the service's code and message alone. |
| A message saying the job's Experiment can't be read, such as the 500 `Linked experiment is not found or not authorized for the training job`. A body with no message, such as plain text or a `detail` only, is read as text instead. | The role can't read the job's Experiment, where saved logs, GPU metrics and checkpoints live: ask for access to it, or use the role that created the job. |
| 401 on a request that sent a PAT, whatever its body, unless the answer carries one of the service's own codes (`5176xx`, as a 401 relayed from a running job's backend does) | The most common reasons Snowflake rejects a PAT, such as a user with no network policy. |

Any other refusal, such as a missing `CREATE EXPERIMENT` privilege or a stage
that can't be found ([section 3.7](#37-access-control)), shows the service's
code and message alone. An explanation always follows the service's message
and never replaces it. The CLI prints the same text, and the TUI shows the
same status, code, message and explanation on one line, without the URL.

Every `requests.HTTPError` the client raises for an answer also carries these
attributes: `server_code`, `server_message` (the message as the error shows
it), `snowflake_request_id`, and `explanation` (None when there is none). That
includes `DatabaseAccessError`, whose `explanation` is the schema explanation
under its first line. The chunk-group errors, `AccountJobListUnavailable`,
`InvalidPageToken` and a 3xx keep their own messages, so their `explanation`
is None. A message longer than 1,000
characters is cut and ends in `...`, and common credential patterns in it are
redacted. The error's `.response` is still the service's answer. A 3xx keeps
its `Unexpected redirect` text. A body that is not JSON, or has neither field,
adds no code or message to the error's text; a 401 on a request that sent a PAT
still gets its explanation.

Most data-plane calls and request polls require a `running` job. `tail-logs` is
the exception allowed during `placing`.

### 3.7 Access control

Each call runs as the role of the credential that signs it. A role needs a
privilege on the database and on the schema in the request path, for example
`USAGE` on both, and these further privileges for each operation:

| Operation | Required privileges |
|---|---|
| Create a job ([5.1](#51-create-job---post-)), including a model deployment | `USE CORTEX TRAINING` on the account. `CREATE EXPERIMENT` on the schema when `experiment_name` is omitted, or `MODIFY` on that experiment when it is named. |
| Create a job that imports from `external_stage_path` | The privileges above, plus `READ` on that stage. |
| Create a model deployment from another job's checkpoint | The privileges above. The role must also be the source job's owner role (the role that created it) and have a privilege on the source job's database and schema. |
| Get, cancel, list checkpoints, export or delete a checkpoint, experiment run, request status, and every training or generation call | The job's owner role (the role that created it). |
| List jobs ([5.3](#53-list-jobs---get-)) | Returns the jobs the role owns. |
| Capacity ([5.5](#55-capacity---get-capacity)) | None beyond the database and schema. The per-submitter breakdown counts only jobs the role can list. |
| List models ([5.4](#54-list-models---get-apiv2cortex-trainingmodels)) | None. |
| Chat completions on a deployment ([14](#14-model-deployments)) | The deployment's owner role. |

The owner role counts when it is the session's primary role, an active
secondary role, or inherited by one of them. A job belongs to the role that
created it, and that ownership cannot be granted to another role. To share
access, run the workload under one role.

`USE CORTEX TRAINING` is held by `ACCOUNTADMIN`. An `ACCOUNTADMIN` grants it to
the roles that create jobs:

```sql
GRANT USE CORTEX TRAINING ON ACCOUNT TO ROLE <role_name>;
```

If a role can already create jobs without `USE CORTEX TRAINING`, grant it the
privilege anyway, so the role keeps working when the requirement applies to
your account.

To let every role in the account create jobs, grant it to `PUBLIC`. Do this
only when the account does not need to limit who can start GPU training:

```sql
GRANT USE CORTEX TRAINING ON ACCOUNT TO ROLE PUBLIC;
```

A request without a required privilege is refused with the status below. Where
the cause is a missing privilege on something that may also not exist, the
response is the same either way, so it does not reveal whether the object
exists.

| Cause | Status and code | Message |
|---|---|---|
| No `USE CORTEX TRAINING` (job creation) | 403, code `003001` | `... Your primary role <role> must have USE CORTEX TRAINING granted on ACCOUNT <account>.` |
| Database or schema in the path not accessible | 400, code `517602` | `Schema <database>.<schema> is not found or not authorized` |
| No `CREATE EXPERIMENT` on the schema | 400, code `517602` | `CREATE EXPERIMENT privilege required on schema <schema>` |
| Named experiment not accessible | 400, code `517602` | `Experiment <name> not found or not authorized` |
| No `MODIFY` on the named experiment | 400, code `517602` | `MODIFY privilege required on experiment <experiment>` |
| External stage not accessible, or no `READ` on it | 400, code `517602` | `Stage <stage> is not found or not authorized` |
| Job not owned by the role, or not found | 404, code `517601` | `Training job <job_id> not found in <schema>` |
| Source checkpoint for a model deployment not accessible | 404, code `517601` | `Source job was not found or is not authorized for the active roles` |
| Chat completions: database, schema or deployment not accessible | 404 | `The requested model is not available.` |

Every 400 refusal shares code `517602`, which also covers other invalid
requests; match the message to tell them apart.

Chat completions report an inaccessible database or schema as 404, unlike the
management API's 400, so that an inference request cannot tell whether a
namespace exists.

---

## 4. Endpoint index

Paths are relative to the prefix in [section 2.1](#21-base-url).

| REST path | HTTP | Client method | Purpose |
|---|---|---|---|
| `/` | `POST` | `create_job`, `create_job_from_body` | Create a job |
| `/` | `GET` | `list_jobs` | List jobs, optionally filtered by status |
| `/api/v2/cortex-training/models` | `GET` | `list_models` | Account-level active models; not under the schema prefix |
| `/capacity` | `GET` | `get_capacity`, `get_capacity_breakdown` | Account reservation and GPU usage, optionally broken down |
| `/{job_id}` | `GET` | `get_job`, `wait_for_job` | Job and sub-job status |
| `/{job_id}:cancel` | `POST` | `cancel_job` | Cancel a job |
| `/{job_id}/experiment-run` | `GET` | `get_experiment_run` | Resolve experiment/run metadata |
| `/{job_id}/checkpoints` | `GET` | `list_checkpoints` | List checkpoints |
| `/{job_id}/checkpoints/{checkpoint_id}:export` | `POST` | `export_checkpoint` | Export checkpoint file links |
| `/{job_id}/checkpoints/{checkpoint_id}` | `DELETE` | `delete_checkpoint` | Delete a checkpoint |
| `/{job_id}/forward-backward` | `POST` | `forward_backward` | Submit forward plus backward |
| `/{job_id}/step` | `POST` | `step` | Submit an optimizer step |
| `/{job_id}/save` | `POST` | `save` | Save a checkpoint |
| `/{job_id}/load` | `POST` | `load` | Load a checkpoint into a running training job |
| `/{job_id}/generate` | `POST` | `generate` | Batch generation |
| `/{job_id}/generate-stream` | `POST` | `generate_stream` | Start polling-based streaming generation |
| `/{job_id}/operation` | `POST` | operation helpers | Generic routed operation |
| `/{job_id}/requests/{request_id}` | `GET` | `get_request_status`, `poll_request` | Poll async work |

The operation endpoint supports the operation types in
[section 7](#7-generic-operation-envelope).

Model deployments add no client-called path: the `*_model_deployment*` methods
use the job paths above, and a deployment serves under
`/inference/v1` ([section 14](#14-model-deployments)).

These calls are outside the Cortex Training prefix:

| REST path | HTTP | Client use | Purpose |
|---|---|---|---|
| `/api/v2/{endpoint}` | `GET` | `iter_jobs` | List jobs across the account ([section 5.3](#across-the-account---get-apiv2endpoint)) |
| `/api/v2/statements` | `POST` | artifact download methods | Resolve the current Snowflake identity |
| `/api/v2/statements` | `POST` | `cortex-training tui` | With a PAT, once the job list first shows jobs: the user and role it signs in as (`SELECT CURRENT_USER(), CURRENT_ROLE()`), for the line under the header. A profile asks on its Connector session instead |
| `/api/v2/statements` | `POST` | `cortex-training login --convert-legacy-config` | With the old config's PAT: look up its user and role (`SELECT CURRENT_USER(), CURRENT_ROLE()`), check the database with `SHOW DATABASES` / `SHOW SCHEMAS`, and, only after showing the SQL and asking, `CREATE DATABASE IF NOT EXISTS` |

---

## 5. Control-plane endpoints

### 5.1 Create job - `POST /`

Typed Python call:

```python
job_id = client.create_job(
    sub_jobs=[training_sub_job, sampling_sub_job],
    experiment_name=None,
    hardware="B200",
    idle_timeout_seconds=1800,
    pending_timeout_seconds=86400,
)
```

REST body:

```json
{
  "sub_job_configs": [
    {
      "job_type": "sampling",
      "model_name": "Qwen/Qwen3-1.7B",
      "inference_config": {
        "max_seq_len": 2048,
        "n_gpus": 1
      }
    }
  ],
  "experiment_name": "optional-experiment",
  "hardware": "B200"
  "idle_timeout_seconds": 1800,
  "pending_timeout_seconds": 86400
}
```

`sub_job_configs` must be a non-empty list carrying **zero or one** `training`
sub-job and any number of `sampling` sub-jobs. A second training sub-job is
rejected with `at most one training sub-job is supported per job`; the server
enforces the same rule for every caller. A `log_probability` (or `log_prob`)
sub-job is rejected client-side with
`sub_job_configs[INDEX].job_type: log_probability sub-jobs are not currently
supported`.

The typed path validates each `SubJobConfig`; `create_job_from_body()` checks the
outer body, the non-empty list, the training-sub-job count, and each sub-job's
`job_type` for the unsupported log-probability spellings before forwarding it.
It also normalizes every `peft_config` the body carries, rewriting it in
place and rejecting an invalid one before the request is sent (see
[section 8.2](#82-trainingconfig)), and rejects a training
`ds_config.zero_optimization.stage` of 3 or higher (ZeRO-3 is not supported).
Everything else in a raw body, `optimizer` included, is forwarded exactly as
given. `cortex-training submit` repeats those
checks so `--dry-run` fails the same way without a connection.

#### GPU hardware - `hardware`

Optional. One of `H200`, `B200`, or `B300`; every sub-job in the job runs on
that GPU type. Omitted means `H200`. Any other value is rejected — the typed
`create_job()` path raises `ValueError` before sending, and the server rejects
an unknown value on the raw `create_job_from_body()` path. The typed path also
accepts the `Hardware` enum (`Hardware.B200`) in place of the string.

See [GPU hardware](../concepts/hardware.md) for the job-level model and how
capacity is scoped per type.

#### `idle_timeout_seconds`

Optional. Bounds how long the job may sit idle before the server reclaims it.

| Value | Behavior |
|---|---|
| Omitted | Server default applies, currently 30 minutes. |
| `0` | Disables reclamation for this job. Not a zero-second timeout — the job is not reclaimed for being idle, though it can still be cancelled or terminated. |
| `300` through `604800` | Use that many seconds. |

Negative values, `1`-`299`, values above `604800`, and non-integers are rejected.

#### `pending_timeout_seconds`

Optional. Bounds how long the job may stay `pending` waiting for capacity before
it fails with reason `pending_timeout`.

| Value | Behavior |
|---|---|
| Omitted | Server default applies, currently 24 hours. |
| `300` through `604800` | Use that many seconds. |

There is no disable value: `0` is rejected, along with negatives, `1`-`299`,
values above `604800`, and non-integers.

When either field is set, Get job and List jobs echo it back; when omitted it may
be absent from those responses.

#### Access control for creating a job

Creating a job needs `USE CORTEX TRAINING` on the account, a privilege on the
database and schema in the path, and either `CREATE EXPERIMENT` on the schema
(`experiment_name` omitted) or `MODIFY` on the named experiment. See
[section 3.7](#37-access-control). Without `USE CORTEX TRAINING` the request is
refused with 403 before the body is checked.

Response:

```json
{"job_id": "job-id"}
```

### 5.2 Get job - `GET /{job_id}`

The response shape consumed by this repository is flat at each sub-job:

```json
{
  "job_id": "job-id",
  "status": "running",
  "reason": "",
  "reason_details": "",
  "created_at": "2026-07-20T18:00:00Z",
  "updated_at": "2026-07-20T18:01:00Z",
  "state_changed_at": "2026-07-20T18:01:00Z",
  "status_history": [
    {"status": "PENDING", "entered_at": "2026-07-20T18:00:00Z"},
    {"status": "PLACING", "entered_at": "2026-07-20T18:00:04Z"},
    {"status": "INITIALIZING", "entered_at": "2026-07-20T18:00:21Z"},
    {"status": "RUNNING", "entered_at": "2026-07-20T18:01:00Z"}
  ],
  "submitted_by": "SOME_USER",
  "owner_role": "SOME_ROLE",
  "sub_jobs": [
    {
      "sub_job_id": "job-id:training:0",
      "job_type": "training",
      "status": "running",
      "model_name": "Qwen/Qwen3-1.7B",
      "training_config": {
        "optimizer": {"name": "AdamW", "lr": 0.0001},
        "max_seq_len": 2048,
        "train_batch_size": 8,
        "n_gpus": 8
      }
    }
  ]
}
```

Each `sub_jobs[]` entry is the sub-job's config plus the `sub_job_id` and
`status` the service adds. On service versions that report it, once the job is
running the config is the sub-job's **effective** config: `job_type`,
`model_name`, `dtype`, `seed` (`null` when unset), any `source_checkpoint_info`,
and the `training_config` or `inference_config` the job runs with, the service's
defaults filled in (`null` for an optional field left unset). A key the service
did not use, such as a misspelled one, is not in it. Before the job runs, on
services that don't report it, and for model deployments, the entry is the
config as submitted, and its whole numbers may come back as floats
(`"n_gpus": 4.0`).

The record also has `hardware` (the default when none was set), `comment`
(`null` when none was set), and `idle_timeout_seconds` /
`pending_timeout_seconds` when they were set (see
[section 5.1](#51-create-job---post-)). It does not name the job's experiment;
see [section 5.7](#57-experiment-run---get-job_idexperiment-run).

#### Launching a job like another

`create_job_body_from_job(job, experiment_name=...)` turns a Get job record
into a CreateJob body for a job configured like it, which
`create_job_from_body()` takes as it is:

```python
from cortex_training import create_job_body_from_job

name = client.get_experiment_run(job_id)["experiment_name"]
body = create_job_body_from_job(client.get_job(job_id), experiment_name=name)
new_job_id = client.create_job_from_body(body)["job_id"]
```

The body has `hardware`, `comment`, `experiment_name`, `idle_timeout_seconds`,
`pending_timeout_seconds` and `sub_job_configs`, each with the value the job
runs with, and each sub-job has the record's fields plus `dtype`, `seed` and
`source_checkpoint_info`. A timeout the record lacks is the service's default
from [section 5.1](#51-create-job---post-) (1800 and 86400 seconds); a
`comment`, `dtype`, `seed` or `source_checkpoint_info` it lacks is `null`, as is
`experiment_name` when none is given. Given the job's own, the new job joins
that experiment as a new run. A model deployment, which can set neither, keeps
`pending_timeout_seconds` and `experiment_name` `null`. Left out are `job_id`
(the service rejects one on create), `sub_job_id`, `status`, `reason`, the
times, `status_history`, `submitted_by`, `owner_role` and `image_tag` (a new job
runs the current image). A sub-job started from external weights has
`source_checkpoint_info: {"external_stage_path": null}` to fill in, as the record
does not say which weights. Whole-number floats become integers. It raises
`ValueError` for a record with no sub-jobs or no `hardware` (the service could
not read the job). `cortex-training get JOB_ID` prints the same body, with the
job's experiment, and adds the record's `status_history` when it has one, which
`cortex-training submit` drops; `get --raw` prints the record.

`wait_for_job()` repeatedly calls this endpoint until `running`.

`state_changed_at` (UTC time the job entered its current `status`) is optional
and may be absent. The client reads it for the stalled-upload warnings in
[section 12.3](#123-persisted-stdout-download); without it, those warnings skip
the recent-start grace period and still require the sub-job to be `running`.
The TUI reads it too, for how long a job has been in its status and when an
ended job ended.

`status_history` lists every status the job has entered, oldest first, each with
the UTC time it entered it (`entered_at`, to the second). Each status lasts until
the next entry's `entered_at`; the last one is in progress until the job has
ended, and the status it ends in has no duration. A job that is cancelled,
terminated or fails spends its cleanup in `CANCELLING`, `TERMINATING` or
`FAILING`, while its `status` already reads `CANCELLED`, `TERMINATED` or
`FAILED`; its final entry is entered at `state_changed_at`, once the cleanup has
finished. A service that predates these cleanup entries folds the cleanup into
the final status, entered when the job stopped. Entries can share a time, and a
status the job skipped (`INITIALIZING` can be) has no entry. When the service did
not record a job's earlier statuses, the first entry is not `PENDING`. Statuses
are upper case (`RUNNING`); like `status`, read them without regard to case
([section 3.2](#32-job-states)). The field is absent from list responses
([section 5.3](#53-list-jobs---get-)), when `status` is `unknown`, when the
service has recorded none of the job's statuses, and from services or accounts
that don't report it. `get_job()` and `wait_for_job()` return it as sent.

`submitted_by` (submitting user's name) and `owner_role` (owning role's name)
are best-effort and may be absent, e.g. if the user/role has since been
dropped or the requesting role no longer has access to it. Both fields also
appear on each job entry returned by `list_jobs()`
([section 5.3](#53-list-jobs---get-)).

### 5.3 List jobs - `GET /`

Optional query:

```text
?status=running
```

REST response:

```json
{"jobs": [{"job_id": "job-id", "status": "running", "sub_jobs": []}]}
```

`CortexTrainingClient.list_jobs()` returns only the `jobs` list, not the outer object.
The client forwards the status string without validating an enum.

`status` takes one status. A service that supports it answers a request
filtered on an active one (`pending`, `placing`, `initializing`, `running`) from
the jobs in that status alone. On one that doesn't, and for the other statuses,
a filtered request reads every job in the schema as an unfiltered one does, and
returns only the matching rows. Its `pending` includes `placing` jobs. `active`
and comma lists match nothing, and `done` misses every job that has settled: ask
for `failed`, `cancelled` or `terminated` one at a time instead.
`cortex-training list --status` sends one such request per active status it
names, asking for `pending` for `placing`, and filters the rows itself; for any
other status it requests every job.

#### Across the account - `GET /api/v2/{endpoint}`

Lists the jobs the caller can see in every database and schema of the account,
newest first, one page at a time. The path is outside the per-schema prefix:
`https://{account_host}/api/v2/{endpoint}`. It returns 404 where account-level
listing is not enabled for the account. Jobs in dropped databases or schemas
are not listed. Every other job call stays on the per-schema routes.

Optional query parameters:

| Parameter | Value |
|---|---|
| `database` | Only jobs in this database. SQL identifier rules apply: an unquoted name is case-insensitive, a `"quoted"` one exact. A database the caller cannot see returns 400. |
| `schema` | Only jobs in this schema of `database`, by the same rules. Requires `database`: a schema name alone does not name one schema, and sending it without `database` returns 400. A schema the caller cannot see returns 400. |
| `status` | Comma-separated and case-insensitive: `pending`, `placing`, `initializing`, `running`, `failed`, `cancelled`, `terminated`, and the groups `active` (`pending` through `running`) and `terminal` (`failed`, `cancelled`, `terminated`). `pending` does not include `placing`. Any other value returns 400, `done` included: `cortex-training list --all --status done` sends `cancelled,terminated`, so the `done` that older jobs show is not listed. |
| `submitted_by` | Only jobs submitted by this user, by SQL identifier rules. Jobs with no recorded submitter never match, and an unknown user matches no jobs. |
| `created_after` | Inclusive lower bound on creation time: an RFC 3339 timestamp, or `YYYY-MM-DD` for midnight UTC. Must be earlier than `created_before`. |
| `created_before` | Exclusive upper bound on creation time, in the same forms. |
| `limit` | Page size, 1 to 1000. Defaults to 100. |
| `page_token` | The previous page's `next_page_token`. Send it with the same filters; different filters return 400. |

The creation bounds compare with the time the service recorded the job, which
can differ slightly from the job's `created_at`.

REST response:

```json
{
  "jobs": [
    {
      "job_id": "job-id",
      "database_name": "CORTEX_TRAINING_DB",
      "schema_name": "PUBLIC",
      "status": "RUNNING"
    }
  ],
  "next_page_token": "opaque-token"
}
```

Each job carries the per-schema list's fields plus `database_name` and
`schema_name`. A page can hold fewer than `limit` jobs, or none, and still carry
`next_page_token`; keep requesting until it is absent. The token is opaque and
sealed by the service: pass it back unchanged. A token the service can no
longer open, for example after it rotated the key that seals tokens, returns
400 `Invalid page_token`; start again from the first page. A job whose live
status cannot be read while `status` is set is left out, uncounted, so a page's
size is not a count of what matched.

| Answer | Meaning |
|---|---|
| 403 | Cortex Training is not enabled for the account, or its trial has ended; the per-schema routes answer the same. A 403 without the service's JSON error may come from a network policy or a proxy in front of the service. |
| 404 with an empty body | The service does not have this route yet. |
| 404 with JSON `Account-level job listing is not enabled for this account` | The route is there but not enabled for the account. |
| 405 with an empty body | The Cortex Training REST API is turned off for the account. |

`CortexTrainingClient.iter_jobs(...)` takes the same filters, with `page_size`
for `limit`, checks its arguments on the call, and yields jobs across pages as
you iterate. A `schema` without a `database` is refused before any request, as a
`ValueError`, rather than reaching the service's 400. It raises a 404 at once
instead of retrying it, and never creates the configured database. `CortexTrainingClient.list_jobs_page(...)` reads one
page instead: it takes the same filters plus `page_token`, and per-call
`max_retries` and `request_timeout`, and returns
`{"jobs": [...], "next_page_token": str | None}`. It raises 403, 404 and 405
at once as `AccountJobListUnavailable`, whose `reason` is `forbidden`,
`not_deployed`, `disabled` or `rest_disabled` by the table above, and the 400
`Invalid page_token` as `InvalidPageToken`; both subclass `requests.HTTPError`.
`for_job(job)` returns a client bound to a listed job's `database_name` and
`schema_name`; it borrows the parent's session and creates no database either.

The TUI's job list sends no `created_after`: it reads every job, back to the
first one made. It sends `database` (and `schema` with it) when a search names a
whole one, so that location's jobs are read whole rather than filtered out of
the newest jobs the walk reads; see the job list in `docs/reference/cli.md`. A
page of that list past the first (its `]`) adds `created_before`, one second
after the oldest job of the page before it, to the walk of its newest jobs, and
skips the jobs that page held, as the service bounds by a time it records that
can be a second off the `created_at` it returns. The read behind the list for
search walks from the end of page 1 the same way, by page token, to the end of
the list. A page token is only sent back with the filters it was made under, as
above.

### 5.4 List models - `GET /api/v2/cortex-training/models`

This account-scoped endpoint returns active models configured for new jobs.
It is not under the database and schema prefix. The server resolves the
account from the authenticated session:

```json
{"models": [{"name": "Qwen/Qwen3-8B"}]}
```

`CortexTrainingClient.list_models()` returns only the `models` list. The CLI
`models` command restores the server-shaped envelope. This response is policy
discovery, not a cache or capacity guarantee; a listed model can still wait for
weight synchronization or enough GPUs for a particular job shape.

### 5.5 Capacity - `GET /capacity`

This account-scoped endpoint takes no account id from the caller. The server
resolves the account from the authenticated session. Besides `hardware`
(below), an optional `breakdown` query parameter splits the usage numbers; see
[Breakdown](#breakdown---breakdown).

Optional query:

```text
?hardware=B200
```

`hardware` scopes the numbers to one GPU type and takes the same values as the
create-job field: `H200`, `B200`, or `B300`, defaulting to `H200` when omitted.
`get_capacity()` sends the parameter only when you pass one, and rejects an
unknown value client-side. The CLI `capacity` command, with no `--hardware`
flag, calls this endpoint once per type and wraps the results in
`capacity_by_hardware`.

A known type that the account does not support is rejected with `409` and code
`517604`, for example:

```json
{
  "code": "517604",
  "message": "Cortex training getCapacity failed: unsupported hardware \"B200\": supported hardware is H200, B300"
}
```

The CLI lists such types in `unsupported_hardware` instead of failing, and
fails on any other error.

The SDK attempts each capacity lookup once with at most a 10-second connect
timeout and a 30-second read timeout; a shorter configured request timeout still
wins. This endpoint is a fast control-plane read, so a silent network, proxy, or
service hop fails rather than blocking indefinitely.

```json
{
  "has_reservation": true,
  "max_total_gpus": 64,
  "reserved_gpus": 64,
  "in_use_gpus": 8,
  "pending_gpus": 16,
  "available_gpus": 40
}
```

- `has_reservation`: whether `max_total_gpus` is a *guaranteed* commitment
  rather than a best-effort per-account cap. When false, placement draws on the
  shared pool, so `available_gpus` is an upper bound.
- `max_total_gpus`: the account's GPU ceiling — its commitment when
  `has_reservation`, else its per-account cap. `-1` means no ceiling, `0` a real
  quota of zero, `> 0` the limit.
- `reserved_gpus` **(deprecated)**: use `max_total_gpus` with
  `has_reservation` instead.
- `in_use_gpus`: GPUs the account holds — `placing`, `initializing`, and
  `running` jobs. Queued work is not counted here; see `pending_gpus`.
- `pending_gpus`: GPUs requested by jobs still waiting for capacity
  (`pending`). Claims quota, so it reduces `available_gpus`.
- `available_gpus`: what a new job could start with now, `max_total_gpus −
  in_use_gpus − pending_gpus`, never below zero. When `has_reservation` is
  `true`, it is also capped at what the hardware can currently schedule, so a
  shortfall in your reserved capacity shows here.

Proto3 JSON may omit false or zero fields, so an account holding nothing under a
zero ceiling responds with literally `{}`. `get_capacity()` fills in the
documented defaults for all six keys.

#### Breakdown - `breakdown`

Optional. A comma-separated list of dimensions that split `in_use_gpus` and
`pending_gpus`:

| Dimension | Splits the usage by |
|---|---|
| `job_type` | Sub-job type |
| `submitted_by` | The user who submitted each job |

Names are case-insensitive; blanks and repeats are ignored. More than 8
names, or a name not matching `[a-z_]{1,32}`, is HTTP `400`. A well-formed
name the server does not know is listed in `unsupported_dimensions`. Without
the parameter the response has no `breakdown` key.

The breakdown is enabled per account. Until it is enabled for yours, each
requested dimension reports `DISABLED`. Example for `?breakdown=job_type,submitted_by`:

```json
{
  "has_reservation": true,
  "max_total_gpus": 64,
  "reserved_gpus": 64,
  "in_use_gpus": 44,
  "pending_gpus": 16,
  "available_gpus": 4,
  "breakdown": {
    "unsupported_dimensions": [],
    "job_count": 6,
    "truncated": false,
    "by_job_type": {
      "status": "OK",
      "groups": [
        {"job_type": "TRAINING", "in_use_gpus": 28, "pending_gpus": 16,
         "sub_job_count": 5},
        {"job_type": "SAMPLING", "in_use_gpus": 16, "pending_gpus": 0,
         "sub_job_count": 2},
        {"job_type": "LOG_PROBABILITY", "in_use_gpus": 0, "pending_gpus": 0,
         "sub_job_count": 0}
      ]
    },
    "by_submitted_by": {
      "status": "OK",
      "groups": [
        {"kind": "USER", "submitted_by": "YOUR_USER", "is_caller": true,
         "in_use_gpus": 24, "pending_gpus": 0, "job_count": 2},
        {"kind": "USER", "submitted_by": "SOME_USER", "is_caller": false,
         "in_use_gpus": 8, "pending_gpus": 16, "job_count": 2},
        {"kind": "OTHER", "in_use_gpus": 8, "pending_gpus": 0,
         "job_count": 1},
        {"kind": "UNATTRIBUTED", "in_use_gpus": 4, "pending_gpus": 0,
         "job_count": 1}
      ]
    }
  }
}
```

- `unsupported_dimensions`: always present, possibly empty.
- `job_count`: jobs behind `in_use_gpus` and `pending_gpus`, including those
  holding no GPUs. Present only when a dimension is `OK`.
- `truncated`: the account had more jobs than the server attributes one by
  one; the rest count as `UNATTRIBUTED`. Present only when a dimension is `OK`.
- `by_job_type` / `by_submitted_by`: present only when requested.

Each dimension has a `status` and `groups`. Every status comes with HTTP
`200` and the six totals unchanged:

| `status` | Meaning |
|---|---|
| `OK` | `groups` adds up to `in_use_gpus` and `pending_gpus`. |
| `DISABLED` | Not enabled for the account. `groups` is empty. |
| `UNAVAILABLE` | Cannot be computed for this request, including when the service does not support it yet. `groups` is empty. |

Read the split from `groups`; a newer service may add statuses.

`by_job_type.groups[]`: `TRAINING`, `SAMPLING` and `LOG_PROBABILITY` first,
then any other type (`UNSPECIFIED` or `UNKNOWN` when the service cannot name
it). A job counts under each of its sub-jobs' types. `log_probability`
sub-jobs and sub-jobs that set `multiplex_job_id` add 0 GPUs but count in
`sub_job_count`.

`by_submitted_by` names the submitter of every job the caller can see. Each
job counts in exactly one group:

| `kind` | Jobs |
|---|---|
| `USER` | Submitted by `submitted_by`, and visible to the caller. `is_caller` marks the caller's row. |
| `OTHER` | Not visible to the caller. |
| `UNATTRIBUTED` | No known submitter: none was recorded, the user no longer exists, or the job is past the `truncated` limit. |

`USER` rows come first, most GPUs (`in_use_gpus + pending_gpus`) first and
then by name, then `OTHER`, then `UNATTRIBUTED`. Find the caller's row by
`is_caller`, not position. The breakdown never contains job ids or database
or schema names.

`get_capacity_breakdown(hardware=None, *, dimensions=("job_type",
"submitted_by"))` sends this parameter. It keeps `groups` whenever the server
sends them and passes `status` through as sent. A missing `status` reads as
`OK` with groups and `UNAVAILABLE` without, and a dimension missing from the
response (including from a server without this parameter) is `UNAVAILABLE`.
It fills missing counts with `0` and always lists the three known job types
when there are groups. The CLI exposes it as
[`capacity --breakdown`](cli.md#capacity-breakdown).

### 5.6 Cancel job - `POST /{job_id}:cancel`

No body. Pending, placing, and running jobs enter cancellation. Repeating a
cancel while a job is cancelling or already cancelled is an idempotent success.
Terminated or failed jobs return a precondition/conflict-style error.

`cancel_job()` returns `None`.

### 5.7 Experiment run - `GET /{job_id}/experiment-run`

```json
{
  "experiment_name": "DB.SCHEMA.EXPERIMENT",
  "experiment_run_name": "RUN_NAME"
}
```

`fetch_execution_logs()` uses these values to locate the run's stage.

### 5.8 List checkpoints - `GET /{job_id}/checkpoints`

```json
{
  "checkpoints": [
    {
      "checkpoint_id": "global_step12",
      "global_steps": 12,
      "avg_loss": 0.83,
      "created_at": "2026-07-20T18:05:00Z",
      "checkpoint_type": "resumable"
    }
  ]
}
```

`list_checkpoints()` returns only the `checkpoints` list. The CLI exposes this
method with a required job id and restores the server-shaped JSON envelope:

```bash
cortex-training checkpoints JOB_ID
```

The command prints `{"checkpoints": [...]}`. As with other commands, compact
output is selected with the global option:

```bash
cortex-training --compact checkpoints JOB_ID
```

### 5.9 Export checkpoint

```text
POST /{job_id}/checkpoints/{checkpoint_id}:export
```

No body.

```json
{
  "checkpoint_id": "global_step12",
  "files": [
    {
      "filename": "model.safetensors",
      "url": "https://presigned.example/...",
      "size_bytes": 1073741824
    }
  ],
  "expires_at": "2026-07-20T19:05:00Z"
}
```

The URLs are short-lived.

The CLI command `cortex-training download-checkpoint JOB_ID CHECKPOINT_ID` with
`--output-dir DIRECTORY` lists checkpoints, calls this export endpoint, and
downloads the returned HTTPS links. It accepts repeated `--include` filename
globs and automatically resumes `.partial` files using HTTP Range requests.
The CLI always displays byte and file progress on stderr without
changing the JSON summary on stdout.
The server-provided `size_bytes` must be a non-negative integer or decimal
string; the CLI verifies the downloaded size before promoting a file. See
[Download a checkpoint](cli.md#download-a-checkpoint) for flags and output.

### 5.10 Delete checkpoint

```text
DELETE /{job_id}/checkpoints/{checkpoint_id}
```

No body, and none returned: `200`/`204` on success, so `delete_checkpoint()`
returns `None`. Unlike `:export`, this is a plain `DELETE` verb on the checkpoint
resource. A missing checkpoint is not treated as success — the server's status
(e.g. `404`) propagates as a raised error.

---

## 6. Data-plane endpoints

### 6.1 Forward/backward - `POST /{job_id}/forward-backward`

The body is a DSSST1 frame. The standard object is:

```python
{
    "args": (),
    "kwargs": {
        "input_ids": input_ids,
        "labels": labels,
    },
}
```

ArcticTraining can add backend-owned `context` and `processing` keys.

Build a basic frame with:

```python
payload = serialize_forward_backward_args(
    args=(),
    kwargs={"input_ids": input_ids, "labels": labels},
)
request_id = client.forward_backward(job_id, payload)
result = client.poll_request(job_id, request_id)
```

Or serialize an extended batch directly:

```python
from cortex_training import wire

payload = wire.dumps(
    batch,
    metadata={
        "response_options": {
            "format": "dssst1",
            "delivery": "chunked",
        }
    },
)
```

`forward_backward()` **always** wraps the frame in a DSSST1 request-chunk
envelope, even when it fits in a single chunk, so every logical operation has a
caller-generated identity for idempotent replay. Frames larger than 60 MiB are
split across several chunks. Each chunk is posted to the same path; only the
last response may carry the `request_id`. See
[section 9.3](#93-request-chunking).

**Router replay coordination belongs in frame operation metadata.** For requests that replay sampler routing, encode `router_replay` with `wire.dumps(..., metadata=...)` and use the sampling zone ID returned by bootstrap, not the public sampling sub-job ID. See [section 7.4](#74-bootstrap-router-replay) for the source/target mapping and encoding example.

Typical polled result:

```json
{
  "job_id": "job-id",
  "avg_loss": 1.0237,
  "metrics": {},
  "post_process_outputs": {}
}
```

The exact metrics are backend/loss dependent. The current ArcticTraining
forward/backward response assembler intentionally returns
`post_process_outputs` as an empty object; callers must not assume that
`compute_logprobs` appears there.

When the training sub-job sets `router_replay.mode = "best_effort"` (see
[section 8.2](#82-trainingconfig)), `metrics` of a forward/backward request that
carries router-replay ids also reports how the request's rows were routed. Each row is counted once, however rows are sharded across
data-parallel and sequence-parallel ranks. A "fresh" row is one whose routing
no sampling worker held, so the trainer's own MoE gate routed it.

| Key | Meaning |
|---|---|
| `router_replay/rows_sent` | Rows in the request that carried a router-replay id |
| `router_replay/rows_replayed` | Rows routed with the sampler's captured routing |
| `router_replay/rows_fresh` | Rows routed by the trainer's own gate |
| `router_replay/replayed_fraction` | `rows_replayed / rows_sent` (`0.0` for a request with no rows) |
| `router_replay/tokens_replayed` | Valid tokens in replayed rows (attention-mask count; the padded length when the request has no attention mask) |
| `router_replay/tokens_fresh` | Valid tokens in fresh rows (attention-mask count; the padded length when the request has no attention mask) |

In the default `"strict"` mode these keys are absent.

### 6.2 Optimizer step - `POST /{job_id}/step`

```json
{"learning_rate": 0.00002}
```

The field is optional. `step(job_id)` sends `{}`.

Immediate response:

```json
{"request_id": "request-id", "job_id": "job-id"}
```

Typical result:

```json
{"global_steps": 12, "last_lr": 0.00002}
```

`last_lr` may be a scalar or list depending on the backend.

When per-step peak-memory reporting is enabled (see
[section 8.5](#85-memory-diagnostics-settings)), the result also carries a
`peak_memory` object of byte counts:

```json
{
  "global_steps": 12,
  "last_lr": 0.00002,
  "peak_memory": {"gpu_peak": 123456789, "cpu_peak": 987654321}
}
```

`gpu_peak` is the job-wide maximum GPU high-water mark across ranks for the
current `/forward-backward` plus `/step` cycle; `cpu_peak` is rank 0's current
process RSS. The key is absent when the setting is disabled.

### 6.3 Save checkpoint - `POST /{job_id}/save`

```json
{
  "checkpoint_id": "optional-tag",
  "checkpoint_type": "weights-only"
}
```

Both fields are optional in the Python client request. When `checkpoint_type`
is supplied, the client lowercases and validates it as:

- `resumable`: training weights plus optimizer/training state.
- `weights-only`: Hugging Face-style model assets suitable for sampling
  initialization.

The backend default is `resumable`.

Compatibility caveat: `checkpoint_id` is not represented in the server's
`SaveRequest`, so a caller-selected value is not forwarded. Use the
server-assigned id from the result's `stage_path` or the job's checkpoint list
(below), rather than relying on a caller-selected value.

Immediate response:

```json
{"request_id": "request-id", "job_id": "job-id"}
```

On `release_20260903_175601`, the polled `weights-only` save result observed on
2026-09-07 carries no `checkpoint_id` key:

```json
{
  "job_id": "job-id:training:0",
  "stage_path": "s3://<stage>/.../checkpoints/cp_00000000-0000-4000-8000-000000000001/global_step1/",
  "checkpoint_path": "/tmp/dss.ray_dss/ds/job-<job-id>:training:0/weights-only",
  "checkpoint_tag": "global_step1",
  "version": 1.0
}
```

The durable checkpoint id is the `cp_<uuid>` path segment of `stage_path`
(`/checkpoints/(cp_[0-9a-fA-F-]+)/`), and `GET /{job_id}/checkpoints` lists the
same id with its `checkpoint_type` and `created_at`. Resolve the id from either;
`checkpoint_path` is a mount inside the saving job's containers and does not
resolve from any other job.

### 6.4 Runtime load - `POST /{job_id}/load`

```json
{
  "checkpoint_id": "global_step12",
  "source_job_id": "optional-source-job",
  "target_sub_job_id": "optional-job-id:training:0"
}
```

`checkpoint_id` is required. `source_job_id` loads from another job's checkpoint
store. `target_sub_job_id` routes the load to a specific training sub-job of the
session. The route is asynchronous:

```python
request_id = client.load(
    job_id,
    checkpoint_id="global_step12",
    source_job_id=source_job_id,
    target_sub_job_id=f"{job_id}:training:0",  # optional
)
result = client.poll_request(job_id, request_id)
```

When `target_sub_job_id` is omitted, the service routes the load to the
session's training sub-job (the historical behavior). When supplied, the sub-job
must belong to this session — otherwise the request fails with `400` — and must
be a training sub-job; loading into a non-training (e.g. sampling) zone is
rejected with `501`.

#### Discovering sub-job IDs

Sub-job IDs follow the format `{job_id}:{job_type}:{index}`, for example:
`b1fcb345:training:0`. To discover available training sub-jobs:

```python
job = client.get_job(job_id)
training_sub_jobs = [
    sj for sj in job["sub_jobs"] if sj["job_type"] == "training"
]
for sj in training_sub_jobs:
    print(f"ID: {sj['sub_job_id']}, DP size: {sj['training_config']['n_gpus']}")
```

#### When to use target_sub_job_id (load)

A job has at most one training sub-job, so omit `target_sub_job_id` to use the
default. Use it when you want explicit routing control — for example naming the
sub-job in tooling that must not rely on the server's default resolution. It
selects a training sub-job; the sampling-side selector is `target_sub_job_ids` on
weight sync.

#### DP size compatibility

If the target sub-job has a different `n_gpus` than the checkpoint's source
sub-job (changing DP size), the target sub-job **must** have been created with
`load_optimizer_states: false` in its `SubJobConfig`. The optimizer states are
DP-sharded and cannot be resized. This is a **creation-time** setting; it cannot
be changed at runtime. The server will reject incompatible loads.

### 6.5 Create-time checkpoint initialization

Create-time initialization is not `resume_from_checkpoint` in the typed
`cortex-training` API. To initialize from a checkpoint saved by Cortex
Training, use:

```json
{
  "source_checkpoint_info": {
    "checkpoint_id": "checkpoint-id",
    "source_job_id": "source-job-id"
  }
}
```

This object is a field on `SubJobConfig`. The server stamps scoped `stage_info`
credentials; clients should not provide credentials themselves.

To initialize from a complete Hugging Face safetensors directory uploaded to a
Snowflake stage, use the alternative source field:

```json
{
  "source_checkpoint_info": {
    "external_stage_path": "@MY_DB.MY_SCHEMA.MODEL_IMPORT/qwen-sft-run7"
  }
}
```

`external_stage_path` is mutually exclusive with both `checkpoint_id` and
`source_job_id`. The service resolves the stage and credentials under the
submitting role. The source must be an S3-backed stage containing a flat,
uncompressed Hugging Face safetensors model directory. See
[Start a Job From Your Own Weights](../guides/training/external-weights.md)
for the upload workflow and file requirements.

When initializing from a checkpoint saved by Cortex Training, sampling requires
a `weights-only` checkpoint. The source job no longer needs to be running after
the checkpoint has been saved.

For training initialization from a Cortex Training `resumable` checkpoint, set
`training_config.load_optimizer_states=false` (see
[section 8.2](#82-trainingconfig)) to restore weights only with a fresh
optimizer. This is required when the new job changes data-parallel size, since
the DP-sharded optimizer cannot be resized.

### 6.6 Generate - `POST /{job_id}/generate`

Python call:

```python
request_id = client.generate(
    job_id,
    prompts=["Hello", [1, 2, 3]],
    sampling_params={"max_tokens": 64, "temperature": 0.7},
    routing_key="conversation-1",
    strict=False,
    sub_job_id=f"{job_id}:sampling:1",   # optional
)
```

Logical request object inside the DSSST1 frame:

```json
{
  "prompts": ["Hello", [1, 2, 3]],
  "sampling_params": {"max_tokens": 64, "temperature": 0.7},
  "routing_key": "conversation-1",
  "strict": false
}
```

Rules:

- `sub_job_id` is optional and names which sampling sub-job runs the request;
  discover the ids from `get_job()`'s `sub_jobs`. It is sent as a **query
  parameter** (`?sub_job_id=...`), not inside the frame, because the server routes
  the request before it reads the DSSST1 body. If you omit it, the client sends no
  `sub_job_id` and the server chooses the sub-job. Currently it uses the job's only
  sampling sub-job, and rejects the request (listing the valid ids) when there are
  several. Applies to `generate-stream` identically.
- `prompts` is a list of string prompts, token-id lists, and/or chunked
  `{"chunks": [...]}` prompts (see
  [Chunked prompts](#chunked-modelinput-prompts) below). A flat list of
  integers such as `[1, 2, 3]`, and a bare 1-D tensor, are each read as one
  pre-tokenized prompt rather than as a batch. For a batch of several prompts,
  use the nested form `[[1, 2, 3], [4, 5]]`.
- `sampling_params` may be one object or a list of objects/null values aligned
  with `prompts`.
- `routing_key` may be one string or an aligned list of strings/null values.
- `strict` controls strict routing-key affinity.

Pre-tokenized prompts travel in the frame's tensor section as `int32` tensors,
not as JSON numbers in the frame header. A token id that does not fit `int32`
falls back to `int64` for that prompt, which only doubles its wire size. String
prompts are not converted — the server tokenizes them. Setting
`CORTEX_TRAINING_DISABLE_TENSOR_PROMPTS` to a truthy value puts the token ids
back in the header as JSON lists; the request body is a DSSST1 frame either
way.

For pre-tokenized prompts, the client fetches and caches the sampling sub-job's
`inference_config.max_seq_len`. It rejects a prompt when
`len(prompt) >= max_seq_len`, preserving room for at least one output token.
The check runs before the tensor conversion, so the environment variable above
does not disable it. String prompts are left for the server tokenizer to
validate.

Generate uses the same DSSST1 response options as forward/backward, but unlike
forward/backward it sends the frame unwrapped when it fits, and only splits it
into request chunks above 60 MiB. See [section 9.3](#93-request-chunking).

#### Chunked (`ModelInput`) prompts

A third prompt shape is an ordered list of text and media chunks:

```json
{"chunks": [
  {"type": "encoded_text", "tokens": [1, 2, 3]},
  {"type": "image", "data": "<uint8 tensor>", "format": "png"},
  {"type": "encoded_text", "tokens": [4, 5]}
]}
```

`chunks` must hold at least one chunk. Each chunk is selected by its `type` and
takes only the fields below; an unknown `type` or an unknown field is a 400, so
media is never dropped silently.

| `type` | Field | Type | Notes |
|---|---|---|---|
| `encoded_text` | `tokens` | non-empty token-id list, or a 1-D integer tensor | Token ids from the model's tokenizer |
| `image` | `data` | non-empty 1-D `uint8` tensor | Encoded image bytes |
| `image` | `format` | `"png"` or `"jpeg"` | Must match the bytes (see below) |
| `video` | `data` | non-empty 1-D `uint8` tensor | Encoded video bytes |
| `video` | `format` | `"mp4"` | Must match the bytes (see below) |
| `image`, `video` | `expected_tokens` | integer >= 1, optional | Refused when set (see below) |
| `video` | `fps` | number > 0, optional | Refused when set (see below) |

The server also parses `image_asset_pointer` and `video_asset_pointer`
(`format`, `location`, plus `fps` on video) and `dmel` (`dmel` bytes) chunks,
and refuses them (see below).

In the DSSST1 frame, media `data` is always a 1-D `uint8` tensor in the tensor
section; the server has no JSON form for it and refuses media bytes sent any
other way. `encoded_text` tokens follow the rule for pre-tokenized prompts
above: `int32` tensors, or JSON lists when
`CORTEX_TRAINING_DISABLE_TENSOR_PROMPTS` is set. Media bytes stay tensors in
both cases. Fields that are `None` are left out of the frame.

The server puts one placeholder token id per image or video chunk into the
prompt's token ids, in the chunk's position, and passes the media alongside;
the model's processor expands each placeholder to the media's real token
count. A chunked prompt with only `encoded_text` chunks is sent to the engine
as a plain token-id list.

Python client: pass a `cortex_training.model_input.ModelInput` as a prompt,
alone or in a batch with string and token-list prompts:

```python
from cortex_training.model_input import EncodedTextChunk, ImageChunk, ModelInput

prompt = ModelInput(chunks=[
    EncodedTextChunk(tokens=[1, 2, 3]),
    ImageChunk(data=open("cat.png", "rb").read(), format="png"),
    EncodedTextChunk(tokens=[4, 5]),
])
request_id = client.generate(job_id, prompts=[prompt])
```

The client's length check counts text tokens plus each media chunk's
`expected_tokens`; a media chunk without `expected_tokens` counts as zero, so
the check is a lower bound. The client leaves `expected_tokens` out of the
request, since the server refuses it on a media chunk (below) and expands each
item itself, so a prompt built with it, as a renderer builds one, is sent as is.
`generate_stream` sends a text-only `ModelInput` as its token ids and raises
`ValueError` for one with media before anything is sent.

When a chunked prompt is accepted:

- `POST /{job_id}/generate` accepts `encoded_text`-only chunked prompts on
  every sampling job, whatever its model and whatever the media setting below.
- `image` and `video` chunks are accepted only when media is turned on in the
  service (it is off by default) and the sampling job's model reports that
  modality. The setting and the limits below are read when the service starts.
  A job learns its model's modalities when it is created, so a job created
  while media was off takes no media until it is recreated.
- `POST /{job_id}/generate-stream` refuses every chunked prompt, text-only
  included ([section 6.7](#67-streaming-generate---post-job_idgenerate-stream)).

Refusals. All of these come before a request is created; each `detail` entry
has `type` `unsupported_prompt_shape`, and its `msg` says what was refused
(the chunk, the setting, or the limit) without quoting the media bytes. The
server checks in this order and answers the first that fails: chunk types and
fields, the media setting, the job's modalities, the count and byte limits
(413), then each media chunk's content (400, or 413 for image or video size).
With media on, a request sent in several chunks is also checked as its chunks
arrive: past the per-request media bytes plus frame overhead it answers 413
then, text-only requests included.

- 400 `unsupported_prompt_shape`:
  - `image_asset_pointer`, `video_asset_pointer`, or `dmel` chunks, whatever
    the media setting;
  - an `image` or `video` chunk that sets `expected_tokens`, or a `video`
    chunk that sets `fps` (leave them unset or `null`; the video is sampled at
    the model processor's own rate);
  - `image` or `video` chunks while media is turned off (the message names
    the setting);
  - a modality the job's model does not take ("this job's model takes no
    images");
  - a chunk whose bytes are not its declared `format`, checked by content
    (the check the inference worker runs before it decodes): `png` must open
    with the PNG signature, `jpeg` with `FF D8 FF`, and `mp4` with an `ftyp`
    box as its first box whose major brand is `isom`, `iso2`, `iso4`, `iso5`,
    `iso6`, `mp41`, `mp42` or `avc1`. Any other MP4-family file (HEVC
    `hvc1`/`hev1`, AV1 `av01`, DASH, 3GPP, QuickTime `qt  `) is refused here
    rather than queued and refused by the worker;
  - an image whose PNG `IHDR` or JPEG `SOFn` header states no readable width
    and height: truncated before it, a zero size, a JPEG with no frame header or
    more than one before its scan, or with a reserved `JPG`/`JPGn` marker, or
    whose markers before the scan run past 4096 bytes of fill, marker codes and
    length fields. An image cut off after its header passes this check; if the
    inference worker cannot decode it, the request fails with `error_type`
    `invalid_argument`;
  - a video whose MP4 `moov` box (read wherever it sits in the file, without
    decoding) cannot be walked, or states no video track, a zero frame size or
    no duration. A fragmented MP4 whose `mvhd` states no duration and that has
    no `mvex/mehd` box (common in fragmented ffmpeg output) states no duration:
    the duration limit cannot be checked, so it is refused, and the message
    says to remux it to a non-fragmented MP4 (for example
    `ffmpeg -i in.mp4 -c copy -movflags +faststart out.mp4`) or give it an
    `mehd` box.
- 413 `unsupported_prompt_shape`, naming the limit (defaults in parentheses):
  - image and video chunks in one prompt (64);
  - video chunks in one prompt (1);
  - encoded bytes of one image or video chunk (64 MiB);
  - image and video chunks across all prompts of a request (256);
  - encoded media bytes across a request (512 MiB). With media on, a
    request-chunked generate whose staged chunks pass this plus frame
    overhead is refused before it is reassembled;
  - width or height of one image (8000), read from its header without
    decoding;
  - width x height of one image (25000000);
  - frame width or height of one video (4096), the largest any video track
    states in its MP4 `tkhd` box or `stsd` sample entry;
  - frame width x height of one video (8847360, 4096 x 2160);
  - duration of one video, from the MP4 `mvhd` box (600 seconds).

A media chunk that passes these checks but that the inference worker cannot
decode fails the request with error type `invalid_argument`.

A malformed prompt (none of a string, a token-id list, or a `{"chunks": [...]}`
prompt) answers 400 with one `detail` entry per member of the prompt union:
string, token-id list, `ModelInputPrompt`, and the batch list of them. Older
servers named only the string and token-list shapes.

Not supported yet: asset pointers, `dmel` audio, `expected_tokens`, video
`fps`, chunked prompts on `/generate-stream`, and more than one video per
prompt by default. A video's frame size and duration are checked from its MP4
header only; the codec's own parameters (the H.264 SPS) are not read. How many
frames are sampled from a video is set by the sampling job's engine
configuration, not by the request.

Typical polled result:

```json
{
  "job_id": "job-id",
  "results": [
    {
      "text": " generated text",
      "token_ids": [101, 102],
      "finish_reason": "stop"
    }
  ]
}
```

The backend can add fields such as log probabilities or action masks. For a
request submitted by the same `CortexTrainingClient` instance, `poll_request()`
converts tensor values under `results` back to Python lists, except the `data`
of each `media` item, which stays a 1-D `uint8` tensor (see
[Image output](#image-output) and [Video output](#video-output)).

For a prompt with image or video chunks, a text result also has
`prompt_token_ids`: the prompt's token ids with each media item expanded into
the model's media tokens, as the sampler ran it. Train on these ids to match
the sampler (see [section 10.6](#106-media-in-training-batches)). Prompts
without media (strings, token ids, `encoded_text`-only chunks) do not get it,
and neither do image and video results.

The CLI prints the `text` field from each result by default, and for a result
with `media` writes each item to a file and prints its path. Use
[`ct generate --raw`](cli.md#run-a-generate-smoke-test) to include the full
result and request metadata in JSON, with each media item's `data` as base64
and `"encoding": "base64"`.

#### Image output

This page is the current wire contract for media output (images here, video in
[Video output](#video-output)).

Only a sampling sub-job whose model's serving generates media returns images or
video. In the [model catalog](model-compatibility.md) that is the Cosmos3-Nano
generator sampling job (`h200-inference-generator-lora.json`, engine
`vllm_omni`), which returns images and video; every other catalog sampling job
returns text results. On a Cosmos3-Nano generator sampling sub-job:

- a video request may set `num_frames` (189 when left out) and `fps` (below);
- each request is limited, by default, to 1024x1024 pixels a frame, 253 frames
  and 100 denoising steps (`num_inference_steps`); a request past a limit is
  refused;
- a result carries its file in `media`, a PNG for an image and an MP4 for a
  video, and the settings the sampler used in `settings`.

On a sampling sub-job that generates images, a prompt asks for an image through
its `sampling_params`, given as one dictionary for every prompt or a list aligned
with the prompts, as for text:

```json
{"output_modality": "image", "size": "1024x1024", "num_inference_steps": 50, "guidance_scale": 4.0, "seed": 42}
```

- `output_modality`: `"image"` asks for an image. Every prompt on such a
  sub-job must ask for image or video output; it doesn't return text results,
  so a request that mixes in a text prompt fails.
- `size`: `"WxH"`, the width and height in pixels.
- `num_inference_steps`: a positive integer, the number of denoising steps.
- `guidance_scale`: a number, the classifier-free guidance scale.
- `seed`: an integer, the random seed.

Any of the last four can be left out; the sampler then uses its own default.
The prompt is a non-empty string, the text to generate the image from.

The result for such a prompt carries the image in `media`, and the settings the
sampler used, its defaults included, in `settings`:

```json
{
  "text": "",
  "token_ids": [],
  "finish_reason": "stop",
  "media": [{"type": "image", "format": "png", "data": "<1-D uint8 tensor of the PNG file's bytes>"}],
  "settings": {"size": "1024x1024", "num_inference_steps": 50, "guidance_scale": 4.0, "seed": 42}
}
```

`data` travels as a 1-D `uint8` tensor in the DSSST1 frame's tensor section.
`poll_request()` and `generate(..., wait_seconds=N)` return it as a 1-D
`torch.uint8` tensor whose bytes are exactly the PNG file; every other field
comes back as for text results.

```python
request_id = client.generate(
    job_id,
    prompts=["a lighthouse at dusk"],
    sampling_params={"output_modality": "image", "size": "512x512", "seed": 7},
)
result = client.poll_request(job_id, request_id)
png_bytes = result["results"][0]["media"][0]["data"].numpy().tobytes()
```

The server checks an image request before the sampler runs. The generate call
is still accepted and returns its `request_id`; the request then ends `failed`
with the reason in its `error`, and `poll_request()` (or
`generate(..., wait_seconds=N)`) raises `RuntimeError` with it. It refuses:

- a prompt whose `sampling_params` don't set `output_modality` to `"image"` or
  `"video"`;
- a `sampling_params` key other than those above;
- a `size` that is not two positive integers joined by `x`; a
  `num_inference_steps` that is not a positive integer; a `guidance_scale` that
  is not a number; a `seed` that is not an integer;
- a prompt that is not a string, or is an empty or blank string.

`generate-stream` does not return images.

#### Video output

On a sampling sub-job that generates video, a prompt asks for a video through
its `sampling_params`, given as for images. As there, every prompt on such a
sub-job must ask for image or video output; a request that mixes in a text
prompt fails:

```json
{"output_modality": "video", "size": "832x480", "num_frames": 61, "fps": 16, "num_inference_steps": 30, "guidance_scale": 5.0, "flow_shift": 3.0, "seed": 42}
```

- `output_modality`: `"video"` asks for a video.
- `size`: `"WxH"`, the width and height in pixels. Both must be even, as the
  H.264 video the result carries needs.
- `num_frames`: a positive integer, the number of frames.
- `fps`: a positive number, the frame rate of the video, in frames per second.
- `num_inference_steps`: a positive integer, the number of denoising steps.
- `guidance_scale`: a finite number, the classifier-free guidance scale.
- `flow_shift`: a finite number, the flow-matching schedule's shift.
- `seed`: an integer, the random seed.

Any of the keys after `output_modality` can be left out; the sampler then uses
its own default (for `fps`, 24 when the sampler has none). Without a `seed`,
and with no default seed in the sampler, the server picks one; `settings`
reports the seed used either way.

What the video starts from is the prompt:

| Prompt | Request |
|---|---|
| A non-empty string | Text-to-video |
| `{"chunks": [...]}` of `encoded_text` chunks and one `image` chunk (`png` or `jpeg`) | Image-to-video |
| `{"chunks": [...]}` of `encoded_text` chunks and one `video` chunk (`mp4`) | Video-to-video |

The chunks are those of [Chunked (`ModelInput`) prompts](#chunked-modelinput-prompts).
In a chunked prompt, the `encoded_text` chunks carry the text prompt as token
ids from the model's tokenizer; the server joins them in order and decodes them
back to text, so send the prompt's text alone, without a chat template. The
image or video is the conditioning the video is generated from. A prompt of
`encoded_text` chunks only reaches the sampler as token ids, not text, and is
refused: send text-to-video as a string.

A video-to-video request can add two keys to its `sampling_params`:

- `condition_frame_indexes_vision`: a non-empty list of distinct non-negative
  integers, the latent frame indexes of the conditioning video the sampler
  conditions on.
- `condition_video_keep`: `"first"` or `"last"`, which end of the input video
  is kept as conditioning frames.

Left out, the sampler uses its own defaults.

The result for such a prompt carries the video in `media`, and the settings the
sampler was given, its defaults included, in `settings`:

```json
{
  "text": "",
  "token_ids": [],
  "finish_reason": "stop",
  "media": [{"type": "video", "format": "mp4", "data": "<1-D uint8 tensor of the MP4 file's bytes>"}],
  "settings": {"size": "832x480", "num_frames": 61, "fps": 16, "num_inference_steps": 30, "guidance_scale": 5.0, "flow_shift": 3.0, "seed": 42}
}
```

- The MP4 holds one H.264 video stream (`yuv420p`) and no audio, at the
  `size`, `num_frames` and `fps` that `settings` reports.
- `settings` has `size`, `num_frames`, `fps`, `num_inference_steps`,
  `guidance_scale`, `flow_shift` and `seed`; a setting the sampler has no value
  for is `null`. A conditioned request (image- or video-to-video) adds
  `condition_sha256`: the SHA-256, in hex, of the conditioning file's bytes as
  sent.
- `data` travels and comes back as for images: `poll_request()` and
  `generate(..., wait_seconds=N)` return it as a 1-D `torch.uint8` tensor whose
  bytes are exactly the MP4 file.
- A video result has no `prompt_token_ids`, also for a chunked prompt.

```python
from cortex_training.model_input import EncodedTextChunk, ImageChunk, ModelInput, VideoChunk

video = {"output_modality": "video", "size": "832x480", "num_frames": 61, "fps": 16, "seed": 7}

# Text-to-video.
request_id = client.generate(job_id, prompts=["a lighthouse at dusk"], sampling_params=video)
result = client.poll_request(job_id, request_id)["results"][0]
with open("lighthouse.mp4", "wb") as f:
    f.write(result["media"][0]["data"].numpy().tobytes())

# Image-to-video: the text as token ids from the model's tokenizer
# (for example transformers.AutoTokenizer), then the image.
text_ids = tokenizer.encode("the waves roll in", add_special_tokens=False)
prompt = ModelInput(chunks=[EncodedTextChunk(tokens=text_ids), ImageChunk(data=png_bytes, format="png")])
request_id = client.generate(job_id, prompts=[prompt], sampling_params=video)

# Video-to-video, conditioned on the first two latent frames of the clip.
prompt = ModelInput(chunks=[EncodedTextChunk(tokens=text_ids), VideoChunk(data=mp4_bytes, format="mp4")])
request_id = client.generate(
    job_id,
    prompts=[prompt],
    sampling_params={**video, "condition_frame_indexes_vision": [0, 1], "condition_video_keep": "first"},
)
```

The server checks a video request before the sampler runs. The generate call
is still accepted and returns its `request_id`; the request then ends `failed`
with the reason in its `error`, and `poll_request()` (or
`generate(..., wait_seconds=N)`) raises `RuntimeError` with it. It refuses:

- a prompt whose `sampling_params` don't set `output_modality` to `"image"` or
  `"video"`;
- a `sampling_params` key other than those above;
- a `size` that is not two positive integers joined by `x`, or has an odd width
  or height; a `num_frames` or `num_inference_steps` that is not a positive
  integer; an `fps` that is not a positive number; a `guidance_scale` or
  `flow_shift` that is not a finite number; a `seed` that is not an integer;
- a `condition_frame_indexes_vision` that is not a non-empty list of distinct
  non-negative integers, or a `condition_video_keep` other than `"first"` and
  `"last"`;
- `condition_frame_indexes_vision` or `condition_video_keep` on a request that
  is not conditioned on a video (text-to-video, or image-to-video);
- an empty or blank string prompt, a prompt of token ids or of `encoded_text` chunks
  only, a chunked prompt with more than one image or video, or one whose text
  is missing or decodes to no text;
- a conditioning image that cannot be decoded as a PNG or JPEG, or has more
  than 67,108,864 (2<sup>26</sup>) pixels;
- a conditioning video that cannot be decoded, has no video stream or no
  frames, or has more than 1,024 frames or more than 1 GiB of decoded RGB:
  trim it to the frames to condition on.

The checks of [Chunked (`ModelInput`) prompts](#chunked-modelinput-prompts) come
first: a chunked prompt they refuse is refused by the client before it sends
anything, or answered 400 by the generate call itself.

`generate-stream` does not return video.

#### Waiting for the result (`wait_seconds`)

On server versions that support it, the generate call can wait for the result
instead of returning at once. The wait happens only where the server has it
enabled; otherwise the reply is the plain handle, sent at once, and the
client still applies the waiting retry rule to the call.

```text
POST /{job_id}/generate?wait_seconds=40
```

- `wait_seconds` is a whole number of seconds, 0 or more. The server holds the
  call for at most 40 seconds, and may not wait at all. HTTP 400 comes back only
  when the value is empty or has a character other than `0`-`9` (such as a sign
  or a decimal point); a value of digits alone is accepted, however large, and
  cut down to 40 seconds. The Python client raises `ValueError` for a negative
  or non-integer value before sending. On a request-chunked generate, only the
  final chunk's POST carries it.
- When the call did not wait (`wait_seconds` omitted or `0`, waiting not
  available, or a server that ignores the parameter), the reply is the plain
  handle `{"request_id", "job_id"}`. A server that waited but then could not
  read the request's status also replies with the plain handle; the caller
  polls `request_id` as usual.
- When the call waited, the reply is the body that
  `GET /{job_id}/requests/{request_id}` returns
  ([section 6.8](#68-poll-request---get-job_idrequestsrequest_id)), plus
  `job_id`. As on a poll, `status` is the raw enum name. The generation has
  finished only if it is terminal: `REQUEST_STATE_DONE`,
  `REQUEST_STATE_FAILED` or `REQUEST_STATE_CANCELLED`. If the wait ran out
  first, it is `REQUEST_STATE_PENDING` or `REQUEST_STATE_RUNNING`, there is no
  result yet, and the caller polls `request_id` as usual.
- A chunked result arrives as it does on a poll: the reply carries the first
  `result_chunk` events and a `next_cursor`, and the rest are read with
  `GET /{job_id}/requests/{request_id}?cursor=...`.

Python call:

```python
handle = client.generate(job_id, prompts=["Hello"], wait_seconds=40)
result = handle.result
if result is None:
    result = client.poll_request(job_id, handle.request_id)
```

When `wait_seconds` is not `None` (`0` included), `generate()` returns a
`GenerateHandle`; with the default `None` it returns the bare `request_id`
string. Its `result` is the same value `poll_request()` would return, and
is set only when the reply says the generation succeeded and carries the whole
result (no `next_cursor`). Otherwise it is `None`: the generation was still
running, the server did not wait, the result was chunked, or the reply could
not be decoded, and the caller polls `request_id` as usual. For a chunked
result the chunks that came with the reply are not kept: `poll_request()`
reads the whole result again, from the first chunk. A generation that
failed or was cancelled within the wait makes `generate()` raise the same error
`poll_request()` raises. `wait_seconds=0` sends no wait and returns a handle
with no result. The client keeps no copy of the reply: the handle the caller
holds is the only one. The server keeps a delivered result for about 60
seconds after it last sent it, so a poll made right away (after a `None`
result) still gets it, but a GET much later may not. When `result` is set,
use it instead of polling again: as with a second poll of any generate, a
re-poll returns the values under `results` as tensors, not lists.

For a waiting call, the read timeout is the client's read timeout plus
`wait_seconds`, so the usual read timeout starts when the wait ends. The
call is retried only on failures that come before the generation starts; see
[section 3.5](#35-retries).

#### Per-token log probabilities

On server versions that pass vLLM's `logprobs` and `prompt_logprobs` sampling
options through, two optional `sampling_params` keys add log probabilities to
each result:

| Key | Result field | Contents |
|---|---|---|
| `logprobs: 0` | `logprobs` | One entry per generated token, aligned with `token_ids` |
| `prompt_logprobs: 0` | `prompt_logprobs` | One entry per prompt token; the first entry is `null` because nothing precedes the first token |

Each entry maps a token id to an object that includes `logprob`: the
log probability of that token given everything before it. With `0`, the map
holds only the token that actually appears at that position; a positive value
`k` also includes the `k` most likely alternatives. The token id is a JSON
object key, so it can arrive as a string.

`prompt_logprobs` scores a known token sequence without decoding or
re-tokenizing it: send the sequence as a pre-tokenized prompt with
`max_tokens: 1` and read `prompt_logprobs[i]` as the log probability of prompt
token `i`. The prompt must stay shorter than the sampling sub-job's
`max_seq_len`. The
[on-policy distillation example](../../recipes/distillation/README.md) scores
student rollouts with a teacher this way.

### 6.7 Streaming generate - `POST /{job_id}/generate-stream`

`generate_stream()` accepts the same logical fields as `generate()` and encodes
them into the same DSSST1 frame, including the `int32` tensor encoding of
pre-tokenized prompts described in [section 6.6](#66-generate---post-job_idgenerate).

Unlike `generate`, this path is not request-chunked: the client sends the frame
in a single POST, and the encoded body must not exceed 60 MiB.

This path refuses every chunked `{"chunks": [...]}` prompt, `encoded_text`-only
included, with 400 `unsupported_prompt_shape`; send chunked prompts to
`/generate` ([section 6.6](#chunked-modelinput-prompts)). The Python client's
`generate_stream` never sends one: a text-only `ModelInput` goes as its token
ids, and one with media raises `ValueError` before the request.

**Breaking change.** `POST /{job_id}/generate-stream` no longer accepts a
UTF-8 JSON body. There is no dual encoding and no negotiation — the frame is
the only accepted request form. `CORTEX_TRAINING_DISABLE_TENSOR_PROMPTS`
changes how prompts are encoded *inside* the frame; it does not turn the body
back into JSON. The response is unchanged.

Immediate response:

```json
{
  "request_id": "request-id",
  "job_id": "job-id",
  "count": 2
}
```

Poll the unified request endpoint with `max_events`:

```python
status = client.get_request_status(
    job_id,
    request_id,
    max_events=64,
)
```

Events are opaque backend objects. Common event shapes are:

```json
{"type": "result", "index": 0, "result": {"text": "text", "token_ids": [1, 2]}}
```

```json
{"type": "error", "index": 1, "error": "description"}
```

```json
{"type": "done", "completed": 1, "failed": 1}
```

Streaming event delivery advances a server-side delivery cursor. There is no
client-supplied retry cursor for these stream events, so losing a successful
poll response can lose the events consumed by that response.

### 6.8 Poll request - `GET /{job_id}/requests/{request_id}`

Optional query parameters:

| Parameter | Meaning |
|---|---|
| `max_events` | Event/result-chunk count; server default is 16 and current cap is 512 |
| `cursor` | Retry cursor for cursor-addressed DSSST1 result chunks |

Example:

```json
{
  "request_id": "request-id",
  "status": "REQUEST_STATE_DONE",
  "created_at": "2026-07-20T18:00:00Z",
  "updated_at": "2026-07-20T18:00:01Z",
  "result": {},
  "error": "",
  "events": [],
  "next_cursor": ""
}
```

There are two distinct event-delivery modes:

1. Streaming-generation events are destructively drained by `max_events`.
2. Large DSSST1 results use `result_chunk` events and `next_cursor`.
   `poll_request()` echoes `next_cursor` as `cursor`, validates each chunk hash,
   reassembles the frame, and decodes the result.

`poll_request()` returns `{}` if a successful terminal status has no result. It
raises `RuntimeError` for failed/cancelled status and `TimeoutError` at the
configured deadline.

---

## 7. Generic operation envelope

```text
POST /{job_id}/operation
Content-Type: application/json
```

```json
{
  "operation_type": "weight-sync",
  "sub_job_id": "job-id:training:0",
  "sub_job_type": "training",
  "payload": {}
}
```

- `operation_type` is required.
- `sub_job_id` and `sub_job_type` are optional routing hints. If both are
  supplied, they must resolve to the same target.
- `payload` is operation-specific.
- Byte payloads passed to `CortexTrainingClient.forward()` are converted to
  `{"payload_b64": "...", "content_type": "application/octet-stream"}` inside
  the JSON envelope.
- Operation responses are opaque. If a response contains a `request_id`, poll
  it; otherwise consume it inline.

The service accepts these operation types:

| Operation type | Client method | Execution |
|---|---|---|
| `forward` | `forward`, `fwd`, `fwd_no_grad` | Async |
| `weight-sync` | `weight_sync` | Async |
| `bootstrap-router-replay` | `bootstrap_router_replay` | Inline; poll if a deployment returns a request id |
| `router-replay-discard` | `router_replay_discard` | Inline |
| `reset-prefix-cache` | `reset_prefix_cache` | Inline |
| `cancel-request` | `cancel_request` | Inline acknowledgement |
| `tail-logs` | `tail_logs`, `stream_logs` | Inline cursor page |

Only `tail-logs` is allowed while the job is `placing`; all other operations
require `running`.

### 7.1 Forward

```json
{
  "operation_type": "forward",
  "sub_job_id": "job-id:training:0",
  "sub_job_type": "training",
  "payload": {
    "payload_b64": "base64-data",
    "content_type": "application/octet-stream"
  }
}
```

`forward()`, `fwd()`, and `fwd_no_grad()` all send exactly
`operation_type="forward"`. The aliases do not add no-gradient semantics.

A byte payload is a DSSST1 frame posted as a JSON `/operation` body. A frame
that fits the JSON ceiling is one POST of the raw frame. A larger frame is
split with `wire.encode_byte_chunks` (`kind="request"`, `operation="forward"`)
and each chunk is its own POST whose `payload_b64` is that request chunk. Only
the last POST returns the pollable `request_id`.

**Forward-only replay uses the same metadata contract as forward/backward.** Put `router_replay` in the DSSST1 frame's operation metadata and use the bootstrap-returned sampling zone ID; see [section 7.4](#74-bootstrap-router-replay). Do not put replay coordination in the outer `/operation` JSON envelope or the model batch.

The ceiling is `CORTEX_TRAINING_FORWARD_OPERATION_MAX_JSON_BYTES` (integer
bytes, default 16 MiB, minimum 16 KiB). Dict payloads stay a single plain
`/operation` POST.

Do not treat this route as a portable log-probability API.

### 7.2 Weight sync

```json
{
  "operation_type": "weight-sync",
  "sub_job_id": "job-id:training:0",
  "sub_job_type": "training",
  "payload": {
    "source_sub_job_id": "job-id:training:0",
    "target_sub_job_ids": ["job-id:sampling:0"],
    "weight_format": "vllm"
  }
}
```

`weight_sync()` defaults operation routing to the source training sub-job and
returns the `request_id` string.

Optional payload fields:

- `weight_format`: `"vllm"` (default on server) | `"hf"` for full-model
  weights. For adapter-only synchronization, see
  [section 7.3](#73-lora-adapter-sync).

On server versions that include this behavior, the default weight sync, which
pauses generation and keeps in-flight requests, also clears the sampling
sub-job's prefix cache. No request after the sync reads KV computed under the
old weights. In-flight requests are preempted and recomputed with the new
weights, and the next turn of each conversation recomputes its history, so
generation is somewhat slower right after a sync. Syncs that use another mode
are unchanged. A sampling sub-job can opt out with
`vllm_config.clear_cache_on_weight_sync` (see
[section 8.3](#83-inferenceconfig)).

Each sampling target in the result reports `clear_cache`, at
`targets[].recv.recv.clear_cache`. It is the value the sync sent to the sampling
workers' pause, so it shows what was requested and is not proof that the cache
was cleared. It is `false` when no pause was issued. A result without the key
comes from a server version that predates this behavior. If you set the opt-out
and the result still shows `clear_cache: true`, check the key's spelling and
that it is set under `vllm_config`.

### 7.3 LoRA adapter sync

LoRA synchronization uses the same `weight-sync` operation, but it requires
LoRA to be enabled on both sub-jobs when they are created. It is not sufficient
to change only `weight_format` at sync time:

- The training sub-job's `training_config.peft_config` applies PEFT and makes
  the LoRA adapter parameters trainable.
- The sampling sub-job's `inference_config.peft_config` enables the vLLM LoRA
  manager at engine startup.
- The sampling configuration must match the training adapter's `r`,
  `lora_alpha`, and `target_modules`. Reusing the same configuration object for
  both sub-jobs is the simplest way to keep them aligned.

The sync request transfers only the trained adapter tensors:

```json
{
  "operation_type": "weight-sync",
  "sub_job_id": "job-id:training:0",
  "sub_job_type": "training",
  "payload": {
    "source_sub_job_id": "job-id:training:0",
    "target_sub_job_ids": ["job-id:sampling:0"],
    "weight_format": "lora"
  }
}
```

Subsequent syncs replace the resident adapter under the same stable adapter
identity.

CLI equivalent:

```bash
cortex-training --job-id JOB_ID weight-sync \
  --weight-format lora
```

See [section 13.5](#135-enable-lora-training-and-adapter-sync) for the complete
create, train, sync, and generate workflow.

#### A generation-tower LoRA on a vLLM-Omni sampler

A sampling sub-job whose `vllm_config.engine` is `vllm_omni` and whose
`inference_config.peft_config` is a Cosmos3 generation-tower adapter (its
`target_modules` a list in which every module is a generation-tower module,
one whose name has a part ending in `_moe_gen`, such as `q_proj_moe_gen` or
`mlp_moe_gen.up_proj`) takes the LoRA syncs of a `cosmos3_generator` training
sub-job ([section 10.7](#107-generation-batches-flow-matching)) differently
from a text engine. vLLM-Omni's diffusion stage takes no LoRA engine arguments,
so the server starts the sampler without them, with a policy-sync worker
extension (`vllm_config.extra_engine_kwargs.worker_extension_cls`) and room for
two CPU adapters (`max_cpu_loras` 2, unless set). Each `weight_format: "lora"`
sync is received in the diffusion worker and loaded as a runtime diffusion
adapter under a new adapter id, the previous one removed, before the next
request samples.

Any sampling sub-job on `vllm_omni` sets none of the text engine's fields:
the server refuses, at job create and naming the field, an
`inference_config.max_seq_len` or a `vllm_config` field other than `engine`,
`generation_limits`, `guardrails`, `extra_engine_kwargs`, `extra_env` and
`max_num_seqs` (such as `tensor_parallel_size` or `gpu_memory_utilization`)
set to a value other than its default. The GPUs one engine spans come from
`extra_engine_kwargs` (`num_gpus`, or the product of the parallel sizes and
degrees in `parallel_config` or set flat); `n_gpus` sets the sub-job's GPUs,
so `n_gpus` 2 with one GPU an engine runs two replicas. A colocated sampling
and log-probability job on `vllm_omni` is refused, and each request is capped
by default at 1024x1024 pixels a frame, 253 frames and 100 denoising steps.

Such a sampling sub-job is refused when:

- `target_modules` is a string pattern that names `_moe_gen` modules (list them
  instead), or mixes generation-tower modules with other modules;
- `vllm_config.extra_engine_kwargs.worker_extension_cls` names another
  extension;
- its diffusion stage has more than one worker: `tensor_parallel_size`,
  `ulysses_degree`, `ring_degree`, `cfg_parallel_size` or
  `sequence_parallel_size` above 1 in its `extra_engine_kwargs` or in
  `extra_engine_kwargs.parallel_config` (scale with more replicas through
  `n_gpus` instead). A sub-job on the base model is refused at
  create; one started from a checkpoint is checked when it starts.

A sampling sub-job started from a checkpoint that holds a merged model
directory (`<tag>/diffusers/`, section 10.7) serves that directory, whose
weights already hold the adapter: it starts without the extension and refuses
LoRA syncs. To take a trainer's syncs, start the sampler on the base model.
Any other model on `vllm_omni` with a `peft_config` gets the text engine's LoRA
arguments as before.

### 7.4 Bootstrap router replay

```json
{
  "operation_type": "bootstrap-router-replay",
  "sub_job_id": "job-id:training:0",
  "sub_job_type": "training",
  "payload": {
    "source_sub_job_id": "job-id:sampling:0",
    "target_sub_job_id": "job-id:training:0",
    "max_cache_bytes": 4096
  }
}
```

The sampling sub-job is the routing source and the training sub-job is the
replay target/operation receiver. `max_cache_bytes` is optional.
For a mixed training/sampling job, pass `sub_job_id=target_sub_job_id` (or the
matching `sub_job_type`) because the low-level client does not infer the
operation receiver.

**Successful bootstrap returns the sampling zone ID to use for replay coordination.** Read `sampling_job_id` from the completed `bootstrap-router-replay` result. If the deployment initially returns a `request_id`, poll that request before reading the result. The returned ID identifies the sampling backend paired with the training backend; it is not necessarily the public sampling sub-job ID supplied as `source_sub_job_id`. Retain the mapping for that specific source/target pair, and use the returned ID for subsequent `forward` and `forward-backward` replay requests. Do not reuse the mapping for a different pair.

**Replay coordination belongs in DSSST1 operation metadata, not the model batch.** Pass the pair-level `router_replay` descriptor through `wire.dumps(..., metadata=...)`. The frame stores the descriptor in the safetensors `__metadata__.op` field, and `wire.read_metadata(frame)` returns it. The server selects the bootstrapped pair using `metadata["router_replay"]["sampling_job_id"]`; a descriptor inside `batch` or model `kwargs` does not supply operation metadata.

`router_replay.identity_version` is an integer that may be omitted for legacy replay IDs but must be `1` for `rr1:` sample IDs, where `1` denotes the version-1 exact replay identity protocol.

```python
from cortex_training import wire

# bootstrap_result is the completed bootstrap result for this source/target pair.
frame = wire.dumps(
    batch,
    metadata={
        "response_options": {"format": "dssst1", "delivery": "chunked"},
        "router_replay": {
            "sampling_job_id": bootstrap_result["sampling_job_id"],
            "identity_version": 1,
        },
    },
)
```

**Per-row replay inputs remain in the model payload.** Keep `rr_sample_ids`, `rr_replay_meta`, and `rr_discard` in the batch or model arguments expected by the training backend; only the pair-level `router_replay` descriptor belongs in operation metadata. Both forward endpoints use this placement. Request chunking wraps the completed frame and preserves its replay metadata when the frame is reassembled.

**The low-level client sends the caller's encoded sampler ID unchanged.** `forward()` and `forward_backward()` do not translate public sampling sub-job IDs to sampling zone IDs. Callers must encode the ID returned by bootstrap, or use a higher-level transport that retains the source/target mapping and rewrites the ID before frame serialization.

### 7.5 Router replay discard

```json
{
  "operation_type": "router-replay-discard",
  "sub_job_id": "job-id:sampling:0",
  "sub_job_type": "sampling",
  "payload": {
    "sample_ids": ["sample-1", "sample-2"]
  }
}
```

`router_replay_discard()` also accepts an `extra` payload for forward-compatible
fields. Explicit `extra["sample_ids"]` takes precedence over the method's
`sample_ids` argument.

### 7.6 Reset prefix cache

```json
{
  "operation_type": "reset-prefix-cache",
  "sub_job_id": "job-id:sampling:0",
  "sub_job_type": "sampling",
  "payload": {
    "drain": true,
    "timeout_s": 60.0,
    "retry_interval_s": 0.1
  }
}
```

The shown payload values are the client defaults. `extra` can supply new
backend fields and override `drain`.

### 7.7 Cancel request

```json
{
  "operation_type": "cancel-request",
  "payload": {
    "request_id": "request-id"
  }
}
```

With a self-describing request id, the server can recover the owning sub-job.
For legacy ids, omitting a sub-job hint causes server-side fan-out across the
job's sub-jobs.

### 7.8 Tail logs

```json
{
  "operation_type": "tail-logs",
  "sub_job_id": "job-id:training:0",
  "payload": {
    "cursor": "cursor-0",
    "max_lines": 50
  }
}
```

Response:

```json
{
  "entries": [
    {"_raw": "2026-01-01T00:00:00.123456789Z first line of output"},
    {"_raw": "2026-01-01T00:00:00.123498765Z {\"ts\": \"...\", \"level\": \"INFO\", \"msg\": \"...\"}"}
  ],
  "next_cursor": "cursor-1",
  "eof": false
}
```

Each entry is `{"_raw": "<time> <line>"}`: the RFC 3339 time (nanosecond
precision, UTC) at which the container runtime received the line, one space,
then the line exactly as the process printed it. A line the process printed as
JSON stays a JSON string inside `_raw`; the saved console from
[section 12.3](#123-persisted-stdout-download) has the same lines without the
leading time. Newer deployments may also add `ts` (that time) and `line` (the
line without it) to each entry; `_raw` is unchanged, and clients should ignore
fields they do not use. A page holds at most 2000 entries or 256 KiB. `cursor` omitted
with `max_lines` set returns the newest `max_lines` lines; `cursor` omitted
without `max_lines` reads from the start.

`eof: true` means the head pod can never log again: it is gone, it has reached
a terminal phase, or it is being deleted and its container has exited.
Deployments from before that change never send it, and report `eof: false` for
as long as the pod exists, so clients must not depend on it. `stream_logs()`
repeatedly calls this operation: with `follow=False` it stops at the first
empty page, once it has caught up with the log; with `follow=True` it keeps
polling. Either way it stops at an empty page that reports `eof: true`, and it
ends without an error when the job ends after the stream has read from it (the
tail then answers 404, 409 or 410).

A finished job's pods are gone, so `tail-logs` answers 404, 409 or 410. The client
then reads the job once and, if it has ended, raises at once with a pointer to
the saved console (`cortex-training download-log JOB_ID --log-type stdout`, or
`download_stdout_logs()`). A `sub_job_id` that is not one of the job's
sub-jobs also fails at once and lists the job's sub-jobs. A job that is still
starting keeps the normal retries.

### 7.9 Unsupported zone-events client helper

`CortexTrainingClient.tail_events()` and `stream_events()` send:

```json
{"operation_type": "zmd-events"}
```

The server does not currently accept this operation type, and the methods are
unit-tested only for request construction. Treat them as unavailable.

---

## 8. Create-job schemas

### 8.1 `SubJobConfig`

Exactly one type-specific config is set.

| Field | Type | Required | Notes |
|---|---|---|---|
| `job_type` | `training`, `sampling`, `log_probability` | yes | Typed `JobType` enum. `log_probability` is a schema value only: the client and CLI reject it at submission |
| `model_name` | string | yes | Must be non-empty |
| `training_config` | object | for training | Produced from `TrainingConfig` |
| `inference_config` | object | for sampling/log probability | Produced from `InferenceConfig` |
| `global_batch_size` | integer | no | Top-level passthrough field |
| `dtype` | string | no | Example: `bfloat16` |
| `seed` | integer | no | |
| `model_post_init` | list of strings | no | Server maps to post-init hooks |
| `source_checkpoint_info` | object | no | Create-time initialization from a saved checkpoint or external weights |

Typed factories:

```python
SubJobConfig.training_job(...)
SubJobConfig.sampling_job(...)
```

The typed client has no `resume_from_checkpoint` field. Use
`source_checkpoint_info`.

### 8.2 `TrainingConfig`

The typed client requires:

| Field | Type | Client validation |
|---|---|---|
| `optimizer` | object | Canonicalized; empty only when `gradient_clipping` is set |
| `max_seq_len` | integer | Greater than zero |
| `train_batch_size` | integer | Greater than zero |
| `n_gpus` | integer | Greater than zero |

#### `optimizer` canonicalization

`optimizer` is no longer an opaque non-empty object. The typed `TrainingConfig`
rewrites it into the canonical flat form on construction and rejects anything it
cannot place. The canonical keys are `name`, `lr`, `weight_decay`, `betas`,
`eps`, and `fused`; the wire form is

```json
{"name": "AdamW", "lr": 1e-5, "weight_decay": 0.0, "betas": [0.9, 0.95], "eps": 1e-8}
```

The rewrites are:

- `type` becomes `name`. Setting both to different values is an error.
- `beta1` / `beta2` become `betas`. Supplying only one fills its partner from
  `[0.9, 0.999]`. `betas` together with a disagreeing `beta1`/`beta2` is an
  error.
- A DeepSpeed-style `params` sub-object is flattened onto the top level. A key
  set in both places with different values is an error.
- `gradient_clipping` inside `optimizer` is hoisted onto the typed
  `gradient_clipping` field, which is where the server reads it. When both are
  set the typed field wins and the nested value is dropped. A block holding only
  `gradient_clipping` therefore canonicalizes to `{}`, which is valid.
- Scheduler names (`lr_scheduler`, `lr_scheduler_type`, `warmup_steps`,
  `warmup_ratio`, `warmup_steps_proportion`, `num_warmup_steps`,
  `training_horizon`) are rejected rather than accepted and ignored. Drive the
  learning rate per step from the client, or set a server-side DeepSpeed
  scheduler under `ds_config`.
- Any other key is rejected, as are non-numeric, non-finite, or out-of-range
  values.

Canonicalization never fills defaults — the server owns those, so an explicitly
submitted value stays distinguishable from a defaulted one. `betas` is the one
exception, since its canonical form is a pair.

This runs on the typed `TrainingConfig` path only. `create_job_from_body()`
forwards `optimizer` exactly as given and leaves the rewrite to the server.

Optional typed fields:

- `gradient_clipping`
- `multiplex_job_id`
- `load_optimizer_states`

`load_optimizer_states` controls checkpoint resume behavior for this training
sub-job. When `false`, resuming a `resumable` checkpoint (via
`source_checkpoint_info` or the runtime `/load` endpoint) restores model weights
only and starts the optimizer fresh. Set it `false` to change data-parallel size
while keeping expert parallelism, because the DP-sharded optimizer cannot be
resized; a `true`/default resume against a different DP/world size fails fast
with an actionable error. `None` (omitted) uses the server default (`true`).

`extra_training` is merged as open passthrough data, without overriding typed
keys. `ds_config.zero_optimization.stage` must be 0, 1, or 2: ZeRO-3 is not
supported and is rejected before the request is sent; for CPU optimizer offload
use stage 2 with `zero_optimization.offload_optimizer`. Examples include
`model_provider`, `ep_size`, `ds_config`,
`activation_checkpointing`, `prime_rl` (deprecated, see
[below](#prime_rl-block-deprecated)), `router_replay`, `peft_config`,
`model_options` (see [below](#model_options)), the memory-diagnostics settings
in [section 8.5](#85-memory-diagnostics-settings), and these newer
long-context/memory knobs.

`model_provider` `"arctic"` is the name the shipped MoE configs and this
document use, but the server accepts that provider only as `"prime_rl"` for
now. The Python client and `cortex-training submit` send a training
`model_provider` of `"arctic"` as `"prime_rl"`; a request sent without the
client must use `"prime_rl"`.

The long-context/memory knobs:

- `sp_size`: Ulysses sequence-parallel degree, sharding each sample's sequence
  across `sp_size` ranks. `1` (default) disables it; the server requires
  `world_size % sp_size == 0`.
- `mb_spec`: `{"max_tokens_per_mb": N}`, the most real tokens whose rows are
  packed into one model call (default `10240`). It counts whole rows before
  sequence parallelism splits them, and a row longer than N runs in a call of
  its own.
- `cuda_allocator_conf`: per-job `PYTORCH_CUDA_ALLOC_CONF` string applied before
  PyTorch is imported, e.g. `"expandable_segments:True"` (or `"backend:native"`
  to disable). Omitted uses the server default.
- `ac_config`: activation-checkpointing config, including CPU activation offload
  via `offload_config.enabled=true`. Offload requires `mode="full"`.
- `router_replay`: `{"enabled", "max_cache_bytes", "mode"}`. `mode` is
  `"strict"` (default) or `"best_effort"`; values other than `"strict"` and
  `"best_effort"` are rejected. It applies to the training sub-job
  only: `"best_effort"` with `enabled` `false`, or any `mode` other than
  `"strict"` on a sampling sub-job, is rejected. `"strict"` fails a forward/backward
  request when any of its rows has no routing held by a sampling worker (for
  example, a row generated before a sampler restart); the request error is
  `router_replay_preflight_failed` with `stage` `"receive"` and `reason`
  `"receiver_error"`. `"best_effort"` routes such rows with the trainer's own MoE
  gate, replays the others, and reports the split in the
  `router_replay/rows_*` and `router_replay/tokens_*` metrics of
  [section 6.1](#61-forwardbackward---post-job_idforward-backward). A model
  whose MoE routers cannot route a row by their own gate, or that has no MoE
  routers, rejects `"best_effort"` when the training sub-job starts. With whole-block activation
  checkpointing, `"best_effort"` also requires `ac_config.router_replay_recompute`
  (default `true`); a training sub-job with it disabled rejects `"best_effort"`
  at startup. If the service does not yet support `"best_effort"`, router-replay
  bootstrap fails with a `router replay bootstrap rejected` error; use `"strict"`
  until the service is upgraded. If only some sampling workers lack support, a
  request with a missing row fails exactly as in `"strict"`.

`max_cache_bytes` is the per-worker cap in bytes. The service stores each
expert id as `uint8` when the model has at most 256 experts and as `uint16`
when it has 257 to 65536 experts. A `uint16` capture uses twice as many bytes
as a `uint8` capture for the same sequence length, MoE layer count, and top-k.
The service and the client do not choose the cap: set
`router_replay.max_cache_bytes` in the job body for each sub-job (on a sampling
sub-job built with the SDK, through `extra_sampling["router_replay"]`). The
repository's RL example fills in `5368709120` (5 GiB) for training and
`21474836480` (20 GiB) for sampling on MoE models, and describes an optional
planner that sizes a cap from the expert count, sequence length, MoE layer
count, and top-k; see
[Router-replay capacity planning](../../recipes/rl_quickstart/README.md#router-replay-capacity-planning).

`extra_training["model_provider"] = "dflash2"` trains a DFlash2
speculative-decoding draft against a frozen target. Its options and rules are in
[section 8.6](#86-dflash2-draft-training-and-serving).

For LoRA training, set `extra_training["peft_config"]` to a PEFT
`LoraConfig`-compatible object. It is validated and rewritten client-side, so it
must specify `peft_type="Lora"` — exactly that spelling, not the `"LORA"` a
Hugging Face `adapter_config.json` writes — plus `target_modules`,
`target_parameters`, or both. `r`, `lora_alpha`, `lora_dropout`, and `bias` are
filled with their defaults (`8`, `8`, `0.0`, `"none"`) by the client when
omitted, although explicit values are recommended when the same configuration is
also used by sampling. Unsupported keys are rejected.

`peft_config` is validated the same way on all three submission paths: typed
training, typed sampling ([section 8.3](#83-inferenceconfig)), and the raw
`create_job_from_body()` body. A config with no `peft_config` stays valid, and
every other key in `extra_training` / `extra_sampling` remains open
passthrough.

The current client also rejects an effective PrimeRL config that combines an
enabled/default `fused_cross_entropy` with `fp32_lm_head=True` or an integer
`fused_lm_head_token_chunk_size`. This check runs on the typed
`TrainingConfig` path and reads only those fields, at the top level and in the
`prime_rl` block, never `model_options`. The client is stricter than the
server, for example: it rejects an integer top-level
`fused_lm_head_token_chunk_size` under the default fused cross-entropy on any
job, where the server accepts it when `ep_size` is 1 or omitted; and the server
accepts `fp32_lm_head=true` with fused cross-entropy `true`, `false` or
`liger`, as it accepts `lm_head.fp32`, while the client rejects the field with
an enabled or default fused cross-entropy. To pass the client's check, set
`fused_cross_entropy` to `false` in the same place (top level or the
`prime_rl` block) as the chunk size or `fp32_lm_head`, or, on server versions
that support `model_options`, use it: the client does not check it. A
top-level `fused_cross_entropy` is read
only by the client. In the `prime_rl` block the server also reads
`fused_cross_entropy`: with `ep_size` > 1, `false` there turns the fused head
off. With `ep_size` > 1 the model reads the fp32 head and the chunk size
only from the `prime_rl` block entries, which `lm_head.fp32` and
`lm_head.token_chunk_size` also write; a top-level `fp32_lm_head` alone has no
effect there. With `ep_size` > 1 a top-level `fused_lm_head_token_chunk_size`
alone does not install the chunked head in the model, but the server still
switches the job to chunked log-probability handling, so do not send it alone
there: use `lm_head.token_chunk_size` with `lm_head.cross_entropy` set to
`false` (on server versions without `model_options`,
`prime_rl.fused_lm_head_token_chunk_size` with `prime_rl.fused_cross_entropy`
set to `false`). With `ep_size` 1 or omitted the top-level field installs the
chunked head by itself.

#### `model_options`

This subsection and the next document the API for server versions that
support `model_options`. Older server versions silently ignore the map: the
job runs with its other settings and the options do not apply. See the end of
[the `prime_rl` block](#prime_rl-block-deprecated) for what to keep sending.

`model_options` names each model option once, by one key, instead of through
the top-level fields, the dict fields and the `prime_rl` block above. Send it
in `extra_training` (and, for a sampling sub-job, in `extra_sampling`, see
[section 8.3](#model_options-on-a-sampling-sub-job)). The server checks the
map, writes each option onto the existing field or fields listed in the last
column below, and, when the sub-job starts, checks the keys against what the
model implementation supports. Apart from the `seq_len` default described
[below](#prime_rl-block-deprecated) and the `numerics.fp32_parity` default
(on; see the notes on single keys), this does not change a sub-job that does
not send `model_options`.

The client does not validate `model_options`, on the typed path or on the raw
`create_job_from_body()` path, so `cortex-training submit --dry-run` does not
catch the errors described below.

For a dense model with `ep_size` omitted:

```python
training = SubJobConfig.training_job(
    model_name="Qwen/Qwen3-8B",
    optimizer={"name": "AdamW", "lr": 1e-5},
    max_seq_len=8192,
    train_batch_size=8,
    n_gpus=8,
    extra_training={
        "model_options": {
            "lm_head": {"fp32": True, "token_chunk_size": 4096},
            "attention": {"backend": "flash_attention_3"},
        },
    },
)
```

With `ep_size` > 1, see the chunked LM head note below.

**Shape.** The map nests by key component: `{"lm_head": {"fp32": true}}` sets
`lm_head.fp32`, and the dotted form `{"lm_head.fp32": true}` names the same key.
Naming one key twice is an error. Nesting stops at a key, so the value of a key
is taken as given. `liger` is a single-word key that takes `true` or `false`. A
group of keys, such as `checkpointing` or `lm_head`, cannot be set to `true`,
`false` or any other value as a whole; set one of its keys instead. An absent
key leaves the existing field at its value or default.

**Keys.** A training sub-job accepts these 20 keys. The Runs in column says
where a key applies: `trainer` keys are accepted only in a training sub-job, and
`both` keys in either sub-job. The server checks the type of each value, and
for `numerics.optimization_dtype` the allowed set; for every other key the
model implementation checks the value when the sub-job starts. Where only some
values work, the Value column says so: an even count, or the names that work.

| Key | Runs in | Value | Sets |
|---|---|---|---|
| `checkpointing.mode` | trainer | non-empty string (`full`, `selective`) | `ac_config.mode` |
| `checkpointing.freq` | trainer | positive integer | `ac_config.freq` and `activation_checkpointing` |
| `checkpointing.targets` | trainer | list of strings (target names the model's layers support, such as `norm`) | `ac_config.targets`; used only with `checkpointing.mode` `selective` |
| `checkpointing.offload` | trainer | `true` or `false` | `ac_config.offload_config.enabled`; `false` sets nothing when no `ac_config` block results (see below) |
| `tiled_mlp.token_chunk_size` | trainer | positive integer | `tiled_mlp_token_chunk_size` |
| `lm_head.fp32` | both | `true` or `false` | `fp32_lm_head`; also `prime_rl.fp32_lm_head` when `ep_size` > 1 |
| `lm_head.token_chunk_size` | trainer | positive integer | `fused_lm_head_token_chunk_size`; also `prime_rl.fused_lm_head_token_chunk_size` when `ep_size` > 1 |
| `lm_head.vocab_chunk_size` | trainer | positive integer; takes effect only with `lm_head.token_chunk_size` | `fused_lm_head_vocab_chunk_size` |
| `lm_head.cross_entropy` | trainer | `true`, `false` or `liger` | `prime_rl.fused_cross_entropy` |
| `liger` | trainer | `true` or `false` | `true` applies Liger kernels on a huggingface model; `false` sets nothing |
| `moe.grouped_mm` | trainer | `true` or `false` | `prime_rl.moe_use_grouped_mm` |
| `moe.comm_backend` | trainer | non-empty string (`deepep`, `uccl`) | `prime_rl.ep_comm_backend` |
| `moe.comm_sms` | trainer | even positive integer | `prime_rl.deepep_num_sms` |
| `moe.comm_token_chunk` | trainer | positive integer | `prime_rl.deepep_token_chunk_size` |
| `attention.backend` | trainer | non-empty string (see below) | `attn_implementation` |
| `attention.sparse_mla` | trainer | not available for any model in the catalog that supports training | `prime_rl.sparse_mla_backend` |
| `compile.fullgraph` | trainer | `true` or `false` | `compile.fullgraph` |
| `numerics.fp32_parity` | trainer | `true` or `false` (default `true`) | `prime_rl.fp32_parity` when `ep_size` > 1; the top-level field `fp32_parity` otherwise |
| `numerics.fp32_residual` | trainer | `true` or `false` (experimental, default `false`) | the top-level field `fp32_residual` |
| `numerics.optimization_dtype` | trainer | `bfloat16` or `float32` | `prime_rl.optimization_dtype` when `ep_size` > 1; nothing otherwise |

An omitted `ep_size` counts as 1 throughout this section. Which keys fail when
the sub-job starts depends on the model and on `ep_size`:

- With `ep_size` 1 or omitted these keys fail at startup:
  `checkpointing.mode`, `checkpointing.targets`, `lm_head.cross_entropy`,
  `moe.grouped_mm`, `moe.comm_backend`, `moe.comm_sms`,
  `moe.comm_token_chunk`, `attention.sparse_mla` and
  `numerics.optimization_dtype`.
- With `ep_size` > 1, on models whose Hugging Face `model_type` is
  `qwen3_5_moe` (or `qwen3_5_moe_text`) (in the
  [model catalog](../../model-catalog/README.md), Qwen3.6-35B-A3B), these fail
  at startup: `compile.fullgraph`, `lm_head.vocab_chunk_size`,
  `attention.sparse_mla` and `numerics.fp32_residual`. `model_options.liger`
  set to `true` applies to huggingface models. `ep_size` above 1 needs
  `model_provider` `"arctic"`, so that combination is rejected before the model loads.
- With `ep_size` > 1 a model that is not a supported MoE model fails.

Other models or `ep_size` combinations may fail the job at startup.

Notes on single keys:

- `checkpointing.offload` takes only `true` or `false`. The other offload
  settings (`keep_last_n` and the rest) stay in `ac_config.offload_config`, and
  the two combine; the `ac_config` rule above, that offload requires
  `mode="full"`, still applies. `false` writes nothing when the job sends no
  `ac_config` or `prime_rl.ac_config` block and sets none of
  `checkpointing.mode`, `.freq` or `.targets` in the same map, because with
  `ep_size` > 1 any `ac_config` block turns activation checkpointing on; when
  one of those keys is set it creates the block, and `false` then writes
  `ac_config.offload_config.enabled: false`. It is still rejected against an
  explicit `ac_config.offload_config.enabled: true`.
- When the job also sends a `prime_rl.ac_config` block, which replaces
  `ac_config` for `ep_size` > 1, the `checkpointing.*` keys are written into
  that block too.
- `compile.fullgraph` set to either value turns per-layer `torch.compile` on,
  because the presence of `compile` enables it; `true` also requires each layer
  to compile as one full graph. `tiled_mlp.token_chunk_size` (or
  `tiled_mlp_token_chunk_size`) still cannot be combined with
  `compile.fullgraph=true`.
- Chunked LM head: with `ep_size` > 1, `lm_head.token_chunk_size` needs fused
  cross-entropy off. Set `lm_head.cross_entropy` to `false` (or send
  `prime_rl.fused_cross_entropy` as `false`). Fused cross-entropy defaults to
  `liger` there, and the server rejects the pair. It also rejects
  `lm_head.cross_entropy` set to `true` or `liger` together with an integer
  block `prime_rl.fused_lm_head_token_chunk_size`. `lm_head.fp32` combines
  with fused cross-entropy `true`, `false` or `liger`.
- Fractional token weights: a plain SFT job whose `loss_mask` has values other
  than 0 and 1 needs non-fused cross-entropy and, on every route, the chunked LM
  head off, because the loss then needs the full logits. Leave
  `lm_head.token_chunk_size` and `fused_lm_head_token_chunk_size` unset (with
  `ep_size` > 1 also `prime_rl.fused_lm_head_token_chunk_size`). To turn fused
  cross-entropy off, set `lm_head.cross_entropy` to `false` with `ep_size` > 1,
  or the block entry `prime_rl.fused_cross_entropy` to `false` with
  `model_provider` `arctic` and `ep_size` 1 or omitted; turn off
  `model_options.liger`.
- On server versions that have it, `numerics.fp32_parity` is on by default
  (`true`), so a job that sends no `model_options` runs it, and its
  log-probabilities and loss differ from those of a server version that predates
  the option. It applies to Qwen3.5-MoE models with `ep_size` > 1 and to dense
  Qwen3.5-family models (Hugging Face `model_type` `qwen3_5` or `qwen3_5_text`,
  for example Qwen3.8-27B) with `ep_size` 1 or omitted. With `true` the residual
  adds, partial rotary embedding and GatedDeltaNet beta gate are evaluated in
  fp32, as vLLM does. With `false` they are evaluated in the input dtype, as
  before the option existed, so the trainer's log-probabilities can differ more
  from the sampler's. Other dense models accept the key and are not changed by
  it, except that with sequence parallelism the GatedDeltaNet beta gate of any
  model follows it (so with the default it is evaluated in fp32 there too). With
  `ep_size` > 1 a model that is not Qwen3.5-MoE rejects the key when the sub-job
  starts. To turn the path off, send `"model_options": {"numerics":
  {"fp32_parity": false}}`. A server version that has the option but not
  `model_options` support ignores that map: a dense job cannot turn the path off
  there, and an `ep_size` > 1 job sends `prime_rl.fp32_parity: false`.
- Memory of `numerics.fp32_parity`: with full activation checkpointing (every
  layer: `activation_checkpointing` with `ep_size` 1 or omitted, an `ac_config`
  block of mode `full` and `freq` 1 with `ep_size` > 1), every decoder layer
  after the first holds its residual at the layer boundary as a second tensor,
  so GPU memory rises. For Qwen3.8-27B with rows of 40000 tokens, `sp_size` 4
  and `mb_spec.max_tokens_per_mb` 131072 (calls of about 120000 tokens), peak
  allocated memory was about 92 GiB per GPU with the option set to `false` and
  104 GiB with it on (the default), on GPUs with 139.8 GiB. The device uses more
  than the allocator reports (12 to 15 GiB more for one 262144-token row at
  `sp_size` 8), so leave headroom. With `sp_size` 4 and a budget of 262144
  (calls of about 240000 tokens, 60000 per GPU) the job with the option on ran
  out of memory; the same job with it off was not measured. Memory follows,
  approximately, the tokens each GPU holds in a call, which is the call's tokens
  divided by `sp_size`. `mb_spec.max_tokens_per_mb` (default `10240`, see the
  `extra_training` knobs above) limits how many rows share a call, but a row
  longer than it runs in a call of its own, so for such rows lowering the budget
  does not help: a larger `sp_size` (at most 8 for Qwen3.8), or turning the
  option off, lowers the memory. On a dense Qwen3.5-family model with `liger`
  on, of the decoder-layer and final norms only the first layer's input norm
  still runs Liger's RMSNorm kernel while this option is on.
- `numerics.fp32_residual` (experimental, default `false`) also keeps the
  residual stream in fp32 between decoder layers, instead of rounding it to the
  dtype of each layer's output. It applies only to dense Qwen3.5-family models
  with `ep_size` 1 or omitted; other dense models accept the key and are not
  changed by it, and with `ep_size` > 1 it fails at startup. `true` is rejected,
  when the sub-job starts, if `numerics.fp32_parity` is `false`. It needs more
  memory again (about 122 GiB per GPU allocated in the example above) and,
  together with `numerics.fp32_parity`, ran forward/backward about 6% slower on
  that model than a run on a different server build, so treat the figure as
  approximate.
- The Sets column names top-level fields for `numerics.fp32_parity` (with
  `ep_size` 1 or omitted) and `numerics.fp32_residual`. They carry the key to
  the dense model: send the key, not the field. A field sent without its key
  skips the startup check, and with `ep_size` > 1 it has no effect.
- `numerics.optimization_dtype` is the dtype the trainer keeps and optimizes
  the weights in. Qwen3.5-MoE models with `ep_size` > 1 support it, with
  default `bfloat16`, and with `ep_size` > 1 the sub-job's `dtype` is not
  used. With `ep_size` 1 the sub-job's `dtype` is used, and the key fails at
  startup.
- `attn_impl` (as in the shipped examples), `attn_implementation` (default
  `flash_attention_3`) and `prime_rl.attn`: all that are sent together with
  `attention.backend` must agree. `attn_impl`, when sent, takes precedence over
  `attn_implementation`, and `prime_rl.attn`, when sent, must equal that
  resolved value (`attn_implementation` defaults to `flash_attention_3`), or
  the job fails when it starts.
- Qwen3.5-MoE models with `ep_size` > 1 take `sdpa` (and `eager`, which they
  run as `sdpa`), `flash_attention_3` and `flash_attention_4` as the attention
  backend.

**Not accepted.** Any key that is not in the table is rejected, including
`peft` (LoRA is a training mode; set `peft_config` instead) and
`numerics.reduce_dtype` (gradient reduction always runs in fp32).

**A field and its key together.** A sub-job may send an existing field and the
`model_options` key that sets it only with the same value. Equality is plain
value equality, so `true` and `1` count as equal. The field
`activation_checkpointing` may also be sent as `activation_checkpointing_freq`,
`gradient_checkpointing_freq` or `gradient_checkpointing`; when several are
sent, the first in the order `activation_checkpointing`,
`activation_checkpointing_freq`, `gradient_checkpointing_freq`,
`gradient_checkpointing` counts. So `gradient_checkpointing=true` with
`checkpointing.freq=1` is accepted. Different values are rejected.
`liger=false` is rejected when the same training config already applies Liger kernels.
With `ep_size` above 1 the `fp32_parity` field is not compared: the key writes
`prime_rl.fp32_parity`, and the key is compared with that entry. The shipped
dense training configs send `model_provider` `huggingface`, and the Qwen3.5 and
Qwen3.8 ones a `fused_lm_head_token_chunk_size` of 8192, so `liger: true`, or a
`lm_head.token_chunk_size` other than 8192, is rejected as a conflict until you
change or remove that field.

**Each sub-job on its own.** The server validates each sub-job's map alone and
never copies a key from one sub-job to another. A key that runs on both sides,
such as `lm_head.fp32`, must be set in every sub-job that needs it: in the
training sub-job for the trainer's head and in the sampling sub-job for the
sampler's.

**Invalid maps.** The rejected inputs include:

- a `model_options` that is not an object;
- a key that is not in the table, including `peft` and
  `numerics.reduce_dtype`;
- a key in the wrong sub-job;
- a group set as a whole;
- a value of the wrong type, such as a `tiled_mlp.token_chunk_size` that is not
  a positive integer;
- a field and its key with different values;
- a field that a key writes into and that holds something other than an
  object, such as `prime_rl` set to a number together with a `moe.*` key;
- the chunked LM head combinations described in the notes above.

The client does not catch these inputs. A rejected input may be refused when
you create the job, or the job may be accepted and later end `failed`
([section 3.2](#32-job-states)); the server's message may not be returned to
you.

**Checks when the sub-job starts.** When a training sub-job starts, it checks
each key in `model_options` against what the model implementation supports,
as listed above. The check looks at which keys are present, not at their
values, with one exception: `liger` set to `false` asks for nothing and is
skipped. So `compile.fullgraph: false` is still checked, because it turns
per-layer compile on, and fails where `compile.fullgraph` is not supported. A
key that is not supported fails the sub-job, as do other startup failures such
as a value the model implementation rejects. The job ends `failed`
([section 3.2](#32-job-states)), and its `reason` need not identify the
option. To find the cause, compare the keys you sent against the table above
and the `ep_size` lists after it.

#### `prime_rl` block (deprecated)

`training_config.prime_rl` is deprecated in favor of `model_options`. It keeps
working: the server still accepts the block and reads it as before, apart from
the `seq_len` default described below and the `numerics.fp32_parity` default
(see the notes on single keys), which applies whether or not a job sends the
block. The table gives the entries that have a
key, and a few that the server sets, ignores or rejects. An entry that it does
not list, such as `trust_remote_code`, has no key and stays in the block.

| Block entry | Replacement |
|---|---|
| `ac_config` | `checkpointing.mode`, `.freq`, `.targets`, `.offload`; `router_replay_recompute` and the other `offload_config` fields have no key and stay in the top-level `ac_config` |
| `ep_comm_backend` | `moe.comm_backend` |
| `deepep_num_sms` | `moe.comm_sms` |
| `deepep_token_chunk_size` | `moe.comm_token_chunk` |
| `moe_use_grouped_mm` | `moe.grouped_mm` |
| `fused_cross_entropy` | `lm_head.cross_entropy` with `ep_size` > 1; no key with `ep_size` 1 or omitted (see below) |
| `fused_lm_head_token_chunk_size` | an integer: `lm_head.token_chunk_size`; `"disabled"` or `"auto"` mean no chunked head: omit the key |
| `fp32_lm_head` | `lm_head.fp32` |
| `fp32_parity` | `numerics.fp32_parity` with `ep_size` > 1. Only Qwen3.5-MoE models on server versions that have the option read this entry; a server version without the option, or another model, fails an `ep_size` > 1 job that carries it when the sub-job starts. With `ep_size` 1 or omitted the entry has no effect, while the key does |
| `sparse_mla_backend` | `attention.sparse_mla`, which no model in the catalog that supports training takes |
| `attn` | `attention.backend` |
| `optimization_dtype` | `numerics.optimization_dtype` with `ep_size` > 1; with `ep_size` 1 or omitted the entry is ignored |
| `seq_len` | on server versions with this behavior, set by the server from `max_seq_len` with `ep_size` > 1 (below); no effect with `ep_size` 1 or omitted |
| `reduce_dtype` | rejected: gradient reduction always runs in fp32 |
| `tiled_mlp_token_chunk_size` | rejected in the block: use `tiled_mlp.token_chunk_size` |

With `ep_size` 1 or omitted, `lm_head.cross_entropy` fails at startup and the
block entry `fused_cross_entropy` is the only spelling: with
`model_provider="arctic"` it decides whether the server refuses
forward/backward requests whose loss needs per-token log-probabilities, and
with `"huggingface"` it has no effect. `model_options.liger` is separate: it
applies Liger kernels on a huggingface model.

With `ep_size` 1 or omitted, the block entries `fp32_lm_head`,
`fused_lm_head_token_chunk_size`, `ac_config` and `fp32_parity` have no effect,
while their keys (`lm_head.fp32`, `lm_head.token_chunk_size`,
`checkpointing.freq`, `checkpointing.offload`, `numerics.fp32_parity`) take
effect, so do not translate such an entry mechanically: for example, a block
`fused_lm_head_token_chunk_size` of 4096 does nothing on such a job, while
`lm_head.token_chunk_size` of 4096 turns the chunked LM head on, and a block
`fp32_parity` of `false` does nothing, while `numerics.fp32_parity` set to
`false` turns the fp32 path off. Conversely, the keys for the block entries
`ep_comm_backend`, `deepep_*`, `moe_use_grouped_mm`, `sparse_mla_backend`,
`fused_cross_entropy` and `optimization_dtype`, and for the `mode` and
`targets` parts of `ac_config`, fail a dense job when it starts, so do not
translate those entries for one.

**`seq_len`.** On server versions with this behavior, with `ep_size` > 1 the
server sets the sequence length the model is built for from the sub-job's
`max_seq_len`, and a `prime_rl.seq_len` that is still sent is used instead.
Older server versions leave that length at its default of 4096 unless the
block sends `seq_len`.

A client that may talk to a server version without `model_options` support
keeps sending, with the same values, the fields that the Sets column of the
key table names (and `vllm_config.fp32_lm_head` for sampling). With
`ep_size` > 1 those include the `prime_rl` block entries, sent as before, and
`prime_rl.seq_len` equal to `max_seq_len`; with `ep_size` 1 or omitted, it
sends the top-level field where the Sets column names one, except
`fused_cross_entropy`, which stays in the block. `numerics.fp32_residual` has
no earlier spelling. `numerics.fp32_parity` has one only with `ep_size` > 1,
the block entry `prime_rl.fp32_parity`; a dense job has none, and the
top-level fields named for the two keys in the Sets column do not exist on
such a server, which ignores them. Send
`prime_rl.fp32_parity` only to a server version that has the option and for a
Qwen3.5-MoE model: any other server or model fails an `ep_size` > 1 job that
carries it when the sub-job starts. A server version that supports
`model_options` but has fewer options than the table above accepts only the
keys it knows and rejects the others, such as the `numerics` keys, as unknown
keys.

### 8.3 `InferenceConfig`

The typed client requires:

| Field | Type | Client validation |
|---|---|---|
| `max_seq_len` | integer | Greater than zero |
| `n_gpus` | integer | Greater than zero |

`multiplex_job_id` is optional. `extra_sampling` is an open passthrough object;
common values include `gpu_memory_utilization`, a nested `vllm_config`, and
`model_options` (see [below](#model_options-on-a-sampling-sub-job)).

Enable speculative decoding on a sampling sub-job with
`vllm_config.speculative_config`. The client forwards that block to the
server. Typical keys are `method`, `model` (the draft model), and
`num_speculative_tokens`.

`speculative_config.model` uses the same convention as `model_name`: pass an
`<org>/<model>` Hub id. The server maps it to the baked model cache.
Explicit local paths are used as-is. Callers should not hard-code cache
locations.

```python
sampling = SubJobConfig.sampling_job(
    model_name="Qwen/Qwen3.8-27B",
    max_seq_len=16384,
    n_gpus=8,
    extra_sampling={
        "vllm_config": {
            "tensor_parallel_size": 1,
            "gpu_memory_utilization": 0.85,
            "speculative_config": {
                "method": "dflash",
                "model": "z-lab/Qwen3.8-27B-DFlash2",
                "num_speculative_tokens": 7,
            },
        },
    },
)
```

To serve a draft trained with the `dflash2` provider, set
`speculative_config.from_source_checkpoint` instead of `model`; see
[section 8.6](#86-dflash2-draft-training-and-serving).

For LoRA sampling, set `extra_sampling["peft_config"]` when creating the
sub-job. This enables the vLLM LoRA manager before the model starts. The
adapter's `r`, `lora_alpha`, and `target_modules` must match the training
configuration used for adapter synchronization. It is validated and rewritten by
the same rules as the training block (see
[section 8.2](#82-trainingconfig)).

`vllm_config.clear_cache_on_weight_sync` controls whether a weight sync clears
the sampling sub-job's prefix cache. It is a boolean, default `true`, and
applies only to the default weight sync (see
[section 7.2](#72-weight-sync)). Set it to `false` to opt out, for example
`extra_sampling={"vllm_config": {"clear_cache_on_weight_sync": False}}`. With
`false`, only a best-effort reset after the sync remains. That reset cannot clear
blocks held by running requests, so requests may read KV computed under the old
weights. The key is not validated: a misspelled key is silently ignored, and the
sync keeps clearing the cache. The `clear_cache` key in each sampling target's
sync result shows whether the opt-out was applied (see
[section 7.2](#72-weight-sync)).

For either config type, the server requires `multiplex_job_id` to be a complete
`{job_id}:{sub_job_type}:{index}` id outside the job being created.

#### `model_options` on a sampling sub-job

On the server versions that [section 8.2](#model_options) describes, a sampling
sub-job takes `model_options` in `extra_sampling`, with the shape, conflict and
error rules of that section. It accepts only the keys that run on the
sampler:

| Key | Runs in | Value | Sets |
|---|---|---|---|
| `lm_head.fp32` | both | `true` or `false` | `vllm_config.fp32_lm_head` |

Every other key in the section 8.2 table runs only in the trainer and is
rejected, as are the keys under "Not accepted" in
[section 8.2](#model_options). A rejected input may be refused when you create
the job, or the job may be accepted and later end `failed` ([section
3.2](#32-job-states)); the server's message may not be returned to you. Nothing
is copied from the training sub-job, so a job that wants the fp32 head on both
sides sets `lm_head.fp32` in both sub-jobs:

```python
sampling = SubJobConfig.sampling_job(
    model_name="Qwen/Qwen3-8B",
    max_seq_len=8192,
    n_gpus=2,
    extra_sampling={"model_options": {"lm_head": {"fp32": True}}},
)
```

### 8.4 `source_checkpoint_info`

```json
{
  "checkpoint_id": "checkpoint-id",
  "source_job_id": "source-job-id"
}
```

Exactly one source is required:

- `checkpoint_id` identifies a checkpoint saved by Cortex Training.
  `source_job_id` identifies the job that owns it and is required for cross-job
  initialization.
- `external_stage_path` identifies a complete Hugging Face safetensors
  directory in a stage the submitting role can read. It cannot be combined with
  `checkpoint_id` or `source_job_id`.

```json
{
  "external_stage_path": "@MY_DB.MY_SCHEMA.MODEL_IMPORT/qwen-sft-run7"
}
```

The typed client forwards this object without validating its fields. The server
resolves stage credentials; clients must not provide `stage_info` themselves.

### 8.5 Memory-diagnostics settings

Training workers expose low-volume, customer-facing memory observability through
`training_config` keys. The typed client has no dedicated fields for these, so
pass them through `extra_training`. Each is an optional per-job override; when
omitted or `null`, the server system default applies.

| Key | Type | Effect |
|---|---|---|
| `step_peak_memory_log` | bool | Adds a `peak_memory` object (`gpu_peak`, `cpu_peak` byte counts) to each `/step` result. See [section 6.2](#62-optimizer-step---post-job_idstep). |
| `training_memory_telemetry` | bool | Emits structured allocator events (`fwd_bwd_end`, `step_start`, `step_end`) to the training event stream. |

```python
training = SubJobConfig.training_job(
    model_name="Qwen/Qwen3-1.7B",
    optimizer={"name": "AdamW", "lr": 1e-4},
    max_seq_len=2048,
    train_batch_size=8,
    n_gpus=8,
    extra_training={"step_peak_memory_log": True},
)
```

`step_peak_memory_log` costs one `all_reduce(MAX)` per step; both settings are
off by default. Failure snapshots on a failed `/forward-backward` or `/step` are
independent of these flags. Per-rank operator diagnostics configured by the
launcher are out of scope for this client-facing surface.

### 8.6 DFlash2 draft training and serving

A DFlash2 draft is a speculative-decoding draft model trained against a frozen
target. It spans the training sub-job ([section 8.2](#82-trainingconfig)), the
checkpoint it saves ([section 8.4](#84-source_checkpoint_info)), and a sampling
sub-job that serves it as the speculator ([section 8.3](#83-inferenceconfig)).

#### Training a draft

`extra_training["model_provider"]` accepts `huggingface`, `arctic` ([section
8.2](#82-trainingconfig) explains its spelling), `dflash2`, and
`cosmos3_generator` (a generation tower's training, see [section
10.7](#107-generation-batches-flow-matching)). With `dflash2`,
`model_name` is the frozen target, and the draft is configured by
`extra_training["dflash2"]`.

`extra_training["dflash2"]` is required when the provider is `dflash2` and is
rejected for every other provider. Unknown keys are rejected.

| Key | Default | Meaning |
|---|---|---|
| `draft_config` | required | Contents of the draft's `config.json` (`architectures` and `dflash_config`); always required, even with `init_from` |
| `init_from` | none | Optional existing draft directory (with `model.safetensors`) to warm-start the weights from; the architecture still comes from `draft_config` |
| `attention_backend` | `sdpa` | `sdpa`, `flex_attention`, or `eager` |
| `num_anchors` | `512` | Anchor blocks sampled per sequence; greater than zero |
| `loss_decay_gamma` | `7.0` | Per-slot loss decay; greater than zero, or `null` to disable |
| `selector_loss_alpha` | `1.0` | Weight of the selector loss; zero or greater |
| `selector_stop_gradient` | `false` | Detach the selector's inputs so only its own parameters train on its loss |
| `objective_chunk_blocks` | `128` | Blocks per vocabulary-projection chunk; bounds memory |
| `seed` | `0` | Seed for draft initialization and anchor sampling |

A `dflash2` job is rejected when any of these hold:

- `activation_checkpointing` is anything other than `false`. The draft
  recomputes its own forward, so the default of `true` must be overridden.
- `fp32_parity`, `fp32_residual`, or `text_config_overrides` is set.
- `ds_config.bf16.bf16_master_weights_and_grads` or
  `ds_config.bf16.bf16_optimizer_states` is enabled. The service keeps master
  weights and optimizer states in fp32 for this provider, whatever the job
  asks for, so these two flags cannot turn that off. Copying a `ds_config` from
  another job that sets either flag fails.
- A generic model patch, such as Liger kernels, is requested. Patches are
  rejected, not ignored.
- `sp_size` or `ep_size` is greater than one. The provider supports data
  parallelism only, so both must be `1` or omitted.

Requests use `processing.loss_fn="dflash2"`. It reads `loss_mask`, the usual
prediction-aligned supervision mask, and does not use vocabulary `action_masks` or
`compute_logprobs`. Its ratio metrics are returned as additive
`loss_term_<name>__num` and `loss_term_<name>__den` pairs; divide them to get exact
pooled ratios.

```python
training = SubJobConfig.training_job(
    model_name="Qwen/Qwen3-8B",  # the frozen target
    optimizer={"name": "AdamW", "lr": 1e-4},
    max_seq_len=2048,
    train_batch_size=8,
    n_gpus=8,
    extra_training={
        "model_provider": "dflash2",
        "activation_checkpointing": False,
        "dflash2": {"draft_config": draft_config},  # contents of the draft's config.json
    },
)
```

#### Serving a trained draft

To serve a draft trained with the `dflash2` provider, set
`vllm_config.speculative_config.from_source_checkpoint` to `true` instead of
`model`, and name the training job's weights-only checkpoint in
`source_checkpoint_info` (`checkpoint_id` and `source_job_id`). The checkpoint
becomes the draft model, `model_name` stays the target, and the flag is not
forwarded to vLLM. The checkpoint is not treated as a LoRA adapter.

The flag is rejected unless all of these hold:

- The job is a sampling job.
- `source_checkpoint_info` names a checkpoint saved by Cortex Training, not an
  `external_stage_path`.
- `speculative_config.model` is not set. A job names its draft either by `model`
  or by this flag, not both.

---

## 9. DSSST1 binary wire protocol

### 9.1 Why DSSST1

DSSST1 is a safetensors-based frame implemented by `cortex_training.wire`. It
serializes nested dict/list/tuple structures containing tensors and JSON-safe
values without pickle execution.

`wire.loads()` explicitly rejects legacy pickle and `torch.save` signatures.

### 9.2 Frame contents

A frame is one safetensors blob:

```text
u64 header length | safetensors JSON header | tensor bytes
```

Safetensors metadata contains:

- `dss`: the nested structure skeleton and wire version `DSSST1`.
- `op`: optional operation metadata such as response options, router replay,
  and request/result chunk descriptors.

**Router replay uses the `op` metadata object for both forward endpoints.** See [section 7.4](#74-bootstrap-router-replay) for the `router_replay` descriptor, the bootstrap-returned sampling zone ID, and an encoding example. Per-row replay inputs remain in the model payload, not operation metadata.

Encode/decode:

```python
from cortex_training import wire

frame = wire.dumps(value, metadata=metadata)
value = wire.loads(frame)
metadata = wire.read_metadata(frame)
```

### 9.3 Request chunking

`forward_backward()`, `generate()`, and byte `forward()` call:

```python
wire.encode_byte_chunks(
    frame,
    kind="request",
    operation="fwd-bwd-or-generate-or-forward",
    max_bytes=...,
)
```

`forward_backward()` always sends a chunk envelope, including when the request
fits in one chunk, so every logical operation has a caller-generated identity.
`generate()` still sends the original frame unchanged when it fits, as
`application/octet-stream`. Byte `forward()` also sends the original frame
unchanged when it fits; it splits only when the encoded JSON body would exceed
`CORTEX_TRAINING_FORWARD_OPERATION_MAX_JSON_BYTES` (default 16 MiB). Those
chunks travel inside the `/operation` JSON envelope (`payload_b64`) rather than
as octet-stream. Each DSSST1 request chunk contains:

- A `uint8` payload tensor.
- `chunk_idx` and `total_chunks`.
- `chunk_group_id`.
- Original frame size and SHA-256.
- Operation name.

For forward-backward, `chunk_group_id` is also the idempotency identity and
`frame_sha256` binds that identity to one exact frame:

- The server retains accepted chunks with the training job rather than the
  HTTP connection.
- An unknown group must start at chunk `0`. A later first chunk returns `409`
  with code `chunk_group_restart_required`; the client may replay once from
  chunk `0` using the same encoded chunks and group id.
- Repeating the same group id and frame hash returns or waits for the original
  execution result. It does not run forward-backward again.
- Reusing a group id with a different frame hash, chunk count, or chunk payload
  returns `409`.

The final chunk schedules work and returns the pollable `request_id`. Retrying a
final chunk after losing its response can return a new `request_id`, but both
request records resolve through the same at-most-once forward-backward
execution.

### 9.4 Encoded results

A non-chunked DSSST1 result can appear inside poll JSON as:

```json
{
  "content_type": "application/octet-stream",
  "encoding": "base64",
  "wire_format": "DSSST1",
  "payload_b64": "base64-frame"
}
```

`poll_request()` base64-decodes and passes the frame to `wire.loads()`. If the
JSON envelope also has a `metrics` object, those keys are shallow-merged into
the decoded result's `metrics`. Envelope keys win on collision. Payload
`metrics` are kept when the envelope has none.

A result with `payload_b64` but no `wire_format` is left encoded unless
`poll_request()` is completing a `forward()` request id minted by this client.
In that case the blob is decoded the same way and envelope `metrics` are merged.

### 9.5 Result chunks

Large results can arrive through poll events:

```json
{
  "type": "result_chunk",
  "payload_b64": "base64-chunk-frame",
  "payload_sha256": "sha256"
}
```

A poll can also include `next_cursor`. `poll_request()` drains all pages,
validates chunk SHA-256 values, uses `wire.decode_result_chunks()`, and returns
the reconstructed object. Terminal-page `result.metrics` are merged into that
object with the same envelope-wins rule as [section 9.4](#94-encoded-results).

---

## 10. Forward/backward batch contract

### 10.1 Transport-level object

The transport accepts a DSSST1 object. The minimal conventional shape is:

```python
batch = {
    "args": (),
    "kwargs": {
        "input_ids": input_ids,
        "labels": labels,
    },
}
```

Common model kwargs are `input_ids`, `attention_mask`, `position_ids`, and
`labels`, generally shaped `[batch, sequence]`.

### 10.2 Readable payload helper

`build_forward_backward_payload(spec)` is a CLI/readability helper. It builds
only `args` and `kwargs`, then calls `serialize_forward_backward_args()`.

Direct tensor-shaped JSON:

```json
{
  "payload": {
    "kwargs": {
      "input_ids": {"data": [[1, 2, 3]], "dtype": "long"},
      "labels": {"data": [[2, 3, -100]], "dtype": "long"}
    }
  }
}
```

It can also tokenize `texts` with a configured Transformers tokenizer.

When building labels, supported strategies are:

- `next_token` / `shifted_input_ids`
- `input_ids` / `self`
- `none`
- explicit tensor data

The default helper strategy is next-token labels. It rolls input ids left,
sets the last target to `ignore_index` (default `-100`), and can mask padding.

### 10.3 ArcticTraining extensions

ArcticTraining serializes a larger object directly with `wire.dumps()`:

```python
batch = {
    "args": (),
    "kwargs": {...},
    "context": {...},
    "processing": {
        "loss_fn": "grpo",
        "config": {...},
        "post": [...],
    },
}
```

`context` and `processing` are open backend contracts. Their accepted keys,
registered loss functions, and post-processors come from the deployed training
backend, not the REST schema. The optional ratio controls of the `grpo` loss and
its variants, and the `grpo` teacher term, both described below, are an
exception: their configuration keys, context tensors, and the metrics named
below, are listed here.

Do not use `build_forward_backward_payload()` for this extended shape: that
helper currently ignores `context` and `processing`.

#### Ratio controls for the CISPO loss

On server versions that include these controls, the `grpo` loss and its variants
`ap_grpo`, `grpo_echo_v1`, and `ap_grpo_echo_v1` accept optional ratio controls
in `processing.config`. All are off by default, and any active control requires
`use_cispo_loss` to be `true`. The masks drop tokens from the CISPO policy term
only; the loss normalizers stay as they were.

| Key | Meaning |
|---|---|
| `ratio_mask_bounds_pos`, `ratio_mask_bounds_neg` | Inclusive importance-ratio bands, chosen by the sign of the token's advantage (see below). A pair `[low, high]` of finite numbers or `null`, with `low < high` and `low >= 0`; a `null` end is unbounded |
| `prob_diff_mask_max_pos`, `prob_diff_mask_max_neg` | Finite, non-negative maximum directional probability gap between the current policy and the sampler |
| `seq_mask_stat` | The sequence statistic that the sequence gate tests: `mean_log_ratio` (default) or `mean_k3` |
| `seq_mask_bounds_pos`, `seq_mask_bounds_neg` | Inclusive bands for that statistic, chosen by advantage sign (see below). A pair of finite numbers or `null`, with `low < high`; a `null` end is unbounded |
| `ratio_m2_threshold` | Finite, positive M2PO filtering threshold for the current-policy versus sampler ratio |
| `log_ratio_sq_coef` | Finite, non-negative coefficient of a squared log-ratio penalty. Unlike the masks, the penalty is computed over the original loss mask whatever the masks drop. A positive value is rejected with `token-mean` aggregation when `sequence_loss_weights` is present |
| `ratio_stats` | Boolean. `true` reports the ratio metrics (histograms, mask counts, and the metrics below) without enabling a mask |
| `ratio_mask_rebalance` | Boolean. `true` rescales the kept advantages of each sign that keeps any mass so that its total returns to its pre-mask value (see below) |

A control is active as soon as its key is present with a valid value, even a
neutral one such as `log_ratio_sq_coef: 0.0`. An explicit `null` is rejected for
every ratio-control key, so omit a key to leave it off; inside a bounds pair, a
`null` end still means unbounded. An explicit `false` of `ratio_stats` or
`ratio_mask_rebalance` does not count: a request whose only ratio-control keys
are one or both of these set to `false` is inert and needs no `use_cispo_loss`.
The mixed losses `grpo_mixed_v1` and `ap_grpo_mixed_v1` reject every
ratio-control key, including an explicit `false`, so that policy-only gates
cannot affect NLL tokens.

The `_pos` and `_neg` gates split tokens by the sign of the token-level
advantage, before any sequence-level averaging and including the teacher term
when it is enabled. An advantage of exactly `0` counts as positive. With
`importance_sampling_level` set to `"sequence"`, the CISPO term uses each
sequence's averaged advantage while the gates keep the token-level sign, so the
two can differ. A sequence is tested against `seq_mask_bounds_pos` when it has
at least one positive-side token and against `seq_mask_bounds_neg` when it has
at least one negative-side token, and a band violation drops only that side's
tokens.

Whenever a ratio control is active, the `metrics` of the forward/backward result
carry the keys below. Keys ending in `_sum` are added up over workers. The
result also carries other ratio-control entries, such as per-drop counts and
further histogram bins, that are not listed here.

| Metric | Meaning |
|---|---|
| `ratio_mask_pos_pre_mass_sum`, `ratio_mask_neg_pre_mass_sum` | The advantage mass before masking: `\|A\|` summed over the policy tokens with advantage `A >= 0` (`pos`) or `A < 0` (`neg`). It goes through the loss's own normalization (for `token-mean`, divided by the number of policy tokens in the whole request), without the data-parallel factor and without importance, clip, `rollout_is_weights`, or `behav_imp_weight_cap` weights. `A` is the advantage the CISPO term uses: with `importance_sampling_level` set to `"sequence"`, each sequence's averaged advantage, so the sequence counts as `pos` or `neg` as a whole by the sign of its mean |
| `ratio_mask_pos_kept_mass_sum`, `ratio_mask_neg_kept_mass_sum` | The same sums over the tokens that survive every active drop (ratio band, probability gap, sequence gate, `ratio_m2_threshold`) |
| `ratio_mask_kept_k3_sum` | The sum over the kept tokens of `exp(d) - 1 - d`, where `d` is the trainer log probability minus the sampler log probability (`old_log_probs_shifted`), clamped to `[-20, 20]`. It is raw, not divided by the loss denominators, and is `0` when the request has no `old_log_probs_shifted` |
| `ratio_trainable_token_count`, `ratio_mask_dropped_token_count` | The policy tokens the ratio controls see, and how many of them some active drop removes |
| `seq_stat_bin_<i>_sequence_count`, `i` from `0` to `6` | The number of sequences whose log ratio (current policy minus sampler log probability), averaged over the sequence's policy tokens, falls in bucket `i` of the edges `-0.2, -0.05, -0.01, 0.01, 0.05, 0.2`. Each bucket includes its upper edge: bucket `0` holds values up to `-0.2` and bucket `6` values above `0.2`. It always bins the mean log ratio, also when `seq_mask_stat` is `mean_k3` |
| `ratio_mask_rebalance` | The flag as `0.0` or `1.0` |
| `ratio_rebalance_pos_post_mass_sum`, `ratio_rebalance_neg_post_mass_sum` | Only with `ratio_mask_rebalance` set to `true`. The kept mass of the sign after scaling: equal to its pre-mask mass, up to rounding, when the sign's kept mass is positive, and `0` when it is not |
| `ratio_rebalance_pos_unrestored_mass_sum`, `ratio_rebalance_neg_unrestored_mass_sum` | Only with `ratio_mask_rebalance` set to `true`. The pre-mask mass of a sign whose kept mass is `0`, and `0` otherwise |

The four mass sums equal their value for the unsplit batch, up to rounding, when
the loss normalization is request-global: `token-mean`; `prompt-mean` with
`prompt_group_ids` (the service derives the request-wide counts it needs) or with
client-supplied `sequence_loss_weights`; and the `seq-mean-token-sum`,
`seq-mean-token-sum-norm`, and `seq-mean-token-mean` values of `loss_agg_mode`
when the client sends a request-global `global_batch_size`. Otherwise each call
normalizes by its own counts, and so do these sums. Sequence-parallel shards
count once, and a worker with no policy token reports `0`. The `post` and
`unrestored` sums below are in the same normalized units and are also added up
over workers. The k3 sum and the two counts are not normalized: they add up across microbatches, workers, and
sequence-parallel ranks in every aggregation mode, apart from the placement
effects below.

`ratio_m2_threshold` ranks the tokens of one model call, so with it the kept
mass, the dropped count, and the k3 sum depend on how rows are placed on
workers, while the pre-mask mass does not. The baseline `m2_threshold` key,
which is not `ratio_m2_threshold`, acts on the tokens a worker holds in one call
(under sequence parallelism, on each rank's own window) and removes tokens
before the ratio controls act. Those tokens are in neither the pre-mask nor the
kept mass, and are excluded from `ratio_trainable_token_count`. With it the
masses, the k3 sum, and the counts depend on how rows are placed in calls and on
the sequence-parallel split, and with several calls per worker on
`max_tokens_per_mb`. With either key the restoration scale below depends on
placement as well.

The clamp of `d` applies to the reported k3 sum only: `seq_mask_stat` set to
`mean_k3` gates on the unclamped k3. The kept-token mean is
`ratio_mask_kept_k3_sum / (ratio_trainable_token_count -
ratio_mask_dropped_token_count)`. When the request carries
`old_log_probs_shifted`, the service also reports
`trainable_logprob_lowvar_all/mean`, the same estimator over every trainable
token before masking, with the same clamp. With no drop, no token removed by the
baseline `m2_threshold`, and finite log probabilities,
`ratio_mask_kept_k3_sum / ratio_trainable_token_count` equals it up to rounding.
The service computes `trainable_logprob_lowvar_all/mean` with `exp(d) - 1 - d` in
float32, which loses precision for `|d|` of about `1e-3` or less, so a gap there
comes from that metric. A trainer log probability that is not finite is replaced
by `0` before the loss, and its token still counts. A sampler log probability
that is not finite at a trained token makes the request fail, so no k3 sum is
returned.

With `ratio_mask_rebalance` set to `true`, once the masks have decided which
tokens to drop, the kept tokens of positive advantage are scaled by `P0/Pk` and
those of negative advantage by `N0/Nk`. `P0` and `N0` are
`ratio_mask_pos_pre_mass_sum` and `ratio_mask_neg_pre_mass_sum`; `Pk` and `Nk`
are `ratio_mask_pos_kept_mass_sum` and `ratio_mask_neg_kept_mass_sum`; all four
are summed over all workers. Every worker applies the same scale, and each sign
returns to its own pre-mask mass, not to the other sign's. Only advantage
magnitudes change: which tokens are dropped, the counts, and the k3 sum do not
depend on the scaling. The scale is computed for one forward/backward request,
so a step split across several requests gets one scale per request, and a sign
that loses all its mass in one part is not restored there. A sign whose kept mass
is `0` has nothing to scale, including a sign whose only surviving tokens have
advantage `0`: its scale is `1` and its pre-mask mass is reported as
unrestored. With nothing dropped, both scales are `1` and the objective is
unchanged, up to rounding. The scale is not capped and is not reported, but it
can be computed from the reported masses, and it is large when little of a
sign's mass survives (`100` when one of 100 equal-magnitude positive tokens is
kept). The CISPO ratio clip (`is_weight_clip_max`, when set) still applies
independently of the scaling, so the restoration does not equalize
ratio-weighted gradients.

`ratio_mask_rebalance` set to `true` and `ratio_m2_threshold` each require one
packed model call per worker. A request that would need more than one call per
worker is rejected before it is dispatched to the workers, with an error that
names the key (both keys when both are set) and the per-worker call counts. The
training sub-job's `training_config.mb_spec.max_tokens_per_mb` budget (default
`10240` tokens when `mb_spec` or the key is omitted) must therefore be large
enough to keep each worker's share in one call. Two rejections come later:
`ratio_m2_threshold` is also rejected under sequence parallelism, and an active
ratio control without `use_cispo_loss` is rejected. A worker raises both when it
resolves the loss, before any forward pass.

#### Teacher term for on-policy distillation

On server versions that include it, the `grpo` and `ap_grpo` losses accept a
teacher term that adds, at every trained token, a clipped teacher-minus-policy
log ratio to that token's advantage:

```text
advantage[i] += teacher_tau * clamp(teacher_log_probs_shifted[i] - log_prob[i],
                                    -teacher_clip_negative, teacher_clip)
```

`log_prob[i]` is the training policy's own log probability, detached. With
`context["advantages"]` all zero, this term is the whole signal and the update
is an on-policy distillation step on reverse KL to the teacher; with task
advantages, the two add.

| Key | Meaning |
|---|---|
| `teacher_tau` | Finite, non-negative weight of the term. `0` (the default) turns it off |
| `teacher_clip` | Finite, positive upper clip on the log ratio. Required when `teacher_tau > 0` |
| `teacher_clip_negative` | Optional finite, non-negative magnitude of the lower clip. Defaults to `teacher_clip` |

When `teacher_tau > 0`, `context` must carry `teacher_log_probs_shifted`: a
floating-point tensor with the same shape as the prediction-aligned
log probabilities, where position `i` holds the teacher's log probability of
`input_ids[:, i + 1]` (see [section 10.4](#104-shifted-log-probability-convention)).
Positions outside `loss_mask` are ignored, as are positions whose teacher value
is not finite. The term also requires the default token-level
`importance_sampling_level`, and with `token-mean` aggregation it rejects
`sequence_loss_weights`. Configuration keys are checked by name, so a misspelled
key fails the request instead of training without the term.

With the term enabled, the `metrics` of the forward/backward result carry:

| Metric | Meaning |
|---|---|
| `teacher_tau` | The weight that was applied |
| `teacher_term_token_count` | Tokens that received the term |
| `teacher_log_ratio_sum` | Sum of the unclipped teacher-minus-policy log ratios over those tokens |
| `teacher_clipped_log_ratio_sum` | The same sum after clipping |

`-teacher_log_ratio_sum / teacher_term_token_count` is a per-token estimate of
the reverse KL from the policy to the teacher on the trained tokens.

### 10.4 Shifted log-probability convention

ArcticTraining's RL adapter documents `_shifted` log-probability tensors as:

```text
tensor[:, i] is the log probability of input_ids[:, i + 1]
```

This is an ArcticTraining processing convention, not a REST-level field
requirement.

### 10.5 Custom losses

`forward_backward_custom()` (see
[Custom losses](python-sdk.md#custom-losses)) trains on a custom loss `L`
computed in the client over the per-token log-probabilities `logprobs`. It uses
the existing routes; a client in another language can send the same frames.

The forward pass is a `forward` operation with `sub_job_type: "training"` and
this frame. Rows are right-padded, and `labels[i, j]` is `input_ids[i, j + 1]`,
or `-100` from each row's last token on:

```python
{
    "args": (),
    "kwargs": {
        "input_ids": input_ids,            # [B, S] int64, valid tokens first
        "attention_mask": attention_mask,  # [B, S] int64
        "position_ids": position_ids,      # [B, S] int64, arange(S) per row
        "use_cache": False,
        "labels": labels,                  # [B, S] int64
    },
}
```

The result's `logprobs` is a `[B, S]` float32 tensor: `logprobs[i, j]` is the
log-probability of `labels[i, j]`, and `0` where the label is `-100`.

The backward pass is a forward/backward request with the loss
`weighted_cross_entropy`:

```python
{
    "args": (),
    "kwargs": {"input_ids": ..., "attention_mask": ..., "position_ids": ..., "use_cache": False},
    "context": {
        "input_ids": input_ids,
        "loss_mask": loss_mask,                  # [B, S] float32, 1 where a position predicts a real token
        "logprob_weights_shifted": w,            # [B, S] float32, w = -g, zero outside loss_mask
    },
    "processing": {"loss_fn": "weighted_cross_entropy", "post": ["compute_logprobs"]},
}
```

`w[i, j]` weights the log-probability of token `j + 1` of row `i`, and the loss
trains `L_surrogate = -sum(w * logprobs)` over the whole request, without
normalizing, however the server splits it across ranks and micro-batches. Its
gradient with respect to `logprobs[i, j]` is `-w[i, j]`, so sending `w = -g`,
where `g[i, j]` is `dL/dlogprobs[i, j]`, makes the model gradient
`sum(g * dlogprobs/dtheta)`, which is that of `L`. With `w = loss_mask` it is
the summed causal cross-entropy, which makes the loss usable directly for
per-token weighted SFT, negative weights included.

The server rejects the request before the model runs when `w` is missing, not
float32, shaped differently from `loss_mask`, not finite, or nonzero where
`loss_mask` is 0; when `temperature` is not 1; and when
`processing.config` carries a key the loss does not know (it has no options).
Do not send `batch_num_tokens` or `dp_size`; the server derives both. A server
without this loss fails the request with an error containing
`is not a registered`.

The result's `metrics["weighted_cross_entropy_objective_sum"]` is
`L_surrogate`, not `L`; read it rather than `avg_loss`, whose scale depends on
how the server combines its ranks' losses.

### 10.6 Media in training batches

A forward/backward ([section 6.1](#61-forwardbackward---post-job_idforward-backward))
or forward ([section 7.1](#71-forward)) batch may carry media leaves next to
its model kwargs, at the top level of the batch or of its `kwargs`:
`pixel_values`, `image_grid_thw`, and `image_row_ids` for images, and their
video counterparts (such as `pixel_values_videos` and `video_grid_thw`). A
leaf that is `None` does not count as media.

Instead of the pixel and grid leaves of a kind, a batch may carry the encoded
items, for the server to preprocess: `image_bytes` (PNG or JPEG) or
`video_bytes` (MP4), a list with one 1-D `uint8` tensor per item
(`cortex_training.client.encoded_media_items` builds it from bytes or
`ImageChunk` / `VideoChunk`s), still with the kind's row ids. Beside `kwargs`,
the frame then sets `media_processing`: the sampling job's media engine
settings (`media_io_kwargs`, `mm_processor_kwargs`, `hf_overrides`,
`video_pruning_rate`, `trust_remote_code`, only those it sets; `{}` for a job
that sets none). The training job runs vLLM's processor on the items with those
settings, as the sampler does, so training sees the frames and pixels the
sampler saw; the batch's placeholder tokens must then be the sampler's own
expansion of each item, so train on the `prompt_token_ids` generate returned for
it. `media_processing_from_job(job)` reads the settings from a job record or
the create-job body that made it, and
`CortexTrainingClient.sampling_media_processing(job_id)` from the job;
`serialize_forward_backward_args(..., media_processing=...)` adds them to the
frame. A kind comes one way or the other in a batch, not both.

They are behind the same service media setting as media prompts
([section 6.6](#chunked-modelinput-prompts)), off by default. The server
reads only the frame header, before the batch is staged on the job:

- Media off: any media leaf answers 400 `unsupported_prompt_shape` with
  `loc` `["batch"]`, naming the leaves and the setting.
- Media on, the job's model takes no media: 400 `unsupported_prompt_shape`
  with `loc` `["batch"]` when the service has no media layout for the model's
  `model_type`, naming the type, or when that layout does not fit the model's
  config, giving the reason. A job does not fail at create for either; it
  takes text-only batches.
- Media on: 413 `unsupported_prompt_shape` naming the limit when a batch
  exceeds either cap:
  - 1024 images and videos, counted as rows of `image_grid_thw` and
    `video_grid_thw`;
  - 4194304 patches, counted as rows of `pixel_values` and
    `pixel_values_videos`.

For a request-chunked forward/backward whose frame header does not fit in its
first chunk, or a job whose model type the server could not learn at create,
the training job applies the same checks when it decodes the batch, and the
request fails with error type `invalid_argument` instead of an HTTP error.

A batch that passes those checks must also carry `mm_token_type_ids`, which
places each image and video token in its row, and 2-D `input_ids`, and its
media leaves must agree with each other and with the batch's rows:

- A kind's three leaves travel together: `pixel_values`, `image_grid_thw` and
  `image_row_ids` for images, `pixel_values_videos`, `video_grid_thw` and
  `video_row_ids` for videos. Sending one or two of them is refused, the row
  ids included, also for a one-row batch.
- The grid is `[items, 3]` (`t`, `h`, `w` per item), and the row ids hold one
  row index per item, each in `[0, rows)` of the batch's `input_ids`, and
  non-decreasing (items in row order).
- The values have exactly as many rows (patches) as the grid describes: the
  sum over items of `t * h * w`.
- Media leaves sit at the top level of the batch or of its `kwargs`; a media
  leaf inside `context` (or any other nested dict) is refused.

These are checked by the training job when it dispatches the batch, not by the
HTTP layer: a batch that breaks one is accepted, and the request then fails
with error type `invalid_argument`, naming the leaf, the shapes or the row ids
(never the pixels).

Under sequence parallelism the job cuts each packed call into `sp_size` equal
windows, and the windows are not media-aware: an image or video whose tokens
straddle a window boundary fails the request with error type
`invalid_argument`, naming the item's kind, index, token span and the boundary
(never its pixels). Where the boundaries fall follows from the row lengths and
`max_tokens_per_mb` (`training_config.mb_spec.max_tokens_per_mb`, section 8),
which together decide which rows pack into a call. To fix it, lower `sp_size`
(`sp_size` 1 never splits), or change `max_tokens_per_mb` or the rows' lengths
so each item's tokens sit inside one window.

### 10.7 Generation batches (flow matching)

A forward/backward batch whose `processing.loss_fn` is `"flow_matching"` is a
generation batch: it trains a model's video and image generation tower, on a
training sub-job with `model_provider` `cosmos3_generator`. Its rows are
captions and the media each caption should generate, and it has its own leaves,
never the media inputs of [section 10.6](#106-media-in-training-batches):

| Leaf | Shape and type | Meaning |
|---|---|---|
| `input_ids` | `[rows, tokens]` integer | Each row's framed caption token ids (see below), right-padded |
| `attention_mask` | `[rows, tokens]` integer | 1 on each row's caption tokens, 0 on padding; every row has at least one caption token |
| `target_video_bytes` | list of 1-D `uint8` tensors | The target videos (MP4), one per video row, in row order |
| `target_video_row` | `[videos]` integer | Each target video's row |
| `target_image_bytes` | list of 1-D `uint8` tensors | The target images (PNG or JPEG), one per image row, in row order |
| `target_image_row` | `[images]` integer | Each target image's row |
| `num_cond_frames` | `[rows]` integer | Latent frames at the start of a row's target given as clean conditioning: 0 generates from the caption alone, 1 continues from the first frame (image-to-video), 2 from the first two (video-to-video); 0 for an image |
| `is_image` | `[rows]` bool | Whether a row's target is an image |
| `fps` | `[rows]` float | Optional. The rate a video row's frames are taken at, in frames per second: the video's own rate; 0 for an image. A row with 0, or a batch without the leaf, is trained with no frame rate. The server refuses only a negative or non-finite rate; the SFT recipe caps it at 30 (NVIDIA's `max_30fps`) |

Each row's caption is framed as a chat turn: the model's chat template
rendered with the caption as the only, user, message (no system message) and
the assistant's generation prompt. For a Qwen chat template that is
`<|im_start|>user\n{caption}<|im_end|>\n<|im_start|>assistant\n`. A dropped
caption (unconditional generation) is the same framing around an empty caption,
never zero tokens. The server appends `<|im_end|>` and `<|vision_start|>` after
the framed caption and adds nothing else.

Each row has exactly one target, a video or an image. The server encodes the
target media to latents at the training resolution and draws each row's noise
level and noise. The table lists the leaves a client sends; the server also
accepts `latents` (per-row latents instead of the target leaves, never both),
`sigmas` with `noise` (the draws), or a `seed` to draw them from (with neither,
it draws from the job's training seed). A generation batch carries no labels.
`cortex_training.client.encoded_media_items` builds a `*_bytes` leaf.

The loss's `processing.config` holds `resolution` (`"256"`, `"480"` or
`"720"`), the resolution the server encodes the targets at, and the loss's
scales: `loss_scale`, `image_loss_scale` and `normalize_by_active`. The server
takes `resolution` out of the config before it builds the loss, which accepts
only the three scales. A generation batch sets no `media_processing`, which stays the sampling engine's
settings of section 10.6.

#### The training sub-job

A generation batch trains only on a training sub-job with
`extra_training["model_provider"] = "cosmos3_generator"` (the sub-job's
`training_config.model_provider`), and such a job trains only on generation
batches: a forward/backward with another `processing.loss_fn`, or with no
`processing` (the plain fine-tuning path), fails with error type
`invalid_argument`. Its options are `extra_training["cosmos3_generator"]`
(the sub-job's `training_config.cosmos3_generator`), an object with one key;
any other key is refused, and so is the object on a job of another provider:

| Key | Default | Meaning |
|---|---|---|
| `trainable_keys` | none (every parameter trains) | A non-empty list of non-empty strings: only the parameters whose name contains one of them train, the rest are frozen. `["moe_gen", "time_embedder", "vae2llm", "llm2vae"]` is a full fine-tune of the generation tower with the reasoner frozen. A key that matches no parameter fails the job when its model loads. Not with `peft_config`, which trains only its adapter |

The create request is refused, before any model loads, when the job sets
`sp_size` or `ep_size` above 1 (data parallelism only),
`activation_checkpointing` (under any of its names) to anything but `false`
(it defaults to `false` for this provider, so leaving it unset is valid),
`fp32_parity` or `fp32_residual` (also as `model_options.numerics.fp32_parity`
or `fp32_residual`),
`text_config_overrides`, or `trainable_keys` with `peft_config`; when it sets
a model patch other than `peft_config`, the only one the generator applies:
`use_liger` to `true`, `compile`, `tiled_mlp_token_chunk_size`,
`fused_lm_head_token_chunk_size`, `fp32_lm_head` to `true`, or
`ac_config.offload_config.enabled` to `true` (also through `model_options`:
`liger`, `compile.fullgraph`, `tiled_mlp.token_chunk_size`,
`lm_head.token_chunk_size`, `lm_head.fp32`, `checkpointing.offload`); or when
the sub-job's `dtype` is `float16` or `fp16` (it trains in `bfloat16` or
`float32`). Leaving these unset is valid.

#### Every leaf the server reads

Besides the leaves in the table above, a generation batch may send:

| Leaf | Shape and type | Meaning |
|---|---|---|
| `latents` | one `[C, T, H, W]` floating-point tensor per row, or one `[rows, C, T, H, W]` tensor | Each row's target already encoded (`T` is 1 for an image), instead of the target leaves; never both. Every entry finite and non-empty, every row with the same channel count |
| `sigmas` | `[rows]` float | Each row's noise level, in [0, 1]; only with `noise` |
| `noise` | one tensor per row, shaped like the row's latents | Each row's noise, finite floating point; only with `sigmas` |
| `seed` | int in [0, 2**63) | Draws every row's noise level and noise from this seed; not with `sigmas` and `noise` |

A batch that sends none of `sigmas`, `noise` and `seed` is drawn from the job's
training seed and its count of accepted batches of that loss since the job
started or last loaded a checkpoint (a resumed job draws under the loaded
step, so it does not redraw the noise its checkpoint trained on). The leaves
may also be sent in the request `context`, but not both ways; any other
context key is refused.

Limits on the target leaves:

- each `target_video_bytes` or `target_image_bytes` item is a non-empty 1-D
  `uint8` tensor of at most 256 MiB (268435456 bytes);
- a target video is an MP4 with a video stream, no display rotation and at
  most 253 decoded frames (the server stops decoding past 253 and refuses the
  clip; send it sampled to at most that many); its frames are cut to the
  largest `4k + 1`;
- a target image is a PNG or a JPEG (an MPO JPEG's first picture);
- the job's checkpoint must hold the VAE (`vae/` in its Diffusers layout) to
  encode targets.

A batch is refused, with error type `invalid_argument` and a message naming the
leaf or the row, when it sends a `*_bytes` leaf without its `*_row` leaf or the
other way round, a `*_row` with a different count from its items or a row
outside the batch, two targets for one row or none for a row, an `is_image`
flag that disagrees with the row's target, both `latents` and target leaves,
`sigmas` without `noise` or the other way round, a `seed` with them, a
`num_cond_frames` outside [0, T) (at least one noisy latent frame), a
`resolution` other than the three, an unknown leaf, fewer rows than
data-parallel ranks, or a job of another provider.

#### Metrics

The result's `metrics` hold the request's values over every data-parallel
rank, among them
`flow_matching_per_item_loss` (each row's loss, in row order),
`flow_matching_loss_sum` and `flow_matching_item_count` (the request's totals),
and `flow_matching_loss` and `flow_matching_items` (their mean and count).

#### The checkpoint's model directory

A `weights-only` save of a `cosmos3_generator` job keeps the usual checkpoint
(the Hugging Face weights at the tag root, and a LoRA job's adapter under
`default/`) and also holds one Diffusers model directory, `<tag>/diffusers/`:

| Path | Content |
|---|---|
| `model_index.json` | The source checkpoint's |
| one folder per component `model_index.json` names (such as `scheduler/`, `text_tokenizer/`, `vae/`) | Copied from the source checkpoint |
| `transformer/` | The source's `config.json`, and the transformer weights with the trained generation tower in them: a LoRA adapter merged in, or a full fine-tune's tower tensors |
| `provenance.json` | Which tensors are trained and which are the source's |

A sampling sub-job whose engine is `vllm_omni` started from such a checkpoint
serves `<tag>/diffusers/` as its model. Whether a job's checkpoints carry the
directory is decided once, when the job starts: a source checkpoint without the
Diffusers pipeline, or a LoRA job the merge cannot carry (an adapter module
outside the generation tower, `target_parameters`, `bias` training, a trained
parameter outside the adapter), saves without it, as any other job, and the
job's log says why once. A source checkpoint the job cannot read fails the job
at start.

### 10.8 Generation batches (DiffusionNFT)

A forward/backward batch whose `processing.loss_fn` is `"diffusion_nft"` trains
the same generation tower with NVIDIA's DiffusionNFT objective, on rollouts an
RL client sampled and scored (the Cosmos3 RL recipe,
`recipes/rl_quickstart/cosmos3_nft`). It is a
[section 10.7](#107-generation-batches-flow-matching) batch, with the same
leaves, framing, targets and draws, plus one leaf:

| Leaf | Shape and type | Meaning |
|---|---|---|
| `advantages` | `[rows]` float | Each row's group-relative advantage, every entry a finite number (the recipe sends each reward minus its caption group's mean, over the group's standard deviation, clipped to the advantage bounds) |

As in 10.7, `fps` is optional: a row with 0, or a batch without the leaf, is
trained with no frame rate. The recipe sends each video row the rate its
rollout was generated at, at most 30 as the SFT recipe caps a clip's rate.

The rows of one caption group are consecutive. The server splits the batch into
objective batches: each maximal run of consecutive rows with the same caption
ids is one objective batch. It refuses a run whose rows differ in latent shape,
`is_image` or `num_cond_frames`. So a client keeps each caption group one run:
the same caption ids on all of a group's rows, and different ids from the group
before it (the recipe drops a whole group's caption, never one row's, and never
two consecutive groups'). It also refuses a batch with fewer rows than
data-parallel ranks, an `sp_size` other than 1, a model provider other than
`cosmos3_generator`, and ZeRO stage 3 (partitioned parameters).

`processing.config` holds `resolution` (required, as in 10.7) and the keys
below; any other key is refused. Numbers must be finite numbers (not bools).

| Key | Default | Accepted |
|---|---|---|
| `beta` | 1.0 | > 0 |
| `kl_beta` | 1.0 | >= 0; 0 drops the reference term |
| `policy_loss_scale` | 5.0 | > 0 |
| `advantage_high`, `advantage_low` | 5.0, -5.0 | `advantage_high` > `advantage_low` |
| `r_map` | `"linear"` | `"linear"` (clipped advantages mapped linearly to [0, 1]) or `"sigmoid"` (a sigmoid of advantage / `r_tau`) |
| `r_tau` | 0.5 | > 0 when `r_map` is `"sigmoid"` |
| `uniform_timestep` | false | bool: draw noise levels uniformly in [0.001, 0.999] instead of the training schedule |
| `refresh_old` | false | bool: set the old policy to the current one before this request's loss |
| `old_refresh_every` | none | int >= 1: the client's refresh cadence, reported in the metrics only |

The server keeps the old policy and the frozen reference on each training rank
as copies of the trainable parameters (the LoRA adapter, or the trained tower
tensors). The first `diffusion_nft` request after the job's start or its last
checkpoint load takes the old policy and, when its `kl_beta` is above 0, the
reference: the reference is the policy at that request. A checkpoint load (the
create-time restore of a resumed job, or a load that rolls a job back) drops
both copies, so the job re-anchors: its KL term then pulls toward the loaded
checkpoint's policy, not toward the run's start model. A later request takes
the old policy again only when it sets `refresh_old`. A request with `kl_beta`
above 0 after a first request with `kl_beta` 0 is refused (no reference was
kept).

The result's `metrics` hold the request's values over every data-parallel rank:

| Metric | Meaning |
|---|---|
| `nft_per_item_loss` | Each row's loss, in row order |
| `nft_item_count`, `nft_items` | The request's rows |
| `nft_loss_sum`, `nft_policy_loss_sum`, `nft_kl_loss_sum`, `nft_advantage_sum`, `nft_r_sum`, `nft_r_square_sum`, `nft_positive_error_sum`, `nft_negative_error_sum` | The request's totals over its rows |
| `nft_loss`, `nft_policy_loss`, `nft_kl_loss`, `nft_advantage_mean`, `nft_r_mean`, `nft_r_second_moment`, `nft_positive_error`, `nft_negative_error` | Each total over `nft_item_count` |
| `nft_objective_batches` | The request's caption groups |
| `nft_old_refreshed` | 1 when this request set the old policy to the current one, else 0 |
| `nft_old_refresh_every` | The request's `old_refresh_every`, when it sends one |
| `nft_kl_reference_step` | With `kl_beta` above 0: the global step whose policy the reference holds, taken at the first `diffusion_nft` request after the job's start or its last checkpoint load |

---

## 11. Result summary

These are conventional backend results, not closed REST schemas:

| Operation | Common result |
|---|---|
| `forward-backward` | `job_id`, `avg_loss`, `metrics`, `post_process_outputs`; `metrics` carries the ratio-control metrics when those controls are active (see [section 10.3](#103-arctictraining-extensions)) |
| `step` | `global_steps`, `last_lr`, optional `peak_memory` |
| `save` | `job_id`, `stage_path` (carries the `cp_<uuid>` id), `checkpoint_path`, `checkpoint_tag`, `version` — no `checkpoint_id` key in the observed release (see 6.3) |
| `load` | `checkpoint_id` and backend load metadata |
| `generate` | `job_id`, `results[]` |
| `weight-sync` | Completion/transfer metadata; each sampling target's result carries `clear_cache` (see [section 7.2](#72-weight-sync)) |
| `forward` | Backend-specific forward-only result |

Generic-operation responses and fields inside `metrics` or generation results
are intentionally open.

---

## 12. Logs and events

### 12.1 Live logs

Use `tail_logs()` for one cursor page or `stream_logs()` for an iterator. This
uses the `tail-logs` operation described in [section 7.8](#78-tail-logs).

The server reads the selected sub-job's zone-manager/head-pod stdout. It can
serve empty, non-EOF pages during placement while the pod is still appearing.

### 12.2 Full execution-log download

`download_execution_logs(job_id, output_dir, *, resume=False, sub_job_ids=None,
progress=None, transfer_timeout_seconds=300)` saves every file below a
`/_logs/{sub_job_id}/` subtree to `<output_dir>/<sub_job_id>/<filename>`
without holding it in memory. Each file is downloaded into a hidden
`.execution-log-*.tmp` directory beside its destination, made readable only by
its owner (mode `0600`), and then moved into place, so an interrupted download
leaves any earlier copy as it was. A file present under both `_logs/` and
`checkpoints/_logs/` keeps the `_logs/` copy.

A staged execution-log file is replaced as a whole while the job runs, and
`GET` cannot fetch part of one. With `resume=True`, a file whose staged size and
checksum (from `LIST`) match those recorded beside the earlier copy, in
`.<filename>.artifact.json`, is not fetched again; a changed file is
downloaded in full. `transfer_timeout_seconds` bounds each `GET` attempt and is
raised for a large file to its size at 512 KiB/s. `progress` receives one
status line per file, ending in `"\n"`, in the same form as for persisted
stdout. A name in `sub_job_ids` with no execution logs raises
`NoChunksError`, which lists the sub-jobs that have some.

Return:

```python
[
    {
        "sub_job_id": "job-id:training:0",
        "filename": "execution.jsonl",
        "artifact_uri": "snow://experiment/DB.SCHEMA.EXPERIMENT/versions/RUN/_logs/job-id:training:0/execution.jsonl",
        "saved_path": "/path/to/output/job-id:training:0/execution.jsonl",
        "bytes": 309000000,
        "unchanged": False,
    }
]
```

`unchanged` is `True` when `resume` kept the earlier copy.

`fetch_execution_logs(job_id)` returns the same files with their bodies in
memory. An execution log can be hundreds of megabytes, so prefer
`download_execution_logs()` for anything but small jobs. It:

1. Calls `GET /{job_id}/experiment-run`, once per job for the client (see
   [section 12.7](#127-download-sessions)).
2. For profile clients, opens an independent connection from the same
   Snowflake profile.
3. For direct PAT clients, resolves the current user and role through the SQL
   statements API and opens an equivalent Connector session.
4. Uses experiment artifact `LIST` and `GET` to download every object below a
   `/_logs/{sub_job_id}/` subtree.

Return:

```python
[
    {
        "sub_job_id": "job-id:training:0",
        "filename": "execution.jsonl",
        "artifact_uri": "snow://experiment/DB.SCHEMA.EXPERIMENT/versions/RUN/_logs/job-id:training:0/execution.jsonl",
        "content": "...",
    }
]
```

The client returns logical artifact URIs and does not expose physical storage
paths or object-store credentials.

### 12.3 Persisted stdout download

`download_stdout_logs(job_id, output_dir, *, resume=False, max_workers=None,
progress=None, on_chunk=None, sub_job_ids=None, strict=False,
stale_after_seconds=600, transfer_timeout_seconds=300, preview_seconds=None,
on_preview=None)`
downloads gzip chunks under
`_stdout/{sub_job_id}/`, orders them by chunk name (which starts with the
chunk's UTC time), and streams them into `<output_dir>/<sub_job_id>/stdout.log`.
If a run has chunks for one sub-job under both `_stdout/` and
`checkpoints/_stdout/`, the two lists are merged by chunk name and a name found
in both keeps the `_stdout/` copy; the sub-job's result gets a warning.
`preview_seconds` and `on_preview` give the first sub-job named in
`sub_job_ids` its console's newest output first, the same way
`download_metrics` previews metrics (see
[section 12.4](#124-gpu-metrics-download)); that sub-job is written first, and
without `sub_job_ids` there is no preview.

The chunks are found with an experiment artifact `LIST` of each of the two
roots. When `sub_job_ids` names one of the job's sub-jobs, the download lists
only that sub-job's folder in each, `_stdout/{sub_job_id}/` and
`checkpoints/_stdout/{sub_job_id}/`, so the listing returns that sub-job's
chunks rather than the whole run's; naming several, or one whose id has
characters other than letters, digits, `_`, `.`, `:` and `-`, lists the roots
whole. Once
a listing of both roots finds a sub-job's chunks under just one, the client,
and every client `for_job()` makes from it, lists only that one for the
sub-job's later downloads of the same kind of chunk that name it alone, until
that finding is 10 minutes old; it lists the other root too when that one
holds none of them. A sub-job with chunks under both roots has both listed.

Each chunk is one experiment artifact `GET` into a private temporary directory.
Up to `max_workers` (default 16) run at once on one Connector session, each on
its own cursor; fetches may finish in any order, but chunks are appended
strictly in sorted name order. The session, and the listings that come first,
are described in [section 12.7](#127-download-sessions). At most four fetched chunks per worker wait to
be appended, which bounds temporary disk use. `LIST` and `GET` are retried with
bounded exponential backoff on transient Connector, network, and service
errors; a session or token expiry reopens the session. Each `LIST` or `GET`
attempt is also limited to `transfer_timeout_seconds` (default 300; `None`
removes the limit): the Connector's own storage read timeout allows many
minutes per request and retries, so a stalled transfer could otherwise hold a
download indefinitely. An attempt over the limit is abandoned and retried like
any transient error; it only ever writes to its own temporary directory, so a
late finish cannot change the output. Errors another attempt
cannot fix fail immediately: missing privileges, a storage-side access refusal,
an invalid stage or local path, and other statement errors. A chunk that no
longer exists when it is fetched (it was removed after the listing) is skipped
like a damaged chunk, below, and `strict=True` raises instead.

A hidden `.<filename>.manifest.json` beside the file records `version`, the
sorted relative chunk paths, and the committed byte length. While a sub-job is
being rebuilt the output goes to a hidden `.<filename>.partial` file with its
own `.<filename>.partial.manifest.json`; it replaces the destination only once
every chunk is written, so a failed download leaves an earlier destination
untouched. Manifests are checkpointed every 64 chunks or 5 seconds (for long
downloads, at least every tenth of the chunks so far, which keeps manifest
writes proportional to the chunk count) and when a download stops on an error
or interrupt, and only after the data they describe is fsynced, so the recorded
length never exceeds the file. Progress is saved
whether or not `resume` is set. Fetched chunks wait in a private directory under
the system temp directory. It is removed when the download returns, or after a
cancel or error once the `GET`s that were already running finish. A directory
left by a killed process is removed by a later download once it has not been
written for an hour.

`resume=True` first tries to extend the completed file, then a partial one. A
file is extended only when its manifest paths are a prefix of the current
sorted list and the file is at least that many bytes; anything past the
recorded length is truncated first. Otherwise the sub-job is rebuilt from the
first chunk, as it always is with `resume=False`. Leftover temporary files from
a killed download are removed when the next download of that file starts, once
they have not been written for an hour.

A chunk that fails to decompress (bad gzip header, truncated member, corrupt
data) is rolled back from the file, downloaded once more, and then skipped if it
is still damaged. The manifest lists a skipped chunk both in `names` and in an
optional `skipped` array, so resume does not fetch it again; a `resume=False`
download retries it. `strict=True` raises on the first damaged chunk instead.

Each result entry has `sub_job_id`, `filename`, `saved_path`, `chunk_count`
(chunks written), `first_artifact_uri`, and `last_artifact_uri`, plus
`skipped_chunks` (artifact URIs left out of the file) and `warnings`
(customer-facing notices, also logged at WARNING) when either is non-empty.

Stalled-upload warnings never fail the download. When a sub-job's newest chunk
name time (UTC) may be more than `stale_after_seconds` old, the client reads the
job with `GET /{job_id}`. It warns only if the job is `running`, the sub-job's
own `status` (when the response lists it) is `running`, and the job has been in
its current state (`state_changed_at`, when present) for at least
`stale_after_seconds`. Ages are measured with the server's clock from the
response's `Date` header; without one, the local clock is used, so a local
clock that is off can cause or hide a warning. The sub-job's result then gets a
warning such as "newest saved stdout output for SUB_JOB_ID is from
2026-01-01 12:00:00 UTC (14 min ago) while the job is still running; uploads
may be stalled. Contact support if this persists." `None` disables the check.

Progress is reported only through `progress` and `on_chunk`; retries, skipped
chunks, and stalled-upload notices are logged as warnings on the
`cortex_training` logger (and listed in the result's `warnings`). The stall
check reads the job status in the background while chunks are fetched, so it
does not lengthen the download; a status lookup still pending after the chunks
are written is given up to 10 seconds. `progress` receives, for
each sub-job, a status line such as `stdout: [######--------------] 1/3
SUB_JOB_ID` before anything in the output directory changes, an updated line
after each appended chunk (counting only the chunks this call adds), and then
`"\n"` once that sub-job's manifest is written or the sub-job fails. A sub-job
with nothing new gets one message ending in a newline (`stdout: no new chunks
for SUB_JOB_ID`), and a job with no chunks gets `stdout: found 0 chunks`. On a
terminal, the CLI draws one updating line on stderr; a redirected stderr gets
one final line per sub-job.

`on_chunk(sub_job_id, chunks_done, chunks_total, bytes)` reports counts
instead: it is called when a sub-job starts and after each appended chunk, with
totals over the whole sub-job, and the call with `chunks_done == chunks_total`
comes only after that sub-job's file is complete and committed. Both callbacks
run on the calling thread. An error raised by either stops the download as
below. To stop a download on purpose, raise
`cortex_training.DownloadCancelled` from a callback: no new `GET` starts,
workers waiting out a retry backoff stop at once, the chunks already written
are kept for `resume=True`, and the exception is re-raised. Client telemetry
records it as cancelled, not failed. If a download fails or is interrupted
after saving any output, the exception carries
`download_progress_saved = True`. `sub_job_ids` limits the download
to those sub-jobs and raises `cortex_training.NoChunksError` (a `ValueError`
with `sub_job_ids` and `available` attributes) before any `GET` if one has no
chunks. `available` names every other sub-job of the job that has chunks: a
download that listed one sub-job alone then lists both roots whole to find them.
Client telemetry counts a `NoChunksError` as an expected failure, not a failed
one: nothing has been uploaded yet.
Two downloads of the same output directory at once are unsupported.

### 12.4 GPU metrics download

`download_metrics(job_id, output_dir, *, resume=False, max_workers=None,
progress=None, on_chunk=None, sub_job_ids=None, strict=False,
stale_after_seconds=600, transfer_timeout_seconds=300, priority=(),
on_commit=None, preview_seconds=None, on_preview=None)`
applies the same reconstruction to
`gpu.YYYYMMDD-HHMMSS.UUID.gz` chunks under `_metrics/{sub_job_id}/` and writes
`<output_dir>/<sub_job_id>/gpu.jsonl`, including the options, listing, retries,
and the manifests beside that file. Unless `stale_after_seconds` is `None`, it
also reads the job status. While the job is running it also lists stdout
chunks, limited by `sub_job_ids` as its metrics listing is, and a running
sub-job that has had stdout chunks for at least two minutes (judged from its
first stdout chunk and `state_changed_at`) but no metrics chunks is returned
with `chunk_count` 0,
`saved_path`, `first_artifact_uri`, and `last_artifact_uri` set to `null`, and a
warning that metric uploads may be stalled. Such a sub-job may be named in `sub_job_ids` without an error.

For a job that has ended, each sub-job with stdout chunks but no metrics
chunks gets the same kind of entry, with a warning that no GPU metrics were
saved for it: jobs that ran on images from before GPU metrics were uploaded, or
that ended before their first metrics upload, have none. An empty result is
therefore never silent about a sub-job that has output.

While a job is running, and for 120 seconds after it ends (judged from
`state_changed_at`), its last chunks may still be arriving. A stdout or
metrics download in that window gets a warning per sub-job saying so; download
again with `resume=True` a minute or two later to pick them up. These job
lookups are skipped when `stale_after_seconds` is `None`.

Sub-jobs named in `priority` are written first, in that order; `on_commit` gets
each sub-job's result entry once its file is committed. With `preview_seconds`
and `on_preview` (given together), the first sub-job in `priority` gets its
newest samples before the rest of its history: its chunks from
`preview_seconds` before its newest chunk are fetched first (two minutes more,
since a chunk's name gives the time it starts), and `on_preview` gets
`sub_job_id`, `path`, `chunk_count`, `first_artifact_uri` and
`last_artifact_uri`. The file at `path` holds those chunks' rows in time order
and is removed once `on_preview` returns. The chunks are not fetched again, so
the download makes no more requests than without a preview; there is none when
they are most of what the sub-job has new, or when none of them can be read.
Metrics chunks are uploaded about once a minute per sub-job, so a cold download
of a long job is mostly per-chunk round trips: this is how the TUI draws the
window on screen (the newest 10 minutes, where every job opens, and at most the
newest half hour) before the rest of its history arrives.

The reconstructed file contains the JSONL records emitted by the deployed
training runtime. Version 2 GPU rows have no `kind` field and include:

| Field | Meaning |
|---|---|
| `record_version` | Row schema version; currently `2` |
| `sub_job_id` | Sub-job that produced the sample |
| `sample_ts` | RFC3339 UTC scrape time; fractional seconds may use nanosecond precision |
| `worker_num` | Worker ordinal within the sub-job |
| `local_gpu_index` | GPU index within one worker; it repeats across workers |
| `global_gpu_index` | GPU identity within one sub-job; group GPU series by this field |
| `gpu_uuid` | Device UUID reported by the GPU runtime |
| `gpu_util_pct` | GPU utilization percentage gauge |
| `fb_used_bytes` / `fb_free_bytes` | Used and free framebuffer bytes |
| `power_watts` | Board power gauge |
| `gpu_temp_c` | GPU temperature gauge |
| `sm_active_pct` / `sm_occupancy_pct` | Optional SM activity gauges |
| `tensor_active_pct` / `dram_active_pct` | Optional tensor and DRAM activity gauges |
| `seq` / `seq_epoch` | Sample sequence and its opaque generation |
| `sample_interval_s` | Sampling interval in seconds |

One row represents one GPU at one scrape. Gauge values are used as-is rather
than differenced. JSON `null` means unmeasured and is distinct from `0.0`.
`global_gpu_index` is unique only inside a sub-job, so consumers loading more
than one file also group by `sub_job_id`.

The same file also carries one host row per worker per scrape, with
`"kind": "system"` and `record_version` `3`:

| Field | Meaning |
|---|---|
| `kind` | `"system"` |
| `record_version` | `3` |
| `sub_job_id`, `sample_ts`, `worker_num`, `seq`, `seq_epoch`, `sample_interval_s` | As for GPU rows |
| `cpu_util_pct` | Host CPU utilization percentage gauge |
| `cpu_count` | Logical CPUs on the host |
| `mem_used_bytes` / `mem_total_bytes` | Host memory in use and installed |

### 12.5 Training metrics download

`download_training_metrics(job_id, output_dir, ...)` takes the same options as
`download_metrics` and reconstructs a training sub-job's **training metrics**:
what its `/fwd-bwd` and `/step` calls returned, written by the zone to its own
file and staged beside the GPU chunks as
`training.YYYYMMDD-HHMMSS.UUID.gz` under `_metrics/{sub_job_id}/`. It writes
`<output_dir>/<sub_job_id>/training.jsonl`, with its own manifest, so the two
downloads can share an output directory and neither stream's rows reach the
other's file. `cortex-training download-metrics` runs both and reports them as
`metrics` and `training_metrics`.

Only training sub-jobs have these rows, and only where the deployment saves
them; a job opts out by setting `training_config.save_training_metrics` to
`false`. So, unlike the GPU stream, a sub-job with saved stdout and no training
chunks is not warned about, and a sub-job named in `sub_job_ids` without
training chunks is left out of the result rather than raising `NoChunksError`.

The zone appends one row per successful `/fwd-bwd` call and one per successful
`/step`, with `"kind": "training"` and `record_version` `2`. Each row holds the
numbers its call's result carries, as the client receives them; nothing is
combined or computed:

```json
{"kind": "training", "record_version": 2, "sub_job_id": "JOB_ID:training:0",
 "sample_ts": "2026-10-16T18:02:14Z", "seq": 84, "seq_epoch": "...",
 "op": "fwd_bwd", "step": 3, "call": 1, "request_id": "REQUEST_ID",
 "metrics": {"avg_loss": 2.0419, "rank": 0, "sft_model_calls": 1, "sft_packed_rows": 1}}
{"kind": "training", "record_version": 2, "sub_job_id": "JOB_ID:training:0",
 "sample_ts": "2026-10-16T18:02:15Z", "seq": 86, "seq_epoch": "...",
 "op": "step", "step": 3, "call": null, "request_id": "REQUEST_ID",
 "metrics": {"global_steps": 3.0, "grad_norm": 84.37, "last_lr": 0.0001,
             "update_successful": 1.0, "weight_delta_norm_rank0_sample": 0.1447}}
```

| Field | Meaning |
|---|---|
| `kind` | `"training"` |
| `record_version` | `2` |
| `sub_job_id`, `seq`, `seq_epoch` | As for GPU rows; a gap in `seq` means rows were lost |
| `sample_ts` | When the call completed |
| `op` | `"fwd_bwd"` (one `/fwd-bwd` call) or `"step"` (one `/step`) |
| `step` | On a `step` row, the step's `global_steps`. On a `fwd_bwd` row, the step the call counts toward: the previous `/step`'s `global_steps` + 1, or `null` when the zone doesn't know it yet: before it has seen a `/step` (a job's first calls, or the first after the zone restarted), and after a `load-checkpoint` moves the job to another step. Such a call belongs to the `step` row that follows it. A `/fwd-bwd` retried and answered from the first run's cached result is saved once |
| `call` | On a `fwd_bwd` row, the call's place among its step's calls, from 1; `null` on a `step` row |
| `request_id` | The call's request id |
| `metrics` | Every finite number in the result, by its own name |

A `fwd_bwd` row's `metrics` are the result's top-level numbers (`avg_loss`,
that call's own loss) and every number in its `metrics` (`rank`,
`sft_model_calls`, `sft_packed_rows`, or whatever the loss function reports);
a top-level field wins over a nested metric of the same name. A `step` row's
`metrics` are every number in the `/step` result (`global_steps`, `grad_norm`,
`last_lr`, `update_successful`, `weight_delta_*`, ...). Text (such as
`job_id`), lists, booleans, `null`, NaN and infinities are left out, and a row
keeps at most 256 metrics with names of at most 200 bytes.

A step's loss is not saved as such: whether it is the sum or the mean of its
calls' `avg_loss` depends on how the loss was scaled, so each call's own
`avg_loss` is saved and the choice is left to the reader. A `/step` that fails
saves no row, and calls made before it count toward the same step as the retry's
calls. The metrics a loss function returns vary, so consumers should read
whatever names a row has.

In the GPU file, a row without `kind` is a GPU row; a later GPU row may carry
`kind: "gpu"`. Consumers should select rows by `kind` and ignore kinds they do
not support. The TUI's Resources tab uses GPU and system rows; its Training
metrics tab reads `training.jsonl` and shows it per step and per call.

### 12.6 Zone scheduling events

The client contains `tail_events()` and `stream_events()`, but the server does
not accept their operation type. See
[section 7.9](#79-unsupported-zone-events-client-helper).

### 12.7 Download sessions

Each artifact read in sections 12.2 to 12.5 resolves the job's experiment run
(`GET /{job_id}/experiment-run`) and then lists and fetches on a Connector
session. A client, and every client `for_job()` makes from it, resolves each
job's experiment run once and reuses it, since a job's run never changes: they
share what they read, and remember the newest 256 jobs' runs. A failed read is
not kept, so the next call tries again. A chunked download (stdout, GPU
metrics, training metrics) lists its two roots, `_{name}/` and
`checkpoints/_{name}/` (for one sub-job, its folder in each: see
[section 12.3](#123-persisted-stdout-download)), at the same time, each on its
own cursor; one that lists only the root it knows for the sub-job makes one
listing, then one of the other root if that one holds none of the sub-job's
chunks. If the first listing fails, the download waits up to 10 seconds for
the second, which runs on the same session, before it closes that session; one
still running then finishes on a session that is closed, never kept.

A PAT client opens its sessions with `platform_detection_timeout_seconds=0`
(Connector 3.17.2 and later), which skips the Connector's cloud-metadata
probes at login. The probes only report the platform the client runs on, and
off a cloud VM the Connector waits for each to give up: from a fraction of a
second to over two seconds per login. The login itself is unchanged. A profile
client's sessions are opened as its profile says.

By default `download_execution_logs`, `download_stdout_logs`,
`download_metrics` and `download_training_metrics` close their session when
they return, and `fetch_execution_logs` always does. Setting
`keep_artifact_sessions = True` on the client keeps the session of a download
that succeeded, up to two per database and schema (two downloads can run at
once), for the next download, which then starts with its first `LIST` instead
of a login. A session idle for 30 minutes is closed instead of reused, and one
the Connector reports closed is never handed out. A kept session whose first
call fails before any call on it has worked, because it expired on the service
or its connection dropped while kept, is replaced at once by a fresh login,
without the retry backoff and without using one of the retries; if that fresh
login fails, the usual retries take over. A download that fails or is
cancelled, that abandoned an attempt past `transfer_timeout_seconds`, or that
left a listing running on its session, closes its session. `close()` closes the kept sessions, and so does setting
`keep_artifact_sessions` back to `False` on the client that owns them; a
client from `for_job()` shares them and closes none.

`warm_artifact_session(job_id)` prepares a download before it is asked for: it
resolves the job's experiment run and, while sessions are kept and none is kept
for the client's database and schema, logs one in and keeps it. It raises what
resolving the run or logging in raises, and then keeps nothing.

The TUI keeps sessions while it runs. It calls `warm_artifact_session` once a
job's screen has drawn its first log lines (or 1.5 seconds after the screen
opens, when no lines come), so that the job's first Resources or Training
metrics download starts with its listing. A warm-up that fails shows nothing on
screen, as the download then logs in itself and says what failed; its
traceback goes to the TUI's error log (`~/.cortex-training-errors.log`), once
per job screen. When the TUI quits, it closes the sessions it kept, waiting at
most a second.

---

## 13. End-to-end examples

### 13.1 Create training and sampling sub-jobs

```python
from cortex_training.client import CortexTrainingClient, SubJobConfig

client = CortexTrainingClient.from_configs(database=DATABASE, schema=SCHEMA)

training = SubJobConfig.training_job(
    model_name="Qwen/Qwen3-1.7B",
    optimizer={"name": "AdamW", "lr": 1e-4},
    max_seq_len=2048,
    train_batch_size=8,
    n_gpus=8,
    dtype="bfloat16",
)
sampling = SubJobConfig.sampling_job(
    model_name="Qwen/Qwen3-1.7B",
    max_seq_len=2048,
    n_gpus=1,
    dtype="bfloat16",
)

job_id = client.create_job(sub_jobs=[training, sampling])
client.wait_for_job(job_id)

training_id = f"{job_id}:training:0"
sampling_id = f"{job_id}:sampling:0"
```

### 13.2 Generate, train, step, and sync

```python
request_id = client.generate(
    job_id,
    prompts=["Write a short proof."],
    sampling_params={"max_tokens": 256, "temperature": 0.7},
)
rollouts = client.poll_request(job_id, request_id)["results"]

request_id = client.forward_backward(job_id, fwd_bwd_dssst1_frame)
train_result = client.poll_request(job_id, request_id)

request_id = client.step(job_id, learning_rate=1e-4)
step_result = client.poll_request(job_id, request_id)

request_id = client.weight_sync(
    job_id,
    source_sub_job_id=training_id,
    target_sub_job_ids=[sampling_id],
)
client.poll_request(job_id, request_id)
```

### 13.3 Save and runtime load

```python
from datetime import datetime

request_id = client.save(job_id, checkpoint_type="resumable")
client.poll_request(job_id, request_id)
# Select the latest resumable checkpoint without assuming list order.
checkpoint_id = max(
    (cp for cp in client.list_checkpoints(job_id) if cp["checkpoint_type"] == "resumable"),
    key=lambda cp: datetime.fromisoformat(cp["created_at"].replace("Z", "+00:00")),
)["checkpoint_id"]

request_id = client.load(job_id, checkpoint_id=checkpoint_id)
client.poll_request(job_id, request_id)
```

### 13.4 Start sampling from saved weights

```python
from datetime import datetime

request_id = client.save(training_job_id, checkpoint_type="weights-only")
client.poll_request(training_job_id, request_id)
checkpoint_id = max(
    (cp for cp in client.list_checkpoints(training_job_id) if cp["checkpoint_type"] == "weights-only"),
    key=lambda cp: datetime.fromisoformat(cp["created_at"].replace("Z", "+00:00")),
)["checkpoint_id"]

sampling = SubJobConfig.sampling_job(
    model_name="Qwen/Qwen3-1.7B",
    max_seq_len=2048,
    n_gpus=1,
    source_checkpoint_info={
        "checkpoint_id": checkpoint_id,
        "source_job_id": training_job_id,
    },
)
sampling_job_id = client.create_job(sub_jobs=[sampling])
```

### 13.5 Enable LoRA training and adapter sync

Configure the same adapter on both sub-jobs. The training configuration creates
the trainable PEFT parameters; the sampling configuration enables LoRA support
in vLLM before the first adapter sync.

```python
from cortex_training.client import CortexTrainingClient, SubJobConfig

client = CortexTrainingClient.from_configs(database=DATABASE, schema=SCHEMA)

lora_config = {
    "peft_type": "Lora",
    "r": 8,
    "lora_alpha": 8,
    "lora_dropout": 0.0,
    "bias": "none",
    "target_modules": ["q_proj", "k_proj", "v_proj", "o_proj"],
}

training = SubJobConfig.training_job(
    model_name="Qwen/Qwen3-1.7B",
    optimizer={"name": "AdamW", "lr": 1e-4},
    max_seq_len=2048,
    train_batch_size=8,
    n_gpus=8,
    dtype="bfloat16",
    extra_training={"peft_config": lora_config},
)
sampling = SubJobConfig.sampling_job(
    model_name="Qwen/Qwen3-1.7B",
    max_seq_len=2048,
    n_gpus=1,
    dtype="bfloat16",
    extra_sampling={"peft_config": lora_config},
)

job_id = client.create_job(sub_jobs=[training, sampling])
client.wait_for_job(job_id)

training_id = f"{job_id}:training:0"
sampling_id = f"{job_id}:sampling:0"

# Submit a DSSST1 training batch, then update the adapter parameters.
request_id = client.forward_backward(job_id, fwd_bwd_dssst1_frame)
client.poll_request(job_id, request_id)

request_id = client.step(job_id, learning_rate=1e-4)
client.poll_request(job_id, request_id)

# Broadcast only LoRA tensors. Later syncs update the same resident adapter.
request_id = client.weight_sync(
    job_id,
    source_sub_job_id=training_id,
    target_sub_job_ids=[sampling_id],
    weight_format="lora",
)
client.poll_request(job_id, request_id)

# Generation now uses the synchronized resident adapter.
request_id = client.generate(
    job_id,
    prompts=["Write a short proof."],
    sampling_params={"max_tokens": 256, "temperature": 0.7},
)
result = client.poll_request(job_id, request_id)
```

---

## 14. Model deployments

A model deployment is an ephemeral, OpenAI-compatible evaluation endpoint. The
server has no separate deployment resource: a deployment is an ordinary job
([section 5](#5-control-plane-endpoints)) with exactly one `sampling` sub-job
whose `inference_config.deployment_class` is `"EVALUATION"`. The
`CortexTrainingClient.*_model_deployment*` methods and the `cortex-training
model-deployment` CLI build on the job endpoints and never show the backing
job or sub-job IDs.

### 14.1 Deployment IDs

A deployment is identified by the `deployment` output key and the CLI's
`DEPLOYMENT` positional argument. Today that value is always the ID
`sf-ct-<UUID>`, where `<UUID>` is the backing job's canonical lowercase UUID;
names may be accepted later under the same key and argument. Inputs that do
not use exactly this form are rejected before any request is sent
(`deployment must currently be an sf-ct-<UUID> ID`). Use the deployment ID as
the OpenAI `model`; the base URL is `<prefix>/inference/v1` for the
deployment's database and schema (`model_deployment_base_url`).

### 14.2 Deployment spec

`create` accepts one JSON object with exactly these three top-level fields:

```json
{
  "deployment": {"class": "EVALUATION", "min_replicas": 3, "gpus_per_replica": 2, "gpu_type": "H200"},
  "source": {"type": "base_model", "model": "Qwen/Qwen3-1.7B"},
  "inference": {"max_seq_len": 8192}
}
```

`deployment` describes the deployment itself: its class and capacity.

A checkpoint source is `{"type": "checkpoint", "job_id": ..., "checkpoint_id": ...}`
and must name a completed `weights-only` checkpoint
(`recipes/api_quickstart/model-deployment-checkpoint.json`). It names no model: the
server already knows the source job's model and rejects one that does not
match it, so `create` reads the training sub-job's `model_name` from
`GET /{source job_id}` and sends that. `model` is rejected as an unknown key.

The checkpoint can come from a full fine-tune or a LoRA training job. For a
LoRA checkpoint, the server copies the source training sub-job's
`training_config.peft_config` into the deployment, so it serves the base model
with the trained adapter. The spec has no LoRA settings, and `peft_config`
cannot be set on a deployment.

Client-side checks (all others are left to the server):

| Field | Rule |
|---|---|
| every object | no unknown keys; an error names both unknown and missing keys, so a typo such as `min_replica` is reported as such |
| `deployment.class` | `"EVALUATION"` or `"PRODUCTION"`; `PRODUCTION` needs a `checkpoint` or `registry_model` source and `gpus_per_replica` 1 |
| `deployment.name` | required for `PRODUCTION`, refused for `EVALUATION`; an unquoted identifier (a letter or `_`, then letters, digits, `_` or `$`), at most 255 characters. Checked before a checkpoint source is registered |
| `source.type` | `base_model`, `checkpoint`, or `registry_model`; every source field a non-empty string |
| `registry_model` source | `model` and `version` required; `gpus_per_replica` must be `1` |
| counts | positive integers (`true`/`false` and fractions rejected) |
| `deployment.gpu_type` | `H200`, `B200`, or `B300`, case-insensitive |
| `gpus_per_replica` | 1, 2, 4, or 8 |
| `min_replicas * gpus_per_replica` | at most 8, or a multiple of 8 |

Which models can be deployed, and the minimum GPUs per replica each needs, is
decided by the server (`Unsupported model for a model deployment: <name>`), as
for ordinary sampling jobs. New models need no client release. `create
--dry-run` runs only these client-side checks and prints the normalized spec;
it does not read a checkpoint's source job.

The spec becomes a `POST /` body with `idle_timeout_seconds: 0`, top-level
`hardware` set to `gpu_type`, and one sampling sub-job with
`inference_config.{deployment_class, num_replicas, n_gpus, max_seq_len}`,
`inference_config.vllm_config.{tensor_parallel_size, max_model_len}`, and
`source_checkpoint_info: {source_job_id, checkpoint_id}` for a checkpoint
source. `n_gpus` is `min_replicas * gpus_per_replica`.

A `registry_model` source, `{"type": "registry_model", "model": "[[db.]schema.]name", "version": "V1"}`,
serves a registered Model Registry version ([section 16](#16-registered-model-versions)).
The client sends the model fully qualified: a name without a database or schema gets the
client's `database` and `schema` (the CLI's `--database` and `--schema`) filled in.
It is sent to `POST /deployments` instead, as
`{"deployment": {class, min_replicas, gpu_type}, "source": {"type": "registry_model",
"registry_model": {"name", "version"}}, "inference": {"max_seq_len"}}`; the server reads the
version's base model and folders, and chooses the GPUs per replica. Read back, such a
deployment shows `{"type": "registry_model", "model": <base model>}`: the job keeps the
version's folders, not its name. A deployment of weights imported from a stage, which
this client does not create, reads back as `{"type": "external", "model": <base model>}`:
the job does not echo the stage path back.

A `PRODUCTION` deployment always goes to `POST /deployments` with a
`registry_model` source. With a `checkpoint` source the client first checks the
name with `GET /deployments/<NAME>`, which finds a deployment by its
`sf-ct-<UUID>` ID or its name. A 200 means the name is taken: the client raises
an error that names the existing deployment, before anything is registered. A
404 means the name looks free. A name whose deployment belongs to a role the
caller can't see also answers 404, so it still looks free; the create then
fails as described below. Any other error stops `create` before registration.
The client then calls
`:register` ([section 16](#16-registered-model-versions)), waits for it, and
finds the version by its `source_job` / `source_checkpoint` metadata: the
version with the requested name, which that metadata must name, or without a
name the first version it names. A registration that lost a race to another
registration (error `002002` or `092917`), such as a rerun, deploys the version
it asked for when that version came from this checkpoint: the requested name,
or the default `CP_<checkpoint>` name ([section 16](#16-registered-model-versions)).
Every other failed registration raises its own error, even when an older
version of this checkpoint exists. The server does
not register implicitly. `model` and `version` name the version a checkpoint is
registered as, so they are refused, before any request, when nothing is
registered: for an `EVALUATION` checkpoint source without `register`, and for
a `registry_model` or `base_model` source. `create --dry-run` refuses them the
same way, and also refuses `--register` without a `checkpoint` source and
`--gateway` for an `EVALUATION` deployment. A dry run doesn't look the gateway
up, since it sends no request.

When the deployment request fails after a registration, the error names the
registered version. For most failures it also says that creating the
deployment again reuses that version. It leaves that advice out for refusals
that sending the same request again cannot fix, which the client can't check
before registering:

| Refusal | HTTP status and code |
|---|---|
| MODEL DEPLOYMENT records are off for the account (`Model deployments served by Cortex Training are not enabled for this account`), or another feature the request needs is off | 403, `517600` |
| The account's `PRODUCTION` backend can't run a registered version (`source_checkpoint_info is not supported for PRODUCTION deployments on backend ...`) | 400, `517604` |
| The name was taken after the check, or is used by a model, service, or bundle instance in the schema | 409, `517602` |

`drop` ends a `PRODUCTION` deployment
with `DELETE /deployments/sf-ct-<UUID>`, since job cancel refuses it. It sends
the DELETE whatever the status: a failed or ended `PRODUCTION` deployment keeps
its MODEL DEPLOYMENT record until then, and the server refuses to drop a model
a record names. The server answers 404 both for a deployment that is gone and
for one whose record the caller's role does not own; `drop` reports that as
"not found, or the current role does not own it".

A `PRODUCTION` deployment is not served by `<prefix>/inference/v1`, which
answers it with HTTP 403 `deployment_class_not_served`. It is called through an
AI Gateway: `POST https://<account host>/api/v2/aigateways/<gateway>/v1/chat/completions`,
with `model` set to the MODEL DEPLOYMENT's fully qualified name,
`DB.SCHEMA.NAME`, where `NAME` is stored upper-cased. The gateway must allow
that name. Nothing links a deployment to a gateway, so `create` returns
`model` (built from the client's `database` and `schema` and the `name` in the
`POST /deployments` response, or the spec's name, each part written as it is
stored: upper-cased when unquoted, such as `MY_DB`, and quoted otherwise, such
as `"my-db"`) and a `note`:
`SHOW AI GATEWAYS` lists each gateway's address in its `base_url` column, to
which `/v1` is added. It returns no `base_url`. With `gateway` given, the client
runs `SHOW AI GATEWAYS` first and also returns that gateway's `base_url` plus
`/v1`; a gateway the current role can't see is an error, raised before
anything is registered or created. `describe`, `list`, and `wait` leave
`base_url` out for a `PRODUCTION` deployment. While the deployment can serve,
`describe` and `wait` read `GET /deployments/{id_or_name}`, whose top-level
`class` and `name` identify the deployment. They return `model` and `note`
the way `create` builds them. `model` is included whenever the service
returns a name; `note` is included only while the deployment can serve. If
the response has no name, those fields are omitted. Request errors are
raised, except for the explicit API-disabled fallback described below. `create --wait` keeps the fields
from `create`: the gateway's `base_url` while the deployment can serve, when
`gateway` was given, and otherwise no `base_url`.

### 14.3 Statuses

Deployment statuses are derived from the job status
([section 3.2](#32-job-states)):

| Job status | Deployment status |
|---|---|
| `pending` | `PENDING` |
| `placing`, `initializing` | `INITIALIZING` |
| `running` | `READY` |
| `failed` | `FAILED` |
| `cancelling` | `DROPPING` |
| `cancelled`, `done` | `DROPPED` |
| `terminated` | `TERMINATED` |
| anything else | the job status upper-cased (e.g. `UNKNOWN`) |

`wait_for_model_deployment` returns on `READY`. It raises
`ModelDeploymentWaitError` on `FAILED` or `TERMINATED` (naming the failure
code and pointing to `download-log`) or `DROPPED`, and
`ModelDeploymentWaitTimeout` (a `TimeoutError`) when the poll timeout
(`--timeout`, default `--poll-timeout`) passes. The timeout message says the
deployment is still running and holding GPUs. Both carry the last observed
metadata as `deployment`; `create --wait` prints that instead of the initial
`PENDING`. Ctrl+C during `wait` or `create --wait` prints
`interrupted; sf-ct-<UUID> is still running ...` and exits with code 130. No
deployment is dropped automatically.

The server reports why a job is in its status as `reason`, a short token such
as `sub_job_failed`, and `reason_details`, a readable sentence that explains it.
For `FAILED` and `TERMINATED`, these are shown as `failure: {code, message}`
(`code` is `reason`, `message` is `reason_details`), and `wait` includes both
in its error. In any other status, they are shown as `status_reason` and
`status_details` (e.g. `quota_filled` and `needs 8 GPUs; 64 currently
active`), except that the server's `cancelled_by_client` is not repeated for
`DROPPING`/`DROPPED`, where the status already says it; its `reason_details`
is omitted with it. Backing job and sub-job IDs in `reason_details` are
replaced by the deployment ID. `base_url` is shown only while the deployment
can serve: it is omitted for `FAILED`, `DROPPING`, `DROPPED`, and
`TERMINATED`. A `PRODUCTION` deployment never shows the schema route's
`base_url` ([section 14.2](#142-deployment-spec)).

### 14.4 Reading deployments

In the CLI, `create`, `create --wait`, and `wait` print the same summary:
`deployment`, `status`, `base_url`, and `failure` when present. For a
`PRODUCTION` deployment, the summary also includes the fully qualified
`model` when the name is available, with a `note` while the deployment can
serve. `create` and `create --wait` show `base_url` only when `--gateway` was
given; `wait` shows no `base_url` ([section 14.2](#142-deployment-spec)).
`list` prints `deployment` and `status`, oldest first. PRODUCTION rows also
include `class`, `name` when available, and `model` as `DB.SCHEMA.NAME`.
Database, schema, and name use the same stored SQL spelling as `create`.
`describe` prints the full record and includes the stored name under
`spec.deployment.name`. The client methods return the full metadata in every
case.

`list_model_deployments` uses `GET /deployments`. The response contains a
`deployments` list and, when more records remain, `next_page_token`. The
client sends that token as `page_token` on the next request, including after
an empty page. The client reads every page and applies deployment-status
filters locally; the service's status parameter instead names job states.

`get_model_deployment`, `describe_model_deployment`, and
`wait_for_model_deployment` read `GET /deployments/{id_or_name}`. The reference
can be an `sf-ct-<UUID>` ID or a PRODUCTION name such as `SUPPORT_BOT`.
Deployment responses contain job-shaped fields plus `model_id` (the public
deployment ID), `class`, and the stored `name` when present. These reads and
the list use visibility of the MODEL DEPLOYMENT for PRODUCTION, so a role
doesn't also need access to the backing job. A name-based wait keeps the
first returned ID for later polls, even if the name is reused.

When the first list request or an ID read answers HTTP 403 with code
`517600` (deployments API disabled), the client falls back to `GET /` or
`GET /{job_id}`, respectively. The fallback sees only jobs visible to the
current role. Name reads cannot use that fallback. Other errors, including
403 permission errors, 404, and a failure on a later page, are raised rather
than hidden by a fallback.

The client reports what the server stored and does not re-check admission rules,
so a deployment using a model or GPU shape this client does not know about is
still listed. A record is rejected only if
it is malformed: non-positive counts,
`n_gpus != num_replicas * tensor_parallel_size`, or
`max_seq_len != max_model_len`.

`list --status STATUS` (repeatable, case-insensitive) keeps only deployments in
the given statuses; an unknown status is rejected.

`describe` groups the deployment's configuration under `spec` for readability,
in the same `deployment` / `source` / `inference` shape. It is a read view, not
a `create` input: it may gain read-only fields, and it is not guaranteed to be
accepted by `create`.

Missing metadata is reported, not guessed:

- `gpu_type` (and `describe`'s `spec.deployment.gpu_type`) is `null` when the
  server returns no `hardware`, e.g. for a job read while the server cannot
  reach its scheduler.
- The source is `checkpoint` only when the sub-job carries
  `source_checkpoint_info` (see [section 15](#15-known-limitations), item 5).

### 14.5 Dropping

For an ID, `drop_model_deployment` first reads
`GET /deployments/sf-ct-<UUID>`. A PRODUCTION response is ended with
`DELETE /deployments/sf-ct-<UUID>`, with no client-side job read. The DELETE
still requires access to the backing job as well as ownership of MODEL
DEPLOYMENT; a role without job access must drop by name. The client keeps the
requested ID instead of silently deleting by a name that might have been
reused. PRODUCTION records are deleted even after failure or termination.

For EVALUATION, or when ID reads explicitly report the deployments API
disabled, the client retains the job-based cancel behavior and refuses a
job that is not a deployment. If the deployment is `PENDING`, `INITIALIZING`, or
`READY` (or in a status this client does not know), it calls
`POST /{job_id}:cancel`, and the status moves through `DROPPING` to `DROPPED`.
The other statuses are handled without a cancel, as described below.

Dropping by ID is idempotent. When a deployment read, or its legacy job
fallback, answers not-found (code `517601`), `drop` still sends
`DELETE /deployments/sf-ct-<UUID>`. If the DELETE succeeds, the deployment is
reported as dropped. If it also answers 404, `drop` raises "not found, or the
current role can't see it", and suggests dropping by name: by ID, the service
also needs the job to be visible. Any other 404 is raised, since the
deployment may still be running. A `DROPPING` or `DROPPED` EVALUATION
deployment is reported as dropped without a second cancel.

`drop` also takes a `PRODUCTION` deployment's name, such as `SUPPORT_BOT`: any
argument that is an unquoted identifier is a name. For a name, `drop` sends only
`DELETE /deployments/<NAME>`, with no job read. The service finds the
deployment through its MODEL DEPLOYMENT and checks only that the current role
may drop the MODEL DEPLOYMENT, so the role doesn't need to see the job. This is
the way to drop a deployment whose job the role can't see: by ID, the service
also needs the job to be visible. A 404 raises "not found, or the current
role doesn't own its MODEL DEPLOYMENT", and says it might already be dropped.
Dropping by name isn't idempotent: once the deployment is dropped, its name is
free, so a second drop by name gets the 404. The result echoes the name:
`{"deployment": "SUPPORT_BOT", "dropped": true}`.

A `FAILED` or `TERMINATED` EVALUATION deployment holds no GPUs and cannot be
dropped: the server rejects cancelling a failed or terminated job
([section 5.5](#55-cancel-job---post-job_idcancel)). `drop` does not call
cancel for it and returns `dropped: false` with its status. This is not an
error, and the CLI still exits `0`:

```json
{"deployment": "sf-ct-<UUID>", "dropped": false, "status": "FAILED"}
```

Every deployment lookup (`describe`, `wait`, `drop`, and the downloads) treats
the server's job-not-found error (code `517601`) as final on the first attempt,
even for a deployment this client created in the last 120 seconds, which other
lookups keep retrying ([section 3.5](#35-retries)).

### 14.6 Logs and metrics

`download_model_deployment_logs` (execution logs by default, or
`log_type="stdout"`) and `download_model_deployment_metrics` use the downloads
in [section 12](#12-logs-and-events), then write every file directly into the
output directory under its server filename. Sub-job directories are flattened
away; a deployment has exactly one sub-job, so its filenames do not collide. A
file from an earlier download into the same directory is replaced.

Results list each `filename` and `saved_path`. The stdout and metrics results
also include `chunk_count`. Every saved file has mode `0600`.

File contents are written as the server produced them, so a log line may
mention the backing job or sub-job ID.

### 14.7 Errors

Every HTTP error from a deployment method, including `create` and the requests
made by the log and metrics downloads, is replaced by

```text
model deployment sf-ct-<UUID> request failed with HTTP <status> (<code>): <message> (snowflake request id: <id>)
<explanation>
```

`create` has no deployment ID yet, so its errors start with
`model deployment request failed`. The server's error code and message are
kept, so "feature disabled", "not authorized", and "unsupported model" stay
distinguishable, and the explanation the client has for a refusal it
recognizes follows on the lines under them ([section 3.6](#36-errors)). The
backing job ID is replaced by the deployment ID in the message, and the
request URL and raw body are never shown. A job-not-found error becomes
`model deployment sf-ct-<UUID> not found in <DB>.<SCHEMA>`. The error carries
the same attributes as an HTTP error, with the deployment ID in
`server_message`.

Request debug log lines written while a deployment method runs also name the
deployment ID instead of the backing job ID. Local filesystem errors are
raised unchanged.

### 14.8 Calling a deployment

`CortexTrainingClient` does not call the deployment itself; any
OpenAI-compatible client does. This is the behavior a caller sees. The
`test_tc6_*` cases in `tests/test_model_deployment_e2e.py` check the path,
auth, `model`, and length-limit rows against a `READY` deployment; the error
rows are not exercised by a live test. The streaming example
(`recipes/model_deployment/streaming.py`) codes against it.

| Item | Behavior |
|---|---|
| Path | `POST {base_url}/chat/completions`, with `base_url` = `<prefix>/inference/v1` ([section 14.1](#141-deployment-ids)). A `PRODUCTION` deployment is called through an AI Gateway instead ([section 14.2](#142-deployment-spec)) |
| Auth | A Snowflake session token, `Authorization: Snowflake Token="<session token>"`, as `cortex_training.credentials` provides for a profile; or a PAT, `Authorization: Bearer <PAT>` with `X-Snowflake-Authorization-Token-Type: PROGRAMMATIC_ACCESS_TOKEN`. Checked live on this schema route (an `EVALUATION` deployment); a `PRODUCTION` deployment is called through AI Gateway, which hasn't been checked with a session token |
| Expired session | HTTP 401 with code `390112` when the session token has expired: refresh it once (`credential_provider().refresh()`) and retry. `is_auth_expired()` recognizes it |
| Wrong token type | HTTP 401 with code `390303` (`Invalid OAuth access token.`) for a session token sent as `Bearer`: send it as `Snowflake Token="..."`. Refreshing doesn't help |
| `model` | The deployment ID, `sf-ct-<UUID>`; responses echo it as `model` |
| Length limit | `max_completion_tokens`. `max_tokens` is rejected with HTTP 400, `{"error": {"type": "invalid_request_error", "param": "max_tokens", "code": "unsupported_parameter"}}` |
| Not ready | HTTP 503 `endpoint_failed` while the deployment is `PENDING` or `INITIALIZING`, and possibly briefly after it is dropped. Check its status with `get_model_deployment` |
| Unavailable | HTTP 503 on a `READY` deployment: `endpoint_failed` when it is temporarily unavailable, or `frontend_overloaded` when the service is busy. Retry shortly |
| Not found | HTTP 404 `model_not_found` for an unknown or malformed ID, a deployment that has failed or been dropped, or one the caller does not own or that lives in another schema. The last two are deliberate, so a caller cannot tell whether someone else's deployment exists |
| Not permitted | HTTP 403 `feature_disabled` when Cortex Training or model deployments are not enabled for the account, or its trial has expired or has no expiration configured; the message says which. HTTP 403 `deployment_class_not_served` when the deployment exists but this endpoint does not serve its class |
| Routes off | HTTP 405 with an empty body when the inference routes are turned off for the account, or for a wrong HTTP method |

Without `stream`, the response is one `chat.completion` object with
`choices[0].message.content`, `finish_reason`, and `usage`.

With `"stream": true`, the response is `Content-Type: text/event-stream` with
one `data: <chat.completion.chunk JSON>` line per chunk and a final
`data: [DONE]`:

1. The first chunk's delta is `{"role": "assistant", "content": ""}`.
2. Each following chunk's `choices[0].delta.content` is the next text.
3. The last chunk before `[DONE]` has an empty delta and a non-null
   `finish_reason` (`stop`, or `length` at `max_completion_tokens`).
4. With `"stream_options": {"include_usage": true}`, every chunk carries
   `"usage": null` and one more chunk, with `"choices": []`, carries the token
   counts.

The status is already 200 once streaming starts, so a later failure cannot
change it. The example treats a chunk with an `error` key, a `data` line that
is not JSON, or a stream that ends without `[DONE]` as a failed call.

`GET {base_url}/models` is meant to list the `READY` deployments the caller
owns in the schema, but see [section 15](#15-known-limitations), item 6.

---

## 15. Known limitations

These are current gaps, not supported API behavior:

1. `save(checkpoint_id=...)` sends a field that is absent from the server's
   `SaveRequest`, so a caller-selected id is not honored. Use the server-assigned
   id from `stage_path` or the job's checkpoint list (section 6.3).
2. `tail_events()` and `stream_events()` send an operation type the server does
   not accept (see [section 7.9](#79-unsupported-zone-events-client-helper)).
3. `wait_for_job()` does not treat `terminated` as terminal, so a torn-down job
   polls until `poll_timeout` rather than failing immediately.
4. Generate prompt validation resolves `max_seq_len` from the first sub-job
   carrying an `inference_config` rather than matching `job_type="sampling"`. A
   `log_probability` sub-job listed first therefore supplies the wrong window.
5. The server does not yet echo `source_checkpoint_info` when a job is read
   back (it is accepted on create), so a checkpoint model deployment is
   reported with a `base_model` source by `list_model_deployments`,
   `describe_model_deployment`, and `wait_for_model_deployment`
   ([section 14.4](#144-reading-deployments)).
6. `GET {base_url}/models` has been seen to return HTTP 200 with an empty
   `data` list while a `READY` deployment in the same schema served chat
   completions ([section 14.8](#148-calling-a-deployment)). Use
   `list_model_deployments` or `cortex-training model-deployment list` to find
   deployments.
7. Chunked `{"chunks": [...]}` prompts are partly supported: `/generate`
   takes `encoded_text`, `image`, and `video` chunks (media only where the
   service has it turned on), and refuses asset pointers, `dmel`,
   `expected_tokens`, and video `fps`; `/generate-stream` refuses every
   chunked prompt. The Python client leaves `expected_tokens` out of the
   request and sends a text-only `ModelInput` to `generate_stream` as token
   ids. See [section 6.6](#chunked-modelinput-prompts).

## 16. Registered model versions

`POST /{job_id}/checkpoints/{checkpoint_id}:register` registers a saved
`weights-only` checkpoint as a Snowflake Model Registry version of type
`CORTEX_TRAINING`. The body is `{model?, version?, comment?}`; `model` is
`[[db.]schema.]name`. Without `model` and `version` the server uses
`JOB_<job id>` and `CP_<checkpoint id>`, with the hyphens removed and the IDs
upper-cased. A checkpoint ID that already starts with `cp_` gets no second
prefix: `cp_ep3` becomes `CP_EP3`.

The copy runs as an asynchronous SQL statement in the caller's session and
role. The call answers:

| Status | Meaning |
|---|---|
| 202 | started; `job_id` is the statement's query ID (the *operation*), and `Location` is its result URL |
| 200 | this checkpoint already made that version; nothing runs |
| 400 | the body or a name is not valid |
| 403 | registration is not enabled for the account (`517600`), model spec v2 is not enabled (`517610`), or the caller's roles lack CREATE MODEL on the model's schema or OWNERSHIP of the model (`517613`) |
| 404 | not found |
| 409 | the version exists from another source (`517611`), or the model is not a `CORTEX_TRAINING` model (`517612`) |
| 422 | the checkpoint can't be registered, for example because it is not complete; the message says why |

The statement has its own 90-minute timeout, so `wait_for_registration`
waits 95 minutes unless given `timeout`. A registration that another one beat
to the model or the version fails with `002002` or `092917`. Calling
`:register` again then answers 200 when this checkpoint made the version; the
CLI's `model register --wait` checks this itself and reports
`ALREADY_REGISTERED`.

`CortexTrainingClient.register_checkpoint` does not retry a sent call: a second
call while the first still runs starts a second registration.
`wait_for_registration` and `get_registration` read the operation's status
with the Snowflake Connector's `get_query_status` (the SQL API cannot return a
finished `CREATE MODEL`'s result), and `cancel_registration` calls
`POST /api/v2/statements/{operation}/cancel`. A failed or cancelled
registration leaves no model or version. `ABORTING` counts as still running
until it becomes `ABORTED`. An operation ID that Snowflake still doesn't know
after a minute (`NO_DATA`) makes the wait fail; `get_registration` reports it
as `NOT_FOUND`.

`list_registered_versions` runs `SHOW MODELS` (keeping `model_type =
CORTEX_TRAINING`) and `SHOW VERSIONS`, whose `metadata` holds `source_job`,
`source_checkpoint`, and `registration_query_id`, and reads `kind` and
`base_model` from each version's `model/model.yaml`. A version whose
`model.yaml` is missing or can't be read keeps empty `kind` and `base_model`,
gets an `error`, and stays in a `kind`-filtered list. `created_on` is turned
from the SQL API's seconds into an ISO 8601 time in UTC.
`drop_registered_model` first checks with `SHOW MODELS` that the model is a
`CORTEX_TRAINING` model. Unless `force`, it then reads `SHOW MODEL DEPLOYMENTS
IN ACCOUNT FOR MODEL ... [VERSION ...]`, which finds deployments by the model's
ID, and drops nothing while a named deployment still serves the model or
version. It then runs `DROP MODEL` or `ALTER MODEL ... DROP VERSION`, resent
only if the first one never reached Snowflake. The client's database and
schema are quoted in this SQL when they need it.
The server itself refuses both while a named deployment uses the model
(`402156`, "Model is being used by MODEL DEPLOYMENT"); the client then
returns `dropped: false` with a `warning`. The server also refuses dropping a
model's only version (`092958`) or its default version (`092922`).
A statement that the SQL API answers with 202 (still running) is read again
until it ends, for up to `poll_timeout`, so an empty result always means a
finished statement. A large result comes in pages (partitions), and every page
is read.
A cancelled registration's statement ends with error `000604`, which the
client reports as `CANCELLED`.
