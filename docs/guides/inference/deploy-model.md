# Deploy a Model for Streaming Inference

A model deployment serves a model as an OpenAI-compatible chat endpoint:
a base model, a training checkpoint, or weights imported from a stage to try
it yourself, or a registered model version for applications. It is for
real-time (streaming) inference: each request gets its reply token by token as
it is generated. Deployments are
managed with `cortex-training model-deployment`, and you call them with any
OpenAI-compatible client, `requests`, or `curl`.

For a runnable version of this page, see the
[model deployment example](../../../recipes/model_deployment/README.md). To
generate through the Cortex Training generate API instead, see
[Serve a Training Checkpoint](serve-checkpoint.md).

A deployment's `class` decides how it is used:

| | `EVALUATION` | `PRODUCTION` |
|---|---|---|
| For | Trying a model or checkpoint yourself | Serving a model to applications |
| Source | A base model, a checkpoint, or weights in a stage | A registered version |
| Name | None: called by its ID, `sf-ct-<UUID>` | Required, such as `SUPPORT_BOT`; called by its full name `DB.SCHEMA.SUPPORT_BOT` |
| Called through | The schema's `.../cortex-training/inference/v1` URL | The account's default AI Gateway, `SNOWFLAKE` |
| Sign-in for calls | Your profile's session, or a PAT | A bearer token: OAuth, a key-pair JWT, or a PAT |

Both hold their GPUs until you drop them. Sections 1 to 6 use an `EVALUATION`
deployment; [section 7](#7-deploy-for-production) covers `PRODUCTION`, and
[section 8](#8-tune-the-engine) the engine options both accept.

## 1. Write a spec

From a base model:

```json
{
  "deployment": {"class": "EVALUATION", "min_replicas": 1, "gpus_per_replica": 1, "gpu_type": "H200"},
  "source": {"type": "base_model", "model": "Qwen/Qwen3-1.7B"},
  "inference": {"max_seq_len": 8192}
}
```

From a training run, point `source` at a completed `weights-only` checkpoint.
It names no model; the client reads it from the training job. LoRA checkpoints
work the same way: the deployment serves the base model with your adapter,
using the LoRA settings of the training job.

```json
"source": {"type": "checkpoint", "job_id": "TRAINING_JOB_UUID", "checkpoint_id": "CHECKPOINT_ID"}
```

To serve weights you trained elsewhere, import them into a stage
([Start a Job From Your Own Weights](../training/external-weights.md)) and name
the stage folder and the base model they were trained from:

```json
"source": {"type": "external", "model": "Qwen/Qwen3-8B", "stage_path": "@MY_DB.MY_SCHEMA.MODEL_IMPORT/qwen-sft-run7"}
```

`gpus_per_replica` (1, 2, 4, or 8) is the number of GPUs in each replica, and
`min_replicas * gpus_per_replica` must be at most 8 or a multiple of 8. Which
models can be deployed is decided by the server.

Check a spec without creating anything:

```bash
cortex-training model-deployment create --spec deployment.json --dry-run
```

## 2. Create the deployment

```bash
cortex-training model-deployment create --spec deployment.json --wait
```

`--wait` returns once the deployment is `READY`, which can take several
minutes on a cold start. It prints the deployment ID and the endpoint:

```json
{
  "base_url": "https://ACCOUNT.snowflakecomputing.com/api/v2/databases/CORTEX_TRAINING_DB/schemas/PUBLIC/cortex-training/inference/v1",
  "deployment": "sf-ct-DEPLOYMENT_UUID",
  "status": "READY"
}
```

Without `--wait`, `create` returns at `PENDING`; run
`cortex-training model-deployment wait sf-ct-DEPLOYMENT_UUID` later. If waiting
fails, times out, or is interrupted, the deployment keeps running until you
drop it.

From Python:

```python
from cortex_training import CortexTrainingClient

client = CortexTrainingClient.from_configs(database="CORTEX_TRAINING_DB", schema="PUBLIC")
deployment_id = client.create_model_deployment(spec)["deployment"]
ready = client.wait_for_model_deployment(deployment_id)
base_url = ready["base_url"]
```

## 3. Stream a chat completion

Pass the deployment ID as `model`. On this schema route (an `EVALUATION`
deployment's `base_url`), a deployment accepts your profile's Snowflake session
token, which `cortex_training.credentials` provides for any profile (a PAT, a
key pair, SSO), and signs in again when it expires. (A `PRODUCTION`
deployment is called through AI Gateway, which refuses a session token; see
[section 7](#7-deploy-for-production).)

```python
import requests
from cortex_training.credentials import credential_provider, is_auth_expired

with credential_provider() as creds:   # or credential_provider("NAME")
    url = f"{base_url}/chat/completions"
    body = {"model": "sf-ct-DEPLOYMENT_UUID", "max_completion_tokens": 256,
            "messages": [{"role": "user", "content": "Write a haiku about snow."}]}
    sent = creds.headers()             # Authorization: Snowflake Token="..."
    response = requests.post(url, headers=sent, json=body)
    if is_auth_expired(response.status_code, response.content):
        response = requests.post(url, headers=creds.refresh(sent), json=body)
```

The session token goes in `Authorization: Snowflake Token="..."`: sent as a
Bearer token, it's rejected. A Snowflake programmatic access token (PAT) can
also be sent as a Bearer token, as in the examples below, which read it from
`PAT`:

```python
import os

PAT = os.environ["PAT"]
```

Call the deployment once it is `READY`: before that, requests return HTTP 503
(`endpoint_failed`). A `READY` deployment can also return 503 while it is
temporarily unavailable or the service is busy; retry shortly. An unknown,
failed, or dropped deployment, or one you do not own, returns HTTP 404.
Inference is not yet available on all accounts; until it is enabled for yours,
requests return HTTP 403 (`feature_disabled`). See
[REST API reference section 14.8](../../reference/rest-api.md#148-calling-a-deployment)
for every case.

With the `openai` package:

```python
from openai import OpenAI

openai = OpenAI(
    base_url=base_url,
    api_key=PAT,  # sent as "Authorization: Bearer <PAT>"
    default_headers={"X-Snowflake-Authorization-Token-Type": "PROGRAMMATIC_ACCESS_TOKEN"},
)
stream = openai.chat.completions.create(
    model="sf-ct-DEPLOYMENT_UUID",
    messages=[{"role": "user", "content": "Write a haiku about snow."}],
    max_completion_tokens=256,
    stream=True,
)
for chunk in stream:
    if chunk.choices and chunk.choices[0].delta.content:
        print(chunk.choices[0].delta.content, end="", flush=True)
```

With `curl` (`-N` turns off buffering so events print as they arrive):

```bash
curl -N "$BASE_URL/chat/completions" \
  -H "Authorization: Bearer $PAT" \
  -H "X-Snowflake-Authorization-Token-Type: PROGRAMMATIC_ACCESS_TOKEN" \
  -H "Content-Type: application/json" \
  -d '{"model": "sf-ct-DEPLOYMENT_UUID", "stream": true, "max_completion_tokens": 256,
       "messages": [{"role": "user", "content": "Write a haiku about snow."}]}'
```

The streamed response is server-sent events: one `data: {...}` line per
`chat.completion.chunk`, whose `choices[0].delta.content` holds the next piece
of text, and a final `data: [DONE]`. The first chunk's delta carries
`"role": "assistant"` and empty `content`, and the last chunk before `[DONE]` has an empty delta
and the `finish_reason`. Add `"stream_options": {"include_usage": true}` to get
one more chunk, with empty `choices`, that carries the token counts. Leave out
`"stream": true` to get one `chat.completion` object instead.

Limit the reply length with `max_completion_tokens`. The endpoint rejects
`max_tokens` with HTTP 400 (`"param": "max_tokens"`,
`"code": "unsupported_parameter"`).

## 4. Use tools, JSON output, logprobs, and reasoning

A deployment takes most OpenAI chat completions parameters: `temperature`,
`top_p`, `n`, `stop`, `frequency_penalty`, `presence_penalty`, `logit_bias`,
and the four below. Messages are text only: a `content` array, such as one
with an image, is rejected. See
[REST API reference section 14.8](../../reference/rest-api.md#request-parameters)
for every parameter, its limits, and the ones that are refused.

The examples reuse the `openai` client from section 3. Tool calls and reasoning
need no extra deployment options.

### Tools

```python
import json

tools = [{
    "type": "function",
    "function": {
        "name": "get_weather",
        "description": "Get the current weather for a city.",
        "parameters": {"type": "object", "properties": {"city": {"type": "string"}},
                       "required": ["city"]},
    },
}]
messages = [{"role": "user", "content": "What is the weather in Paris right now? Use the tool."}]
reply = openai.chat.completions.create(
    model="sf-ct-DEPLOYMENT_UUID", messages=messages, tools=tools, max_completion_tokens=256,
)
call = reply.choices[0].message.tool_calls[0]  # finish_reason is "tool_calls"
print(call.function.name, json.loads(call.function.arguments))  # get_weather {'city': 'Paris'}

# Run the tool yourself, then send its result back for the answer.
messages += [
    reply.choices[0].message.model_dump(exclude_none=True),
    {"role": "tool", "tool_call_id": call.id, "content": json.dumps({"temp_c": 18, "sky": "sunny"})},
]
final = openai.chat.completions.create(
    model="sf-ct-DEPLOYMENT_UUID", messages=messages, tools=tools, max_completion_tokens=256,
)
print(final.choices[0].message.content)
```

`tool_choice` is `"auto"` (the default), `"required"`, `"none"`, or
`{"type": "function", "function": {"name": "get_weather"}}`. Streamed, a call
arrives in `delta.tool_calls` chunks; the first one for each call carries its
`id` and `function.name`, and the rest add to `function.arguments`.

### JSON output

```python
schema = {
    "type": "object",
    "properties": {"city": {"type": "string"}, "population": {"type": "integer"}},
    "required": ["city", "population"],
    "additionalProperties": False,
}
reply = openai.chat.completions.create(
    model="sf-ct-DEPLOYMENT_UUID",
    messages=[{"role": "user", "content": "Give the largest city in France and its population."}],
    response_format={"type": "json_schema",
                     "json_schema": {"name": "city", "schema": schema, "strict": True}},
    max_completion_tokens=256,
)
print(json.loads(reply.choices[0].message.content))  # {'city': 'Paris', 'population': ...}
```

A reply that finishes with `stop` follows the schema; `length` means it was
cut off. `{"type": "json_object"}` asks for any
JSON object instead; a message must then contain the word "json". A JSON
`response_format` can't be combined with `tools` unless `tool_choice` is
`"none"`.

### Logprobs

```python
reply = openai.chat.completions.create(
    model="sf-ct-DEPLOYMENT_UUID",
    messages=[{"role": "user", "content": "Say hello in five words."}],
    logprobs=True, top_logprobs=2, max_completion_tokens=4,
)
for token in reply.choices[0].logprobs.content:
    print(repr(token.token), round(token.logprob, 3), [alt.token for alt in token.top_logprobs])
# 'Hello' -0.007 ['Hello', 'Hi'] ...
```

`top_logprobs` is at most 5. Streamed, each content chunk carries the
logprobs of its own tokens. Logprobs need thinking off, so a model that
always thinks refuses them.

### Reasoning

```python
reply = openai.chat.completions.create(
    model="sf-ct-DEPLOYMENT_UUID",
    messages=[{"role": "user", "content": "What is 17 * 23?"}],
    reasoning_effort="low", max_completion_tokens=4096,
)
print(reply.choices[0].message.content)  # the answer only
print(reply.usage.completion_tokens_details.reasoning_tokens)  # tokens spent thinking
```

`reasoning_effort` is `none`, `minimal`, `low`, `medium`, `high`, or `xhigh`.
Without it, thinking is off on a model that can turn it off, and `low` on one
that can't. The thinking itself is not
returned, only counted in `usage.completion_tokens_details.reasoning_tokens`.
It counts against `max_completion_tokens`, so a budget that is too small ends
with `finish_reason: "length"` and empty `content`.

## 5. Inspect

```bash
cortex-training model-deployment list --status READY
cortex-training model-deployment describe sf-ct-DEPLOYMENT_UUID
cortex-training model-deployment download-log sf-ct-DEPLOYMENT_UUID --output-dir ./logs
cortex-training model-deployment download-metrics sf-ct-DEPLOYMENT_UUID --output-dir ./metrics
```

A `FAILED` deployment reports `failure: {code, message}`; its execution logs
say why.

## 6. Drop it

```bash
cortex-training model-deployment drop sf-ct-DEPLOYMENT_UUID
```

`drop` by ID is safe to retry, and also ends a deployment that already failed or
terminated. Some older failed or terminated deployments can't be ended; they hold
no GPUs, so `drop` reports `"dropped": false` with their status.

## 7. Deploy for production

A `PRODUCTION` deployment serves a registered model version. Register the
checkpoint first, naming the model and version, and wait until it prints
`"status": "SUCCEEDED"`:

```bash
cortex-training model register --job TRAINING_JOB_UUID --checkpoint CHECKPOINT_ID \
  --model SUPPORT_MODELS --version V1 --wait
```

Then name the deployment and point `source` at the `--model` and `--version`
you registered:

```json
{
  "deployment": {"class": "PRODUCTION", "name": "SUPPORT_BOT", "min_replicas": 1,
                 "gpus_per_replica": 1, "gpu_type": "H200"},
  "source": {"type": "registry_model", "model": "SUPPORT_MODELS", "version": "V1"},
  "inference": {"max_seq_len": 8192}
}
```

```bash
cortex-training model-deployment create --spec production.json --wait
```

The name is an unquoted identifier: a letter or `_`, then letters, digits, `_`
or `$` (`SUPPORT_BOT`, not `support-bot`). The service refuses a name that a
deployment, model, service, or bundle instance in the schema already has
(HTTP 409), so give the deployment and the registered model different names.

`create` prints `model`, the full name to call the deployment by:

```json
{
  "deployment": "sf-ct-DEPLOYMENT_UUID",
  "model": "MY_DB.MY_SCHEMA.SUPPORT_BOT",
  "note": "Call this deployment through an AI Gateway that allows it, with model set as shown. ...",
  "status": "READY"
}
```

Call it through the account's default AI Gateway, `SNOWFLAKE`, with that name
as `model`. AI Gateway takes a bearer token: OAuth, a key-pair JWT, or a PAT,
which the examples below send. It refuses your profile's session token (HTTP 401).
The request and the streamed reply are as in section 3, and the parameters in
section 4 work the same way:

```python
from openai import OpenAI

openai = OpenAI(
    base_url="https://ACCOUNT.snowflakecomputing.com/api/v2/aigateways/snowflake/v1",
    api_key=PAT,
    default_headers={"X-Snowflake-Authorization-Token-Type": "PROGRAMMATIC_ACCESS_TOKEN"},
)
stream = openai.chat.completions.create(
    model="MY_DB.MY_SCHEMA.SUPPORT_BOT",
    messages=[{"role": "user", "content": "Write a haiku about snow."}],
    max_completion_tokens=256,
    stream=True,
)
```

```bash
curl -N "https://ACCOUNT.snowflakecomputing.com/api/v2/aigateways/snowflake/v1/chat/completions" \
  -H "Authorization: Bearer $PAT" \
  -H "X-Snowflake-Authorization-Token-Type: PROGRAMMATIC_ACCESS_TOKEN" \
  -H "Content-Type: application/json" \
  -d '{"model": "MY_DB.MY_SCHEMA.SUPPORT_BOT", "stream": true, "max_completion_tokens": 256,
       "messages": [{"role": "user", "content": "Write a haiku about snow."}]}'
```

On an account with private connectivity, the gateway is on another host:
`DESCRIBE AI GATEWAY SNOWFLAKE` returns its address.

A caller needs USAGE on the database, schema and deployment, and the gateway
must allow the deployment's name. The default gateway allows every name
(`models: ['*']`); an admin who narrows its specification must list the
deployment's full name. A name the caller can't use, or one that isn't fully
qualified, is refused. The schema's
`.../inference/v1` URL refuses a `PRODUCTION` deployment with HTTP 403
(`deployment_class_not_served`).

`describe`, `wait` and `drop` also take the name:

```bash
cortex-training model-deployment describe SUPPORT_BOT
cortex-training model-deployment drop SUPPORT_BOT
```

Only a role that owns the deployment can drop it. A registered model or
version that a `PRODUCTION` deployment still serves can't be dropped: drop the
deployment first. An `EVALUATION` deployment doesn't block the drop; see
[CLI reference: Registered Models](../../reference/cli.md#registered-models).

## 8. Tune the engine

`inference.vllm_config` sets engine options, for either class. For example,
speculative decoding with prompt lookup, which needs no draft model:

```json
"inference": {"max_seq_len": 8192,
              "vllm_config": {"speculative_config": {"method": "ngram", "num_speculative_tokens": 4}}}
```

Or with a smaller base model as the draft:

```json
"vllm_config": {"speculative_config": {"method": "draft_model", "model": "Qwen/Qwen3-0.6B",
                                       "num_speculative_tokens": 4}}
```

Each replica runs with tensor parallelism across its GPUs. To split it
differently, set `tensor_parallel_size` and `pipeline_parallel_size`: their
product must equal `gpus_per_replica`, so `{"tensor_parallel_size": 2,
"pipeline_parallel_size": 2}` needs `gpus_per_replica` 4. A `max_model_len`
must equal `max_seq_len`.

Other vLLM options go in by name, such as `reasoning_parser`,
`tool_call_parser`, `max_num_seqs`, `gpu_memory_utilization` and
`enable_prefix_caching`. `extra_engine_kwargs` passes other vLLM arguments:

```json
"vllm_config": {"reasoning_parser": "qwen3", "max_num_seqs": 64,
                "extra_engine_kwargs": {"seed": 0}}
```

`extra_env` sets environment variables for the engine. The client checks that
it's an object whose names are non-empty strings without `=`; values must be
strings, so write `"1"`, not `1`, and neither can contain a NUL character. The
service refuses a name or a value it doesn't support, and its error at create
lists the supported ones. On some deployments it doesn't check names or
values and passes them to the engine unchanged. Don't put secrets in
`extra_env`: the service stores the values, and `describe` and `--dry-run`
print them.

The service checks the other engine options and refuses one it doesn't accept
when you create the deployment. `describe` shows the engine options as the
service stored them, including the sizes filled in at create; `list` doesn't
show them.

## Reference

- [CLI reference: Model Deployments](../../reference/cli.md#model-deployments)
- [REST API reference section 14](../../reference/rest-api.md#14-model-deployments):
  spec rules, statuses, drop, downloads, and errors, and
  [section 14.8](../../reference/rest-api.md#148-calling-a-deployment) for the
  chat completions request, streaming format, and errors
