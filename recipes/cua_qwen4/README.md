# Computer-Use Chat Server over Generate (Qwen4-35B-A3B)

Serve a computer-use agent from a Cortex Training sampling job. A
computer-use agent sends one or more screenshots with every turn, and most
agents speak the OpenAI chat API. A [model deployment](../model_deployment/README.md)
speaks that API but takes text only, and the
[generate API](../../docs/reference/rest-api.md#66-generate---post-job_idgenerate)
takes images only as chunked prompts. `server.py` sits between the two: it
listens on localhost, turns each `POST /v1/chat/completions` into one chunked
generate on a running job, and answers in the OpenAI shape.

It was built for [FlashCUA](https://github.com/Pranjal2041/FlashCUA)-style agents
on Qwen4-35B-A3B, but any agent that sends OpenAI messages with `data:` image
URLs can use it.

## What it does

- **Chunked image prompts.** Two prompt modes, picked per request:
  - `raw`: the first text part starts with `<|im_start|>`. Every text part is
    the model's own chat-format text and each `image_url` part sits where the
    image placeholder goes. This is how agents that render their own prompts
    send them.
  - `chat`: ordinary OpenAI messages, rendered with the model's processor chat
    template (thinking off unless `--enable-thinking`) and split at its image
    token.

  Images must be PNG or JPEG `data:` URLs; nothing is fetched.
- **The thought split.** The reply is decoded from `token_ids` with special
  tokens kept, because a result's `text` is decoded without them and loses
  `</think>`. `message.content` is the answer and `message.reasoning_content`
  the thought (`null` when there is no `</think>`, for example when thinking is
  off or `max_tokens` cut the thought). The decoded text is cut at the first
  `stop` string, including one that spans a resample (see below).
- **Token bans by rejection sampling.** Generate takes no `logit_bias`. A
  `logit_bias` entry of -100 or below (OpenAI's ban) is emulated: when a
  banned token is sampled at position `k`, the server keeps the first `k`
  tokens and generates again from the prompt plus those tokens, with
  `max_tokens` reduced by `k`.
  - Exact for plain temperature sampling: each resampled position is drawn
    from the distribution given that it isn't the banned token.
  - Approximate with `top_p` or `top_k`. A real logit mask is applied before
    the nucleus is cut, while this cuts first, so the two differ when a banned
    token falls inside the nucleus.
  - At temperature 0 the reply is cut at `k`, since the next-best token can't
    be had this way. It is also cut after 8 resamples. A cut reply ends with
    `finish_reason: "stop"`, or `"length"` when `max_tokens` ran out, and
    `generate.cut` says why it was cut. (`"content_filter"` would make some
    OpenAI clients raise or drop the reply, and the partial answer is valid.)
  - A generate result with text but no `token_ids` can't be checked for a
    banned token, so the request fails with 502.
  - `usage.prompt_tokens` counts the prompt once, not the kept tokens that
    each resample sends again.
  - Any other bias is refused with 400 rather than dropped.

  The reply's `generate` field reports the ban, the resample count and any cut.
- **Errors an agent can act on.** A request that can't succeed as sent (a
  service answer of HTTP 4xx, such as 413 for too many images, or a request the
  client refused before sending) returns 400, so the agent doesn't retry it.
  A rate limit (HTTP 429) that outlasts the client's own retries returns 503,
  so the agent backs off. Service and generation failures, including a
  malformed service reply, return 502. Every error response carries an
  `error.id`, and the server logs a timestamped traceback under that id.
- `GET /v1/models` returns the job id as the one model; `GET /health` returns
  200 while the job is running and 503 otherwise.

## Measured limits

These come from the generate API, not from the server:

| Limit | What to do |
|---|---|
| At most 64 image and video chunks in one prompt, by default (413 `unsupported_prompt_shape`) | Keep at most 64 screenshots in the agent's history. The server refuses more with 400 before it calls generate; `--max-images` changes its cap to match your service |
| `logit_bias` in generate's `sampling_params` isn't supported | Bans are emulated, as above |
| No streaming: `generate-stream` refuses chunked prompts | `stream: true` is refused with 400 |
| No asset pointers: images travel as bytes in every request | Send compact screenshots (JPEG or small PNGs); every turn uploads the whole history |
| Images need media turned on in the service, and a job created while it was on | See [chunked prompts](../../docs/reference/rest-api.md#chunked-modelinput-prompts) |

The sampling job's engine settings for this workload (its `inference_config`
and `vllm_config`) aren't measured yet, so none are recommended here.

One question is open. A model deployment's chat API accepts `logit_bias`, but
not on a deployment with `speculative_config`
([REST API section 14.8](../../docs/reference/rest-api.md#148-calling-a-deployment)).
If a deployment takes images later, a computer-use agent that bans a token
there must choose between speculative decoding and a native ban.

## Run

Install the client from the repository root, plus the Qwen4 processor's
dependencies:

```bash
uv pip install -e .
uv pip install transformers torchvision xgrammar tiktoken
```

Start a sampling job for the model and leave it running (see the
[inference endpoint example](../inference/README.md)):

```bash
python -m recipes.inference.serve model=Qwen/Qwen4-35B-A3B lora=false
```

Then start the server with the printed job id:

```bash
python -m recipes.cua_qwen4.server --job-id JOB_ID
```

It uses the connection profile `cortex-training login` saved; pass
`--connection NAME` for another, or `--config FILE` for a legacy JSON
connection file. It binds `127.0.0.1:18080` by default (`--host`, `--port`).
With `--key-file FILE`, callers must send `Authorization: Bearer <key>`.
A request body over 512 MiB is refused with 413 before it is read
(`--max-body-mb`), a request without a valid `Content-Length` gets 411, and a
connection that stalls for 60 seconds is closed, with 408 when it stalls
in the body (`--socket-timeout`).
`--concurrency` (1) caps generates in flight at once: keep 1 when you measure
turn latency, raise it for throughput. Point the agent at
`http://127.0.0.1:18080/v1` with the job id as the model name.

```bash
curl -s http://127.0.0.1:18080/v1/chat/completions -H 'Content-Type: application/json' -d '{
  "messages": [{"role": "user", "content": "Say hi."}],
  "max_tokens": 32, "temperature": 0.7
}'
```
