# Vision sampler-trainer parity probe (experimental)

Measures how far a sampling job's token log-probabilities drift from a training job's on your own
prompts, and whether prompts with images drift more than text-only prompts. It is a paired design:
the sampler's rollouts are generated once and frozen, and every later arm (the base weights, a
checkpoint, a config change) re-scores exactly the same tokens on a training job.

It doesn't train, and it builds no jobs: start a sampling job and a training job for the same model
yourself (see [the recipes README](../README.md#create-a-job-config-from-the-command-line)) and
pass their IDs. Images need media turned on in the service and a model that takes images; see
[chunked prompts](../../docs/reference/rest-api.md#chunked-modelinput-prompts) and
[media in training batches](../../docs/reference/rest-api.md#106-media-in-training-batches).

## Input

A JSONL file, one prompt per line:

```json
{"id": "q1", "messages": [{"role": "user", "content": "What is in the picture?"}], "images": ["img/q1.png"]}
{"id": "t1", "messages": [{"role": "user", "content": "Name three primes."}]}
```

- `messages`: chat messages, rendered with the model's chat template (`model`).
- `images` (optional): PNG or JPEG paths, relative to the JSONL's folder. They go, in order, at the
  messages' `{"type": "image"}` content parts; with no such part, at the start of the first user
  message. Prompts without images are the text guard set.
- `id` (optional): defaults to the line number; it keys the frozen and arm rows.

## Run

```bash
# 1. Freeze: one rollout per prompt, with the sampler's logprobs.
python -m recipes.vision_parity_probe.probe mode=freeze prompts=prompts.jsonl frozen=runs/frozen.jsonl \
  job_id=SAMPLING_JOB_ID model=Qwen/Qwen3.8-27B max_tokens=512 temperature=1.0

# 2. Re-score: the trainer's logprobs of the same tokens, once per arm.
python -m recipes.vision_parity_probe.probe mode=rescore frozen=runs/frozen.jsonl arm=base \
  job_id=TRAINING_JOB_ID model=Qwen/Qwen3.8-27B

# 3. Report: no service calls. Reads every arm file beside the frozen file.
python -m recipes.vision_parity_probe.probe mode=report frozen=runs/frozen.jsonl out=runs/report.json
```

Add `dry_run=true` to `freeze` or `rescore` to print the plan (prompts, image counts, generate requests,
forward batches) and send nothing; it writes no file. `connection=` and `config=` choose the connection
as in the [other recipes](../README.md#run-a-recipe). In Python, `probe.main(probe.Config(mode=..., ...))`
does the same.

| Argument | Default | Meaning |
|---|---|---|
| `mode` | `report` | `freeze`, `rescore`, or `report` |
| `job_id` | none | The sampling job (`freeze`) or the training job (`rescore`) |
| `model` | none | Model whose chat template renders the prompts (`freeze`), and whose pad id `rescore` uses |
| `prompts` | none | Prompts JSONL (`freeze`) |
| `frozen` | none | Frozen-rollouts JSONL: written by `freeze`, read by `rescore` and `report` |
| `arm` | `base` | Arm label for `rescore` |
| `max_tokens` | 512 | Tokens per rollout |
| `temperature` | 1.0 | Sampling temperature; `rescore` scores at the same temperature |
| `max_prompts_per_request` | 32 | Prompts per generate request |
| `max_rows_per_forward` | 8 | Rows per forward batch |
| `max_tokens_per_forward` | 65536 | Rows x longest row per batch |
| `max_images_per_forward` | 1024 | Images per forward batch (the service cap) |
| `pad_token_id` | the model's | Padding id (masked out of the attention and labels); 0 with no `model` |
| `n_bootstrap` | 1000 | Bootstrap resamples |
| `seed` | 0 | Bootstrap seed |
| `out` | `<frozen stem>.report.json` | Report JSON |

## Files

- Frozen rollouts (`frozen`): per prompt, the messages, image paths and their SHA-256, the prompt
  token IDs the sampler returned (its own expansion of each image into placeholder tokens), the
  sampled token IDs, the sampler's logprob of each, the finish reason, and the sampling job ID,
  sampling parameters and media settings.
- Arm file: `<frozen stem>.<arm>.jsonl` next to the frozen file (`runs/frozen.base.jsonl`), one object per
  prompt: `id`, `arm`, `trainer_logprobs` (one per sampled token), and the training job ID. The frozen file
  isn't changed. Re-scoring refuses an image whose bytes
  changed since the freeze.

## Batching and caps

The caps are the documented service defaults
([generate limits](../../docs/reference/rest-api.md#chunked-modelinput-prompts),
[training-batch limits](../../docs/reference/rest-api.md#106-media-in-training-batches)):

- Freeze refuses a prompt with more than 64 images or an image over 64 MiB, and splits generate
  requests so each has at most `max_prompts_per_request` prompts, 256 images and 512 MiB of images.
- Re-score sends one no-grad `forward` per batch, splitting rows in order so each batch has at most
  `max_rows_per_forward` rows, `max_tokens_per_forward` padded tokens and `max_images_per_forward` images
  (at most 1024, the service cap). A row over a cap on its own is refused.
- Images go to the training job as encoded bytes with the sampling job's media settings, so the
  trainer preprocesses them as the sampler did, on the sampler's placeholder tokens.

## Metrics

For each policy token (each sampled token, never a prompt token) let
`d = trainer_logprob - sampler_logprob` and `r = exp(d)`. Over a set of `N` tokens pooled across
prompts:

| Metric | Formula |
|---|---|
| `k3_kl` | `mean(exp(d) - 1 - d)`, the sampled k3 estimator of KL(sampler ‖ trainer); 0 when equal |
| `ratio_std` | population standard deviation of `r`: `sqrt(mean((r - mean(r))^2))` |
| `clip_fraction` | fraction of tokens with `r < 0.8` or `r > 1.2` (0.8 and 1.2 are inside) |
| `abs_d_p99`, `abs_d_p999` | 99th and 99.9th percentile of `abs(d)`, linear interpolation (`numpy.percentile`) |

Each is reported for:

- every policy token (`all`);
- the first-300-token window: positions 0 to 299 of each rollout (`first_300`);
- 50-token position buckets: bucket `k*50-(k+1)*50` holds positions `50k` to `50k + 49`, counted
  from the first sampled token.

And for each split of prompts: `all`, `images` (prompts with at least one image), `text` (the
text-only guard), and `images=<n>` per image count.

**Intervals.** `ci95` is a 95% percentile interval from a cluster bootstrap over prompts: each of
`n_bootstrap` resamples draws as many prompts as the split has, with replacement, using a NumPy
generator seeded with `seed`; it pools the drawn prompts' tokens in the window and computes the
metric; the interval is the 2.5% and 97.5% quantiles of the draws. Prompts, not tokens, are
resampled, since tokens of one rollout are correlated. A prompt with no tokens in a window is left
out of that window's resample.

`report` prints a markdown table (one row per arm, split and window, each metric as
`value [low, high]`) and writes JSON to `out`:
`{"arms": {<arm>: {"groups": {<group>: {<metric>: {"value", "lo", "hi"}, "prompts", "tokens"}}}}}`, with
metrics `k3_kl`, `ratio_std`, `clip_frac`, `abs_d_p99`, `abs_d_p999` and groups `all`,
`depth_<s>_<s+50>`, `first300` (all prompts), `images`, `text`, and `images_<n>` (prompts with exactly `n`
images, each over all its tokens). An empty group is left out. Each arm also carries `splits`, the full
per-split breakdown (every window of every split) the table prints.

## Reading the results

Compare the `images` and `text` splits of one arm: drift that shows up only with images points at
media preprocessing or the vision tower, drift in both at the language model. Rising buckets point at
drift that compounds with position. Because every arm scores the same frozen tokens, differences
between arms aren't sampling noise of new rollouts.

## Troubleshooting

- `an image prompt's generate result has no prompt_token_ids`: the sampling server is too old to
  return its prompt expansion; the probe refuses rather than guess the placeholder count.
- `the image changed since it was frozen`: re-freeze, so the arms score what the sampler saw.
- A 400 `unsupported_prompt_shape`: media is off in the service, or the model takes no images.
