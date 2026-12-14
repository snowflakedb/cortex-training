# Math GRPO

Train a model on Hendrycks MATH with grouped policy optimization, and evaluate on
MATH-500. Each run creates one job with colocated training and sampling
sub-jobs. The loop generates rollouts, scores them, trains, and syncs weights to
the sampler. The example is in `math_grpo/`: `train.py` is the entry point and
`task.py` holds the prompt, scoring and evaluation. It runs on the shared loop
in `runner.py`.

## Run

The default is Qwen3-8B LoRA at standard context on H200: 4 training GPUs and 2
sampling GPUs. Check capacity first with `cortex-training capacity`.

```bash
python -m recipes.rl_quickstart.math_grpo.train
```

Other models:

```bash
# Qwen3-8B full-parameter
python -m recipes.rl_quickstart.math_grpo.train lora=false

# Qwen3.6-35B-A3B (MoE) LoRA; add lora=false for full-parameter
python -m recipes.rl_quickstart.math_grpo.train \
  model=Qwen/Qwen3.6-35B-A3B context=long lora=true max_tokens=2048

# Qwen3.8-27B full-parameter
python -m recipes.rl_quickstart.math_grpo.train \
  model=Qwen/Qwen3.8-27B lora=false \
  max_tokens=2048 weight_sync_bucket_size=3221225472
```

## Options

| Argument | Default | Meaning |
|---|---|---|
| `model=`, `context=`, `hardware=`, `lora=` | `Qwen/Qwen3-8B`, `standard`, `h200`, `true` | Which catalog files to use |
| `lr=`, `train_batch_size=`, `max_seq_len=` | from the job | Override the job for this run (`max_seq_len` applies to both sub-jobs) |
| `problems_per_batch=`, `group_size=` | 64, 16 | Rollouts per step = problems × group size |
| `max_tokens=`, `temperature=` | 4096, 1.0 | Rollout sampling |
| `max_steps=` | 10 | Training steps |
| `eval_every=`, `n_test=` | 10, all | MATH-500 eval cadence (`0` skips it) and size |
| `weight_sync_format=` | server default | `vllm` or `hf` for full-parameter weight sync. LoRA jobs always sync `lora` |
| `weight_sync_bucket_size=` | server default | Weight-sync transfer bucket in bytes. Set it above the largest single tensor |
| `renderer_name=` | tinker-cookbook's top recommendation | Chat renderer for prompts and the printed evaluate command. Set it for models tinker-cookbook lists no renderer for |
| `job_config=` | none | Use this job file instead of the catalog and `overrides.json`; `lr=`, `train_batch_size=` and `max_seq_len=` still apply |
| `wandb_project=`, `sf_tracking=` | off | [Experiment tracking](../../docs/guides/operations/wandb.md) |

## How the job is built

The job is built as described in
[How an example builds its job](../README.md#how-an-example-builds-its-job).
For RL, the model's training and inference files are combined into one job, and
[`rl/overrides.json`](overrides.json) adds the RL tuning that every model
shares: optimizer betas `(0.9, 0.95)`, `mb_spec.max_tokens_per_mb` 10240, and
ZeRO `reduce_scatter`. Edit that file to change these for every run.

`job_config=` also takes either file of a catalog pair, such as a model's
`<hw>-training-<lora|full>.json` under `model-catalog/models/`: a file with only
a training or only a sampling sub-job takes the other sub-job from the file
beside it whose name swaps `-training-` and `-inference-`. The pair is used as
is, without `rl/overrides.json` or router replay.

Each run that creates its job from the catalog (not with `job_config=` or
`job_id=`) writes the job it built to
`recipes/rl_quickstart/configs/<slug>-<context>-<hw>-<lora|full>.json`, which is
gitignored. To customize a run beyond the command-line options, copy that file,
edit it, and pass it back with `job_config=`.

## Router replay

For MoE models (`architecture: moe` in `model.json`, such as
Qwen3.6-35B-A3B), router replay is turned on for both sub-jobs with fixed caps,
unless you pass `job_config=`:

| Sub-job | Setting |
|---|---|
| Training | `{"enabled": true, "mode": "strict", "max_cache_bytes": 5368709120}` (5 GiB per data-parallel shard) |
| Sampling | `{"enabled": true, "max_cache_bytes": 21474836480}` (20 GiB per sampling replica) |

Any value you set in `rl/overrides.json` wins. For example, to use different
caps and best-effort mode:

```json
{"sub_job_configs": [
  {"job_type": "training", "training_config": {"router_replay": {"max_cache_bytes": 2147483648, "mode": "best_effort"}}},
  {"job_type": "sampling", "inference_config": {"router_replay": {"max_cache_bytes": 17179869184}}}]}
```

`"router_replay": {"enabled": false}` on either sub-job turns router replay off.
In `best_effort` mode, the trainer routes rows the sampler no longer holds with
its own gate, where `strict` mode fails the step. Dense models get no router
replay.

## Router-replay capacity planning

To size caps for a specific job instead of using the fixed defaults, use the
planner in `recipes/utils.py` (`plan_router_replay_caps`, or
`plan_training_cache_bytes` and `plan_sampling_cache_bytes`). Then set the
result in `rl/overrides.json`. The planner only calculates: it doesn't call the
service or change a job.

```text
entry_bytes   = seq_len * num_moe_layers * topk * dtype_bytes   # 1 byte for <=256 experts, else 2
training_cap  = ceil(ceil(batch_size / dp_size) * entry_bytes * safety_factor)
sampling_cap  = ceil(ceil(backlog / replicas * routing_skew) * entry_bytes * safety_factor)
backlog       = max_inflight_rollouts + ceil(batch_size * over_generation_multiplier)
                + batch_size * max(async_depth, 1)
```

The defaults are `routing_skew=2.0` and `safety_factor=1.2`. The skew is an
estimate, not an upper bound. See
[REST API section 8.2](../../docs/reference/rest-api.md#82-trainingconfig) for
`max_cache_bytes`.

```python
from recipes import utils

# Reads the model's Hugging Face config. To skip the download, pass
# num_moe_layers_override=, topk_override= and num_experts_override=.
geometry = utils.resolve_model_moe_geometry("Qwen/Qwen3.6-35B-A3B")
training_cap = utils.plan_training_cache_bytes(
    seq_len=8192,
    geometry=geometry,
    resident_rows=utils.derive_resident_rows(
        batch_size=1024, dp_size=utils.derive_dp_size(training_gpus=8, sp_size=1)
    ),
).max_cache_bytes
```

## Job settings for specific models

Model-specific job fields are documented in the reference docs:

- MoE LoRA targets attention only: see [LoRA and QLoRA](../../docs/guides/training/lora-and-qlora.md).
- `prime_rl` versus `model_options`, and `numerics.fp32_parity` (on by default
  for Qwen3.5-family models; turn it off if a job runs out of memory): see
  [REST API `model_options`](../../docs/reference/rest-api.md#model_options).

## Evaluation and logs

Training logs reward, correctness, format, rollout counts and loss. MATH-500
accuracy is logged as `test/env/all/correct`. After the final save, the example
prints a matching `recipes.inference.evaluate` command that uses the same
prompt, grader and decoding:

```bash
python -m recipes.inference.evaluate \
  model=MODEL context=CONTEXT hardware=HARDWARE lora=LORA \
  source_job_id=TRAINING_JOB_ID checkpoint_id=CHECKPOINT_ID \
  temperature=1.0 max_tokens=MAX_TOKENS
```

## Image and video questions (Cosmos3-Nano)

`media_grpo/` runs NVIDIA's Cosmos-Reason1 RL recipe (its `rl.toml`) on the
same loop: Cosmos3-Nano with a LoRA adapter, 8 rollouts a question, PPO clip
0.2, no KL term, and the `single_choice` plus `format` reward from cosmos-rl's
`reward.py`. It takes the runner's media path, as the
[Geometry3K example](geometry_grpo/README.md) does: each prompt is a
`ModelInput` of the user turn around one image or video, each training row is
the prompt as the sampler expanded it then the sampled tokens, and the batch
carries the item's encoded bytes with the sampling sub-job's media settings.

From the repository root, after the [examples prerequisites](../README.md#prerequisites):

```bash
uv pip install chz av pillow huggingface_hub transformers
python -m recipes.rl_quickstart.media_grpo.prepare_data out_dir=data
python -m recipes.rl_quickstart.media_grpo.train \
  train_data=data/train.jsonl eval_data=data/test.jsonl eval_every=5
```

`prepare_data` writes 64 training and 16 test questions from the RoboVQA
training split of [NVIDIA's Cosmos-Reason1 RL dataset](https://huggingface.co/datasets/nvidia/Cosmos-Reason1-RL-Dataset)
(CC-BY-4.0, read at the revision pinned in `recipes/robovqa.py`): even pairs as
video questions (the clip at 4 fps, MP4), odd ones as image questions (its
middle frame, PNG). `num_train=` and `num_test=` change the counts. Each JSONL
line is one question:
`{"media": "image" or "video", "path": "<file, relative to the JSONL's folder>", "question": "...", "options": {"A": "...", "B": "..."}, "answer": "A"}`,
so other data in that format works too. Images are PNG and videos MP4; their
bytes are sent as they are. `cache_dir=` on the train command is the Hugging
Face cache for the tokenizer and model config.

The job is the catalog's Cosmos3-Nano files as they are. It is built like
every RL job here, then [`media_grpo/overrides.json`](media_grpo/overrides.json)
undoes `rl/overrides.json`'s Math GRPO tuning: AdamW betas (0.9, 0.999), no
`max_tokens_per_mb` cap (a video row can pass 10240 tokens), and no ZeRO
`reduce_scatter`. `lora=false` trains every weight from the catalog's
full-parameter files, and
[`media_grpo/overrides-full.json`](media_grpo/overrides-full.json) sets
Cosmos-Reason1's full-RL rate, `1e-6` (the catalog file carries NVIDIA's
Cosmos3-Nano full-SFT rate, also `1e-6`).
The Cosmos-Reason1 settings above are the
entrypoint's defaults. The task builds its prompts in Cosmos3-Nano's chat format
itself; `renderer_name` defaults to `qwen3`, whose stop token `<|im_end|>` is
Cosmos3-Nano's.

A rollout that sampled a placeholder token of its batch's media prompts (an
image's or a video's, its own kind's or not) cannot be trained on: the batch
would mark it as media, and the training job refuses a placeholder count the
items do not expand to. The runner drops such a rollout, for any media task,
and counts it in `rollouts/dropped`, logged on steps with media prompts.

Each rollout is its own prompt, so a question's image or video goes out once per
rollout: one generate request carries each file `group_size` times, and a step's
request `problems_per_batch` × `group_size` files (64 at the defaults).
`generate()` splits a request over 60 MiB into chunks, so the limit that applies
is the service's encoded-media limit per request (512 MiB by default; see the 413
list under [generate](../../docs/reference/rest-api.md#chunked-modelinput-prompts)):
keep each file under that limit divided by `problems_per_batch` × `group_size`
(8 MiB at the defaults), or lower `problems_per_batch`.

## Text-to-video and text-to-image DiffusionNFT (Cosmos3-Nano)

`cosmos3_nft/` trains Cosmos3-Nano's video and image generation with DiffusionNFT, on
NVIDIA's `NFTObjectiveConfig` settings, in a loop of its own: rollouts from a
vLLM-Omni sampling sub-job, one `diffusion_nft` forward-backward on the
generation tower's LoRA adapter, an optimizer step, and a weight sync after
every step. See [its README](cosmos3_nft/README.md).

```bash
python -m recipes.rl_quickstart.cosmos3_nft.train_t2v prompts_file=prompts.jsonl   # videos
python -m recipes.rl_quickstart.cosmos3_nft.train_t2i prompts_file=prompts.jsonl   # images
```
