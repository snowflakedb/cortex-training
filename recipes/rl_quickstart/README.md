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
| `dataset=` | `math` | Training problems: `math` (Hendrycks MATH, MATH-500 held out), `polaris` ([POLARIS-Project/Polaris-Dataset-53K](https://huggingface.co/datasets/POLARIS-Project/Polaris-Dataset-53K), `problem` and `answer`), or `deepmath` ([zwhe99/DeepMath-103K](https://huggingface.co/datasets/zwhe99/DeepMath-103K), `question` and `final_answer`). Polaris and DeepMath have only a train split, so every choice evaluates on MATH-500 (`eval_every=0` skips it); MATH-500 problems aren't removed from them. Answers are graded like MATH's. Any other name is refused when the config is built |
| `fewshot=` | true | `false` drops the few-shot turn before each problem (training and eval prompts), for long rollouts where the short worked example pulls responses short |
| `use_sampler_logprobs=` | false | Opt-in. Request compact sampler log-probs (`logprobs=0`, `return_sampled_logprobs_only=true`) and send `context["old_log_probs_shifted"]`. Activates GRPO importance weighting and `eps_clip` clipping (changing the training gradient, not only logged metrics) and emits `trainable_logprob_*` trainer-vs-sampler agreement metrics. A rollout that comes back without log-probs raises, unless the run asked for metrics only (`mismatch_metrics=true`, `correction=none`). At a `temperature` other than 1.0, the job's sampling sub-job gets `vllm_config.extra_engine_kwargs.logprobs_mode=processed_logprobs`, so the sampler's log-probs are taken at that temperature, as the trainer's are; a job file that sets another `logprobs_mode` is refused, and so is `top_p` below 1, where neither mode matches the trainer. At 1.0 the job is left as is. An attached job (`job_id=`) keeps the mode it was created with, and the run logs a warning saying so |
| `mismatch_metrics=` | false | Opt-in; needs `use_sampler_logprobs=true`. Log the `mismatch/*` metrics each step (see [Trainer and sampler mismatch](#trainer-and-sampler-mismatch)). Each step then costs one extra no-grad trainer forward. With `use_sampler_logprobs=false` the run logs a warning and no mismatch metrics. If the forward returns no logprobs, a metrics-only run warns once and logs no mismatch metrics on such steps; with a correction the run raises |
| `correction=` | `none` | Opt-in client-side off-policy correction that works with any server loss: `none`, `tis`, or `geo_mask`. Needs `use_sampler_logprobs=true`. With `tis` or `geo_mask`, `old_log_probs_shifted` carries the trainer's own log-probabilities (`pi_old`) instead of the sampler's, so the server's ratio and `eps_clip` don't count the mismatch a second time. A rollout without sampler log-probs, or a trainer forward without usable logprobs, raises. `tis` and `geo_mask` refuse to start with router replay (see [Trainer and sampler mismatch](#trainer-and-sampler-mismatch)) |
| `tis_cap=` | 2.0 | `tis`: each sampled token's advantage is multiplied by `min(pi_old / mu, tis_cap)` |
| `geo_mask_low=`, `geo_mask_high=` | 0.99, 1.01 | `geo_mask`: a sequence whose geometric-mean ratio `exp(mean(log pi_old - log mu))` leaves `[geo_mask_low, geo_mask_high]` gets an all-zero loss mask |
| `save_every=` | 0 | Every N steps, save a `weights-only` checkpoint for evaluating intermediate snapshots (`0` saves only the final `weights-only` checkpoint; the final step never saves a periodic one) |
| `resumable_every=` | 0 | Opt-in. Every N steps, save a `resumable` checkpoint (weights and optimizer state) and record the step to continue from, `problems_per_batch`, and the dataset seed in `log_path/resume-JOB_ID.json` (`0` saves none; the final step never saves one). Independent of `save_every` |
| `resume=` | false | Opt-in. With `job_id=`, load the job's newest `resumable` checkpoint (weights and optimizer state), make the sampler serve those weights, and continue from the data position after it. Rollouts aren't seeded per step, so later steps see the same problems in the same order as an uninterrupted run but can sample different responses. Refuses with `NoResumableCheckpointError` when the job has no resumable checkpoint or `log_path` holds no step for it, and with `ResumeMismatchError` (a `NoResumableCheckpointError`) when the checkpoint was saved with another `problems_per_batch` or dataset seed |
| `poll_timeout=` | client default (1800s) | Client request poll timeout in seconds for `/generate`, `/forward-backward`, `/save`, etc.; overrides any `poll_timeout` in a legacy JSON connection file |
| `idle_timeout_seconds=` | server default (1800s) | Server idle job reclamation timeout in seconds when creating a job (`0` disables reclamation; otherwise `300`–`604800`). Ignored with `job_id=`, and retained in the saved job record if replayed via `job_config=` |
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

## Trainer and sampler mismatch

For each sampled token of a trained rollout, `mu` is the sampler's log-probability
of the token (from generate) and `pi` is the trainer's log-probability of the same
token under the weights that sampled it (`pi_old`, from a no-grad forward before
the step's update). With `d = pi - mu` and `ratio = exp(d) = pi_old / mu`, every
metric is a token mean over the step's sampled tokens unless stated otherwise:

| Metric | Definition |
|---|---|
| `mismatch/k3_kl` | mean(`ratio - 1 - d`), the k3 estimate of KL(sampler ‖ trainer) |
| `mismatch/is_ratio_std` | population standard deviation of `ratio` over tokens |
| `mismatch/clip_frac` | fraction of tokens with `ratio` outside [0.8, 1.2] |
| `mismatch/logprob_diff_p99`, `mismatch/logprob_diff_p999` | 99th and 99.9th percentile of `abs(d)` over tokens |
| `mismatch/kl_sample_train_v1` | mean(`mu - pi`) |
| `mismatch/kl_sample_train_v2` | mean(`0.5 * (mu - pi)^2`) |
| `mismatch/max_abs_diff` | max of `abs(d)` over tokens |

The same names are logged over subsets of tokens: `mismatch/depth_<start>_<end>/`
for response depths `start` to `end - 1` (the first sampled token is depth 0, in
50-token buckets, only buckets with tokens), `mismatch/first300/` for depths 0 to
299, and `mismatch/images_<n>/` for the rollouts whose prompt holds `n` images
(`images_0` for text). Padding rows aren't included. In a metrics-only run
(`correction=none`), a step where some rollouts came back without sampler
log-probs logs a warning and no mismatch metrics, doesn't train on those
rollouts, and sends the sampler log-probs of the others; if none has them, the
run raises.

With router replay, the training forward can't replay the sampler's routing yet,
so that forward sends no router replay fields and runs under the trainer's own
routing, while the trained pass still replays the sampler's. The `mismatch/*`
metrics then compare the trainer under its own routing with the sampler, which
includes any routing difference, and each step logs `mismatch/trainer_routing`
= 1.0 (0.0 would mean the forward replayed the sampler's routing). For the same
reason, `correction=tis` and `correction=geo_mask` refuse to start with router
replay: their `pi_old` must be computed under the trained pass's routing.

`correction=tis` logs `correction/frac_capped`, the fraction of sampled tokens
whose ratio was above `tis_cap`. `correction=geo_mask` logs
`correction/frac_masked`, the fraction of trained sequences it masked; a step
where it masks every sequence logs a warning and skips the optimizer step.

## Evaluation and logs

Training logs reward, correctness, format, rollout counts and loss. With
`use_sampler_logprobs=true` (opt-in), `/forward-backward` carries the sampler's
log-probabilities as `old_log_probs_shifted`, which enables importance weighting
and `eps_clip` clipping against the sampler policy and emits
`trainable_logprob_*` agreement metrics. By default (`use_sampler_logprobs=false`) it
omits them, so GRPO uses detached trainer log-probabilities as π_old
(`approx_kl=0`, `clip_ratio=0`, `importance_weight=1`) and `eps_clip` has no
effect (see
[REST API section 10.3](../../docs/reference/rest-api.md#103-arctictraining-extensions)).
MATH-500 accuracy is logged as `test/env/all/correct`. After the final save, the example
prints a matching `recipes.inference.evaluate` command that uses the same
prompt, grader and decoding:

```bash
python -m recipes.inference.evaluate \
  model=MODEL context=CONTEXT hardware=HARDWARE lora=LORA \
  source_job_id=TRAINING_JOB_ID checkpoint_id=CHECKPOINT_ID \
  temperature=1.0 max_tokens=MAX_TOKENS
```
