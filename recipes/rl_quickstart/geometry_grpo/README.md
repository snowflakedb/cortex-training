# Geometry3K diagram GRPO (experimental)

Train a vision-language model with grouped policy optimization on [Geometry3K](https://huggingface.co/datasets/hiyouga/geometry3k)
diagram problems, on the shared loop in [`runner.py`](../runner.py). Each problem is one diagram (a PNG) and a
question about it. The model is asked to reason step by step and put its final answer in `\boxed{}`. The reward is 1
when that answer is numerically the reference, and 0 otherwise. `task.py` loads the problems, builds the prompts and
scores the answers. It is the task veRL's and NeMo-RL's vision GRPO examples use.

This is internal only. It sends image prompts, which the server serves only on jobs that have media turned on, on a
serving image with Arctic Platform's media support for these models. Today that means a dev image
(`debug_image_tag=`, with `CORTEX_TRAINING_ENABLE_DEBUG_OPTIONS=1`).

## Run

```bash
CORTEX_TRAINING_ENABLE_DEBUG_OPTIONS=1 \
  python -m recipes.rl_quickstart.geometry_grpo.train debug_image_tag=IMAGE_TAG
```

The default is Qwen3.6-35B-A3B with LoRA. Pass `model=Qwen/Qwen3.8-27B` for the dense model, and `lora=false` for a
full-weight run. Each model and mode takes the example's job file:

| Job file | Training GPUs | Sampling GPUs |
|---|---|---|
| [`qwen3.6-35b-a3b-lora.json`](qwen3.6-35b-a3b-lora.json) | 8, EP4 | 8, TP1 |
| [`qwen3.6-35b-a3b-full.json`](qwen3.6-35b-a3b-full.json) | 8, EP8 and SP4 | 8, TP1 |
| [`qwen3.8-27b-lora.json`](qwen3.8-27b-lora.json) | 8, SP8 | 8, TP1 |
| [`qwen3.8-27b-full.json`](qwen3.8-27b-full.json) | 16, SP8 | 8, TP1 |

- Each file is the catalog's standard H200 job for the model and mode, with the Math GRPO overrides. Pass
  `job_config=` to use another job file; another model's job comes from the catalog.
- Under sequence parallelism, a file packs up to 32768 tokens per micro-batch (`mb_spec.max_tokens_per_mb`) instead
  of 10240. The trainer refuses an image whose tokens straddle a cut between ranks' windows, and with 10240 a long
  rollout can leave no cut that a diagram doesn't straddle.
- The renderer defaults to `qwen3_5_disable_thinking`, Qwen3.5's chat format without thinking. tinker-cookbook's
  default renderers for these models think, and 1,024 response tokens can't hold that.
- LoRA leaves the vision tower frozen: the adapters target the language model's projections. A full-weight run
  trains the vision tower too.

The server needs Arctic Platform's dense and MoE Qwen3.5 vision-language loading
([Arctic-Platform#727](https://github.com/Snowflake-AI-Research/Arctic-Platform/pull/727)), and, for Qwen3.8-27B
under sequence parallelism, a vision tower whose attention stays local
([Arctic-Platform#732](https://github.com/Snowflake-AI-Research/Arctic-Platform/pull/732)).

Options are those of [Math GRPO](../README.md#options), plus:
- `n_train` and `n_test`: the number of training and test-split problems;
- `media_preprocessing`: where the training batch's diagrams are preprocessed, `server` (the default) or `client`.
  The `client` mode takes Qwen-VL's processor layout only.

A diagram is a few hundred image tokens, so a step can take many groups: the defaults are 8 problems with 8 samples
each, up to 1,024 response tokens.

## Data and reward

- Problems come from the dataset's train and test parquet files on the Hugging Face hub: 2,101 and 601 problems.
  The 11 whose answers are ratios or statements (`2:3`, `\angle 8 \cong \angle 2`) are left out, since the numeric
  reward can't score them.
- The answer is the content of the response's last `\boxed{}`. It's read as a number: `\frac`, `\sqrt`, `\pi`,
  implicit products, degree signs and common units are understood.
- A decimal reference (`7.85`) takes any answer that rounds to it. An integer takes only itself. An exact form
  (`2 \sqrt { 221 }`) takes any answer within one part in 10^4.
- The evaluator reports `correct` and `boxed` (the share of responses with a `\boxed{}` answer) on the test split.

## Results

On dev images with that media support, each model and mode with this example's job file, 10 steps with an eval at
steps 0, 5 and 9 on 128 test problems:

| Model | Mode | Test accuracy (steps 0, 5, 9) |
|---|---|---|
| Qwen3.8-27B | LoRA | 0.547, 0.664, 0.703 |
| Qwen3.8-27B | full-weight | 0.523, 0.664, 0.750 |
| Qwen3.6-35B-A3B | LoRA | 0.672, 0.656, 0.719 |
| Qwen3.6-35B-A3B | full-weight | 0.672, 0.789, 0.852 |
