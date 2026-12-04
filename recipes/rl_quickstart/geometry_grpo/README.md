# Geometry3K diagram GRPO (experimental)

Train a vision-language model with grouped policy optimization on [Geometry3K](https://huggingface.co/datasets/hiyouga/geometry3k)
diagram problems, on the shared loop in [`runner.py`](../runner.py). Each problem is one diagram (a PNG) and a
question about it. The model is asked to reason step by step and put its final answer in `\boxed{}`. The reward is 1
when that answer is numerically the reference, and 0 otherwise. `task.py` loads the problems, builds the prompts and
scores the answers. This is the image counterpart of the [video example](../video_grpo/README.md), and the task veRL's
and NeMo-RL's vision GRPO examples use.

This is internal only. It sends image prompts, which the client accepts only with
`CORTEX_TRAINING_ENABLE_MEDIA_INPUT=1`, and the server serves images only on jobs that have media turned on, which
today means a dev image (`debug_image_tag=`, with `CORTEX_TRAINING_ENABLE_DEBUG_OPTIONS=1`).

## Run

```bash
CORTEX_TRAINING_ENABLE_MEDIA_INPUT=1 CORTEX_TRAINING_ENABLE_DEBUG_OPTIONS=1 \
  python -m recipes.rl_quickstart.geometry_grpo.train debug_image_tag=IMAGE_TAG
```

The default model is Qwen3.8 Flash-Next. The model catalog no longer lists it, so the example brings its own job
file, [`qwen3.8-flash-next-lora.json`](qwen3.8-flash-next-lora.json). That file is Flash-Next's former standard LoRA
layout (4 training GPUs with EP4, 4 sampling GPUs with TP4), with sequence parallelism off and a 16k-token window.
Under sequence parallelism, the trainer refuses an image whose tokens straddle a window cut, and a diagram problem
fits one window. Pass `job_config=` to use another job file. The renderer defaults to `qwen3_5_disable_thinking`,
Qwen3.5's chat format, which tinker-cookbook does not list for Flash-Next.

For Nemotron 3.5 Super VL, from its catalog files (8 training GPUs with EP8, 4 sampling GPUs with TP4):

```bash
CORTEX_TRAINING_ENABLE_MEDIA_INPUT=1 CORTEX_TRAINING_ENABLE_DEBUG_OPTIONS=1 \
  python -m recipes.rl_quickstart.geometry_grpo.train debug_image_tag=IMAGE_TAG \
  model=nvidia/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-BF16
```

Options are those of [Math GRPO](../README.md#options), plus:
- `n_train` and `n_test`: the number of training and test-split problems;
- `media_preprocessing`: where the training batch's diagrams are preprocessed, `server` (the default) or `client`.
  The `client` mode takes Qwen-VL's processor layout only.

A diagram is a few hundred image tokens, so the defaults take more groups per step than the video example: 8
problems with 8 samples each, up to 1,024 response tokens.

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

On a dev image of the media stack, 30 steps with an eval every 5 steps on 128 test problems:

| Model | Test accuracy, step 0 → 29 | Boxed answers, step 0 → 29 |
|---|---|---|
| Qwen3.8 Flash-Next (this example's job file) | 0.680 → 0.805 | 0.727 → 0.945 |
| Nemotron 3.5 Super VL (catalog files) | 0.227 → 0.281 | 0.320 → 0.359 |

Super VL boxes only about a third of its answers in 1,024 tokens with thinking off, so its accuracy is held down by
the format. A longer `max_tokens` is the first thing to try there.
