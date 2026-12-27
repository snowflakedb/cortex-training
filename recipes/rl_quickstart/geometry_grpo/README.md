# Geometry3K diagram GRPO (experimental)

Train a vision-language model with grouped policy optimization on [Geometry3K](https://huggingface.co/datasets/hiyouga/geometry3k)
diagram problems, on the shared loop in [`runner.py`](../runner.py). Each problem is one diagram (a PNG) and a
question about it. The model is asked to reason step by step and put its final answer in `\boxed{}`. The reward is 1
when that answer is numerically the reference, and 0 otherwise. `task.py` loads the problems, builds the prompts and
scores the answers. It is the task veRL's and NeMo-RL's vision GRPO examples use.

It sends image prompts, which the server serves only on jobs that have media turned on, on a serving image with
Arctic Platform's media support for these models. The deployed image does not have that support yet, so the example
runs its Qwen3.6-35B-A3B and Qwen3.8-27B jobs on `release_20261211_103616_632bd207193` (`EXAMPLE_IMAGE_TAG` in
`train.py`) as a per-job debug image, which the account must be allowed to use. Another model's jobs, Qwen4-35B-A3B's
among them, run on the image the service picks for that model. Pass `debug_image_tag=` to use another image.

## Run

```bash
python -m recipes.rl_quickstart.geometry_grpo.train
```

The task builds its prompts with the model's Hugging Face processor, which needs torchvision. Qwen4-35B-A3B's
processor also needs xgrammar:

```bash
uv pip install torchvision xgrammar
```

The default is Qwen3.6-35B-A3B with LoRA. Pass `model=Qwen/Qwen3.8-27B` for the dense model, and `lora=false` for a
full-weight run. Qwen4-35B-A3B has full-weight jobs only: pass `model=Qwen/Qwen4-35B-A3B lora=false`. The job is
built as Math GRPO's is, from the model catalog and
[`rl/overrides.json`](../overrides.json) (see [How a recipe builds its job](../../README.md#how-a-recipe-builds-its-job)),
plus this example's [`overrides.json`](overrides.json). On H200, the catalog's standard layouts are:

| Model and mode | Training GPUs | Sampling GPUs |
|---|---|---|
| Qwen3.6-35B-A3B, LoRA | 8, EP4 | 8, TP1 |
| Qwen3.6-35B-A3B, full-weight | 8, EP8 and SP4 | 8, TP1 |
| Qwen3.8-27B, LoRA | 8, SP8 | 8, TP1 |
| Qwen3.8-27B, full-weight | 16, SP8 | 8, TP1 |
| Qwen4-35B-A3B, full-weight | 8, EP8 | 8, TP1 |

- This example's `overrides.json` packs up to 32768 tokens per micro-batch (`mb_spec.max_tokens_per_mb`) instead of
  10240. Under sequence parallelism, the trainer refuses an image whose tokens straddle a cut between ranks'
  windows (`max_tokens_per_mb / sp_size`), and with 10240 a long rollout or high-resolution image can leave no cut
  that a diagram doesn't straddle.
- Rollout and evaluation `/generate` batches with more than 256 media items are split automatically across concurrent
  requests (`generate_results` in `recipes/utils.py`) so large rollout batches do not hit the 256-item `/generate`
  cap. Each `/forward-backward` call is still subject to the server's per-batch training media caps (4,194,304 patches
  and 1,024 media items; see [REST API section 10](../../../docs/reference/rest-api.md#103-arctictraining-extensions)).
- `hardware=b300` takes the catalog's B300 files, which have no Qwen3.6-35B-A3B LoRA job.
- Pass `job_config=` to use a job file as is, without the catalog or either overrides file.
- The renderer defaults to `qwen3_5_disable_thinking`, Qwen3.5's chat format without thinking, and to
  `qwen4_disable_thinking` for Qwen4-35B-A3B. tinker-cookbook's default renderers for these models think, and 1,024
  response tokens can't hold that.
- LoRA leaves the vision tower frozen: the adapters target the language model's projections. A full-weight run
  trains the vision tower too.

Options are those of [Math GRPO](../README.md#options), plus:
- `n_train` and `n_test`: the number of training and test-split problems;
- `media_preprocessing`: where the training batch's diagrams are preprocessed, `server` (the default) or `client`.
  The `client` mode takes Qwen-VL's processor layout only.

A diagram is a few hundred image tokens, so a step can take many groups: the defaults are 8 problems with 8 samples
each, up to 1,024 response tokens.

## Inkling 2 Small (experimental)

```bash
python -m recipes.rl_quickstart.geometry_grpo.train model=thinkingmachines/Inkling-2-Small-MXFP8 \
    debug_image_tag=<image with Inkling 2 image support>
```

- `debug_image_tag=` is required: the example's `EXAMPLE_IMAGE_TAG` was chosen for the Qwen models, and its server
  refuses Inkling 2 image chunks, so an Inkling 2 run on it, or with no tag (`debug_image_tag=None`), is refused
  before any job is created.

- The catalog has Inkling 2 Small on H200 only (standard and long context), so keep `hardware=h200`. LoRA is the
  default; `lora=false` runs full-weight (below).
- The prompt is Inkling's chat template at thinking effort level 0 (`reasoning_effort="none"`): a system effort
  line, the diagram in its own user message as a PNG image chunk of one `<|unused_200054|>` per 40x40 tile, then
  the question.
- Sampling stops on tinker-cookbook's `tml_v0` stop token (200006) when the installed cookbook maps the model, and
  on the model's eos (also 200006) when it does not.
- Server preprocessing only: `media_preprocessing=client` is refused.
- `tests/test_geometry_grpo.py::test_an_inkling_prompt_is_its_template_with_the_diagram_as_one_image_chunk` also runs
  on the real tokenizer when `INKLING_TOKENIZER_PATH` names a directory with its files (`tokenizer.json`,
  `chat_template.jinja`), and that variant skips otherwise. The other Inkling tests use a tiny tokenizer on the
  vendored chat template.
- Untested: no training run on Inkling 2 Small has been made with this example, so there are no results for it,
  and no image tag for it is given here.

### Full-weight (untested on GPUs)

```bash
python -m recipes.rl_quickstart.geometry_grpo.train model=thinkingmachines/Inkling-2-Small-MXFP8 lora=false \
    debug_image_tag=<image with Inkling 2 image support>
# 262,144-token context: add context=long
```

- The job takes the catalog's `h200-training-full.json` (32 H200s, EP32; SP8 and batch 4 for `standard`, SP16 and
  batch 2 for `long`) and `h200-inference-full.json` (8 H200s, TP8). Neither has had a live run (`null` in
  `model.json`), and no full-weight run of this example has been made.
- The learning rate is 3e-6, from `rl_quickstart/overrides-full.json`, as for every full-weight GRPO job built
  from the catalog (the file's 2e-5 is an SFT rate); `lr=` on the command line still wins.
- Weights sync to the sampler as `hf`: Inkling's training adapter has no direct vLLM export.
  `weight_sync_format=vllm` with `lora=false` is refused before any job is created.
- The optimizer is offloaded to CPU: each 8-GPU training node needs about 1.2 TB of host RAM for it (and about
  60 GB more on `long` for offloaded activations). See the Inkling 2 Small note in
  [model compatibility](../../../docs/reference/model-compatibility.md#model-notes) for the per-GPU arithmetic.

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

On qa6, on dev images with that media support, each model and mode with the job this example builds on H200 (the
Qwen3.6-35B-A3B LoRA runs packed 10240 tokens per micro-batch, before this example's `overrides.json`), 10 steps
with an eval at steps 0, 5 and 9 on 128 test problems:

| Model | Mode | Test accuracy (steps 0, 5, 9) |
|---|---|---|
| Qwen3.8-27B | LoRA | 0.547, 0.664, 0.703 |
| Qwen3.8-27B | full-weight | 0.523, 0.664, 0.750 |
| Qwen3.6-35B-A3B | LoRA | 0.672, 0.656, 0.719 |
| Qwen3.6-35B-A3B | full-weight | 0.672, 0.789, 0.852 |

On qa6, on `release_20261210_115329_df2c5ddb9c4` (the example's previous image), LoRA, 5 steps with an eval at steps 0 and 4
on 64 test problems:

| Model | Job | Test accuracy (steps 0, 4) |
|---|---|---|
| Qwen3.8-27B | the example's defaults | 0.625, 0.719 |
| Qwen3.6-35B-A3B | the example's defaults, 10240 tokens per micro-batch | 0.719, 0.719 |
| Qwen3.6-35B-A3B | the example's defaults with its `overrides.json` (32768 tokens per micro-batch) | 0.766, 0.766 |

On qa6, on `EXAMPLE_IMAGE_TAG`, with `hardware=b300` (FlashAttention 4), full-weight, 10 steps with an eval at steps
0, 5 and 9 on 128 test problems:

| Model | Training GPUs | Test accuracy (steps 0, 5, 9) |
|---|---|---|
| Qwen3.8-27B | 16, SP8 | 0.563, 0.789, 0.742 |
| Qwen3.6-35B-A3B | 8, EP8 and SP4 | 0.703, 0.734, 0.781 |

Qwen4-35B-A3B on a test deployment, on the image the service picks for it, from a clean install (`uv pip install -e .`,
tinker-cookbook nightly, `uv pip install torchvision xgrammar`), with `model=Qwen/Qwen4-35B-A3B lora=false` and the
example's other defaults, 10 steps with an eval at steps 0, 5 and 9 on 128 test problems:

| Hardware | Test accuracy (steps 0, 5, 9) |
|---|---|
| H200 | 0.727, 0.742, 0.758 |
| B300 | 0.734, 0.773, 0.773 |
