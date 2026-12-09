# Paint with code (GRPO)

## What it does

The policy writes a p5.js 2.x + p5.brush sketch that paints a watercolour flower. The sketch is rendered in headless
chromium and scored; the model only ever sees text (images exist on the reward side only). Each rollout batch is 8
prompts x 8 samples, trained with the `grpo` loss on a LoRA job built from the catalog (see
[`recipes/README.md`](../../README.md), "How an example builds its job").

Reward per sample, as published:

- **0** when there is no valid sketch (no `javascript` fence, no `setup`/`draw`, over 24,000 characters, a banned
  token such as `fetch`, `eval` or `document.`, or a `data:image/` URI), when the sketch errors without a canvas, or
  when a gate fails: not WEBGL, `text(`, a bare p5 shape call, an unknown `brush.*` method, no `brush.circle` or
  `brush.endShape`, or a blank render (under 0.5% of pixels more than 30 from the corner-average colour).
- Otherwise `0.05 + 0.05*length + 0.30*sigmoid(mu/4) + 0.60*wins`. `length` is 0 below 150 or above 6000 estimated
  tokens (characters / 4), 1 from 3000 to 6000, and linear from 150 to 3000. `mu` is the HPSv3 aesthetic score with
  the prompt "a loose watercolour flower". `wins` is a pairwise judge's win rate against 4 references (2 "love",
  2 "okay"), each judged in both orders; a reference missing either vote is left out.
- An infrastructure failure (renderer, probe or judge down) gives no reward: the sample is dropped, and its group's
  advantages use the mean and sample standard deviation of the kept samples only.

**By default there is no pairwise judge**, as in the first live run. It uses the gates, the length score and HPSv3
on CPU, so the judge's 0.60 weight scores 0 and rewards top out at 0.40. `judge=cortex` turns on a judge on Snowflake
Cortex (see [Cortex pairwise judge](#cortex-pairwise-judge)). The probe and the judge are pluggable:
`PaintTask(renderer=, probe=, judge=, references=)`, with `references.ReferencePool` for the reference pool.

## Default model, dataset and hardware

- Model: `thinkingmachines/Inkling-2-Small-MXFP8`, LoRA, from the catalog's `standard` layouts: training on 32 H200,
  sampling on 8 H200. Prompts are built with Inkling's own tokenizer chat template (there is no tinker-cookbook
  renderer for Inkling), with thinking off (`reasoning_effort=none`).
- Prompts: one species x 8 palettes from the published template, shuffled with `Random(7)` and cycled: 224 train,
  8 eval.
- References (for a judge): [`FineEnvs/watercolour-reference-pool`](https://huggingface.co/datasets/FineEnvs/watercolour-reference-pool)
  (CC-BY-4.0), loaded at run time, not vendored. Rows whose `reference_photo_licence` is `cc-by-sa` are dropped,
  leaving 167 of 178 (73 love, 94 okay).
- Renderer: node and chromium, with `puppeteer-core@23.11.1`, `p5@2.3.2` and `p5.brush@2.2.1`. The packages are
  **fetched with npm at setup**, not vendored: `train` installs them into `$PAINT_RENDER_HOME` (default
  `~/.cache/cortex-training/paint-render`) unless `$PAINT_RENDER_HOME/node_modules` already holds all three. Each
  render is a node subprocess with a 180 s limit driving headless chromium with SwiftShader WebGL: 700x700 viewport,
  600x600 canvas, a seeded `Math.random`, the canvas polled with `toDataURL` until two reads match, and every network
  request from the page refused. Chromium comes from `PAINT_RENDER_CHROMIUM`, `PUPPETEER_EXECUTABLE_PATH`,
  `CHROMIUM_PATH`, then `chromium` on `PATH`; node from `PAINT_RENDER_NODE`, then `PATH`. Without a browser, every
  render reports `unavailable` and its sample is dropped.
- HPSv3 probe: `hpsv3==1.0.0` pins `transformers==4.45.2`, older than tinker-cookbook needs, so it cannot share the
  training environment. The probe runs in a **separate Python** given by `PAINT_PROBE_PYTHON`, which runs
  `probe_server.py` and talks JSON lines over stdin and stdout. Set it up once:

  ```bash
  python3.12 -m venv ~/hpsv3-venv
  ~/hpsv3-venv/bin/pip install hpsv3==1.0.0 matplotlib tensorboard  # hpsv3 needs the last two but does not declare them
  export PAINT_PROBE_PYTHON=~/hpsv3-venv/bin/python
  export PAINT_PROBE_THREADS=16  # torch CPU threads for the probe
  ```

  The first call downloads the published HPSv3 checkpoint. A batch's renders run in a thread pool and its images go
  to the probe in one call.

## Run

```bash
python -m recipes.rl_quickstart.paint_with_code.train
```

A 2-step smoke run:

```bash
python -m recipes.rl_quickstart.paint_with_code.train max_steps=2
```

To time the probe on CPU:

```bash
python -m recipes.rl_quickstart.paint_with_code.bench_probe n=8 threads=16
```

## Cortex pairwise judge

`judge.CortexPairwiseJudge` asks a vision model through the SQL function `AI_COMPLETE` which of two paintings of a
watercolour hibiscus is better, with both images inline in one call, in the named-argument form with fixed settings:

```sql
AI_COMPLETE(model => '<judge_model>',
            prompt => PROMPT('... {0} ... {1}', TO_FILE(TO_BINARY(<a>, 'BASE64'), 'image/png'),
                                                TO_FILE(TO_BINARY(<b>, 'BASE64'), 'image/png')),
            model_parameters => {'temperature': 0, 'max_tokens': 8}, show_details => TRUE)
```

Each image's PNG bytes are bound as base64 text (A first), never formatted into the SQL; no stage and no `PUT` are
needed. (`AI_COMPLETE` refuses images read from a stage with `TO_FILE(<stage>, <path>)`: "FILE external references are
not supported yet. The inline flag must be TRUE.") A PNG larger than `judge.MAX_IMAGE_BYTES` (320 KB) is downscaled
with Pillow until it fits, so both images stay well inside one statement and under the model's image limit (3.75 MB
for Claude models); an image that cannot be re-encoded drops the sample as an infrastructure failure.
`temperature` is always 0, `max_tokens` is `judge_max_tokens=` (8 by default; the answer is one letter), and
`show_details` returns the reply with its token usage, which the credit counter reads. The vote is the reply's first
word when it is `A` or `B` once markdown emphasis and punctuation are stripped (`A`, `A.`, `**A**`, `**B** is better`);
anything else (`I pick A`, `A or B`) is a missing vote. A failed call (connection, timeout or quota) drops the sample
as an infrastructure failure. The prompt (`judge.JUDGE_PROMPT`) was written for this recipe: Modal's judge prompt is
not published, so rewards are not comparable to Modal's curve.

```bash
python -m recipes.rl_quickstart.paint_with_code.train judge=cortex judge_connection=my_profile
```

What the caller must provide:

- **A warehouse.** `AI_COMPLETE` runs in a warehouse, so the connection profile must set one (`warehouse = ...`);
  the session's current warehouse is used.
- **Access to the model.** The role needs to use `AI_COMPLETE` and `judge_model` in the account's region.

No stage is needed. `judge_stage=@DB.SCHEMA.PAINT_JUDGE` is a fallback, off by default, for accounts where staged
`TO_FILE` images work: each image is then `PUT` (under a `paint-judge-<random>/` prefix, not removed) to that internal
stage, which must be created with `ENCRYPTION = (TYPE = 'SNOWFLAKE_SSE')`, and read back from it.

Before a job is submitted, `train` makes one tiny judge call (two generated 8x8 images) and stops with an error that
says what is missing if there is no warehouse, the model cannot be used, or the reply is not a readable `A` or `B`
(a reply cut short by `judge_max_tokens=` or a model that will not answer with one letter).

**What leaves the training job:** every render that passes the gates and the 4 references
drawn for it are sent, inside the SQL call, to the connection's Snowflake account and the Snowflake-hosted model.

Each step asks 512 votes (64 renders x 4 references x 2 orders), at most `judge_concurrency` at once. Per step it logs
`judge/calls`, `judge/votes` (calls that gave `A` or `B`), `judge/input_tokens` and `judge/output_tokens` from the
replies, and `judge/credits` when `judge_credits_per_million_tokens=` is set to the model's rate from Snowflake's
credit consumption table. **Cost estimate (not measured):** if an image costs on the order of 1,000 input tokens, a call
is about 2,000 tokens, so a step is about 1 million tokens and a 100-step run about 100 million tokens. Check the
logged tokens on a 2-step run before a full one.

## Options

| Argument | Default | Meaning |
|---|---|---|
| `problems_per_batch=` | 8 | Prompts per rollout batch |
| `group_size=` | 8 | Samples per prompt |
| `max_steps=` | 100 | Rollout batches; the 224 train prompts (28 batches) are cycled in order until there are this many |
| `max_tokens=` | 8192 | Sampling budget per sample |
| `temperature=` | 1.0 | Sampling temperature |
| `reasoning_effort=` | `none` | Inkling chat-template thinking effort |
| `probe_threads=` | none | CPU threads for HPSv3; none reads `PAINT_PROBE_THREADS` |
| `render_workers=` | 8 | Sketches rendered at once |
| `tokenizer=` | the model | Tokenizer to build prompts with |
| `judge=` | `none` | Pairwise judge: `none` (wins score 0) or `cortex` |
| `judge_model=` | `qwen3-vl-235b-a22b` | `AI_COMPLETE` model for the judge |
| `judge_connection=` | `connection` | Snowflake connection profile for the judge; none falls back to `connection`, then the default |
| `judge_stage=` | none | Fallback only: a `SNOWFLAKE_SSE` stage to `PUT` the images to; none sends them inline |
| `judge_concurrency=` | 16 | Judge calls at once |
| `judge_timeout_s=` | 120 | Time limit per statement, in seconds |
| `judge_max_tokens=` | 8 | `max_tokens` for each judge reply (temperature is always 0) |
| `judge_credits_per_million_tokens=` | none | The model's rate, to log `judge/credits` |

The shared job arguments (`model=`, `context=`, `hardware=`, `lora=`, `job_config=`, `lr=`) are described in
[`recipes/README.md`](../../README.md).

## Beyond the published recipe

Five options, all off by default, so the defaults reproduce the published port exactly. They address what a
first run without the judge showed.

| Argument | Default | What it does | Why |
|---|---|---|---|
| `prompt_set=` | `published` | `varied` builds prompts from 46 subjects (flowers, animals, still life, landscapes, buildings), each with a palette and a framing that fits the subject. It also swaps the system prompt for a subject-neutral one: the same p5.brush skeleton, methods and opacity and bleed guidance, without the published one-flower composition rules (five petals, stem and leaves), which made the model paint a flower even for a lighthouse. A seeded 20% of the subjects (two per category) appears only in the eval prompts | The published 224 prompts are 8 prompts repeated, and the policy painted the hibiscus template for unseen subjects |
| `eval_every=` | none | Every this many steps, samples one completion per eval prompt from the loop's sampler (no gradient), scores it with the training reward and logs `eval/reward_mean`, `eval/mu_mean` (kept samples), `eval/gate_pass` (all samples) and `eval/dropped`, and with a judge its counts as `eval/judge/` apart from the step's `judge/` | Nothing measured overfitting; with `prompt_set=varied` the eval subjects are held out |
| `probe_shaping=` | `sigmoid` | `group_rank` replaces `sigmoid(mu/4)` with the sample's rank among its group's kept mu values, scaled to [0, 1] (ties average; a group of one gets 0.5); the 0.30 weight stays | `sigmoid(mu/4)` is 0.89 at mu 8.5, so the reward stopped moving while HPSv3 still improved |
| `min_group_reward_std=` | 0.0 | Drops a group whose kept rewards have a sample std below this, like `remove_constant_reward_groups`, and logs `groups/dropped_low_std` | Most groups were near-ties (std 0.004-0.04), and dividing by that std turns noise into full-size advantages |
| `color_weight=` | 0.0 | Adds `color_weight * colour` to the reward: `colour` is the mean over the painted pixels (the ones `paint_fraction` counts) of `max(0, 1 - ΔE76/100)` to the palette word's reference colour, in CIE Lab, in [0, 1]. The reward's maximum becomes `1 + color_weight` | The reward had no term for following the brief's palette |

Subject adherence (is it a fox?) is out of scope for these options: HPSv3 scores image quality and the colour term
only the palette. The pairwise judge (`judge=cortex`) is the route for it.

A suggested varied run:

```bash
python -m recipes.rl_quickstart.paint_with_code.train prompt_set=varied eval_every=5 \
  probe_shaping=group_rank min_group_reward_std=0.01 color_weight=0.1
```

## Expected results and metrics

Logged per step: `reward/mean` and `reward/std` over kept samples, `rollouts/dropped` (infrastructure drops),
`rollouts/trained`, and `env/all/length`, `env/all/mu`, `env/all/probe` and `env/all/paint`; with `judge=cortex`,
also `env/all/wins` and the `judge/` counts above. Modal publishes only a
reward curve made with a judge, so a run without one is not directly comparable to it.

## Checkpoint and evaluation

The run saves a checkpoint at the end and prints the `recipes.inference` command to sample from it.

## Troubleshooting

- `rollouts/dropped` equals `rollouts/total`: every render reports `unavailable` (chromium, node or the packages
  missing), or the probe server failed to start. Check `PAINT_PROBE_PYTHON` and the logged probe warning.
- Every reward is 0: the completions have no valid sketch. Check that the model answers in a `javascript` fence.

## Provenance

Ported from Modal's `paint_flowers` example
([modal-labs/modal-examples](https://github.com/modal-labs/modal-examples), `06_gpu_and_ml/paint_flowers/`,
`paint_flowers.py` and `helpers/__init__.py`), released under the MIT License by the modal-examples repository. Its
prompts, system prompt, extraction rules, gates, length score, reward composition, renderer page and infrastructure
drop rule are kept as published. The base model (Qwen3.5-4B there), the trainer (Cortex Training GRPO here) and the
sandboxing (a local subprocess here) differ.
