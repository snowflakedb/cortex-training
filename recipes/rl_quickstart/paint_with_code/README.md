# Paint with code (GRPO)

<!-- DRAFT (call 1): items marked TODO are checked against the published source before submission. -->

## What it does

The policy writes a p5.js + p5.brush sketch that paints a watercolour flower. The sketch is rendered in headless
chromium and scored; the model only ever sees text (images exist on the reward side only). Each rollout batch is 8
prompts x 8 samples, trained with the `grpo` loss on the shared RL job layout (see
[`recipes/README.md`](../../README.md), "How an example builds its job").

Reward per sample:

- **Gates** (reward 0): no `javascript` fence, no `setup`/`draw`, over 24,000 characters, a banned token, a
  `data:image/` URI, not WEBGL, `text(`, a bare p5 shape call, an unknown `brush.*` method, no `brush.circle` /
  `brush.endShape`, or a blank render (under 0.5% of pixels more than 30 (L1) from the mean corner colour).
- Otherwise `0.05 + 0.05*length + 0.30*sigmoid(mu/4) + 0.60*wins`, where `length` is 0 below 150 or above 6000
  estimated tokens (characters / 4), 1 from 3000 to 6000, linear from 150 to 3000; `mu` is the aesthetic probe
  (HPSv3); `wins` is the pairwise judge's win rate against 4 references (2 "love", 2 "okay"), each judged in both
  orders.
- An infrastructure failure (renderer, probe or judge down) gives no reward: the sample is dropped and its group's
  advantage mean and std are taken over the kept samples only.

**The first live run has no pairwise judge**: it uses the gates, the length score and HPSv3 on CPU, so the judge's
0.60 weight scores 0 and rewards top out at 0.40. The judge and the probe are pluggable
(`PaintTask(probe=, judge=, references=)`).

## Default model, dataset and hardware

- Model: `thinkingmachines/Inkling-2-Small-MXFP8`, LoRA, from the catalog's `standard` layouts (training 32 x H200,
  sampling 8 x H200). Prompts are built with Inkling's own tokenizer chat template (there is no tinker renderer for
  Inkling), with thinking off (`reasoning_effort=none`).
- Prompts: one species x 8 palettes from the published template, shuffled with `Random(7)`: 224 train, 8 eval.
- References: `FineEnvs/watercolour-reference-pool` (CC-BY-4.0), loaded at run time, not vendored; rows whose
  `reference_photo_licence` is `cc-by-sa` are dropped (167 of 178 rows remain: 73 love, 94 okay).
- Renderer: node + `puppeteer-core@23.11.1`, `p5@2.3.2`, `p5.brush@2.2.1`, chromium with SwiftShader WebGL, 700x700
  viewport, 600x600 canvas, seeded `Math.random`, no network for the sketch. TODO: fetched at setup vs vendored.

## Run

```bash
python -m recipes.rl_quickstart.paint_with_code.train
```

Environment for the renderer: `PAINT_RENDER_HOME` (a folder whose `node_modules` holds the three packages),
`PAINT_RENDER_CHROMIUM` (else `PUPPETEER_EXECUTABLE_PATH`, `CHROMIUM_PATH`, then `chromium` on `PATH`). The probe
reads its CPU thread count from `PAINT_PROBE_THREADS`. To time the probe:

```bash
python -m recipes.rl_quickstart.paint_with_code.bench_probe n=8
```

## Options

| Argument | Default | Meaning |
|---|---|---|
| `problems_per_batch=` | 8 | prompts per rollout batch |
| `group_size=` | 8 | samples per prompt |
| `max_steps=` | 100 | rollout batches |
| `max_tokens=` | 8192 | sampling budget per sample |
| `reasoning_effort=` | `none` | Inkling chat-template thinking effort |

The shared job arguments (`model=`, `context=`, `hardware=`, `lora=`, `job_config=`, `lr=`) are in
[`recipes/README.md`](../../README.md).

## Expected results and metrics

`reward/mean` over kept samples, `rollouts/dropped` (infrastructure drops), and `env/all/length`, `env/all/mu`,
`env/all/painted_fraction`. The published curve (with a judge) is not directly comparable to a judge-less run.

## Checkpoint and evaluation

The run saves a checkpoint at the end and prints the `recipes.inference` command to sample from it.

## Troubleshooting

- `rollouts/dropped` equals `rollouts/total`: the renderer reports `unavailable` (chromium, node or the packages
  missing) or the probe failed to load.

## Provenance

Ported from Modal's `paint_flowers` example
([modal-labs/modal-examples](https://github.com/modal-labs/modal-examples), `06_gpu_and_ml/paint_flowers/`).
TODO: licence as stated by the modal-examples repo.
