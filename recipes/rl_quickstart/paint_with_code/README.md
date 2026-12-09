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

**The first live run has no pairwise judge.** It uses the gates, the length score and HPSv3 on CPU, so the judge's
0.60 weight scores 0 and rewards top out at 0.40. The probe and the judge are pluggable:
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

The shared job arguments (`model=`, `context=`, `hardware=`, `lora=`, `job_config=`, `lr=`) are described in
[`recipes/README.md`](../../README.md).

## Expected results and metrics

Logged per step: `reward/mean` and `reward/std` over kept samples, `rollouts/dropped` (infrastructure drops),
`rollouts/trained`, and `env/all/length`, `env/all/mu`, `env/all/probe` and `env/all/paint`. Modal publishes only a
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
