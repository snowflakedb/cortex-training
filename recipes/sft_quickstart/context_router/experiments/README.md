# Context router experiments

The scripts behind [`../results/REPORT.md`](../results/REPORT.md). Run them from the repository root.
They read paths and the connection profile from environment variables.

| Script | What it does |
|---|---|
| `prep_rows.py` | Keep router rows whose prompt fits 32,768 tokens under every sweep tokenizer, optionally shuffle, and print label and decision-type counts plus steps per epoch |
| `sweep.py` | Launch per model an optional untrained baseline plus full-parameter and LoRA SFT, all detached, with one log each and a `manifest.json` |
| `evaluate.py` | Generate on a test set from finished runs or untrained models, then append metrics to `scores-<tag>.jsonl` |
| `score_by_type.py` | Overall metrics plus accuracy per decision type (switch kind, hard or ordinary continuation) for TACO rows |

```bash
# 1. Router rows from TACO packets (see ../README.md), then filter and shuffle
python -m recipes.sft_quickstart.context_router.experiments.prep_rows rows.jsonl train.jsonl --shuffle

# 2. Sweep: untrained baselines + full + LoRA for the four models
CR_TRAIN=train.jsonl CR_TEST=test.jsonl CR_RUNS=runs/sweep CR_CONNECTION=PROFILE \
  python -m recipes.sft_quickstart.context_router.experiments.sweep

# 3. Score finished runs on a test set, one at a time
CR_RUNS=runs/sweep CR_TEST=bench.jsonl CR_TAG=taco CR_WAIT=1 CR_CONNECTION=PROFILE \
  python -m recipes.sft_quickstart.context_router.experiments.evaluate qwen3.5-9b-lora qwen3.5-9b-base

# 4. Break down by decision type
python -m recipes.sft_quickstart.context_router.experiments.score_by_type bench.jsonl \
  runs/sweep/qwen3.5-9b-lora/completions_taco.jsonl
```

Notes from the runs in the report:

- LoRA runs use attention-only targets for every model (`sweep.ATTN`), so the 30B mixture-of-experts model is comparable; evaluation serves them with the same targets.
- On a pool without a reservation, jobs can queue past the client's default 1800 s; every command here passes `poll_timeout=7200`. If a client still dies, list your jobs and cancel the ones it left behind.
- Launch from a shell that may close only with every stream redirected, as `sweep.py` and `evaluate.py` do; otherwise the clients die with the shell.
