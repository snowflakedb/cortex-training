# Run GRPO from TRL

[TRL](https://github.com/huggingface/trl) can run GRPO against Cortex
Training. TRL's `AsyncGRPOTrainer` drives the loop from your machine while
Cortex runs training and sampling as separate sub-jobs, so the driver needs
no local GPU.

The example below trains Qwen3-1.7B on GSM8K. It lives in the Arctic Platform
repository rather than under `recipes/` here, and TRL's entry point drives it
rather than this client's.

## Prerequisites

A Cortex account with capacity for 8 GPUs: 4 for training and 4 for sampling.
Follow [connection setup](../../../docs/getting-started/setup.md), or run
`cortex-training login` to set up a Snowflake connection profile, then confirm
capacity:

```bash
cortex-training login
cortex-training capacity
```

The driver machine needs no GPU. GSM8K is loaded from Hugging Face
(`openai/gsm8k`, config `main`) at launch.

## Install

```bash
git clone https://github.com/huggingface/trl
git -C trl checkout 3b24f2fcd85102893a9175483da2636eb49c1a22

git clone https://github.com/Snowflake-AI-Research/Arctic-Platform
cd Arctic-Platform

pip install -q uv
uv pip install -e '.[cortex]'
uv pip install -e ../trl
uv pip install math-verify datasets
```

`math-verify` is what TRL's `accuracy_reward` imports. The Cortex extra pulls
the SnowAPI client. It does not pull DeepSpeed or vLLM; those run inside the
Cortex sub-jobs.

## Configure

The Arctic Platform launcher reads its connection only from `ARCTIC_CORTEX_*`
environment variables, so `cortex-training login` alone is not enough.

Start each launcher command below with `python -m cortex_training.env --`. It
runs the command with `ARCTIC_CORTEX_HOST`, `ARCTIC_CORTEX_DATABASE`,
`ARCTIC_CORTEX_SCHEMA` and `ARCTIC_CORTEX_PAT` set from the profile
`cortex-training login` saved (add `connection=NAME` before `--` for another).
The token is only in that command's environment: it's never printed or left in
your shell. Run it where cortex-training is installed; it works from any folder.

<!-- Arctic-Platform#618 row 3a widens this sentence to every profile. -->
This works for profiles that sign in with a programmatic access token (PAT), as
profiles `cortex-training login` creates do.

**CI, with no profile:** set `ARCTIC_CORTEX_HOST`, `ARCTIC_CORTEX_DATABASE`,
`ARCTIC_CORTEX_SCHEMA` and `ARCTIC_CORTEX_PAT` from your CI secrets, and run
the launcher commands without the prefix.

## Run

From `Arctic-Platform/recipes/rl/trl/gsm8k_cortex`:

```bash
python -m cortex_training.env -- bash run_qwen3_1.7b_gsm8k_grpo_cortex.sh
```

That is the 250-step recipe: Qwen3-1.7B, 8 samples per prompt, sequence length
1024, completion length 256, 32 prompts per step, seed 42, and old log
probabilities from the trainer. Thinking and ZoRRo are off. Sampling and
training each use 4 GPUs. The reward is TRL's `accuracy_reward`.

Stop the driver with `kill -INT`, not `SIGTERM`. The client cancels its Cortex
job on the way out.

## Results

A 250-step run finishes in about 30 minutes. The reward below is the mean
training-batch `accuracy_reward` over the 20 steps ending at that step, not a
held-out pass@1.

| Step | Reward |
|---|---|
| 20 | 0.43 |
| 40 | 0.62 |
| 60 | 0.63 |
| 80 | 0.75 |
| 100 | 0.79 |
| 120 | 0.77 |
| 140 | 0.73 |
| 160 | 0.80 |
| 180 | 0.76 |
| 200 | 0.80 |
| 220 | 0.85 |
| 240 | 0.76 |
| 250 | 0.81 |
