# Post-train on a Harbor Hub dataset

Go straight from a dataset on [Harbor Hub](https://hub.harborframework.com) to
a post-trained model. Hub runs your agent in each task's sandbox and grades
every rollout with the task's own verifier, as `harbor run` would. Cortex
Training samples the agent's model calls and trains the model on the rewards.
You pick the dataset; every other setting is in one JSON file.

## Run

```bash
pip install "cortex-training[harbor-hub]"
cortex-training login                  # a profile that signs in with a PAT
export HARBOR_API_KEY=...              # https://hub.harborframework.com

echo '{"num_eval_tasks": 96, "max_turns": 4, "groups_per_batch": 6, "max_steps": 20, "training_gpus": 2, "sampling_gpus": 4}' > config.json
cortex-training train --harbor-hub-dataset reasoning-gym/reasoning-gym-easy --config config.json --check
cortex-training train --harbor-hub-dataset reasoning-gym/reasoning-gym-easy --config config.json --detach
cortex-training train-report ~/harbor-hub-runs/RUN
```

`--check` takes about 15 seconds and requests no GPUs. It refuses an unknown or
invalid setting by name; checks that Hub accepts your key, organization, agent,
and every task; names any secret a task needs that Hub doesn't have, with the
command that adds it; and checks the Cortex connection. `--detach` checks the
same things, then trains in the background and prints the run directory. `train-report` shows the run's progress and its
held-out pass rate with standard errors. `ct` is the same command as
`cortex-training`.

## Results

This config trains `Qwen/Qwen3.5-4B` (thinking off) with a rank-32 LoRA
adapter, the `pi` agent with up to 4 turns, 6 tasks × 8 rollouts per step at
learning rate 5e-5. `reasoning-gym/reasoning-gym-easy` holds 288 puzzles from
96 families; 96 tasks are held out and attempted twice at each evaluation.

| Held-out, average of two runs | Base model | Step 5 | Step 10 | Step 15 | Step 20 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| Fully solved, pass@1 | 43% | 64% | 63% | 68% | **69%** |
| Mean reward | 0.45 | 0.67 | 0.66 | 0.70 | 0.72 |

The two runs went from 49% to 73% and from 37% to 66%. Each pass@1 of one run
has a standard error of about 3.5 points. A step took about three minutes,
nearly all of it rollouts on Hub, and a run about two hours.

## Settings

The config file takes any of these; `--check` prints all of them with the
values a run will use.

| Setting | Default | |
| :--- | :--- | :--- |
| `num_eval_tasks` / `eval_dataset` | `0` / none | Tasks of each dataset held out for evaluation, or another dataset to evaluate on |
| `exclude_tasks` | `[]` | Tasks left out of training and evaluation, by `org/name` or `name` |
| `screened_by` | none | A run directory: train only on the tasks its last evaluation solved sometimes, but not always |
| `model_name` | `Qwen/Qwen3.5-4B` | Any model the [catalog](../../model-catalog/README.md) trains, or with `max_steps` 0, serves |
| `imitate` | none | A run directory: train on its solved rollouts before RL |
| `start_from` | none | A run directory (its last checkpoint) or `{"job": ..., "checkpoint": ...}`; the optimizer starts fresh |
| `lora_rank` / `lora_target_modules` | catalog | `0` trains the full weights, as do models the catalog has no adapter for |
| `learning_rate` | `5e-5` | `5e-6` for full weights |
| `groups_per_batch` × `group_size` | `8` × `8` | Rollouts per step |
| `max_steps` | `50` | `0` only evaluates |
| `harbor_agent` / `max_turns` | `pi` / `10` | The Hub agent and its turn limit; agents without one, such as `codex`, run until they finish or time out |
| `harbor_organization` | your workspace | Hub organization the rollouts bill to |
| `agent_timeout_multiplier` | `2.0` | Scales each task's agent timeout |
| `enable_thinking` | `false` | |
| `max_tokens` / `max_seq_len` | `4096` / catalog | Tokens per model call / per rollout |
| `hardware` | `h200` | GPU type, such as `b300`; `--check` says which are free. A model can have an adapter in the catalog on one type and only full weights on another |
| `training_gpus` / `sampling_gpus` | catalog | |
| `idle_timeout_minutes` | `120` | How long Cortex keeps the job without a call, such as while Hub queues rollouts |
| `eval_every` / `eval_group_size` | `5` / `2` | The held-out tasks don't depend on `seed` |
| `save_every` | `5` | The last step always saves |
| `seed` | `0` | Order of the training tasks |
| `wandb_project` / `wandb_name` | none | |
| `max_concurrent_rollouts` | `64` | Hub's relay refuses calls beyond about 130 |

The Cortex job comes from the [model catalog](../../model-catalog/README.md):
GPUs, how the model is split across them, context length, and adapter. Settings
in the file change only their part of it.

## Resume

To continue a run that stopped, repeat its command with `--resume` and its
`--run-dir`. It loads the last checkpoint with its optimizer state and goes on
with the next step. Raise `max_steps` to train a finished run for longer.

## Screen, then train

`"max_steps": 0` only evaluates, and uses no training GPUs. Evaluate the base
model on most of the dataset, or on a sample of several
(`--harbor-hub-dataset org/a,org/b`), then train on the tasks it solves some of
the time by setting `"screened_by"` to that run's directory. `"imitate"` starts
training from another run's solved rollouts, such as a stronger model's.
`train-report RUN --compare OTHER` compares two runs task by task.

## Chain stages

Each saved checkpoint is a line of `checkpoints.jsonl` in the run directory.
Set `"start_from"` to a run directory to start a new run, with other settings or
another dataset, from its last checkpoint and a fresh optimizer. `--check` confirms the
checkpoint exists and was trained with the same `model_name`, `lora_rank`, and
`lora_target_modules`.

## With a coding agent

`cortex-training skills install` gives agents such as Claude Code a guide to
these commands: check, screen the base model, train, follow the run, and report
results with their standard errors. The agent only edits the config file.

## Stop

Ctrl-C, `kill PID`, or the end of training cancels the run's Hub and Cortex
jobs. A run killed with `kill -9` can't; cancel its job with
`cortex-training cancel JOB_ID`, using the job `train-report` names, or Cortex
reclaims it after `idle_timeout_minutes` (120) without a call.

The loop and how rollouts are trained are documented in Arctic Platform's
[Harbor Hub recipe](https://github.com/Snowflake-AI-Research/Arctic-Platform/tree/main/recipes/rl/harbor_hub).
