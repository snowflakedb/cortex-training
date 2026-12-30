# Train on a Harbor Hub dataset

`cortex-training train --harbor-hub-dataset ORG/NAME --config config.json` RL-trains a model on a dataset published on
[Harbor Hub](https://hub.harborframework.com). Hub runs each task's sandbox,
agent, and verifier; Cortex Training samples the agent's model calls and trains
on the rewards. The dataset is a flag and **every other setting is in one JSON
file**: to run an experiment, edit that file and run the commands below.
Nothing else needs changing.

## Rules

- **Only edit the config file.** Change one setting at a time against a run
  you already have, and say what's being tested in `--comment`.
- **Always `--check` before training.** It refuses a wrong setting by name
  and requests no GPUs.
- **A run holds GPUs until it exits.** Stop it with `kill <pid>`, never
  `kill -9`: SIGTERM cancels its Hub and Cortex jobs. Only cancel a job with
  `cortex-training cancel JOB_ID` if its run is gone and the job's comment is the
  user's.
- **Never print `HARBOR_API_KEY`** or a token. Never invent a Hub secret: give
  the user the `harbor hub secrets add` command the check printed.

## Checklist

```
- [ ] 1. Setup: profile with a PAT, HARBOR_API_KEY, the harbor-hub extra
- [ ] 2. --check passes; held-out size chosen
- [ ] 3. Base model screened (max_steps 0): pass@1 between ~0.1 and ~0.85
- [ ] 4. Training run started with --detach
- [ ] 5. Followed with train-report to the end
- [ ] 6. Results reported with their standard errors
```

### 1. Setup

Do Steps 1 to 3 of [SKILL.md](SKILL.md) first. Then confirm, without printing
values:

```bash
test -n "$HARBOR_API_KEY" && echo "Hub key set" || echo "HARBOR_API_KEY missing"
python -c "import arctic_platform.integrations.harbor.training" && echo installed || echo 'run: pip install "cortex-training[harbor-hub]"'
```

The profile must sign in with a programmatic access token (PAT), since a run
outlasts a browser sign-in; if `train` says it doesn't, the user runs
`cortex-training setup-pat`.

### 2. Check

Datasets are browsed at <https://hub.harborframework.com/datasets>; pass
`org/name`, optionally `@version`. Start from an empty config:

```bash
echo '{}' > config.json
cortex-training train --harbor-hub-dataset ORG/NAME --config config.json --check
```

About 15 seconds. The JSON it prints has the task count (`train_tasks`), where
rollouts bill (`hub`), the Cortex connection (`cortex`), and every setting
with the value the run would use (`config`). Choose the held-out size from the
task count, set it, and check again:

- 300 or more tasks: `"num_eval_tasks": 96`. With `eval_group_size` 2 that is
  192 attempts, about ±0.035 on pass@1.
- 100 to 299: a third of the tasks.
- Under 100: a quarter, with `"eval_group_size": 4`; changes under about 0.15
  are then noise.
- If the user names a separate eval dataset: `"eval_dataset": "ORG/OTHER"`.

Keep the held-out settings in every later config, so every run is evaluated
on the same tasks.

### 3. Screen the base model

Copy the config and set `"max_steps": 0`; the run then only evaluates.

```bash
cortex-training train --harbor-hub-dataset ORG/NAME --config base.json --run-dir ~/harbor-hub-runs/NAME-base --comment "USER harbor hub NAME base" --detach
cortex-training train-report ~/harbor-hub-runs/NAME-base
```

About 15 minutes, a third of it waiting for Cortex to place the job. It uses no
training GPUs. With 300 or more tasks, screen more of them, with
`"eval_group_size": 4`, and set `"screened_by"` to this run's directory when
training: only tasks solved sometimes, but not always, teach the model.

| Base pass@1 | Meaning | Next |
| :--- | :--- | :--- |
| below ~0.1 | Nearly every group scores all 0; nothing to learn from | Larger `model_name`, more `max_turns`, or an easier dataset |
| ~0.1 to ~0.85 | Learnable | Train |
| above ~0.85 | Nearly saturated | A harder dataset |

Before blaming the model, read the report's `failures` and a few
`trajectories/step_0/eval/*.json` with reward 0. Tasks that never run (a
sandbox that won't start) go in `"exclude_tasks"`.

### 4. Train

Start from the defaults, which are validated on `Qwen/Qwen3.5-4B` with LoRA:

```bash
cortex-training train --harbor-hub-dataset ORG/NAME --config config.json --comment "USER harbor hub NAME what-is-tested" --detach
```

It prints `run_dir` and `pid`. If the check says the job will wait for GPUs and
names a free type, set `"hardware"` to it. To continue a run that stopped,
repeat its command with `--resume --run-dir RUN_DIR`. To start a new stage from
a finished run, set `"start_from"` to its run directory; the check confirms the
checkpoint fits `model_name` and the LoRA settings.

### 5. Follow

Every few minutes:

```bash
cortex-training train-report RUN_DIR
```

JSON on stdout (`status`, `step`, `evals`, `failures`, `cortex_job`), a table
on stderr. The first step takes 5 to 10 minutes including placement. Healthy:
`train/graded` near 1, steady minutes per step, `train/solved` noisy but not
falling to 0. Act on:

- `status` is `exited` before the last step: read the end of `run.log` in the
  run directory. The run cancels its Cortex job when it exits. Once the cause
  is fixed, `--resume` continues it.
- `train/solved` falls to 0 with rollouts at `max_turns`: the policy
  collapsed. Stop the run and lower `learning_rate`.
- `every group's rewards were equal` in `run.log` on most steps: the tasks
  are too easy or too hard for the model now.
- `AgentTimeoutError` among the failures: raise `agent_timeout_multiplier`.
- `NonZeroAgentExitCodeError` with `claude-code`: it ran out of turns, which
  leaves the rollout ungraded. Raise `max_turns`.

### 6. Report

Tell the user the dataset, model and `changed_settings`; pass@1 at each eval
with its `standard_error`, and the `change` from the first eval with its
`change_standard_error`, which is measured task by task. **A change under twice its standard error is noise.**
Compare within a run, or two runs with `train-report RUN --compare OTHER`: base
pass@1 on the same tasks has differed by 0.1 between runs. pass@1 rising with `pass_at_k` flat means the model got
consistent on tasks it could already solve. Give the last checkpoint and the
run directory, so a later run can `"start_from"` it.

## Tuning notes

Measured on `Qwen/Qwen3.5-4B`, LoRA rank 32; check anything else on a short
run.

- `learning_rate` 5e-5 raised held-out pass@1 on reasoning-gym-easy from 0.43
  to 0.64 in five steps and 0.69 by step 20, averaged over two runs. On longer terminal
  tasks, 1e-5 to 4e-5 left reward flat, 1e-4 rose for ten steps then
  collapsed, and 3.4e-4 fell within two steps. Full weights need a much
  lower rate: at 1e-4, two steps took `Qwen/Qwen3.6-35B-A3B` from solving 88%
  of 16 held-out attempts to none; at 5e-6, the default for them, it held. `--check` prints
  `lora_rank`; `0` means full weights.
- `"enable_thinking": false` halves rollout time on short tasks.
- A step waits for its slowest rollout; `groups_per_batch` × `group_size` up
  to `max_concurrent_rollouts` (64) runs in one wave.
