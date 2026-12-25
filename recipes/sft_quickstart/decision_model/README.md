# Decision-model SFT

Train a small model to make one decision at a time on your own data: it reads a
state and a question with a fixed list of options, and answers with the key of
one option. Routing a ticket, picking an agent's next action, a yes/no policy
check, or choosing a route are all this shape.

The example has four steps, each a module run with `python -m`:

1. `prepare.py` validates your JSONL and renders it as chat SFT rows.
2. `train.py` trains on the answer key and the end-of-turn token only. With
   `soft_loss=`, it can also train toward a teacher's option probabilities.
3. `score.py` scores a checkpoint on held-out rows by restricted-option
   log-probabilities, and compares two runs with a paired bootstrap.
4. `compat_import.py` is only for base models whose tokenizer is custom code
   (see [Troubleshooting](#troubleshooting)).

The loss math is in `losses.py`, the metrics in `metrics.py`, and the row
rendering in `task.py`. `data/example.jsonl` is a 20-row synthetic set to try the
commands on; it's too small to learn from.

## Defaults

| | |
|---|---|
| Model | `Qwen/Qwen3.5-4B`, full-parameter, standard context, H200 (from the [model catalog](../../../model-catalog/README.md)) |
| Learning rate, batch | From the catalog file (2e-5 and 8 for this model), cosine schedule with 3% warmup |
| Steps | One epoch of your rows (`epochs=1`) |
| Loss | Token-mean negative log-likelihood of the answer key and the end-of-turn token |

## Data format

One JSON object per line:

```json
{"id": "a03", "group": "session-2",
 "state": "User said: \"Delete the staging table.\" Two tables match.",
 "question": "What should the assistant do next?",
 "options": [{"key": "run_tool", "text": "Drop the first table"},
             {"key": "ask_user", "text": "Ask which table to drop"},
             {"key": "refuse", "text": "Decline"}],
 "answer": "ask_user",
 "teacher_probs": {"run_tool": 0.05, "ask_user": 0.9, "refuse": 0.05}}
```

| Field | Required | Meaning |
|---|---|---|
| `question` | yes | The decision to make |
| `options` | yes | At least 2. Either all strings (`["Billing", "Sales"]`), keyed by `key_style=`, or all `{"key", "text"}` objects, which keep their keys |
| `answer` | yes | The correct option: its `key` for keyed options, its text for string options |
| `state` | no | The context the decision is made in |
| `id` | no | A unique row id (default: the line number). `score.py` pairs runs by it |
| `group` | no | Rows that are near-duplicates of each other (the same session, ticket thread, or template seed). The train/val split and the bootstrap keep each group together |
| `teacher_probs` | no | A teacher's probability for each option, named like `answer`. Only `soft_loss=` reads it |

`prepare.py` checks every row before it writes anything, and stops at the first
problem with the row's id: a missing question, fewer than 2 options, duplicate
options or keys, an answer that isn't an option, a key with whitespace breaks,
or bad `teacher_probs`.

It prints a summary with the row and group counts per split, the duplicates
dropped, the gold-position counts, and each split's label shares.

Each output row keeps `messages` (system prompt, the user turn, and the answer
key as the assistant turn), plus `id`, `group`, `keys`, `gold`, `label` (the answer
as the input names it), and `teacher_probs` on the final keys. The user turn looks like this:

```text
State:
User said: "Delete the staging table." Two tables match.

Question:
What should the assistant do next?

Options:
- run_tool: Drop the first table
- ask_user: Ask which table to drop
- refuse: Decline

Answer with one option key.
```

## Quickstart

```bash
# 1. Validate and render; hold out 20% of groups for validation.
python -m recipes.sft_quickstart.decision_model.prepare \
  input=recipes/sft_quickstart/decision_model/data/example.jsonl out_dir=data/decisions \
  val_fraction=0.2 shuffle_options=true balance_gold=true

# 2. Train.
python -m recipes.sft_quickstart.decision_model.train \
  dataset=data/decisions/train.jsonl max_seq_len=8192 connection=PROFILE

# 3. Score the checkpoint train.py printed, on the held-out rows.
python -m recipes.sft_quickstart.decision_model.score \
  model=Qwen/Qwen3.5-4B context=standard hardware=h200 lora=false \
  source_job_id=TRAINING_JOB_ID checkpoint_id=CHECKPOINT_ID \
  rows=data/decisions/val.jsonl out=runs/new/preds.jsonl connection=PROFILE

# Compare with an earlier run scored on the same rows (no endpoint needed).
python -m recipes.sft_quickstart.decision_model.score \
  preds=runs/new/preds.jsonl baseline=runs/old/preds.jsonl
```

For a separate test file, run `prepare.py` on it with `val_fraction=1`: every
row goes to `val.jsonl`. Use the same `key_style` and system prompt as for
training.

## Options

### `prepare.py`

| Argument | Default | Meaning |
|---|---|---|
| `input=`, `out_dir=` | required | The decision JSONL, and where to write `train.jsonl` and `val.jsonl` |
| `key_style=` | `letters` | Keys for string options: `letters` (A, B, ...), `numbers` (1, 2, ...), or `text` (the option text is the key, for short labels). Keyed options ignore it |
| `shuffle_options=` | `false` | Shuffle each row's option order, so the model can't learn a position. Letter and number keys follow the new order; explicit keys move with their text |
| `balance_gold=` | `false` | Put the answer at each position equally often, per option count |
| `val_fraction=` | `0` | Share of groups held out to `val.jsonl`. The split hashes `group` with `seed`, so it's stable when you add rows |
| `seed=` | `0` | The shuffle and split seed |
| `dedupe=` | `true` | Drop rows that repeat an earlier row's state, question, options, and answer (whatever their ids and option order) before the split, and warn about rows that ask the same thing with different answers |
| `system_prompt_file=` | none | A file whose text replaces the default system prompt |

### `train.py`

| Argument | Default | Meaning |
|---|---|---|
| `dataset=` | required | `train.jsonl` from `prepare.py` |
| `model=`, `context=`, `hardware=`, `lora=` | `Qwen/Qwen3.5-4B`, `standard`, `h200`, `false` | Which catalog file to use |
| `lr=`, `train_batch_size=`, `max_seq_len=` | from the job | Override the job for this run. Decision rows are short, so `max_seq_len=8192` is usually plenty |
| `lr_schedule=`, `warmup_ratio=` | `cosine`, `0.03` | `cosine`, `linear`, or `constant`, after a linear warmup over that share of the steps |
| `epochs=`, `max_steps=` | `1`, none | Passes over the data; `max_steps` wins when set |
| `bucket_chunk=` | `0` | Sort each run of this many batches by length before batching, then shuffle the batches. Every batch is padded to its longest row, so on data with mixed lengths this cuts padding; try 50 |
| `init_source_job_id=`, `init_checkpoint_id=` | none | Start from a resumable checkpoint of an earlier training job instead of the base model |
| `init_stage_path=` | none | Start from Hugging Face weights on a stage, `@DB.SCHEMA.STAGE/path` (see [external weights](../../../docs/guides/training/external-weights.md)) |
| `save_at=` | none | Extra weights-only saves at these fractions of the run, for example `0.25,0.5,0.75` |
| `save_final_resumable=` | `true` | Also save a resumable checkpoint at the end, so a later run can start from it |
| `job_id=`, `start_step=` | none, `0` | Resume a run whose client stopped (see [Resume](#resume-a-run)) |
| `soft_loss=` | `none` | `kl`, `brier`, or `softce_brier` to also train toward `teacher_probs` (see [Soft labels](#soft-labels-from-a-teacher)) |
| `soft_lambda=`, `soft_mix=`, `max_soft_options=` | `0.5`, `0.8`, `32` | The soft term's weight, the gold share of the `softce_brier` target, and the most options a row can have to train on its soft labels |
| `seed=` | `0` | Batch order |
| `enable_thinking=`, `renderer_name=` | `false`, none | The chat renderer. Keep thinking off: the answer must be the key alone |
| `job_config=` | none | Use this job file instead of the catalog |
| `wandb_project=`, `sf_tracking=` | off | [Experiment tracking](../../../docs/guides/operations/wandb.md) |

### `score.py`

| Argument | Default | Meaning |
|---|---|---|
| `rows=`, `out=` | none | Held-out rows from `prepare.py`, and where to write each row's scores |
| `model=`, `context=`, `hardware=`, `lora=`, `job_config=`, `max_seq_len=` | as `train.py` | The inference job, as for [`recipes.inference.generate`](../../inference/README.md) |
| `source_job_id=`, `checkpoint_id=` | none | The checkpoint to serve. Omit both to score the base model |
| `job_id=` | none | Attach to a running inference endpoint instead of starting one |
| `preds=` | none | Re-score a scores file without an endpoint |
| `baseline=`, `bootstrap_metric=`, `n_boot=` | none, `accuracy`, `2000` | Another run's scores on the same rows: adds the difference and its 95% interval (`accuracy`, `macro_f1`, or `brier`) |

## How scoring works

`score.py` doesn't decode. For each row it sends one sequence per option to
the endpoint (the prompt, the option's key, and the end-of-turn token) with
`prompt_logprobs`, and sums the log-probabilities of the key and end-of-turn
tokens. The prediction is the highest-scoring key, and the option
probabilities are the softmax of those scores over the row's keys. The token
ids come from the same renderer as training, so training and scoring read the
same tokens. Each option is its own sequence, so options can't affect each
other's scores, and the endpoint's prefix cache makes the shared prompt cheap.

It reports:

| Metric | Meaning |
|---|---|
| `accuracy` | Share of rows whose top key is the answer |
| `macro_f1` | Unweighted mean F1 over the answer labels |
| `chance_accuracy` | Expected accuracy of a uniform guess over each row's options |
| `chance_corrected_accuracy` | `(accuracy - chance) / (1 - chance)`: 0 is guessing, 1 is perfect. Compare rows with different option counts with this, not with accuracy |
| `ece` | Expected calibration error of the top option's probability, over 10 bins |
| `brier` | Multiclass Brier score of the option probabilities (0 is best, 2 is worst) |
| `vs_baseline` | With `baseline=`: the difference, its 95% interval, and a two-sided bootstrap p-value. The bootstrap resamples whole groups, so near-duplicate rows don't narrow it |

## Soft labels from a teacher

When you have a teacher's probability over the options (a larger model, an
ensemble, or several annotators' votes), `soft_loss=` trains the student's
option distribution toward it. Each row with `teacher_probs` is sent as one
sequence per option, and the student's distribution `q` is the softmax over
the options' key-and-end-of-turn log-probabilities, the same score `score.py`
reads. Every row keeps the answer key's negative log-likelihood (CE), and per
row with teacher `p`:

| `soft_loss=` | Row loss |
|---|---|
| `kl` | `CE + soft_lambda * KL(p ‖ q)` |
| `brier` | `CE + soft_lambda * Σ (q − p)²` |
| `softce_brier` | `CE + softCE(t, q) + soft_lambda * Σ (q − t)²`, with `t = soft_mix * onehot(answer) + (1 − soft_mix) * p` |

Rows without `teacher_probs`, or with more than `max_soft_options` options,
train on CE alone. In our runs soft labels helped from about 4B parameters up
with a teacher clearly stronger than the student, and only late in the run
(see [Lessons](#training)). Compare both calibration (ECE and Brier) and accuracy on
held-out rows against an SFT run: a teacher that is confidently wrong pulls the
student with it, which `softce_brier`'s gold share limits. Each row costs one
sequence per option, so a step costs more than an SFT step. The loss runs in
this process through
[`forward_backward_custom`](../../../docs/reference/python-sdk.md#custom-losses),
as in the [custom-loss example](../custom_loss/README.md).

## Resume a run

If the client stops (a laptop sleeps, a network drops) while the job keeps
running, attach to the job and continue from the last finished step:

```bash
python -m recipes.sft_quickstart.decision_model.train <the same settings> \
  job_id=TRAINING_JOB_ID start_step=STEPS_DONE
```

Keep every other setting, including `epochs` or `max_steps` and `seed`, as in
the first run: the batch order and the learning rate schedule are computed
from them, so the run carries on as if it hadn't stopped. A resumed run
cancels the job at the end unless you pass `keep_job=true`.

## Lessons from training decision models

These come from training decision models of several sizes, from under 1B to
about 35B parameters. Where a lesson held at some sizes and not others, it
says so.

### Training

- **Continue a strong checkpoint at a low learning rate, on new data.** When
  you have a model that already does the task and get new labelled data, start
  from it (`init_source_job_id=` and `init_checkpoint_id=` for its resumable
  checkpoint, or `init_stage_path=`) at a learning rate several times lower
  than the first run's, for one epoch. Train on the new data mixed with a
  replay of the old (about a quarter of each batch worked best for us), or the
  model forgets what it knew. In our runs this was the largest single
  improvement, more than any loss or schedule change. A weights-only checkpoint
  can't start a training job, which is why `train.py` also saves a resumable
  one by default.
- **More steps of plain SFT on the same data hurts.** Continuing the best
  checkpoint with CE alone, without new data, scored *below* its parent at
  both sizes we checked (about 9B and 35B). A continuation needs new information: new rows, or a
  teacher's soft labels.
- **Soft labels help larger models, and only late in the run.** With a teacher
  clearly stronger than the student, `soft_loss=kl` beat a CE-only twin run
  from about 4B parameters up. At 2B and below it gave nothing or hurt. The
  gain shows up late: soft-label runs are level with or behind their CE twin
  early on, and ahead by the end, so compare at the final checkpoint (or
  several), not at the first save. Much of the gain is that soft labels
  prevent the damage a CE-only continuation does. A teacher about as good as
  the student gave no gain.
- **LoRA is a good default at mid size.** At about 9B parameters, LoRA rank 32
  came within noise of full fine-tuning on our decision benchmarks, and kept
  much more of the base model's skill on a task family it wasn't trained on
  (agent-trace analysis). It was slightly weaker on some retrieval-style
  decisions. It was also 1.5 to 4 times faster per step in our runs. Decision fine-tuning
  erodes skills outside the training mix at every size, so check the tasks you
  care about against the base model, not only the decision benchmark.
- **Check that step-0 loss doesn't depend on the parallelism config.** Before
  a long run on a new model or a new GPU layout (sequence-parallel size, CPU
  offload, GPU count), run a few steps with each config you might use, keeping
  every `train.py` setting that isn't the layout the same. The batch order
  depends only on the data and those settings, so the first batch is identical
  and its `train_nll` should agree closely. In our runs one sequence-parallel
  setting gave a step-0 loss several times higher than the others: a silently
  wrong forward pass that trained, logged, and produced speed numbers like a
  healthy run.

### Data and labels

- **Real labelled data beats templated synthetic data.** Rows written from a
  few templates teach the template: the model learns the surface form, and
  held-out scores on real rows improve much less than on synthetic ones. More
  real labelled rows helped more than more synthetic rows. If you do
  generate data, vary the wording, the option order, and the number of options.
- **Hold out by group.** Rows from one session, one ticket thread, or one
  generator seed are near-duplicates. A random row split puts them on both
  sides and inflates validation scores. Set `group` and let `prepare.py` split
  by it, and score the final model on a test set from a different source or
  time window.
- **Dedupe on what the model sees, and re-check label priors after every
  filter.** Rows from different sources, or from one source under several ids,
  often render to the same example. `prepare.py` drops rows that repeat an
  earlier row's state, question, options, and answer whatever their ids
  (`dedupe=true`), before the split, and lists rows that ask the same thing
  with different answers. Any cap, subsample, dedupe, or decontamination step
  can also silently change the label mix: a balancer that emits one class
  first and a row cap that keeps the front, or a decontamination pass that
  removes one class. `prepare.py` prints `train_label_shares` and
  `val_label_shares`. Compare them with the shares you expect where the model
  will run, after every such step.
- **Validate generated or judged labels on an anchor before scaling.** When an
  LLM rewrites program-labelled data into natural text, or labels data as a
  judge, first measure how often it keeps the right label on a held-out set
  with human or programmatic gold. In our runs a strong rewriter silently
  changed the label on more than a tenth of items, concentrated on exactly the
  hard cases. Judges given a vague instruction over-flagged, and a rubric that
  defined what counts fixed most of it. Set a pass bar, fix the prompt and add
  a mechanical post-check when it fails, and re-validate on fresh items: never
  re-use a test split that already failed.
- **Filter for difficulty with the student's own errors.** Synthetic or easy
  rows that the model already gets right teach little. Score a candidate pool
  with `score.py` and the current model, then keep the rows it gets wrong plus
  about as many that it gets right, balanced by label. The most useful wrong
  options (distractors) are a real model's own wrong answers, not mechanical
  perturbations, which are usually too easy. Two cautions: selecting by
  disagreement with the model also concentrates annotation errors, so
  spot-check the selected rows; and a model can't find label noise in rows it
  trained on, so use a model that never saw them.
- **Shuffle and balance options.** Without `shuffle_options` and
  `balance_gold`, the answer is often at the same position, and the model can
  learn the position instead of the decision. Also check the gold-position
  distribution of every new source: a position that is never the answer is
  often an off-by-one in the source's labels.
- **Budget `max_tokens` for the thinking channel.** When a reasoning model
  writes labels, rewrites, or teacher answers, its thinking counts against
  `max_tokens`. Too small a budget makes it stop mid-thought and return no
  answer, which looks like a model failure. Don't compare a judge that reasons
  with a model that answers directly, either: compare like with like.

### Readout and evaluation

- **Score with the model's own end-of-turn token.** If the score is the key's
  tokens alone, a key that is a token prefix of another (`option_3` and
  `option_36`, `yes` and `yes_but`) always scores at least as high as the
  longer key, because the longer key's probability is the shorter one's times
  the rest. The model can then never be read as choosing `option_36`. Adding
  the end-of-turn token asks whether the answer *ends* after the key, which
  fixes it. The token must be the one the model's chat template ends a turn
  with, which differs between model families. `train.py` and `score.py` both
  take the key and end-of-turn tokens from the training renderer, so they
  follow the model, and train and read exactly the same tokens.
- **Read chance-corrected accuracy and calibration, not only accuracy.** A
  two-option question at 75% and a ten-option question at 75% are not the same
  result. Before calling one run better than another, check that the paired
  bootstrap interval excludes zero. When you compare a fine-tuned model with
  its base by generated answers, also report the rows where both answered in
  the expected format: much of an apparent gain can be the fine-tuned model
  learning the key format, not the skill.

## Expected results

Each step logs `train_nll` (the token-mean NLL of the answer key and the
end-of-turn token) and `lr`. With `soft_loss=`, it also logs `train_loss`,
`option_acc` (how often the student's top option is the answer, on rows with
soft labels), and `teacher_kl` and `teacher_brier` (the distance to the
teacher). `train_nll` usually falls fast, since there are only two or three
target tokens per row. A falling `train_nll` doesn't by itself mean the model
generalizes: score held-out groups with `score.py`.

After the final save, `train.py` prints the `score.py` command for the
checkpoint, with the inference job's `model=`, `context=`, `hardware=` and
`lora=` filled in.

## Troubleshooting

- **`the trained span for key ... decodes to ...`:** the chat renderer adds
  tokens to the answer, for example a thinking block. Keep
  `enable_thinking=false`, or pass a `renderer_name=` without thinking.
- **A custom-code tokenizer (`Qwen/Qwen4-35B-A3B`):** the base model's root
  tokenizer is custom code, with `auto_map` in its config and Python files
  beside it. Loading it needs `trust_remote_code=True` and extra packages, and
  an imported checkpoint that carries it might not load where remote code isn't
  allowed. The base repository also has a plain fast tokenizer with a Jinja
  chat template under `tokenizer-compat/`. To import a checkpoint of this
  model, build the directory with `compat_import.py`, which links the weights,
  copies the `tokenizer-compat/` files, and removes `auto_map` from the
  processor configs:

  ```bash
  python -m recipes.sft_quickstart.decision_model.compat_import \
    checkpoint_dir=PATH_TO_CHECKPOINT out_dir=PATH_TO_IMPORT_DIR \
    rows=data/decisions/val.jsonl
  ```

  With `rows=`, it also checks that the compat tokenizer gives exactly the
  same token ids as the training renderer for prompt + key + end of turn, and
  warns when any row differs. Upload the directory as described in
  [external weights](../../../docs/guides/training/external-weights.md).
- **`skipped_rows` grows:** those rows are longer than `max_seq_len`. The
  answer is the last token, so a truncated row would train on nothing, and
  `train.py` skips it instead. Raise `max_seq_len` or shorten the state.
- **`does not support custom losses yet`** with `soft_loss=`: the service
  doesn't have the server loss `weighted_cross_entropy` yet. Train without
  `soft_loss=`.
- **A job never starts:** check capacity with `cortex-training capacity`, and
  cancel any job an earlier attempt left pending.
