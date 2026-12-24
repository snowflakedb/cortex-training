# Label-token classifier SFT

Fine-tune a chat model to answer with exactly one of K label strings: a binary
decision such as `YES`/`NO`, or a multi-class label such as `YES`/`NO`/`NA` or
`SATISFIED`/`DISSATISFIED`/`NA`. The model stays a normal chat model: it reads
your prompt and writes the label, so you serve and score it like any other
checkpoint.

Two ways to train:

- **Hard labels** (`label_mode=hard`): standard SFT on the gold label and its
  end-of-turn token. One forward pass per row.
- **Soft labels** (`label_mode=soft`): each row can carry a target distribution
  over the labels, for example from a larger teacher model or several
  annotators. The loss is `−Σₖ qₖ · log p(labelₖ)`, so the model learns how
  confident to be, not just which label wins. Rows without a distribution use
  their gold label, optionally with `label_smoothing`. One forward pass per
  label per row.

The loss is computed in this process with
[`forward_backward_custom`](../../../docs/reference/python-sdk.md), as in the
[custom-loss example](../custom_loss/README.md). A label can span several
tokens: its log-probability is the sum over its tokens, found by rendering the
K answers and taking the tokens where they differ.

```mermaid
flowchart LR
    R["row: messages + gold label<br/>(+ optional label_probs)"] --> M{label_mode}
    M -->|hard| H["1 sequence with the gold label<br/>loss = −log p(gold)"]
    M -->|soft| S["K sequences, one per label"]
    S --> P["log p(labelₖ) = Σ token log-probs over the label"]
    P --> N{normalize}
    N -->|vocab| V["−Σ qₖ log p(labelₖ)"]
    N -->|labels| C["−Σ qₖ log softmaxₖ(log p(labelₖ))"]
```

## Defaults

| | |
|---|---|
| Model | `Qwen/Qwen3-8B`, LoRA, standard context, H200 (from the [model catalog](../../../model-catalog/README.md)) |
| Labels | `YES,NO` |
| Loss | `label_mode=hard` |
| Steps | 100 |

## Data

One JSON object per line, with a `messages` chat whose **last message is the
assistant's label**, written exactly as in `labels=`:

```json
{"messages": [{"role": "system", "content": "Label the session: SATISFIED, DISSATISFIED or NA."},
              {"role": "user", "content": "...the session..."},
              {"role": "assistant", "content": "DISSATISFIED"}]}
```

For soft labels, add `label_probs`. It can omit labels (they count as 0) and is
renormalized to sum to 1:

```json
{"messages": [...], "label_probs": {"DISSATISFIED": 0.7, "NA": 0.25, "SATISFIED": 0.05}}
```

Put the label options in the prompt: the model is choosing among strings it has
to write. Keep labels distinct as whole words; the scorer matches longer labels
first, so `SATISFIED` doesn't match inside `DISSATISFIED`.

## Train

```bash
# Binary decision, hard labels
python -m recipes.sft_quickstart.classifier.train \
  dataset=data/train.jsonl labels=YES,NO

# Three classes with an abstain option
python -m recipes.sft_quickstart.classifier.train \
  dataset=data/train.jsonl labels=YES,NO,NA

# Three classes, soft labels from a teacher
python -m recipes.sft_quickstart.classifier.train \
  dataset=data/train.jsonl labels=SATISFIED,DISSATISFIED,NA \
  label_mode=soft normalize=labels
```

## Options

| Argument | Default | Meaning |
|---|---|---|
| `model=`, `context=`, `hardware=`, `lora=` | `Qwen/Qwen3-8B`, `standard`, `h200`, `true` | Which catalog file to use |
| `lr=`, `train_batch_size=`, `max_seq_len=` | from the job | Override the job for this run. `train_batch_size` counts rows, so soft mode sends K times as many sequences |
| `dataset=`, `dataset_split=` | required, `train` | Labeled rows, as above |
| `labels=` | `YES,NO` | Comma-separated label strings, two or more |
| `label_mode=` | `hard` | `hard`: SFT on the gold label. `soft`: match a distribution over all labels |
| `label_smoothing=` | `0.0` | Soft mode only. For rows without `label_probs`, spread this much probability evenly over all labels |
| `normalize=` | `vocab` | Soft mode only. `vocab` scores each label's full-vocabulary probability, which also pushes probability onto the label set. `labels` renormalizes over the K labels first, like a classification head |
| `max_steps=` | 100 | Training steps |
| `poll_timeout=` | 1800 | Seconds to wait for the job to start. Raise it when capacity is shared |
| `renderer_name=`, `enable_thinking=` | auto, `false` | Chat template; `Qwen/Qwen3-4B-Instruct-2507` needs `renderer_name=qwen3_instruct` |
| `job_config=` | none | Use this job file instead of the catalog, for example to change the LoRA targets |

## Expected results

Each step logs:

- **Hard mode:** `train_nll` (token-mean NLL of the gold labels, as in conversational SFT) and `loss_weight_sum` (label plus end-of-turn tokens).
- **Soft mode:** `train_soft_ce`, `train_acc` (rows where the model's highest-scoring label matches the target's) and `label_mass` (the probability the model puts on the label set; it should rise toward 1 with `normalize=vocab`).

Soft labels cost K forward passes per row, against 1 for hard labels. Start with
hard labels, and use soft labels when you have calibrated targets worth
matching or when the model's confidence matters downstream.

## Checkpoint and evaluation

After the final save, the example prints a `recipes.inference.generate` command
for the checkpoint. Generate on held-out rows (the chat is rendered without its
label) with `temperature=0` and a small `max_tokens`, then score:

```bash
python -m recipes.inference.generate ... prompts_file=data/test.jsonl \
  out=data/completions.jsonl temperature=0 max_tokens=8
python -m recipes.sft_quickstart.classifier.score \
  labels_file=data/test.jsonl completions=data/completions.jsonl labels=SATISFIED,DISSATISFIED,NA
```

`score.py` reports accuracy, per-label precision, recall and F1, macro-F1, the
confusion matrix (with a `None` column for completions that name no label) and
the unparsed share. With imbalanced labels, read per-label recall and macro-F1
rather than accuracy.

## Troubleshooting

- **Labels that share leading tokens** (for example `NO` and `NA` in a tokenizer that splits them as `N` + `O` and `N` + `A`) are fine: each label's span starts where the answer starts, so a shared token counts toward every label.
- **`label renderings ... collapse to the same tokens`**: two labels render to identical tokens. Use distinct label strings.
- **`label ... is not one of`**: a row's last assistant message isn't in `labels=`, for example because of casing or trailing punctuation. Labels are matched after stripping whitespace only.
- **A row longer than `max_seq_len`** can lose its label to truncation. Drop such rows before training.
- **The job never starts and the client times out**: capacity is busy. Pass `poll_timeout=7200`, and cancel any job an earlier attempt left pending.
