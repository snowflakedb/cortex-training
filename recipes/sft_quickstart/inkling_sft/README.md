# Chat SFT with Images on Inkling 2 Small (experimental)

LoRA (or full-weight) SFT of Inkling 2 Small (`thinkingmachines/Inkling-2-Small-MXFP8`) on your own chat rows with
images, on the shared SFT loop in [`runner.py`](../runner.py). The example ships no dataset: bring a JSONL file whose
data you may train on.

Experimental: the rows, loss masks and job bodies are checked offline (`tests/test_inkling_sft.py`, with
Inkling 2 Small's chat template and token ids), but no run on the service has been validated yet.

## Rows

One JSON object a line:

| Key | Meaning |
|---|---|
| `messages` | The chat: `system`, `user`, `assistant` and `tool` turns, with `tool_calls` and `reasoning_content` as Inkling 2's chat template takes them. A `user` or `tool` turn's `content` can be a list of `{"type": "text", "text": ...}` and `{"type": "image", "image": <path>}` parts |
| `tools` | Optional: the tool definitions the template renders |
| `images` | Optional: the image parts' own paths, in order (checked against them) |
| `id` | Optional: the row's name in refusals; `row <i>` (counting from 0) otherwise |
| `meta.supervise_turns` | Optional: the assistant turns to train on (0-based); every turn otherwise |
| `meta.loss_weight` | Optional: the weight of the row's supervised tokens; 1.0 otherwise |

Image paths are relative to `image_root=`, or absolute.

## Inkling 2 Small

- Each image is `<|content_image|>` then `ceil(H/40) * ceil(W/40)` pads `<|unused_200054|>`, H and W the image's own
  size; PNG and JPEG files go as their bytes (`image_bytes`) for the training job to preprocess, any other image as
  a PNG of its RGB pixels.
- Each supervised assistant turn trains from its role token `<|message_model|>` through
  `<|content_model_end_sampling|>`.
- `reasoning_content` is the thinking segment; the template's thinking effort is `reasoning_effort=` (`none` by
  default), the same for every row.
- The job is the catalog's LoRA layout on H200 for `context=` (a comment-only `overrides.json`); `lora=false` takes
  its full-weight layout.

Inkling 2 Small trains on H200 only. Its catalog layouts:

| `context=` | `lora=` | `max_seq_len` | Rows a step | lr | GPUs, `sp_size` |
|---|---|---|---|---|---|
| `standard` (default) | `true` (default) | 65,536 | 4 | 1e-4 | 32, 8 |
| `long` | `true` | 262,144 | 4 | 1e-4 | 32, 8 |
| `standard` | `false` | 65,536 | 4 | 2e-5 | 32, 8 |
| `long` | `false` | 262,144 | 2 | 2e-5 | 32, 16 |

`lr=`, `train_batch_size=` and `max_seq_len=` override the catalog's values.

### Full-weight (`lora=false`, untested on GPUs)

`lora=false` takes the catalog's `h200-training-full.json` for `context=`: 32 H200s with EP32, SP8 and 4 rows a step
(`standard`) or SP16, 2 rows a step and activation checkpoints offloaded to CPU (`long`), the optimizer offloaded to
CPU with bf16 master weights, gradients and Adam states. The learning rate is that file's 2e-5 (the catalog gives one,
so the 1e-5 fallback for a file without one does not apply); `lr=` overrides it. Every weight trains, the vision tower
included (the LoRA layout leaves it frozen). The job is a training job alone: no sampler runs and no weights are synced
during training; sample a saved checkpoint afterwards as the run's log shows. Each 8-GPU node needs about 1.2 TB of
host RAM for the offloaded optimizer; see the Inkling 2 Small note in
[model compatibility](../../../docs/reference/model-compatibility.md#model-notes). Neither file has had a live run.

## Refused rows

The training job refuses a row that puts an image in an assistant message and a row longer than `max_seq_len`. The
task refuses the same rows (`RowRefused`, naming the row by its `id`, or `row <i>` counting from 0) instead of
truncating or replacing them, as it does a row that is malformed otherwise (no `messages`, an unknown role, tool-call
arguments that are not an object, an image without a file path, an `images` list that is not its image parts' own
paths in order, `supervise_turns` naming a turn the row does not have).

The job lets an Inkling 2 image's tokens cross sequence-parallel windows, so no step is refused for where its images
fall. It refuses every step of fewer rows than data-parallel shards (`n_gpus // sp_size`). With `preflight=true`,
every row the run uses is encoded before the job is created, and the run stops listing the refused rows (or the
step size the job refuses). Without it, a refused row stops the run at its step.

## Run

```bash
# IMAGE_TAG: a serving image with Inkling 2 image support (debug_image_tag= below)
python -m recipes.sft_quickstart.inkling_sft.train \
  data=rows.jsonl image_root=images debug_image_tag=$IMAGE_TAG preflight=true

# The long context, full-weight
python -m recipes.sft_quickstart.inkling_sft.train \
  data=rows.jsonl image_root=images debug_image_tag=$IMAGE_TAG context=long lora=false
```

For a smoke run, add `max_steps=5`.

| Argument | Default | Meaning |
|---|---|---|
| `data=`, `image_root=` | required, none | The JSONL rows and the directory their image paths are relative to |
| `context=` | `standard` | `standard` or `long`, as above |
| `lora=` | `true` | `false` takes the catalog's full-weight layout, as above |
| `max_steps=` | 1000 | Steps of `train_batch_size` rows, in file order, repeating the file as needed |
| `lr_schedule=`, `warmup_ratio=` | `cosine`, `0.013` | The learning-rate schedule |
| `reasoning_effort=` | `none` | The chat template's thinking effort for every row |
| `tokenizer=` | `model` | Inkling 2's tokenizer and chat template (model id or directory) |
| `preflight=` | `false` | Check every row and step the run uses before creating the job, as above |
| `eval_every=`, `log_path=` | 0, `/tmp/cortex-training-recipes/inkling-sft` | As in the other SFT examples |
| `debug_image_tag=` | required, none | The serving image the jobs run on, with Inkling 2 image support; a run without one, or on the Qwen examples' image (which refuses Inkling 2 image chunks), is refused before any job |

The [video QA example](../video_inkling/README.md) builds on this task's row rules for clips as frames.

## Untested

- No run on the service: the job, the server's preprocessing of the images for Inkling and the loss curve are
  unvalidated, in both contexts.
