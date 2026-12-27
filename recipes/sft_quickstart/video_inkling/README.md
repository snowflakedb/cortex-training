# Synthetic Video QA SFT on Inkling 2 Small (experimental)

LoRA SFT of Inkling 2 Small (`thinkingmachines/Inkling-2-Small-MXFP8`) on short generated clips of coloured shapes,
on the shared SFT loop in [`runner.py`](../runner.py), with the job and checks of
[`../inkling_sft/`](../inkling_sft/README.md).

Experimental: the clips, rows, loss masks, job bodies and the evaluation's prompts are checked offline
(`tests/test_video_inkling.py`, with Inkling 2 Small's chat template and token ids), but no run on the service has
been made yet.

## Video as frames

Inkling 2 takes a video at sampling time as timestamped frames
([`cortex_training.media.video_as_frames`](../../../src/cortex_training/media.py)): per frame its time
`<{t:.1f} seconds>` (t = the frame's index / the clip's fps), then the frame as an image, its marker
`<|content_image|>` then one pad `<|unused_200054|>` per 40x40 tile. A training batch has no video kind for this
model, so each row carries its clip in that layout, with the frames as images:

| | This example |
|---|---|
| User turn | The clip's video part, then the question. The video renders where an image part would: the role token `<\|message_user\|>`, the clip's frame block exactly as `video_as_frames` gives it, then `<\|end_message\|>` ([`recipes/inkling_chat.py`](../../inkling_chat.py), `training_ids_with_frames`) |
| Media | The frames' PNG bytes, in order, as the row's images (`image_bytes`), one pad run per frame |
| Supervised tokens | The answer, from its role token `<\|message_model\|>` through `<\|content_model_end_sampling\|>`, next-token aligned |
| Job | The catalog's LoRA layout on H200 for `context=` (no overrides) |

## The clips

[`clips.py`](clips.py) draws each clip with PIL and numpy, fixed by its id: 160x160 or 240x160 frames, 4 to 8 fps,
2 to 4 seconds (at most 32 frames, the number sampling takes by default), two or three shapes, each its own
colour, that appear at different frames and never touch, so every answer can be read off the frames by colour.
Each clip asks four questions, whose answers follow from its parameters:

| `qtype` | Question | Answer |
|---|---|---|
| `direction` | Which way does the mover move? | `left`, `right`, `up` or `down` |
| `bounces` | How many times does the bouncer bounce off the edges? | Digits, `2` |
| `first`, `later` | Which of two shapes appears first (or later)? | The shape's name, `<colour> <kind>` |
| `appear_time` | At what second does a shape appear? | The time sampling prints before its first frame, `1.5` |

The train split (`train-000000` on, seeds from 0) and the held-out split (always its 128 clips, `heldout-000000` on,
seeds from 10^9) share no id and no seed. To write a split as JSONL (one row per clip and question) with its frames as
PNG files under `image_root` (`n` is the number of train clips; the held-out split ignores it):

```bash
PYTHONPATH=src:. python -m recipes.sft_quickstart.video_inkling.clips \
  split=train n=4096 out=data/train.jsonl image_root=data
PYTHONPATH=src:. python -m recipes.sft_quickstart.video_inkling.clips \
  split=heldout out=data/heldout.jsonl image_root=data
```

A row's keys:

| Key | Value |
|---|---|
| `id` | The row's unique id, `<clip_id>#q<n>` |
| `clip_id`, `split`, `seed` | The clip, its split (`train` or `heldout`) and the seed it is drawn from |
| `fps`, `frames` | The clip's frame rate and its frames' PNG paths, relative to `image_root` or absolute; frame `i` is shown at `i / fps` seconds |
| `question`, `answer`, `qtype` | The question, its exact answer and its type (above) |
| `shapes` | The shapes the question names, each `{name, rgb}`: the name as written in the question, the colour it is drawn in |

Training does not need the files: without `data=`, the rows are the train split's first `train_clips` clips, drawn
in memory. The files are the same rows, to inspect or to train from.

## Train

Inkling 2 Small trains with LoRA on H200 only. Its two catalog layouts:

| `context=` | `max_seq_len` | Rows a step | lr | GPUs, `sp_size` |
|---|---|---|---|---|
| `standard` (default) | 65,536 | 4 | 1e-4 | 32, 8 |
| `long` | 262,144 | 4 | 1e-4 | 32, 8 |

```bash
# IMAGE_TAG: a serving image with Inkling 2 image support (debug_image_tag= below)
python -m recipes.sft_quickstart.video_inkling.train debug_image_tag=$IMAGE_TAG preflight=true

# From the JSONL files
python -m recipes.sft_quickstart.video_inkling.train data=data/train.jsonl image_root=data \
  debug_image_tag=$IMAGE_TAG preflight=true
```

| Argument | Default | Meaning |
|---|---|---|
| `data=`, `image_root=` | none | The clips CLI's JSONL rows and the directory their relative frame paths are under |
| `train_clips=` | 4096 | Without `data=`: how many train clips to draw (four rows each) |
| `context=` | `standard` | `standard` or `long`, as above |
| `max_steps=` | 1000 | Steps of `train_batch_size` rows, in order, repeating the rows as needed |
| `lr=`, `train_batch_size=`, `max_seq_len=` | the catalog's | Override the catalog's values; at most 32 rows a step |
| `reasoning_effort=` | `none` | The chat template's thinking effort for every row (use the same when evaluating) |
| `tokenizer=` | `model` | Inkling 2's tokenizer and chat template (model id or directory) |
| `preflight=` | `false` | Check every row the run uses before creating the job, as below |
| `debug_image_tag=` | required, none | The serving image the jobs run on, with Inkling 2 image support; a run without one, or on the Qwen examples' image (which refuses Inkling 2 image chunks), is refused before any job |

## Refused rows and steps

The task refuses (`RowRefused`, naming the row by its `id`) a row longer than `max_seq_len` and a row with more
frames than sampling takes (32). A step of more rows than a training batch's 1,024 media items hold at
`num_frames` frames a row (32 rows at 32 frames) is refused before the job. With `preflight=true`, every row the run uses is encoded before the job
is created, and the run stops listing the refused rows; without it, a refused row stops the run at its step.

The job packs each step's rows into sequence-parallel calls (`sp_size` 8 and `dp_size` = `n_gpus // sp_size` = 4 in
the catalog layouts) and lets an Inkling 2 image, here a frame, cross a window boundary, so no step is refused for
where its frames fall and nothing is added to a row.

## Evaluate

[`evaluate.py`](evaluate.py) samples each held-out question at temperature 0 and scores exact match, overall and per
`qtype`. Each prompt is a `ModelInput`. `mode=images` (the default) sends the user turn as the row trains on it, each frame as an
image chunk in its marker's place (the frame layout `video_as_frames` gives); `mode=video` sends the clip as an MP4
video chunk where the frames go (it needs `opencv-python-headless` to encode the clip). The reply must be one text
answer of the question's form (`clips.parse_answer`: surrounding whitespace and one final full stop are dropped,
nothing else is forgiven), or it counts as wrong.

```bash
python -m recipes.sft_quickstart.video_inkling.evaluate job_id=JOB_ID \
  data=data/heldout.jsonl image_root=data log_path=/tmp/video-inkling-eval
```

`job_id=` is a running job that samples the model to evaluate; without `data=`, the held-out rows are drawn in
memory. `main` returns the metrics (`accuracy`, the exact-match rate, with `n`, `by_qtype` and `unparsed`) and writes
them with each row's reply to `log_path/metrics.json`.

## Untested

- No run on the service: the job, the server's preprocessing of the frames, the loss curve and the evaluation are
  unvalidated, in both contexts.
- That sampling places a video chunk where an image part's marker goes (role token, frames, `<|end_message|>`), as
  the rows assume; `mode=video` and the MP4 encoding have not been run.
- That inkling_sft's step layout matches the job's on a live run.
- Whether the shapes' answers are learnable from 40x40-tile frames at these sizes.
