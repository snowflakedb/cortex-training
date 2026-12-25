# CAD tool-loop GRPO (experimental)

Train a vision-language model to write a small CAD-like program in a multi-turn tool loop. Each turn the policy
writes a program in `<program>...</program>`; the tool renders it (`render.py`, a deterministic pure-Python stub
renderer with PIL, no external CAD code) and returns the PNG views inside the tool message, so later turns see
images. The episode ends when the policy replies without a program or after `max_turns`. The reward is the mean
pixel IoU of the last render with the target views.

It sends image prompts, so it runs on the same models and media-capable serving image as
[Geometry3K GRPO](../rl_quickstart/geometry_grpo/README.md): Qwen3.6-35B-A3B (the default) and Qwen3.8-27B get its
`EXAMPLE_IMAGE_TAG` as a per-job debug image unless you pass `debug_image_tag=`. It has not run against a live
server yet (`last_validated: null`).

## Why a top-level recipe with its own loop

The shared RL loop in [`rl_quickstart/runner.py`](../rl_quickstart/runner.py) samples one completion per prompt and
scores it: it has no turns, no tool and no rows that grow across turns. Like
[distillation](../distillation/README.md), whose episodes also play several tool turns, this recipe needs its own
episode loop and row building, so it lives at `recipes/cad_tool_rl/` next to `distillation/` rather than as an
`rl_quickstart/<task>/` folder. It still builds its job and batches with the runner's public `job_body`,
`processing_block`, `should_eval` and `should_save` and the helpers in `recipes/utils.py`, so the job and the train
step match an RL quickstart run.

## Default model, data and hardware

- Model: Qwen3.6-35B-A3B with LoRA (`model=Qwen/Qwen3.8-27B` for the dense model, `lora=false` for full weight).
- Data: synthetic. Each problem is a seeded random target program of `views` views (`task.make_problem`),
  rendered by the stub renderer; `n_train` seeds train, and held-out problems use seeds from 1,000,000 on.
- Hardware: `hardware=h200` by default. The job is built from the model catalog, `rl/overrides.json` and this
  folder's `overrides.json` (see [How a recipe builds its job](../README.md#how-a-recipe-builds-its-job)), so it
  takes the catalog's standard layouts listed in
  [Geometry3K GRPO](../rl_quickstart/geometry_grpo/README.md) (for the default, 8 training GPUs with EP4 and 8
  sampling GPUs with TP1). Pass `job_config=` to use a job file as is.

The prompts come from the model's Hugging Face processor (its chat template and image token); when the full
processor can't load (a missing optional package), the recipe uses the tokenizer and the chat template the model
ships. Each image is an inline PNG chunk that the sampler expands into the model's image tokens.

## Run

```bash
python -m recipes.cad_tool_rl.train max_turns=5 views=2
```

Each step plays `group_size` episodes for each of `problems_per_batch` problems (16 by default), turn by turn.

## Program language

`box X Y W H`, `circle X Y R` and `line X1 Y1 X2 Y2` on a 64x64 canvas; a line `---` starts a new view, and each
view with a shape is one PNG. So a tool reply holds zero, one or several images. A program that does not parse
returns the error to the policy as text.

## Rows: the prefix merge rule

`trajectory.trajectory_to_rows(turns, *, drop_images_older_than=None)` turns a trajectory into rows of `tokens`,
`loss_mask` (1 on action tokens, 0 on observation tokens) and `images` (in placeholder order). A turn merges into
the previous row when that row's tokens (previous observation plus action) are an exact token prefix of the turn's
sampled `prompt_token_ids` and its images are a prefix of the turn's images; otherwise a new row starts. Each step
logs `cad/rows_merged` (rows holding more than one turn) and `cad/rows_new_fallback` (turns that started a new row
because the prefix rule failed). To keep the prefix, a later turn's prompt is the previous prompt plus the sampled
action tokens plus the chat template's rendering of the new messages, rather than a fresh rendering.

`drop_images_older_than=K` replaces tool renders drawn more than K turns ago with a text note: turn T's prompt keeps
the renders of turns T-K to T-1, so K=1 keeps only the latest. The target views in the first user message are the task specification and are never dropped. That changes
earlier tokens, so the prefix breaks and the turn takes the new-row fallback (logged); a row is never
stitched from two different contexts.

A row with several images trains as a `RowMedia` (any number of items); `MediaPrompt` holds one.

## Options

| Config field | Default | What it does |
| --- | --- | --- |
| `max_turns` | 5 | Turns per episode. |
| `views` | 1 | Target views per problem, and the most views a tool render shows: a program that draws more (up to `render.MAX_VIEWS`, 16) shows its first `views`, and the tool says so. |
| `problems_per_batch` | 4 | Problems per step. |
| `group_size` | 4 | Episodes per problem; GRPO advantages are taken within a group. |
| `max_tokens` | 512 | Sampled tokens per turn. |
| `n_train` | 1024 | Distinct training problems (seeds); steps cycle through them. |
| `n_test` | `None` (8) | Held-out problems for `eval_every`. |
| `drop_images_older_than` | `None` | Keep every image when `None`; otherwise keep the renders of the last K turns (never dropping the target views). |
| `max_images_per_prompt` | 64 | The server's per-prompt image cap. A config under which a prompt could pass it (target views plus `views` per kept render, `views * (1 + min(max_turns - 1, drop_images_older_than))`) raises `TooManyImagesPerPrompt` before anything is sent. |
| `max_images_per_request` | 256 | The server's per-request image cap. A turn's prompts are split into as many generate requests as it takes; only a config under which one prompt could pass it on its own raises `TooManyImagesPerRequest`, before anything is sent. |
| `use_sampler_logprobs` | `True` | Request the sampler's per-token logprobs and send them as `old_log_probs_shifted`, at each row's action tokens. At a `temperature` other than 1.0 the sampling sub-job then gets `vllm_config.extra_engine_kwargs.logprobs_mode=processed_logprobs`, so they are taken at that temperature, as the trainer's are; another `logprobs_mode` in a job file, or `top_p` below 1, is refused. At 1.0 the job is left as is. An attached job (`job_id=`) keeps the mode it was created with, and the run logs a warning saying so. |
| `eval_every` | 0 | Every N steps, log `eval/reward_mean` over `n_test` held-out problems. |
| `save_every` | 0 | Save a checkpoint every N steps; a checkpoint is always saved at the end. |

The job fields (`model`, `context`, `hardware`, `lora`, `job_config`, `lr`, `train_batch_size`, `max_seq_len`,
`renderer_name`, `debug_image_tag`) work as in [Geometry3K GRPO](../rl_quickstart/geometry_grpo/README.md).

So what the policy writes never stops the run: views are clamped, so a run whose config passes the check never builds
an oversized prompt, and a turn over the request cap is split. (Called without a view limit, `loop.run_episodes`
withholds a render that would overrun a cap and tells the policy in a render error.) Both cap errors subclass `ImageCapExceeded`. After each request the loop checks
that every result's `prompt_token_ids` holds one image placeholder run per image the prompt carried, and raises
`PlaceholderMismatch` otherwise; the same check runs on each row before it is batched.

## Expected results and metrics

No live run has been recorded yet (`last_validated: null`), so there are no reference reward curves. What a healthy
run logs each step:

- `reward/mean`: mean pixel IoU of each episode's last render with its target, in [0, 1]; it should rise over steps.
  `eval/reward_mean` is the same on held-out problems, sampled at `eval_temperature`.
- `cad/rows_merged` and `cad/rows_new_fallback`: without `drop_images_older_than`, every multi-turn episode should be
  one merged row and `cad/rows_new_fallback` should be 0. With it set, expect about one fallback per drop.
- `rows/trained`, `rows/padding`, `train/avg_loss`, `optim/lr`, `time/total`.

## Checkpoint and evaluation

`save_every=N` saves every N steps and a checkpoint is always saved at the end (`save_example_checkpoints`);
`eval_every=N` logs `eval/reward_mean`. To serve or evaluate a saved checkpoint, see the
[inference endpoint](../inference/README.md).

## Troubleshooting

- `TooManyImagesPerPrompt` / `TooManyImagesPerRequest` at start: a prompt could overrun a cap under this config.
  Set `drop_images_older_than`, lower `max_turns` or `views`; the cap defaults are the server's.
- `cad/rows_new_fallback` above 0 without `drop_images_older_than`: the chat template does not re-render earlier turns
  as sampled (for example it rewrites thinking blocks), so turns can't merge. Training stays correct, on more rows;
  the INFO log names each turn that started a new row.
- `PlaceholderMismatch`: the sampler expanded a different number of images than the prompt carried, usually a
  serving image without media support for the model. For the models in `EXAMPLE_MODELS`, keep the default
  `debug_image_tag` (geometry's media-capable image).
- An image straddling a sequence-parallel cut: see this folder's `overrides.json` (32768-token micro-batches).

## Provenance

Written for cortex-training. The prefix merge rule follows Tinker's `trajectory_to_data`; tools that return images
follow Fireworks' `visual_toolbench`.

## Files

- `train.py`: config and the training loop. It reuses `rl_quickstart/runner.py`'s `job_body`, `processing_block`,
  `should_eval` and `should_save`; the runner's own loop samples once per problem, so it can't run a tool loop.
  A step shorter than the data-parallel ranks is padded with loss-free rows from dropped groups, as the runner does.
- `loop.py`: the tool loop, caps, placeholder check and row conversion.
- `trajectory.py`: `Turn`, `Row` and `trajectory_to_rows`.
- `render.py`: the stub renderer and scorer. `task.py`: synthetic target problems.
- `env.py`: `example_action(i)`, a well-formed reply that calls the render tool (a different program per `i`).
- `overrides.json`: packs micro-batches up to 32768 tokens.
