# Cosmos3-Nano generation SFT on video and image

Fine-tune the generation (diffusion) tower of [NVIDIA Cosmos3-Nano](https://huggingface.co/nvidia/Cosmos3-Nano)
on video and image rows, with LoRA or every weight of the tower; the reasoner stays frozen. It runs on the shared
SFT loop in [`runner.py`](../runner.py): `train.py` is the entry point and `task.py` builds the rows (see
[Data](#data)). For the reasoner (text answers about images and videos), see the [Cosmos3 recipe](../cosmos3/README.md).

## How a row is built

Each row is a caption and the encoded video (MP4) or image (PNG) that the tower learns to generate from it. The
task hands rows to the runner with its `generation_example()` hook, and the runner:

1. Builds the job from the catalog's generator training file (`h200-training-generator-lora.json` or
   `h200-training-generator-full.json`): one training sub-job, no sampling sub-job.
2. Sends each step's rows as one generation batch (see
   [Generation batches](../../../docs/reference/rest-api.md#107-generation-batches-flow-matching) in the REST
   reference): the captions' `input_ids` and `attention_mask`, the target media (`target_video_bytes` with
   `target_video_row`, `target_image_bytes` with `target_image_row`), and per row `num_cond_frames`, `is_image` and
   `fps`, with the `flow_matching` loss, whose config holds the training `resolution`. The job encodes the media to
   latents.

Each time a row is trained on, it draws as NVIDIA's `vision_sft_nano` does:

- A video row's conditioning: text-to-video (no conditioning frame) with probability 0.7, image-to-video (the
  first latent frame given) with 0.2, video-to-video (the first two) with 0.1. Image rows are text-to-image.
- Caption dropout: with probability 0.1 the whole caption is emptied, and the row trains unconditional generation.

Each caption is sent as a chat turn, as NVIDIA's training frames it: the caption (at most 2,048 tokens) as the only,
user, message, with no system message, followed by the assistant's generation prompt
(`<|im_start|>user\n{caption}<|im_end|>\n<|im_start|>assistant\n`). A dropped caption is the same framing around an
empty caption. Each video row also carries the rate its frames are taken at: the clip's own frame rate, at most 30
frames per second. A video file with no frame rate is refused before the job is created.

The draws are seeded by `seed=`, the step and the row's position in it, so a run with the same seed repeats them.

A clip has `1 + (frames - 1) // 4` latent frames (counted at no more than 30 frames per second), and at least one
must stay noisy. When a draw asks for more conditioning frames than a short clip holds, the run lowers it to the
most the clip holds (a 5-frame clip, 2 latent frames, takes at most 1; a single frame takes 0) and keeps training.
NVIDIA's code does not show how it handles such a clip, so this is the recipe's choice.

## Run

From the repository root, after the [examples prerequisites](../../README.md#prerequisites):

```bash
uv pip install chz av pillow huggingface_hub transformers
python -m recipes.sft_quickstart.cosmos3_generator.train
```

The run downloads the RoboVQA pairs and clips, builds 16 rows (even pairs are videos, the clip re-encoded at 4
frames per second; odd pairs are images, the clip's middle frame), creates one job from the catalog's
standard-context generator LoRA file for H200 (8 H200 GPUs; check capacity with `cortex-training capacity`), and
trains 150 steps of 8 rows. It then saves a weights-only checkpoint.

Your own rows, at 480p:

```bash
python -m recipes.sft_quickstart.cosmos3_generator.train train_data=rows.jsonl resolution=480
```

`rows.jsonl` holds one `{"video": "clip.mp4", "caption": "..."}` or `{"image": "still.png", "caption": "..."}`
object per line; relative paths are taken from the file's folder. Every row of the file trains, cycled through;
`num_rows=` takes that many from the start. Before it submits the job, the run loads the tokenizer and checks every
row against the limits in [Data](#data); it reads each row's media file when the row's step runs.

From Python, the same run is:

```python
from recipes.sft_quickstart.cosmos3_generator import train

train.main(train.Config(train_data="rows.jsonl", lora=False))
```

## The two jobs

Both take their optimizer and schedule from NVIDIA's Cosmos3-Nano configs
([cosmos-framework](https://github.com/NVIDIA/cosmos-framework)): AdamW, betas (0.9, 0.95), eps 1e-6, no weight
decay, gradient clipping 0.1, and a linear warmup from 0 over 50 steps, then a cosine decay to 0 at the end of the
cycle. A run longer than the cycle stays at 0 after it, as NVIDIA's scheduler does.

| | LoRA (`lora=true`, default) | Full (`lora=false`) |
|---|---|---|
| NVIDIA config | the video LoRA example | `vision_sft_nano` |
| Trains | rank 32, alpha 64, dropout 0 adapters on the tower's attention (`q_proj_moe_gen`, `k_proj_moe_gen`, `v_proj_moe_gen`, `o_proj_moe_gen`) and MLP (`mlp_moe_gen.gate_proj`, `up_proj`, `down_proj`) | every weight of the tower: `moe_gen`, `time_embedder`, `vae2llm`, `llm2vae` |
| Learning rate | 5e-4 | 1e-4 |
| Rows per step | 8 | 16 |
| Steps, schedule cycle | 150, 200 | 500, 1000 |

The full job lists the trained parameter groups as `training_config.cosmos3_generator.trainable_keys`; every
other weight is frozen. Both jobs set `max_seq_len` 45,056, NVIDIA's packing budget; the `cosmos3_generator`
loader does not read it, so it limits no row.

### Where the service differs from NVIDIA's runs

The service cannot follow these parts of NVIDIA's configs, so a run here is not the same run:

- **No EMA.** NVIDIA's full job keeps an exponential moving average of the weights (rate 0.1) and evaluates it;
  the service trains and saves the weights themselves. Its LoRA example has EMA off, as here.
- **Gradient clipping without `force_finite`.** NVIDIA clips to norm 0.1 and replaces non-finite gradients; the
  service clips to 0.1 only.
- **No activation checkpointing.** NVIDIA checkpoints every layer (full) or selected ones (LoRA); the generator jobs
  run without it (`activation_checkpointing` false), so a step needs more GPU memory.
- **No `torch.compile`.** NVIDIA compiles the full job's model; the generator jobs run it uncompiled.
- **Fixed rows per step.** NVIDIA packs rows up to 45,056 tokens per GPU, so its rows per step vary; here each step
  has a fixed number of rows (`train_batch_size`).
- **No caption metadata.** NVIDIA appends the clip's duration, frame rate and resolution to each caption; the
  recipe sends the caption text without them, in its chat framing.
- **The job reads the frames.** Which frames of a clip train (NVIDIA takes the first ones, at no more than 30
  frames per second) and the resizing are the job's, at the training resolution.

## Service requirements

- The training sub-job takes `model_provider` `cosmos3_generator` (with its `cosmos3_generator` options) and the
  `flow_matching` loss. Without them the job is refused when it is created.
- Forward/backward takes generation batches (`loss_fn` `flow_matching`): caption ids, the target videos and images
  (`target_*` leaves), `num_cond_frames`, `is_image` and `fps`, with `resolution` in the loss config. The job
  encodes the media to latents and draws the noise levels.

## Options

| Argument | Default | Meaning |
|---|---|---|
| `lora=` | true | LoRA (true) or full fine-tuning of the generation tower (false) |
| `context=`, `hardware=` | `standard`, `h200` | Which catalog files to use |
| `lr=`, `train_batch_size=`, `max_seq_len=` | from the job (`max_seq_len` 45056) | Override the job for this run |
| `max_steps=` | 150 (LoRA), 500 (full) | Steps |
| `lr_schedule=`, `warmup_ratio=`, `warmup_start_ratio=`, `min_lr_ratio=`, `lr_cycle_steps=` | `cosine`, 0.25, 0, 0, 200 (LoRA); `cosine`, 0.05, 0, 0, 1000 (full) | The runner's schedule over the job's rate; the cycle can run past `max_steps` |
| `train_data=` | none (RoboVQA) | A JSON Lines file of `video` or `image` rows with a `caption` |
| `num_rows=` | every row of `train_data`, else 16 | Training rows, from the start of the data, cycled through |
| `resolution=` | `256` | Training resolution: `256`, `480` or `720` |
| `seed=` | 0 | Seeds each row use's conditioning and caption-dropout draws |
| `cache_dir=` | `/tmp/cortex-training-recipes/cosmos3-generator-sft/data` | Where the dataset is downloaded |
| `job_id=` | none | Attach to a running job; other settings come from the job the run would build, so keep them matching |
| `wandb_project=`, `sf_tracking=` | none, false | Metrics logging, as in the other examples |

## Expected results

Each step logs `train_loss`, the flow-matching loss (the mean squared error of the predicted velocity), and the
step's `learning_rate`. The loss is noisy from step to step, since each step draws new noise levels; it trends
down over the run. Metrics are written under `log_path`.

## Data

The default rows come from the RoboVQA part of
[NVIDIA's Cosmos-Reason1 RL dataset](https://huggingface.co/datasets/nvidia/Cosmos-Reason1-RL-Dataset)
(its training split), downloaded at the revision in `recipes/robovqa.py`, as in the Cosmos3 recipe. The dataset
is by NVIDIA and is licensed under [CC-BY-4.0](https://creativecommons.org/licenses/by/4.0/). Its pairs are
questions, not captions: each row's caption is the question followed by its answer's text, a stand-in that shows
the loop. Use `train_data=` with real captions for a useful model.

A `train_data=` file's rows are checked before the job is created, and a row that breaks one of these limits stops
the run with a `ValueError` naming the file and line (or the row):

- each line is a JSON object with one of `video` or `image` (a file path) and a non-empty `caption`;
- each media file exists and holds at most 256 MiB (268435456 bytes), the server's limit on one target item;
- each video has a frame rate and at most 253 frames, read from its container header: the server stops decoding a
  target video past 253 frames and refuses it, so send a longer clip sampled to at most 253 frames.

The server's limits on generation batches are in the
[REST reference](../../../docs/reference/rest-api.md#107-generation-batches-flow-matching).
