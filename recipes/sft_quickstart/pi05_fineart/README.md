# pi0.5 FineART Fine-Tuning (experimental)

Fine-tune the pi0.5 base policy, [`lerobot/pi05_base`](https://huggingface.co/lerobot/pi05_base),
on [FineART](https://huggingface.co/datasets/lerobot/FineART) (cc-by-4.0), a bimanual dataset from a
Trossen Stationary AI robot, with LoRA or full-parameter training and the settings of openpi's
`pi05_aloha_pen_uncap` config, then score it against the base on held-out episodes.

The batches, the `pi05_flow` loss, the training loop and the policy loader are the
[pi0.5 LIBERO recipe's](../pi05_libero/README.md); this folder adds what FineART needs: the fixed
train and held-out episodes, a reader that takes only those episodes from FineART's shared data
files, a fetch script that downloads only them, and an open-loop evaluation. Experimental: the
batches are checked offline against the Hugging Face `PI05Processor`, but no run on the service has
been validated yet (`last_validated` is null in [`example.yaml`](example.yaml)).

## The data

FineART (revision `15746b76ddc21ffd38d73888fefe2e7a1496385b`) has 40,543 episodes of 151 tasks
at 30 fps, four 360 x 640 cameras, and a 14-dimensional state and action (7 per arm: five arm joints,
`gripper` and `gripper_finger`), in LeRobot format `v3.0`. The recipe uses:

| Split | File | Episodes | Tasks | Frames |
|---|---|---|---|---|
| Train | [`train_subset_episodes.json`](train_subset_episodes.json) | 3,096 (up to 25 per task) | 151 | 18.4 million (170 hours) |
| Held-out | [`heldout_episodes.json`](heldout_episodes.json) | 277 (2 per task) | 141 | 1.7 million |

The splits are seeded per task and share no episode; the 10 tasks with a single episode have no
held-out episode. The data parquet files hold about 192 episodes each from both splits, so
`FineArtDataset` reads only the frames of the episodes it's given, by `episode_index`.

Per frame ([`data.py`](data.py)):

- **Cameras:** `cam_high` in the base slot and `cam_left_wrist` and `cam_right_wrist` in the wrist
  slots, as openpi's ALOHA policy feeds them; `cam_low` is not used. Each 360 x 640 frame is resized to
  126 x 224 with 49 black rows above and below (`image_resize=lerobot`, the preprocessing pi0.5 was
  trained with; see the LIBERO recipe's [Images](../pi05_libero/README.md#images)).
- **Prompt:** `Task: {task}, State: {14 state bins};\nAction: ` with the episode's task from
  `meta/tasks.parquet`. `prompt=task+subtask` appends the subtask active at the frame (from the
  `language_persistent` column), an experiment rather than a vendor setting.
- **Actions:** the frame's action and the 49 after it, mapped to [-1, 1] with the dataset's `q01`
  and `q99`, zero-padded to 32; the loss compares the first 14 (`action_dim` 14, the width of
  `action` in `meta/info.json`).

## Setup and download

```bash
uv pip install -e .
uv pip install chz pyarrow pandas pillow datasets av huggingface_hub transformers==5.25.0 peft

# The plan for the held-out episodes, without downloading them
python -m recipes.sft_quickstart.pi05_fineart.fetch root=~/data/fineart split=heldout max_bytes=20e9 dry_run=true
# Then the download
python -m recipes.sft_quickstart.pi05_fineart.fetch root=~/data/fineart split=heldout max_bytes=20e9
python -m recipes.sft_quickstart.pi05_fineart.fetch root=~/data/fineart split=train max_bytes=200e9
```

[`fetch.py`](fetch.py) downloads only the named episodes (`split=`, `episodes=` or `limit=`):
the metadata, each episode's video file for the three cameras, and each episode's rows, read from the
Hub's data files by range requests (one row group per episode) into local data files of the same
names. It first plans every file and its bytes, refuses a plan over `max_bytes`, and with
`dry_run=true` only logs the plan. Each run appends the files it wrote, with their sizes and
SHA-256, to the copy's `MANIFEST.md`. The train split's three cameras are about 150 GB; the
held-out split's about 14 GB. The tokenizer is PaliGemma's (`google/paligemma-3b-pt-224`, gated
on Hugging Face: accept its terms and log in with `hf auth login`).

## Run

```bash
python -m recipes.sft_quickstart.pi05_fineart.train data=~/data/fineart

# LoRA on the action expert
python -m recipes.sft_quickstart.pi05_fineart.train data=~/data/fineart lora=true

# A short smoke run on 20 train episodes
python -m recipes.sft_quickstart.pi05_fineart.train data=~/data/fineart limit=20 \
  max_steps=20 warmup_steps=5 train_batch_size=8
```

The options are the LIBERO recipe's ([Options](../pi05_libero/README.md#options)) with these
defaults and additions:

| Argument | Default | Meaning |
|---|---|---|
| `data=` | required | A local FineART copy (from `fetch.py`) |
| `split=` | `train` | `train` or `heldout` |
| `episodes=` | none | Comma-separated episode indices, instead of the split |
| `limit=` | none | Only the first N episodes, one task at a time |
| `prompt=` | `task` | `task`, or `task+subtask` |
| `cameras=` | `cam_high`, `cam_left_wrist`, `cam_right_wrist` | The dataset feature of each slot |
| `lr=`, `train_batch_size=` | 2.5e-5, 64 | openpi's `pi05_aloha_pen_uncap` peak rate and batch |
| `max_steps=` | 12,000 | Training steps (openpi's 20,000; see [Recipe](#recipe)) |
| `warmup_steps=`, `decay_steps=`, `decay_lr=` | 1,000, 30,000, 2.5e-6 | openpi's default cosine schedule |

### Resume a cut run

The run goes through the LIBERO recipe's loop, so a cut run restarts as described in
[Resume a cut run](../pi05_libero/README.md#resume-a-cut-run). The settings here are 12,000
steps at batch 64; save resumable checkpoints, and restart in a new job from the last one:

```bash
python -m recipes.sft_quickstart.pi05_fineart.train data=~/data/fineart save_every=1000 save_type=resumable \
  resume_job_id=<job id> resume_checkpoint_id=<checkpoint id> start_step=<step>
```

Keep `split`, `episodes`, `limit`, `prompt` and `cameras` as they were too, with the rates, the batch
and `seed`: they decide the frames of each step.

## Recipe

From openpi's `pi05_aloha_pen_uncap` (`src/openpi/training/config.py`), a pi0.5 fine-tune from
`pi05_base` on a LeRobot dataset with FineART's camera names, and the defaults of its
`TrainConfig` and `src/openpi/training/optimizer.py`:

| Setting | openpi | Here |
|---|---|---|
| Batch | 64 | 64 (`train_batch_size`) |
| Learning rate | linear warmup from 2.5e-5 / 1,001 over 1,000 steps, cosine decay to 2.5e-6 at step 30,000 | The same, sent with each step |
| Optimizer | AdamW, betas (0.9, 0.95), eps 1e-8, weight decay 1e-10, gradient norm clipped at 1 | The same (catalog file) |
| Steps | 20,000 | 12,000: every run here went unstable after about step 12,000 (below) |
| Cameras | `cam_high`, `cam_left_wrist`, `cam_right_wrist` | The same |
| Actions | deltas for the first 6 of each arm's 7 dimensions, the 7th absolute; ALOHA joint flips (`adapt_to_pi`) | Absolute actions, as LeRobot's pi0.5 trains; no flips |
| EMA of the weights | 0.99 | None: the service keeps no moving average |
| Master weights | JAX training state (not compared here) | fp32 (`fp32_masters` in [`overrides.json`](overrides.json)); bf16 compute |

openpi trains 20,000 steps in JAX. Here every run went unstable after about step 12,000 (the median
gradient norm up from about 0.086, spikes to 22, the loss from 0.025 to 0.035 and above), with bf16
or fp32 master weights, at two learning rates and with clipping at 1.0 or 0.25, and every run was
clean through step 12,000, so the recipe stops there on the same schedule. The cause is not identified.

Every frame of the named episodes is a training sample, including the idle ones that
`meta/sampling/sampling_index.npz` strips (3% of FineART's frames).

## Held-out evaluation

FineART has no simulator, so [`eval_heldout.py`](eval_heldout.py) scores the policy open loop: on
held-out episodes it samples a 50-step chunk from a start frame with the policy's own sampler
(10 denoising steps) and compares it with the 50 recorded actions.

```bash
# The base alone, on 20 held-out episodes (CPU is enough; slow)
python -m recipes.sft_quickstart.pi05_fineart.eval_heldout data=~/data/fineart base=~/pi05_base \
  limit=20 max_chunks_per_episode=2

# The base against a LoRA run's checkpoint, or a full-weight one (full=checkpoint)
python -m recipes.sft_quickstart.pi05_fineart.eval_heldout data=~/data/fineart base=~/pi05_base \
  adapter=checkpoint limit=None max_chunks_per_episode=4 device=cuda output=heldout.json
```

- **Start frames:** every 50th frame of the episode's idle-free segments in
  `meta/sampling/sampling_index.npz`, at most `max_chunks_per_episode` of them, spread over the episode.
- **Noise:** each chunk's starting noise is fixed by `seed=` and the start frame, so every policy is
  sampled from the same noise.
- **Metric** ([`metric.py`](metric.py), `heldout_error`): the predicted chunk is mapped back to
  FineART's units, and both it and the recorded chunk are normalized with the action quantiles
  (`2 (x - q01) / (q99 - q01) - 1`); L1 is the mean absolute difference over the 14 dimensions and
  the steps before the episode's end, L2 the root mean square per dimension, averaged. One unit is
  half the `q01` to `q99` range of a dimension.
- **Report:** per policy, the pooled L1 and L2, the mean of the per-episode L1 with its standard
  error over episodes, the mean over tasks of the per-task L1, and the mean per-episode difference
  to the base with its standard error. `hold` (the state at the start frame held for 50 steps) is a
  baseline any policy should beat.

The policy is loaded with the LIBERO recipe's [`policy.py`](../pi05_libero/README.md#loading-the-trained-policy):
`load_full` for the base and full-weight checkpoints, `load_policy` for a LoRA adapter.
