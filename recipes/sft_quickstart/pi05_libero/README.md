# pi0.5 LIBERO Fine-Tuning (experimental)

Fine-tune the pi0.5 base policy, [`lerobot/pi05_base`](https://huggingface.co/lerobot/pi05_base),
on the LIBERO manipulation benchmark, with LoRA or full-parameter training and the settings of
openpi's `pi05_libero` config. pi0.5 is a vision-language-action model: a PaliGemma prefix
reads the camera images, the task and the robot state, and an action expert predicts the next
50 actions with a flow-matching loss.

Experimental: the batches are checked offline against the Hugging Face `PI05Processor` (prompt,
actions) and LeRobot's image preprocessing. On the service, the recipe's LoRA and full fine-tuning
runs have trained on LIBERO, each with a training loss that stayed below its own control run
at `lr=0` (whose weights do not move); see [Expected results](#expected-results)
for the LIBERO score. The recipe is not marked validated yet (`last_validated` is null in
[`example.yaml`](example.yaml) and in the catalog).

## What a step sends

Each step sends `train_batch_size` frames as one forward-backward request with the loss
`pi05_flow` and its `action_dim`, the dataset's action width (7 for LIBERO), so the loss
compares only those of the 32 padded action dimensions; then it steps the optimizer. Per frame ([`task.py`](task.py)):

| Key | Shape | What |
|---|---|---|
| `pi05_observation_images` | `[n_cam, 3, 224, 224]` | One slot per name in `cameras=` (1 to 3; pi0.5 has three: base, left wrist, right wrist), each resized to fit 224 x 224 and scaled to [-1, 1] (see [Images](#images)). LIBERO's two cameras by default |
| `pi05_observation_image_mask` | `[n_cam]` bool | False for an empty slot |
| `pi05_actions` | `[50, 32]` | The frame's action and the 49 after it in its episode, mapped to [-1, 1] with the dataset's `q01` and `q99` quantiles, zero-padded |
| `pi05_action_is_pad` | `[50]` bool | True past the episode's end (those steps repeat its last action, as LeRobot does) and from step `action_horizon` on |
| `input_ids`, `attention_mask` | `[L]` | 256 `<image>` tokens per present camera, `<bos>`, then `Task: {task}, State: {state in 256 bins};\nAction: `, right-padded |

The default sends LIBERO's two cameras in the base and left-wrist slots and no third slot.
openpi fills the third (right wrist) with a masked empty image; the model encodes every slot
but reads image features only for the present ones, so an empty slot changes neither the loss
nor the predicted velocity, and costs a third more upload and vision compute. LeRobot's pi0.5
adds no empty slot by default either (`empty_cameras=0`). Name an empty slot with an empty name,
as in `cameras=observation.images.image,observation.images.image2,`.

The prompt is the one `PI05Processor` (transformers 5.25.0) builds: underscores and newlines in
the task become spaces, and the state, normalized with its own quantiles, is cut into 256 bins
over [-1, 1]. `L` is 256 tokens per present camera plus `max_text_tokens` (200, LeRobot's and
openpi's text budget), 712 for LIBERO; a longer prompt is refused rather than cut. The state
reaches the model only through the prompt, so the batch has no state tensor.

[`rows.py`](rows.py)'s `build_batch` builds the same one-sample batch from a frame already read
(camera images, state, task, action chunk and the dataset's quantiles), through the same code,
to check batches without a LeRobot dataset.

### Images

`image_resize=lerobot` (default) preprocesses as pi0.5 was trained: LeRobot's
`resize_with_pad_torch`, a copy of openpi's, run in the model on the float frame in [0, 1]. It
resizes to fit 224 x 224 with the aspect ratio kept (bilinear, in float32 with no rounding to
uint8), pads black bars centred on both sides, then scales to [-1, 1], so the bars and an empty
slot are -1. LIBERO's 256 x 256 frames are resized to
224 x 224 without bars; a 360 x 640 frame becomes 126 x 224 with 49 black rows above and below.
`image_resize=transformers` follows `PI0ImageProcessor` instead: bicubic with antialiasing, and
the padding (bottom and right only) added after scaling, so it is 0 (grey), as is an empty slot.

## Setup

```bash
uv pip install -e .
uv pip install chz pyarrow pandas pillow datasets transformers==5.25.0
uv pip install av  # only for the video copy, lerobot/libero

# The data: HuggingFaceVLA/libero stores the camera images in the parquet files.
hf download HuggingFaceVLA/libero --repo-type dataset --local-dir ~/data/libero
```

[`lerobot/libero`](https://huggingface.co/datasets/lerobot/libero) holds the same frames with
the cameras as AV1 videos, decoded with PyAV (slower). Both are LeRobot format `v3.0`; another
format is refused. The tokenizer is PaliGemma's, `google/paligemma-3b-pt-224`, which is gated on
Hugging Face: accept its terms and log in with `hf auth login` first.
`lerobot/pi05_base` ships no tokenizer. The recipe was checked against `lerobot/pi05_base` revision
`22c30e5b34f9e7ab738b1b34fc2fc5ecfe2d28f0` and transformers 5.25.0, whose `PI05Processor` it matches.

## Run

The default is full-parameter training on eight H200s, openpi's `pi05_libero` settings:

```bash
python -m recipes.sft_quickstart.pi05_libero.train data=~/data/libero

# LoRA on the action expert
python -m recipes.sft_quickstart.pi05_libero.train data=~/data/libero lora=true

# A short smoke run
python -m recipes.sft_quickstart.pi05_libero.train data=~/data/libero \
  max_steps=20 warmup_steps=5 train_batch_size=8
```

## Options

| Argument | Default | Meaning |
|---|---|---|
| `data=` | required | A local LeRobot `v3.0` dataset directory |
| `cache_dir=` | the Hugging Face cache | Where the memory-mapped copy of the parquet images goes (about the size of the data) on first use |
| `model=`, `context=`, `hardware=`, `lora=` | `lerobot/pi05_base`, `standard`, `h200`, `false` | Which catalog file to use |
| `lr=`, `train_batch_size=`, `max_seq_len=` | from the job: 5e-5, 256, 1,024 | Override the job for this run. `lr` is the peak |
| `max_steps=` | 30,000 | Training steps |
| `warmup_steps=`, `decay_steps=`, `decay_lr=` | 10,000, 1,000,000, the peak | openpi's warmup and cosine schedule; the defaults hold the peak after warmup |
| `action_horizon=` | 50 | Supervised steps per chunk; the rest are marked in `pi05_action_is_pad`. 10 is openpi's `pi05_libero` loss |
| `cameras=` | `observation.images.image,observation.images.image2` | The dataset feature of each of 1 to 3 slots; an empty name is an empty slot |
| `tokenizer=` | `google/paligemma-3b-pt-224` | The PaliGemma tokenizer |
| `max_text_tokens=` | 200 | Text budget of the prompt after the image tokens |
| `image_resize=` | `lerobot` | LeRobot's and openpi's image preprocessing, or `transformers` (see [Images](#images)) |
| `image_dtype=` | `bfloat16` | `float32` is the processor's dtype; `bfloat16` halves the upload: the images are about 154 MB a step at batch 256 with two cameras (77 MB per slot) |
| `seed=` | 0 | Frame order: shuffled passes over every frame |
| `save_every=` | 0 | Also save a `save_type` checkpoint every N steps |
| `save_type=` | `weights-only` | The type of the `save_every` checkpoints; `resumable` also holds the optimizer state (see [Resume a cut run](#resume-a-cut-run)). The final checkpoint is always weights-only |
| `resume_job_id=`, `resume_checkpoint_id=` | none | Create the job from this job's resumable checkpoint |
| `start_step=` | 0 | The step the run starts at: the step the resumable checkpoint was saved at |
| `job_config=` | none | Use this job file instead of the catalog and `overrides.json` |
| `wandb_project=`, `sf_tracking=` | off | [Experiment tracking](../../../docs/guides/operations/wandb.md) |

The job is built as described in
[How a recipe builds its job](../../README.md#how-a-recipe-builds-its-job).
[`overrides.json`](overrides.json) ships empty: the catalog file carries the `pi05` model
provider, SDPA attention, the batch, the learning rate and openpi's AdamW settings.

### Resume a cut run

openpi's settings are 30,000 steps at batch 256; save `resumable` checkpoints
(`save_every=1000 save_type=resumable`) so that a run that was cut can restart. A resumable checkpoint
holds the weights and the optimizer state; the job's checkpoint list shows each one's step.
Restart in a new job from the last one, with the job, the checkpoint and its step:

```bash
python -m recipes.sft_quickstart.pi05_libero.train data=~/data/libero save_every=1000 save_type=resumable \
  resume_job_id=<job id> resume_checkpoint_id=<checkpoint id> start_step=<step>
```

Keep every other setting as it was: `max_steps`, the batch, the rates, `seed` and the data,
because the run sends each step's learning rate itself and takes the frames of step N from
`frame_order(...)` at `N * train_batch_size`. The new job must have the same GPU count as the
one that saved the checkpoint. The steps after the checkpoint are trained again, and if the job's
first step does not report `start_step + 1` (it restored another step) the run stops.

## Recipe

From openpi's `pi05_libero` (`src/openpi/training/config.py`) and
`src/openpi/training/optimizer.py`:

| Setting | openpi | Here |
|---|---|---|
| Batch | 256 | 256 (`train_batch_size`) |
| Learning rate | linear warmup from 5e-5 / 10,001 over 10,000 steps, then 5e-5 | The same, sent with each step |
| Optimizer | AdamW, betas (0.9, 0.95), eps 1e-8, weight decay 1e-10, gradient norm clipped at 1 | The same (catalog file) |
| Steps | 30,000 | 30,000 |
| Action horizon | 10 | All 50 steps of the model's chunk, as LeRobot's pi0.5 trains; `action_horizon=10` supervises openpi's 10 |
| EMA of the weights | 0.999 | None: the service keeps no moving average, so `ema_decay=` is refused |
| State in the prompt | no (`discrete_state_input=False`) | yes, as `PI05Processor` and LeRobot's pi0.5 build it |

The LoRA file (rank 16, alpha 16) adapts the action expert's `q_proj` and `v_proj` and the
action and time projections, the targets of LeRobot's pi0.5 LoRA default.

## Expected results

Each step logs `train_loss` (the step's flow-matching loss), `action_steps` (the supervised
action steps in the batch), `lr` and the optimizer's metrics, and the run ends with a
weights-only checkpoint. Evaluating the policy in the LIBERO simulator happens outside the
service: there is no sampling job for action models.

LIBERO, full fine-tuning (the default), at step 30,000: 1,845 of 2,000 episodes
succeed (0.9225), against 1,914 of 2,000 (0.957) for
[`lerobot/pi05_libero_finetuned`](https://huggingface.co/lerobot/pi05_libero_finetuned) on the
same simulator, seeds and protocol (all four suites, 50 initial states per task, 2,000
episodes). The gap is open. The known differences from openpi's recipe are listed in
[Recipe](#recipe): there is no EMA of the weights, the loss covers all 50 action steps
where openpi supervises 10, and the state is in the prompt. A second run, continued from the
default run's step-24,000 checkpoint with the rate decayed on a cosine from 5e-5 to 2.5e-6 at
step 30,000 (a schedule the options above don't express in one run), reached 1,868 of 2,000
(0.934), against the default run's 0.9225. Both are single runs. It's still short of the
reference, so the default schedule stays openpi's. The LoRA file has no LIBERO score yet.

## Loading the trained policy

[`policy.py`](policy.py) loads a downloaded weights-only checkpoint (`uv pip install peft`
too). A LoRA run's checkpoint holds the base at its root and the adapter under `default/`;
a full-weight run's holds the trained weights.

```python
from recipes.sft_quickstart.pi05_libero.policy import load_full, load_policy, sample_actions

model = load_policy("~/pi05_base", "checkpoint")  # LoRA: a local snapshot of the base, and the checkpoint (or its default/)
model, report = load_full("checkpoint")  # full weights; a missing weight is refused
actions = sample_actions(model, batch)  # [B, 50, 32], in the batch's normalized action space
```

`load_policy` places every adapter tensor by its name and refuses one that fits no LoRA
weight of the model. `PeftModel.from_pretrained` is not used: at transformers 5.25.0 and
peft 0.21.3 it renames the adapter with transformers' pi0 checkpoint conversion, which
leaves the `action_in_proj` adapter unloaded with only a warning. `batch` is the recipe's
batch (`Pi05Batcher.batch` or `rows.build_batch`); `sample_actions` runs the model's own
`sample_actions` (10 denoising steps).
