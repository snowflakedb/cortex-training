# Cosmos3-Nano SFT on image and video

Fine-tune the reasoner of [NVIDIA Cosmos3-Nano](https://huggingface.co/nvidia/Cosmos3-Nano), with LoRA or every
language-model weight, on robot video question answering, with image and video rows. It runs on the shared SFT loop in [`runner.py`](../runner.py),
like the conversational example. The example is in this folder: `train.py` is the entry point and `task.py` builds
the rows from [`recipes/robovqa.py`](../../robovqa.py) (see [Data](#data)).

## How a row is built

The task builds each row's prompt by hand, in Cosmos3-Nano's chat format (Qwen-VL's): a user turn around one
image or video, sent as its encoded file in a chunked prompt
([`ModelInput`](../../../docs/reference/rest-api.md#chunked-modelinput-prompts)), and the answer's tokens. It hands
them to the runner with the task's `media_example()` hook, and the runner:

1. Builds the job with a sampling sub-job beside the training one (the catalog's inference file with its
   training file, LoRA or full-parameter, as for RL).
2. Sends each step's prompts to the sampling sub-job as one generate of one token. The sampler expands each item
   into the model's media tokens and returns the expanded ids (`prompt_token_ids`).
3. Trains on each row as those ids then the answer (`recipes.utils.sequence_from_rollout`), only the answer's
   tokens weighted, with the item's encoded bytes in the batch (`recipes.utils.media_batch_inputs`) and the
   sampling sub-job's media settings as the frame's `media_processing`, so the trainer decodes and processes
   the item as the sampler does and finds the same number of media tokens.

## Run

From the repository root, after the [examples prerequisites](../../README.md#prerequisites):

```bash
uv pip install chz datasets av pillow huggingface_hub transformers
python -m recipes.sft_quickstart.cosmos3.train
```

The run downloads the RoboVQA pairs and clips, builds eight rows from the first eight pairs (even pairs are video
rows, the clip re-encoded as H.264 High, yuv420p, at 4 frames per second; odd pairs are image rows, the clip's
middle frame as PNG), creates one job from the catalog's standard-context LoRA files for H200 (10 H200 GPUs; check
capacity with `cortex-training capacity`), and trains 8 steps of 8 rows (the job's `train_batch_size`) at the
job's rate on every step (`lr_schedule=constant`). It then saves a weights-only checkpoint and prints a command
that serves it.

Other settings:

```bash
python -m recipes.sft_quickstart.cosmos3.train num_rows=16 num_eval_rows=8 eval_every=4 max_steps=16 lr=5e-5
```

## Full-parameter fine-tuning

```bash
python -m recipes.sft_quickstart.cosmos3.train lora=false
```

`lora=false` builds the job from the catalog's full-parameter training and inference files, so no sub-job carries
a `peft_config`, and uses NVIDIA's Cosmos3-Nano reasoner full-SFT settings
([cosmos-framework](https://github.com/NVIDIA/cosmos-framework)'s `videophy2_sft_nano`): AdamW lr 1e-6, betas
(0.9, 0.95), weight decay 0.1 ([`overrides-full.json`](overrides-full.json)), gradient clipping 1.0, and 50 steps
warmed up from 0.05x over 5, then a cosine decay toward 0.1x. The saved checkpoint holds the whole model.

## Service requirements

- Generate takes chunked prompts with `encoded_text`, `image` and `video` chunks on a sampling sub-job whose
  model takes images and videos, and returns each media prompt's `prompt_token_ids`. Without them the first
  generate answers 400, or the run stops with "the sampler did not take its media".
- Forward/backward takes media as encoded bytes (`image_bytes`, `video_bytes` with `image_row_ids`,
  `video_row_ids`) and the frame's `media_processing`
  ([REST API section 10.6](../../../docs/reference/rest-api.md#106-media-in-training-batches)) on a training
  sub-job whose model takes images and videos. Without them the first step answers 400.
- A full run (`lora=false`) needs a trainer that freezes Cosmos3-Nano's vision tower in a full-parameter job: the
  model runs its vision tower only on rows with an image or a video, so a trainable tower would get gradients on
  some GPUs and not others.

## Options

| Argument | Default | Meaning |
|---|---|---|
| `lora=` | true | LoRA (true) or full-parameter (false) training |
| `context=`, `hardware=` | `standard`, `h200` | Which catalog files to use |
| `lr=`, `train_batch_size=`, `max_seq_len=` | from the job | Override the job for this run |
| `max_steps=` | 8 (LoRA), 50 (full) | Steps |
| `lr_schedule=`, `warmup_ratio=`, `warmup_start_ratio=`, `min_lr_ratio=` | `constant`, 0, none, 0 (LoRA); `cosine`, 0.1, 0.05, 0.1 (full) | The runner's schedule over the job's rate |
| `num_rows=` | 8 | Training rows, from the start of the split, cycled through |
| `num_eval_rows=`, `eval_every=` | 0, 0 | Held-out rows after the training ones, and how often their `valid_nll` is logged |
| `cache_dir=` | `/tmp/cortex-training-recipes/cosmos3-sft/data` | Where the dataset is downloaded |
| `job_id=` | none | Attach to a running job with a training and a sampling sub-job. The media settings sent with each batch are read from it; other settings come from the job the run would build, so keep them matching |
| `wandb_project=`, `sf_tracking=` | none, false | Metrics logging, as in the other examples |

## Expected results

Each step logs `train_nll`, the mean loss of the answer tokens. With the same rows repeated, it falls over the 8
steps. Metrics are written under `log_path`.

## Data

The rows come from the RoboVQA part of
[NVIDIA's Cosmos-Reason1 RL dataset](https://huggingface.co/datasets/nvidia/Cosmos-Reason1-RL-Dataset)
(`robovqa/robovqa_rl_qa_pairs.json` and `robovqa/clips.tar.gz`, its training split), downloaded at the revision
in `recipes/robovqa.py` (`HF_REVISION`); the run logs the commit it read. The dataset is by NVIDIA and is licensed
under [CC-BY-4.0](https://creativecommons.org/licenses/by/4.0/). The example re-encodes its clips and takes still
frames from them; it uses no other split. Each question is followed by its options (`A. ...`), and the answer is
the letter and its option (`B. no`).
