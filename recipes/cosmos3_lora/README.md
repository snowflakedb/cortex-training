# Cosmos3-Nano LoRA and full fine-tuning on image and video

Fine-tune the reasoner of [NVIDIA Cosmos3-Nano](https://huggingface.co/nvidia/Cosmos3-Nano) with LoRA, or every
weight of its language model (`lora=false`, see [Full-parameter fine-tuning](#full-parameter-fine-tuning)), on robot
video question answering, with image and video rows, then sample with the trained weights. The job is built from
the model catalog (`model-catalog/models/cosmos3-nano/`): the training-LoRA file trains, and the inference-LoRA
file samples. The example is in this folder: `train.py` is the entry point, `data.py` downloads and builds the rows,
`media.py` encodes the media and builds the prompts and training batches, and `loop.py` runs the steps.

## Run

From the repository root, with a connection profile set up by `cortex-training login` (see
[Prerequisites](../README.md#prerequisites)):

```bash
uv pip install -e .
uv pip install chz av pillow huggingface_hub transformers
python -m recipes.cosmos3_lora.train
```

The run:

1. Downloads the RoboVQA question and answer pairs and their clips (see [Data](#data)), and builds nine rows from
   the first nine pairs: even pairs are video rows (the clip re-encoded as H.264 High, yuv420p, at 4 frames per
   second), odd pairs are image rows (the clip's middle frame, as PNG). The last row is held back for sampling.
2. Creates one job with a training and a sampling sub-job from the catalog's standard-context LoRA training and
   LoRA inference files for H200 (10 H200 GPUs). Check capacity first with `cortex-training capacity`.
3. Sends each training row's prompt, with its image or video, to the sampling sub-job, which expands the media
   into the model's media tokens (`prompt_token_ids`).
4. Trains 8 LoRA steps of 8 rows (the job's `train_batch_size`). Each training batch carries the rows' encoded images and videos, not pixels,
   and the sampling sub-job's media settings, so the trainer decodes and processes them as the sampler does. Only
   the answer tokens are trained.
5. Saves the adapter as a weights-only checkpoint, syncs it to the sampling sub-job, and samples the held-back
   row there, then starts a LoRA inference job from the checkpoint and samples the same row from it.

Other settings:

```bash
python -m recipes.cosmos3_lora.train num_rows=17 batch_size=8 max_steps=16 lr=5e-5
```

## Full-parameter fine-tuning

```bash
python -m recipes.cosmos3_lora.train lora=false
```

runs the same steps without an adapter. The job is built from the catalog's full-parameter files
(`h200-training-full.json` trains, `h200-inference-full.json` samples), so it carries no `peft_config`. It trains
at an SFT rate of 2e-5, set by [`overrides-full.json`](overrides-full.json) over the training file's 1e-6, which is
the rate the media GRPO example trains at; `lr=` still overrides it. Every weight of the language model trains. The
vision tower stays frozen, as with LoRA: the trainer freezes it for this model when it builds the job, because the
model runs its vision tower only on rows with an image or a video, and a trainable tower would get gradients on
some GPUs and not others. Step 5 then saves the whole model as a weights-only checkpoint, syncs every weight
(frozen ones included) to the sampling sub-job in the client's default full-weight format, and samples the
held-back row there, then starts an inference job from the checkpoint and samples the same row from it. The
summary names the two answers `synced_weights_answer` and `checkpoint_answer`.

## Service requirements

The recipe uses the service's media wire shapes ([REST API](../../docs/reference/rest-api.md), sections 6.1 and
6.6), which depend on the service version and its settings:

- Generate takes chunked prompts (`{"chunks": [...]}` with `encoded_text`, `image` and `video` chunks), with media
  turned on for the service, on a sampling sub-job whose model takes images and videos, and returns each media
  prompt's expanded `prompt_token_ids`. Without them the first generate answers 400, or the run stops with "the
  sampler did not take its media".
- Forward/backward takes media as encoded bytes (`image_bytes`, `video_bytes` with `image_row_ids`,
  `video_row_ids`) and the frame's `media_processing`, with media turned on for the service, on a training sub-job
  whose model takes images and videos. Without them the first training step answers 400.
- A full run (`lora=false`) needs a trainer that freezes Cosmos3-Nano's vision tower in a full-parameter job.
- Weight sync takes `weight_format="lora"`, so only the adapter is synced to the sampling sub-job. A full run
  (`lora=false`) sends no `weight_format`, so every weight is synced in the service's default full-weight format.

## Options

| Argument | Default | Meaning |
|---|---|---|
| `lora=` | `true` | `true` trains a LoRA adapter; `false` fine-tunes every language-model weight |
| `context=`, `hardware=` | `standard`, `h200` | Which catalog files to use |
| `lr=`, `max_seq_len=` | from the job | Override the job for this run |
| `num_rows=` | 9 | Rows from the start of the training split; the last is held back |
| `batch_size=`, `max_steps=` | the job's `train_batch_size` (8), 8 | Rows a step, and steps |
| `max_tokens=` | 64 | Tokens sampled for the held-back row |
| `cache_dir=` | `/tmp/cortex-training-recipes/cosmos3-lora/data` | Where the dataset is downloaded |
| `job_id=` | none | Attach to a running job instead of creating one. The run still reads the job it would build, such as its media settings, so keep them matching the attached job |
| `log_path=` | `/tmp/cortex-training-recipes/cosmos3-lora` | Where `metrics.jsonl` and `summary.json` are written |

## Expected results

Each step logs `train_nll`, the mean loss of the answer tokens, and the kinds of rows in the step. With the
same rows repeated, `train_nll` falls over the 8 steps. The run ends with a summary: the job and checkpoint IDs,
each step's loss, and the held-back row's answer from the base model, from the synced adapter, and from the
LoRA inference job. Each step's metrics are written to `metrics.jsonl` and the summary to `summary.json`, under
`log_path`.

## Data

The rows come from the RoboVQA part of
[NVIDIA's Cosmos-Reason1 RL dataset](https://huggingface.co/datasets/nvidia/Cosmos-Reason1-RL-Dataset)
(`robovqa/robovqa_rl_qa_pairs.json` and `robovqa/clips.tar.gz`, its training split), downloaded at the revision
in `data.py` (`HF_REVISION`); the run logs the commit it read. The dataset is by NVIDIA and is licensed under
[CC-BY-4.0](https://creativecommons.org/licenses/by/4.0/). The recipe re-encodes its clips and takes still frames
from them; it uses no other split.
