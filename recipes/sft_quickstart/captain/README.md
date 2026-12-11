# CaPtain Robot-Agent SFT (experimental)

Full-parameter SFT of Qwen3.5-4B on CaPtain's code-as-policy robot-agent
trajectories: multi-turn chats with camera images (2 to 40 per row) and tool
calls, plus packed visual-QA rows. It runs on the shared SFT loop in
[`runner.py`](../runner.py) with CaPtain's settings, so the trained model is
comparable to the CaPtain-4B-SFT release.

Experimental: the batches have been built and checked offline against
CaPtain's own trainer (same rows, labels and supervised token counts per
step), but no run on the service has been validated yet (`last_validated` is
null in [`example.yaml`](example.yaml)).

## CaPtain

CaPtain (Fan et al., 2026; [paper](https://arxiv.org/abs/2610.40799),
[code](https://github.com/waltstephen/CaPtain)) post-trains a vision-language
model to control a robot by writing code against a perception and motion API.
The SFT data,
[`YijiaFan/CaPtain-SFT-Data`](https://huggingface.co/datasets/YijiaFan/CaPtain-SFT-Data),
holds 24,440 rows (about 26 GB with images) of up to about 65,536 tokens: per-request views of LIBERO episodes
and packed visual-QA rows.

The task ([`task.py`](task.py)) imports `RolloutSFTDataset` from a CaPtain
checkout, so chat templating, image preprocessing, assistant-only labels,
prefix-packed `supervise_turns`, the text-hint mask and per-row loss weights are
CaPtain's code, not a port. The CaPtain code is MIT-licensed. The data's
trajectories were generated with OpenAI models, and its visual-QA images come
from third-party sets with their own terms; read the data card's "Licenses and
terms" before you train on it or share what you train. Nothing from CaPtain is
part of this repository.

## What it uses from the service

| Need | How |
|---|---|
| Many images per row | Each `TrainSequence` carries a `RowMedia` with all of the row's images; `media_batch_inputs` sends them with one `image_row_ids` entry per image ([REST API 10.6](../../../docs/reference/rest-api.md#106-media-in-training-batches)) |
| Image preprocessing | `media_preprocessing=server` (default) sends each image file's bytes as `image_bytes`; the training job runs vLLM's processor on them with its default settings. `client` sends the Hugging Face processor's float32 `pixel_values`, up to about 225 MB per row for this data |
| CaPtain's constant normalizer | `loss_tokens_per_step=C` trains on `weighted_cross_entropy` with `logprob_weights_shifted = loss_mask / C`, so each step's loss is `sum(weight * NLL) / C` however the server splits the rows |
| CaPtain's untied `lm_head` | `external_stage_path=` starts the job from your upload of the untied base ([external weights](../../../docs/guides/training/external-weights.md)) |

Media in training batches is behind a service setting that is off by default;
the account must have it on, and the service must have a media layout for
Qwen3.5 (`model_type` `qwen3_5`). Without it the first step answers 400
`unsupported_prompt_shape`.
The deployed image does not have that support yet, so the example runs its
jobs on `release_20261210_115329_df2c5ddb9c4` (`EXAMPLE_IMAGE_TAG` in
`train.py`) as a per-job debug image, which the account must be allowed to use.
Pass `debug_image_tag=` to use another image.

## Setup

```bash
# Client dependencies, in the environment that runs the example
uv pip install -e .
uv pip install 'tinker-cookbook @ git+https://github.com/thinking-machines-lab/tinker-cookbook.git@nightly'
uv pip install pillow torchvision

# CaPtain at the revision the task was written against
git clone https://github.com/waltstephen/CaPtain
git -C CaPtain checkout 325342b41ca4049c5541f2c940ab674e2fbe476a

# The data (about 26 GB) and CaPtain's step order: every step of 16
# rows mixes agent and QA rows in the global ratio
hf download YijiaFan/CaPtain-SFT-Data --repo-type dataset --local-dir CaPtain-SFT-Data
python CaPtain/sft/train/mix_order.py --inp CaPtain-SFT-Data/data/sft.jsonl --out sft_mix16.jsonl --world 16

# C for this data at 16 rows a step (13205.9 for the full mix, the default)
QA_W=0.5 python CaPtain/sft/train/sup_tokens.py sft_mix16.jsonl Qwen/Qwen3.5-4B 16
```

CaPtain trains from Qwen3.5-4B with `lm_head` untied from the input
embeddings. To match it, untie the base and upload it as described in
[Start a Job From Your Own Weights](../../../docs/guides/training/external-weights.md),
then pass the stage path as `external_stage_path=`:

```bash
hf download Qwen/Qwen3.5-4B --local-dir Qwen3.5-4B
python CaPtain/sft/scripts/untie_base.py Qwen3.5-4B qwen35-4b-untied
# Upload config.json, model.safetensors and the tokenizer and processor files of
# qwen35-4b-untied to @MY_DB.MY_SCHEMA.MODEL_IMPORT/qwen35-4b-untied
```

Without `external_stage_path=` the job trains the catalog's Qwen3.5-4B, whose
`lm_head` stays tied to the embeddings.

## Run

```bash
python -m recipes.sft_quickstart.captain.train \
  captain_repo=CaPtain data=sft_mix16.jsonl image_root=CaPtain-SFT-Data \
  external_stage_path=@MY_DB.MY_SCHEMA.MODEL_IMPORT/qwen35-4b-untied
```

The job is the catalog's `Qwen/Qwen3.5-4B` `standard` training file on 8 H200
GPUs, with CaPtain's batch and length, and `numerics.fp32_parity` off
([`overrides.json`](overrides.json)). For a smoke run, add `max_steps=5`.

| Argument | Default | Meaning |
|---|---|---|
| `captain_repo=`, `data=`, `image_root=` | required, required, none | The CaPtain checkout, the JSONL rows, and the directory their image paths are relative to |
| `external_stage_path=` | none | Start from these weights instead of the catalog model's |
| `freeze_vision=` | `false` | Send `training_config.freeze_vision: true`, CaPtain's frozen vision tower ([REST API](../../../docs/reference/rest-api.md)). Needs a server version whose trainer supports it; otherwise the vision tower trains too. The run stops before its first step if the running job's record shows the field was dropped; a record that echoes the submitted config cannot confirm it, so check the job's logs |
| `train_batch_size=`, `max_steps=` | 16, 2292 | Rows per step; 2,292 steps is 1.5 epochs of the full mix |
| `lr=`, `lr_schedule=`, `warmup_ratio=` | `1e-5`, `cosine`, `0.013` | 30 warmup steps of 2,292, then cosine to 0 |
| `max_seq_len=` | 66048 | A few rows encode slightly past 65,536 tokens; a longer row stops the run at its step rather than being truncated |
| `preflight=` | `false` | Encode every row the run uses before creating the job and fail listing the rows CaPtain rejects, such as ones over `max_seq_len`. Slow on the full mix |
| `loss_tokens_per_step=` | 13205.9 | CaPtain's `C`; `None` trains on each step's token-weighted mean |
| `qa_loss_weight=`, `mask_text_hints=`, `mask_seed=` | 0.5, 0.2, 0 | CaPtain's per-token weight of QA rows, text-hint mask probability and its seed |
| `processor=` | `model` | The Hugging Face processor that renders the rows |
| `media_preprocessing=` | `server` | `server` or `client`, as above |
| `debug_image_tag=` | `EXAMPLE_IMAGE_TAG` | The serving image the jobs run on, as above |

## Mapping to CaPtain's trainer

| CaPtain (HF Trainer + DeepSpeed ZeRO-3, 16 GPUs) | This example |
|---|---|
| One row per rank, 16 ranks, sequential over the `mix_order.py` file | 16 rows per step in file order, on 8 GPUs (2 rows per GPU) |
| `--loss-tokens-per-step C` | `loss_tokens_per_step=C` |
| AdamW, weight decay 0, clip 1.0, lr 1e-5, 30 warmup steps, cosine | The catalog's AdamW (weight decay 0, clip 1.0) with the same schedule; warmup starts at lr/30 rather than 0 |
| `--freeze-vision` (333.5M vision parameters frozen, 4.84B trained) | `freeze_vision=true` on a server version that supports it; without it the vision tower trains too |
| bf16 residual stream, sdpa attention | `numerics.fp32_parity` off ([`overrides.json`](overrides.json)); the catalog's flash attention 3 |
| ZeRO-3 | The catalog's ZeRO-2 (the same update) |
| Untied base (`untie_base.py`) | `external_stage_path=` |
| HF processor pixels | vLLM's processor on the training job (`server`), or the HF processor's (`client`) |

With server preprocessing, the HF processor still renders each row on the
client for its placeholder tokens; the training job refuses a row whose
placeholder count is not vLLM's expansion of its images. Both resize with the
model's `preprocessor_config.json`, so the counts agree.

Each step logs `train_loss` (`sum(weight * NLL) / C`, CaPtain's logged loss)
and `train_nll` (the token-weighted mean). The heaviest step of the full mix
holds 483 images and about 100 MB of request, inside the service's 1024-image
cap.

## Evaluate

Download the final weights-only checkpoint (`cortex-training download-checkpoint
JOB_ID CHECKPOINT_ID --output-dir ./captain-sft`) and run CaPtain's LIBERO
harness on it with vLLM, as its README describes. If the exported `config.json`
does not say `tie_word_embeddings: false`, set it before loading the weights in
vLLM, or the trained `lm_head` is discarded.
