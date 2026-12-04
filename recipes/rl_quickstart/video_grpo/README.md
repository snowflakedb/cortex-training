# Video question answering GRPO (experimental)

Train Nemotron 3.5 Super VL with grouped policy optimization on short synthetic videos, on the shared loop in
[`runner.py`](../runner.py). Each clip is 32 frames of one to three squares of one colour moving across a grey
field; its question asks which way they move, what colour they are, or how many there are, and the reward is an
exact match on the one-word answer. `task.py` renders the clips, builds the prompts and scores the answers.

This is internal only. It sends video prompts, which the client accepts only with
`CORTEX_TRAINING_ENABLE_MEDIA_INPUT=1`, and the server serves video only on jobs that have media turned on, which
today means a dev image (`debug_image_tag=`, with `CORTEX_TRAINING_ENABLE_DEBUG_OPTIONS=1`). The default server
preprocessing of training media also needs an image whose training job takes encoded media (`video_bytes`); on
one that does not, pass `media_preprocessing=client`.

## Run

It needs PyAV and torchvision beside the recipe dependencies in [`recipes/README.md`](../../README.md):

```bash
uv pip install av torchvision
CORTEX_TRAINING_ENABLE_MEDIA_INPUT=1 CORTEX_TRAINING_ENABLE_DEBUG_OPTIONS=1 \
  python -m recipes.rl_quickstart.video_grpo.train debug_image_tag=IMAGE_TAG
```

The job is Super VL's standard-context LoRA files from the model catalog: 8 training GPUs (EP8) and 4 sampling
GPUs (TP4). Options are those of [Math GRPO](../README.md#options), plus `n_train` and `n_test`, the number of
training and held-out clips, and `media_preprocessing`, where the training batch's clips are preprocessed:
`server` (the default) or `client`, below.

## How a video travels

- **Sampling:** the prompt is a `ModelInput` of chat text up to the model's video marker, the MP4 as a
  `VideoChunk`, and the rest of the chat text. The sampler decodes the clip, samples 32 frames evenly, expands
  them into the model's video tokens and returns the expanded ids as `prompt_token_ids`.
- **Training:** a rollout trains on those expanded ids plus its completion, with `video_row_ids` naming each
  video's row and `mm_token_type_ids` marking its tokens. The video itself goes one of two ways:
  - `media_preprocessing=server` (default): the batch carries the MP4 as `video_bytes`, and the frame carries
    `media_processing`, the media settings the job gives the sampler (from its `vllm_config` and
    `extra_engine_kwargs`; for Super VL, the `pynvvideocodec` video backend and `video_pruning_rate` 0). The
    training job runs vLLM's processor on the clip with those settings, so it trains on the frames and pixels
    the sampler saw.
  - `media_preprocessing=client`: the client decodes the clip with PyAV at the same 32 frame indices, runs it
    through the model's Hugging Face processor and sends the result as `pixel_values_videos` and
    `video_grid_thw`. It matches the sampler only while PyAV and the Hugging Face processor agree with vLLM's
    decoding and the job's media settings.

  Either way the training job checks that every video's token count matches its grid.

Each row carries its own clip: about 6 KB of MP4 with server preprocessing, about 50 MB of bf16 pixels
for Super VL's 4,096 video tokens with client preprocessing. The defaults, 4 problems with 4 samples each, are
sized for the latter.

## Evaluation and logs

Training logs reward and correctness. Held-out accuracy is `test/env/all/correct`, with
`test/env/all/correct_direction`, `_color` and `_count` per question kind, at temperature 0 by default.
