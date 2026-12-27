# Sampling Configuration

Sampling sub-jobs currently configure model name, precision, sequence length,
GPU count, vLLM settings, and optional PEFT settings.

Enable speculative decoding with `vllm_config.speculative_config`. Pass the
draft model as an `<org>/<model>` Hub id, the same convention as
`model_name`. See [InferenceConfig](../rest-api.md#83-inferenceconfig).

Generation requests can specify temperature, top-p, maximum tokens, stop
strings, and stop token IDs. See the [CLI reference](../cli.md#run-a-generate-smoke-test)
and [REST API reference](../rest-api.md#66-generate---post-job_idgenerate).

## Multimodal image preprocessing

Encoded image prompts (`ImageChunk`) are decoded and resized using the
checkpoint's `preprocessor_config.json` defaults (`min_pixels`, `max_pixels`,
`patch_size`, `merge_size`) overlaid with any `mm_processor_kwargs`,
`media_io_kwargs`, and `hf_overrides` configured in the sampling sub-job's
`vllm_config`.

Small differences in `min_pixels`/`max_pixels`, resize interpolation,
re-encoding format (PNG vs JPEG), or `mm_processor_kwargs` can change base VLM
evaluation scores across serving stacks even on the exact same model weights.
Set explicit `mm_processor_kwargs` and `media_io_kwargs` in `vllm_config` if you
need exact parity with an external evaluation pipeline. For keeping training
preprocessing aligned with the sampler via `media_processing`, see
[REST API section 10.6](../rest-api.md#106-media-in-training-batches).

## Sampler log-probabilities

To request per-token log-probabilities from `/generate` (including the compact
`return_sampled_logprobs_only` format), see
[Per-token log probabilities](../rest-api.md#per-token-log-probabilities). For
passing them back to `/forward-backward` as `old_log_probs_shifted`, see
[Trainer-vs-sampler log-probability agreement metrics](../rest-api.md#trainer-vs-sampler-log-probability-agreement-metrics).

A shared typed sampling configuration and documented defaults remain planned.
