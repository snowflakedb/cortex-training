# Model Compatibility

The [model catalog](../../model-catalog/README.md) is the source of truth for
which models Cortex Training supports: a model supports a combination of
context, GPU type, training or inference, and LoRA or full weights when the
catalog has a job file for it. The table lists H200 support. Every Qwen and
Nemotron model also has B300 files that match its H200 files, except
`Qwen/Qwen3.6-35B-A3B`, which has no B300 LoRA files, and
`Qwen/Qwen4-35B-A3B`, which has no long-context B300 file.
`deepseek-ai/DeepSeek-V4.1-Flash-1017` has a standard-context B300 LoRA
training file. Pick B300 files with `hardware=b300`. Treat GPU
counts and optimization values as starting points that might need adjustment
for a specific workload.

| Model | Architecture | Training | Inference | Long-context `max_seq_len` |
|---|---|---|---|---|
| `Qwen/Qwen3-0.6B` | dense | standard | standard | — |
| `Qwen/Qwen3-1.7B` | dense | standard | standard | — |
| `Qwen/Qwen3-4B-Instruct-2507` | dense | standard, long | standard, long | 262,144 |
| `Qwen/Qwen3-8B` | dense | standard | standard | — |
| `Qwen/Qwen3.5-2B` | dense | standard, long | standard, long | 262,144 |
| `Qwen/Qwen3.5-4B` | dense | standard, long | standard, long | 262,144 |
| `Qwen/Qwen3.5-9B` | dense | standard, long | standard, long | 262,144 |
| `Qwen/Qwen3.8-27B` | dense | standard, long | standard, long | 262,144 |
| `Qwen/Qwen3-30B-A3B` | MoE | standard | standard | — |
| `Qwen/Qwen3.6-35B-A3B` | MoE | standard, long | standard, long | 262,144 |
| `Qwen/Qwen4-35B-A3B` | MoE | standard | standard, long | 262,144 |
| `meta-models/Muse-Spark-Open-816B-A42B` | MoE | — | standard, long | 262,144 |
| `deepseek-ai/DeepSeek-V4.1-Flash-1017` | MoE | standard, long | standard, long | 262,144 |
| `openai/gpt-oss-120b` | MoE | — | long | 131,072 |
| `google/gemma-3-4b-it` | dense | standard, long | standard, long | 131,072 |
| `google/gemma-4-31B-it` | dense | standard, long | standard, long | 262,144 |
| `google/medgemma-1.5-4b-it` | dense | standard, long | standard, long | 131,072 |
| `google/medgemma-4b-it` | dense | standard, long | standard, long | 131,072 |
| `zai-org/GLM-5.3` | MoE | — | standard, long | 720,896 |
| `zai-org/GLM-5.3-Flash` | MoE | standard, long | standard, long | 262,144 |
| `zai-org/GLM-5.3-Flash-BF16` | MoE | standard, long | standard, long | 262,144 |
| `nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-BF16` | MoE | standard, long | standard, long | 262,144 |
| `nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16` | MoE | standard, long | standard, long | 262,144 |
| `thinkingmachines/Inkling-2-Small-MXFP8` | MoE | standard, long | standard, long | 262,144 |

`standard` and `long` are each model's smaller and larger `max_seq_len` tiers,
so the boundary differs between models. Most trainable models have LoRA and full
files; some have only one, and inference-only models have full-weight files. The
model's catalog folder lists exactly which files it has. The examples pick a file with
`model=`, `context=`, `hardware=` and `lora=` (see
[Run an example](../../recipes/README.md#run-an-example)).

The examples that tokenize prompts pick a chat renderer from tinker-cookbook
(`recipes.inference.serve` and distillation need none):

- Conversational SFT and the inference `generate`/`evaluate` commands default
  to thinking off, and accept `enable_thinking=` and `renderer_name=`. DARE
  defaults to thinking on.
- Math GRPO accepts `renderer_name=`. Without it, it uses tinker-cookbook's
  top recommendation for the model, which is thinking on for hybrid Qwen3
  models.
- Distillation takes no renderer arguments: it renders each conversation with
  the model's own chat template from its tokenizer, thinking off, so it also
  runs models that tinker-cookbook has no renderer for.

tinker-cookbook lists no renderer for Qwen3-0.6B, Qwen3-1.7B, Qwen3.5-2B,
the Gemma and MedGemma models, or GLM 5.3 Flash BF16, so
pass `renderer_name=` for those. Pick a
renderer from tinker-cookbook's
[renderer list](https://tinker-docs.thinkingmachines.ai/tutorials/core-concepts/rendering/#available-renderers)
whose chat template matches the model's own (its `tokenizer_config.json` on
Hugging Face); a mismatched template trains and samples on the wrong format.
Qwen3.5-2B's template defaults to thinking off, unlike Qwen3.5-4B's, so
`renderer_name=qwen3_5_disable_thinking` matches it.
Qwen3-4B-Instruct, GLM 5.3, GLM 5.3 Flash and gpt-oss have only thinking
renderers, so with a thinking-off default pass `enable_thinking=true` or
`renderer_name=`. No tinker-cookbook renderer matches Inkling 2 Small's
tokenizer, so the examples that tokenize prompts don't run it; build its
prompts with its own tokenizer.

## Model notes

- **Inkling 2 Small:** LoRA training uses the `arctic` provider and
  FlexAttention on 32 H200s across four nodes (EP32/SP8, ZeRO-2), with
  rank-16 adapters on the attention `wq_du`/`wv_dv` projections only. LoRA
  goes on the routed experts only when the sampler serves them in BF16; on
  today's samplers the experts are served in 8 bits and take no LoRA, so a
  sampling sub-job's expert target such as `experts.w1` is refused: the
  service decides from the model it serves, and the client refuses early for
  the model names it knows (see the
  [REST API](rest-api.md#optimizer-canonicalization)). Expert parallelism uses
  UCCL with a 2,048-token MoE chunk, and the LM head is chunked at 2,048 tokens with
  `prime_rl.fused_cross_entropy=false`. The `long` tier offloads activations to
  CPU. Sampling serves the MXFP8 checkpoint with TP8 on eight H200s and the
  `inkling` tokenizer, reasoning and tool-call parsers; LoRA sampling runs
  with prefix caching off. Router replay is disabled.

  Full-parameter training files (`h200-training-full`, both tiers) are not
  yet validated by a live run (`null` in `model.json`). They keep the LoRA
  layout's FlexAttention, MoE backend and LM-head chunking on the same 32
  H200s (EP32; SP8 with `train_batch_size` 4 for `standard`, SP16 with
  `train_batch_size` 2 and activation-checkpoint offload for `long`), and
  follow DeepSeek V4.1-Flash's full-parameter file for the optimizer: at EP32
  on 32 GPUs the expert data-parallel size is 1, so ZeRO-2 shards nothing for
  the experts, and the optimizer is offloaded to CPU with bf16 master weights,
  gradients and Adam states (set in the file's own `bf16` block). Gradients
  accumulate in bf16 (`data_types.grad_accum_dtype`). Left unset, accumulation
  defaults to fp32, and ZeRO-2 with CPU offload then keeps an fp32 gradient
  buffer for all of a GPU's 18.3B expert parameters on the GPU until the
  optimizer step, about 73 GB, which does not fit beside the weights and
  activations. A step is one micro-batch (`gradient_accumulation_steps` 1), so
  bf16 accumulation sums no micro-batches, and cross-GPU gradient reductions
  stay in fp32. Estimates, from the model's configuration (48 MoE layers of
  384 experts, hidden size 4,608, expert width 2,304: about 587B expert and 7B
  other parameters, trained in bf16):

  | Per GPU | `standard` (8,192 tokens per GPU) | `long` (16,384 tokens per GPU) |
  |---|---|---|
  | Weights: 1/32 of the experts plus the replicated rest, bf16 | about 51 GB | about 51 GB |
  | Gradients, bf16: the reduce bucket and the CPU-offload staging buffer, streamed to the host | about 3 GB | about 3 GB |
  | Layer checkpoints, 48 layers (`standard` also keeps each layer's MoE output for `combine_replay`) | about 7 GB on GPU | about 7 GB, offloaded to CPU |
  | Working set: one layer's recompute and backward, MoE dispatch and expert activations, one 2,048-token LM-head chunk | about 6 GB | about 10 GB |
  | Total, of 141 GB, before CUDA, NCCL and UCCL buffers | about 67 GB | about 64 GB |

  Images add to this: the vision tower isn't checkpointed, and every GPU that
  holds part of an image encodes the whole image, about 4 MB per image token.

  Host RAM: each GPU's optimizer partition (its 18.3B expert parameters and
  1/32 of the rest) holds bf16 master weights, gradients and two Adam moments,
  8 bytes per parameter, about 148 GB, so an 8-GPU node needs about 1.2 TB for
  the optimizer alone, plus about 60 GB of offloaded checkpoints on `long`.
  RL pairs these files with the full-weight inference files, which use the
  LoRA files' engine settings (`inkling` tokenizer mode, bf16, prefix caching
  and FlashInfer autotuning off). Weights sync to the sampler as `hf`: the
  training adapter has no direct vLLM export.

- **Gemma 4 31B:** both training tiers use SDPA. Full-attention layers have head
  dimension 512, which FlashAttention 3 rejects. Gemma 3 and MedGemma keep
  FlashAttention 3; every one of their layers is 256.
- **DeepSeek V4.1-Flash:** full-parameter and attention LoRA train from the
  official checkpoint. LoRA inference records routes on every layer
  (`swa_bounded_replay` off). The sampler names the attention projections
  `wq_a`, `wkv`, `wq_b`, and `wo_b`. tinker-cookbook renders it as
  `deepseekv4_1`, and `deepseekv4_1_disable_thinking` with thinking off.
- **Muse Spark Open 816B-A42B:** sampling only, in bf16 on 16 H200s (two
  nodes) with `tensor_parallel_size` 16. The weights take about 104 GiB per GPU,
  so `gpu_memory_utilization` is 0.92; at the 0.8 used by smaller models the KV
  cache has no room. Sampling returns the model's raw reasoning and answer
  text; apply its chat template to the prompt tokens. The long tier stops at
  262,144 tokens, although the model supports about 1,000,000. LoRA, training,
  longer contexts, image, video and audio input are not offered or validated. The model is
  gated on Hugging Face, and its license adds terms for products and services
  built on it; read it before use.
- **Qwen4-35B-A3B:** full-weight training on eight GPUs (expert parallelism 8,
  no sequence parallelism, `qsa_flex` attention) and sampling on eight GPUs with
  one GPU per replica, on H200 and B300 at the standard context. The long tier is
  sampling only, on H200, and stops at 262,144 tokens, although the model
  supports about 1,000,000. Its tokenizer and processor are custom code: the
  training files set `prime_rl.trust_remote_code`, and a client that loads the
  tokenizer itself needs `trust_remote_code=True`. It runs on a preview vLLM
  build, so the catalog pins it to a specific backend image. LoRA, long-context
  training, longer contexts, speculative decoding and decode context
  parallelism are not offered or validated.
- **Qwen3.6-35B-A3B:** LoRA training and checkpoint save/load require the
  `arctic` model provider, and LoRA is limited to `q_proj`, `k_proj`,
  `v_proj`, and `o_proj`. Routed-expert LoRA is not yet supported.
