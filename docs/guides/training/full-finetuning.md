# Full-Parameter Fine-Tuning

The conversational SFT example trains all parameters whenever the job config has
no `peft_config` block. Its default job, the `Qwen/Qwen3-8B` standard-context
full file in the [model catalog](../../../model-catalog/README.md), is one of
those, so the plain command is already a full fine-tune:

```bash
python -m recipes.sft_quickstart.conversational.train
```

For a MoE model, pick it from the catalog; its training file sets
`model_provider` and `ep_size`:

```bash
python -m recipes.sft_quickstart.conversational.train \
  model=Qwen/Qwen3.6-35B-A3B \
  context=long
```

Full fine-tuning generally requires more memory than LoRA at the same GPU count;
see [LoRA and QLoRA](lora-and-qlora.md) for the lighter path. To serve or
evaluate the checkpoint, see [Serve a training checkpoint](../inference/serve-checkpoint.md)
and the [inference example](../../../recipes/inference/README.md#evaluate).
Validated hardware ranges are not yet documented.

## Which modules train

- **Full-parameter fine-tuning** (no `peft_config`): every parameter in the
  model with `requires_grad=True` is updated by the optimizer. For
  vision-language models, that includes the vision tower and the multimodal
  projector/merger as well as the language model.
- **LoRA** (`peft_config` present): base model weights—including the vision
  tower and multimodal projector on vision-language models—remain frozen, and
  only the adapter weights matching `peft_config.target_modules` are trained.
