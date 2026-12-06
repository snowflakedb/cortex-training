# Run a Quick SFT Job

The conversational SFT example fine-tunes Qwen3-8B on a one-example chat dataset.
The model learns to answer “Who trained you?” with “Snowflake AI Research.”

Install the example dependency.

```bash
uv pip install 'tinker-cookbook @ git+https://github.com/thinking-machines-lab/tinker-cookbook.git@nightly'
```

## Run your first training job

The default job is full-parameter `Qwen/Qwen3-8B` at standard context on four
H200 GPUs. Check capacity with `cortex-training capacity`, then start a short
run. The example uses the profile saved by `cortex-training login` or your
default Snowflake profile. Pass `connection=<name>` to use another profile.

```bash
python -m recipes.sft_quickstart.conversational.train \
  max_steps=10
```

The example creates the training job, loads the model, and tokenizes the chat
dataset. It runs 10 forward-backward and optimizer steps, saves a weights-only
checkpoint, and cancels the job to release the GPUs. Watch for `train_nll` in
the output. It should decrease as the model learns.

Add `lora=true` for LoRA or `model=` for another model. See the
[SFT example](../../recipes/sft_quickstart/README.md) for all options and
[sizing and batching](../concepts/sizing-and-batching.md) for how batch settings
interact.

## Verify with inference

After saving the checkpoint, the training example prints a generation command
with the job and checkpoint IDs and matching model settings. Run that command
to check what the model learned. For the default run, the command has this
form.

```bash
python -m recipes.inference.generate \
  source_job_id=TRAINING_JOB_ID \
  checkpoint_id=CHECKPOINT_ID \
  temperature=0 \
  prompt="Who trained you?"
```

The expected answer is `Snowflake AI Research`. To score the checkpoint, use
the [inference evaluation example](../../recipes/inference/README.md#evaluate).
