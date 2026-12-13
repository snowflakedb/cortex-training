# Text-to-video and text-to-image DiffusionNFT (Cosmos3-Nano)

Reinforcement learning of Cosmos3-Nano's video and image generation with DiffusionNFT,
on the settings of NVIDIA's `NFTObjectiveConfig` (cosmos-framework,
`posttrain/algorithm/nft.py`). One job holds a training sub-job that trains a
LoRA adapter on the generation tower (`model_provider` `cosmos3_generator`) and
a sampling sub-job on the vLLM-Omni engine that generates the rollouts. Two
entries share the loop, the job's shape and the adapter: `train_t2v` (videos)
and `train_t2i` (images, on the optimizer, KL weight and sampling settings of
NVIDIA's public text-to-image recipe; see [Options](#options)). Each step:

1. `generate` on the sampling sub-job: `group_size` copies of each of
   `prompts_per_step` captions, each copy with its own seed;
2. a reward for each video or image, and group-relative advantages (each reward minus
   its group's mean, over the group's standard deviation, clipped to the NFT
   advantage bounds; 0 when a group's rewards are all equal);
3. one `forward_backward` with `processing.loss_fn` `diffusion_nft`;
4. `optimizer_step` at the job's learning rate, then a LoRA `weight_sync` to the
   sampling sub-job, so the next rollouts come from the updated policy.

The loss, the old and frozen-reference policies and the encoding of each file
run on the service. See [`nft.py`](nft.py) for the loop.

## Run

From the repository root, after the [examples prerequisites](../../README.md#prerequisites):

```bash
uv pip install chz transformers
python -m recipes.rl_quickstart.cosmos3_nft.train_t2v prompts_file=prompts.jsonl   # videos
python -m recipes.rl_quickstart.cosmos3_nft.train_t2i prompts_file=prompts.jsonl   # images
```

`prompts.jsonl` holds one caption per line: `{"prompt": "a lighthouse at dusk, waves breaking on the rocks"}`.

## Options

The video entry's arguments (the image entry's follow the table):

| Argument | Default | Meaning |
|---|---|---|
| `prompts_file=` | required | JSONL of `{"prompt": str}` captions |
| `model=`, `context=`, `hardware=` | `nvidia/Cosmos3-Nano`, `standard`, `h200` | Which catalog files to use; only `lora=true` is supported |
| `lr=`, `train_batch_size=`, `max_seq_len=` | from the job | Override the job for this run |
| `max_steps=` | 10 | Training steps |
| `prompts_per_step=`, `group_size=` | 2, 4 | Rollouts a step = captions × group size (NVIDIA's group size is 4) |
| `size=`, `num_frames=`, `fps=` | `832x480`, 61, 16 | The videos; width and height must be even |
| `num_inference_steps=`, `guidance_scale=` | 20, 3.0 | Sampling |
| `flow_shift=` | the resolution's training shift | 3, 5 and 10 at 256, 480 and 720 lines |
| `resolution=` | the shorter side of `size` | The training resolution: `256`, `480` or `720` |
| `seed=` | 42 | Base of the rollout seeds (every rollout of a run gets its own) and of the caption order |
| `reward=` | `compressibility` | `compressibility` (minus the MP4's size in kB), `incompressibility`, or `package.module:function` taking `(prompt, file_bytes)` and returning a float |
| `caption_dropout=` | 0 | Share of training rows whose caption is replaced by the empty caption |
| `refresh_old_every=` | 10 | The old policy is set to the current one every this many steps, from the first |
| `nft_beta=`, `nft_kl_beta=`, `nft_policy_loss_scale=` | 1.0, 1.0, 5.0 | DiffusionNFT's mixing, KL and policy-loss weights |
| `nft_advantage_low=`, `nft_advantage_high=` | -5, 5 | Advantage clip before the linear map to an optimality weight |
| `nft_r_map=`, `nft_r_tau=`, `nft_uniform_timestep=` | `linear`, 0.5, false | The optimality-weight map, its sigmoid temperature, and uniform noise levels |
| `job_config=`, `job_id=` | none | Use this job file, or attach to a running job |
| `wandb_project=`, `sf_tracking=` | off | [Experiment tracking](../../../docs/guides/operations/wandb.md) |

The image entry, `train_t2i`, takes the same arguments but the video ones
(`num_frames=`, `fps=`, `flow_shift=`), with these defaults:

| Argument | Default | Meaning |
|---|---|---|
| `prompts_per_step=`, `group_size=` | 1, 8 | Rollouts a step = captions × group size (group size 8: NVIDIA's text-to-image profile; one caption a step: the recipe's) |
| `size=` | `720x720` | The images; any width and height (PNG), the shorter side 256, 480 or 720 unless `resolution=` is set |
| `num_inference_steps=`, `guidance_scale=` | 20, 1.0 | Sampling; the image wire has no flow shift, so the sampler uses its own |
| `reward=` | `jpeg_compressibility` | Minus the decoded image's size as an RGB JPEG at quality 95, in kB; also `jpeg_incompressibility`, the file-size `compressibility` and `incompressibility`, or `package.module:function` |
| `nft_kl_beta=` | 0 | No KL anchor to the frozen reference (NVIDIA's text-to-image profile); the other `nft_*` defaults are the video entry's |
| `log_path=` | `/tmp/cortex-training-recipes/cosmos3-nft-t2i` | Metrics |

Its job also takes [`overrides-lora-t2i.json`](overrides-lora-t2i.json):
AdamW at `lr` 3e-4 with betas (0.9, 0.95); `lr=` still overrides it.

The default rewards are DDPO's compressibility rewards: minus the MP4's size
for a video, minus the decoded image's JPEG size for an image. They are
stand-ins that need no reward model; pass your own with `reward=`.

### Whose defaults

| Default | Source |
|---|---|
| The DiffusionNFT settings (`nft_*`): beta 1, KL weight 1, policy loss scale 5, advantages clipped to [-5, 5], the linear map, tau 0.5, the training noise schedule | NVIDIA's `NFTObjectiveConfig` |
| Images: 720x720 (`height`, `width`, `resolution` "720"), group size 8, guidance 1.0, KL weight 0, AdamW 3e-4 with betas (0.9, 0.95), 20 sampling steps | NVIDIA's public text-to-image profile (`NFT_T2I_PUBLIC_HPSV3_CONTRACT` in `cosmos_framework/posttrain/config/experiment/nft/__init__.py`, NVIDIA cosmos-framework) |
| Videos: group size 4, 20 sampling steps, guidance 3.0 | NVIDIA's `NFTConfig` defaults (`group_size`, `sample_steps`, `guidance`; its guidance 3.0 is the generic default, which the text-to-image profile sets to 1.0) |
| The old policy refreshed every 10 steps, the KL reference frozen at the start | NVIDIA's (`old.update_every`, `ref`) |
| Advantages over the sample standard deviation plus 1e-4 | NVIDIA's (`advantage_eps`) |
| A video's flow shift from its resolution (3, 5 or 10; 5 at the default 480 lines, NVIDIA's `sampler_shift`) | The recipe's: the tower's training shift |
| The video `size` 832x480, `num_frames` 61, `fps` 16 | The recipe's |
| `prompts_per_step` 2 for videos, 1 for images | The recipe's: 8 rollouts a step, one a training GPU of the catalog's job (NVIDIA's text-to-image profile accumulates 4 caption groups an optimizer step, `grad_accum` 4) |
| The rollout seeds (one a rollout, from `seed`), the caption order | The recipe's |
| The compressibility rewards (MP4 size; the image's JPEG size at quality 95, DDPO's) | The recipe's stand-ins, which need no reward model and run in CPU tests; NVIDIA's text-to-image profile scores with HPSv3 |
| LoRA rank 32, alpha 64, dropout 0; for videos AdamW 3e-5, (0.9, 0.999); eps 1e-8, no weight decay, no clipping | The recipe's |

Where the image entry departs from NVIDIA's text-to-image profile, by the
recipe's choice: the profile's optimality map is `sigmoid` with tau 0.3 and
uniform noise levels, and the image entry keeps `NFTObjectiveConfig`'s linear
map, tau 0.5 and the training schedule (set `nft_r_map=sigmoid nft_r_tau=0.3
nft_uniform_timestep=true` for the profile's); the profile's LoRA is on the
four attention projections only, AdamW eps 1e-6 and gradient clipping at 1.0,
and the image entry shares the video entry's adapter, eps 1e-8 and no
clipping; the profile's sampler shift is 5.0, and the image wire has no flow
shift, so the sampler uses its own.

## How the job is built

The catalog's Cosmos3-Nano LoRA files, then
[`overrides-lora.json`](overrides-lora.json) (instead of `rl/overrides.json`):

- training: `model_provider` `cosmos3_generator`, no activation checkpointing
  and no fused LM head (that loader applies neither), AdamW `lr` 3e-5, betas
  (0.9, 0.999), eps 1e-8, no weight decay, `gradient_clipping` 0, and a LoRA
  adapter of rank 32, alpha 64, dropout 0 on the tower's seven projections
  (`q_proj_moe_gen`, `k_proj_moe_gen`, `v_proj_moe_gen`, `o_proj_moe_gen`, and
  `mlp_moe_gen`'s `gate_proj`, `up_proj` and `down_proj`);
- sampling: `vllm_config.engine` `vllm_omni`, `guardrails` false (the default
  loads NVIDIA's gated guardrail models at engine start; rollouts are scored by
  the reward) and the same adapter. vLLM-Omni's diffusion stage takes no LoRA
  engine arguments, so the service starts this sampler with Arctic's Cosmos3
  policy-sync worker extension instead: each LoRA `weight_sync` is received in
  the diffusion worker and served as a runtime diffusion LoRA (vLLM-Omni's
  `add_lora`, a fresh adapter id per step, the previous one removed) on every
  sampling replica, before the next rollout;
- the image entry adds [`overrides-lora-t2i.json`](overrides-lora-t2i.json):
  AdamW `lr` 3e-4 with betas (0.9, 0.95).

## The training batch

One row per rollout, in the order the rollouts were asked for (the image
entry's keys are `target_image_bytes` and `target_image_row`, its files PNGs,
and `is_image` true):

| Key | Shape | Value |
|---|---|---|
| `input_ids`, `attention_mask` | `[B, N]` | The caption framed as one user turn of the model's chat template, then the generation prompt, with no system prompt; right-padded |
| `target_video_bytes` | B tensors | Each rollout's MP4 (image: PNG), as returned (1-D `uint8`) |
| `target_video_row` | `[B]` | The row of each file |
| `num_cond_frames` | `[B]` | 0: generated from text alone |
| `is_image` | `[B]` | false (image: true) |
| `advantages` | `[B]` | float32 |

`processing` is `{"loss_fn": "diffusion_nft", "config": {...}}`, the
DiffusionNFT settings above plus `resolution`, `refresh_old` (whether the old
policy is refreshed this step) and `old_refresh_every` (the cadence).

### Caption groups and objective batches

NVIDIA's objective (`unpack_nft_batch`) takes one caption group at a time: the
copies of one caption, with their files and advantages. The rows here are
group-major, so rows `g × group_size` to `(g + 1) × group_size − 1` are caption
`g`'s copies:

- The image entry asks for one caption a step by default, so each
  forward-backward is exactly one caption group (8 rows, one a training GPU,
  as NVIDIA lays out a group: one member a GPU).
- With several captions a step (the video entry's default 2, or
  `prompts_per_step=` above 1), one forward-backward carries several groups.
  This is a requirement on the service's `diffusion_nft` loss, which is not in
  this repository: it must split the rows into objective batches at group
  boundaries (every group is `group_size` consecutive rows, the row count over
  `prompts_per_step`), so that each objective batch holds the rows of one
  group only. At the catalog's one row a training GPU, each GPU's rows are one
  row, which meets it. To keep each forward-backward to one group whatever the
  service does, set `prompts_per_step=1`.

## Results and checkpoints

Each step logs `reward/mean`, `reward/std`, `train/avg_loss` and the service's
loss metrics to `log_path`. The run ends by saving a weights-only checkpoint
(the LoRA adapter under `default/`).

## Troubleshooting

- A size whose shorter side is not 256, 480 or 720 is refused; set
  `resolution=` to the one the size trains at.
- `group_size=1` is refused: advantages are relative to a caption's group.
- A video size with an odd side is refused (its file is H.264); an image size
  is not.
