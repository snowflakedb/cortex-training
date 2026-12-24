# Context Decision Models: SFT topic-switch routers on Cortex Training

*Technical report for the `context_router` example. Results from December 2026 runs on Cortex Training.*

## TL;DR

- We fine-tuned 4 open-weight Qwen models to decide, at each new user turn, whether it **continues** the current context or **breaks** to a new topic (the SessionBreak / TACO router task).
- **12 model configurations** (4 models × untrained / full-parameter / LoRA) ran in **one parallel sweep** on Cortex Training. All 8 training jobs finished within **about 47 minutes of wall-clock time**, using about **17 H200 GPU-hours** in total, launched from a single CPU machine.
- Fine-tuning raises topic-switch recall from **31–55% to 94–97%** on every model.
- **LoRA beats full-parameter fine-tuning on all 4 models** at equal steps and data: higher F1 and fewer false alarms.
- The main remaining error with real-data training is **false alarms (12–15% for LoRA)**, which come from training on a 50/50 class split when real traffic is about 10% topic switches.
- **On TACO's public benchmark (locked1–3, 7,884 decisions on unseen tasks), synthetic-trained routers reach F1 0.915–0.947 and 92–95% accuracy on all four models, including the 4B (F1 0.940).** That compares with 0.43–0.63 untrained and 0.68–0.79 for internal-data training. The hardest switch type ("same entity, new goal") goes from about 20% to about 85% correct.
- **Synthetic data from TACO, generated through Cortex, also produced the best router on the internal-data test:** Qwen3.5-9B with LoRA on 4,201 synthetic rows scores F1 0.658 on real traffic (vs 0.633 with real training data) with 6.8% false alarms. Transfer depends on the base model: the 9B and 30B-A3B transfer, the 4B and 8B don't.

## Task

Given a multi-turn conversation between a user and an assistant, decide whether the **last** user question is related to an earlier turn:

- **YES**: related, so keep the context (continue).
- **NO**: a new self-contained topic, so drop the context (break).

The model answers with one word. We treat **NO (topic switch) as the positive class**, because a missed switch carries stale context forward and a false alarm throws away useful context.

## Data

| | |
|---|---|
| Source | *internal-data*: real multi-turn assistant conversations (not released) |
| Labels | YES/NO relation labels from an LLM labeler |
| Filtering | Degenerate bot-loop conversations (the same question repeated) removed before splitting |
| Split | Train/test split by conversation hash (10% test), so no conversation appears in both |
| Training set | `balanced` variant: **6,867** examples, 50% YES / 50% NO |
| Test set | **4,587** examples, **451 NO (9.8%)**, the natural rate |
| Length | Rows longer than 32,768 tokens under any of the 4 tokenizers are dropped (25 train, 1 test) |

**The always-YES baseline gets 90.2% accuracy and catches zero topic switches**, so accuracy is reported only for completeness. The headline metrics are NO-recall, NO-precision, NO-F1 and the false-alarm rate (the share of YES conversations predicted NO).

## Setup

| | |
|---|---|
| Platform | Snowflake Cortex Training (serverless H200), `sft_quickstart` conversational recipe |
| Orchestration | One CPU machine runs all recipe clients; Cortex Training runs every GPU job |
| Steps | 215 (≈1 epoch), batch 32, max_seq_len 32,768, loss on answer tokens only |
| LR | 2e-5 for full-parameter, 1e-4 for LoRA |
| LoRA | r=32, α=32, dropout 0, **attention-only** (`q,k,v,o`) for all 4 models. MoE routed experts don't support LoRA, so one shared adapter keeps the comparison fair |
| Eval | Greedy (temperature 0), max 8 tokens, first YES/NO token parsed. 0% unparsed in every run |

## Results

Test set: 4,587 conversations (451 topic switches). Best per model in **bold**.

| Model | Tuning | NO recall | NO precision | NO F1 | False-alarm rate | Accuracy |
|---|---|---|---|---|---|---|
| Qwen3-4B-Instruct-2507 | none | 30.8% | 46.0% | 0.369 | 3.9% | 89.6% |
| | full | 95.8% | 40.3% | 0.567 | 15.5% | 85.6% |
| | LoRA | 96.7% | 41.6% | **0.581** | 14.8% | 86.3% |
| Qwen3-8B | none | 55.4% | 29.8% | 0.388 | 14.2% | 82.8% |
| | full | 94.0% | 37.8% | 0.539 | 16.9% | 84.2% |
| | LoRA | 96.0% | 45.7% | **0.620** | **12.4%** | 88.4% |
| Qwen3.5-9B | none | 50.3% | 61.0% | 0.552 | **3.5%** | **92.0%** |
| | full | 94.5% | 35.7% | 0.519 | 18.5% | 82.8% |
| | LoRA | 96.2% | 47.2% | **0.633** | 11.8% | 89.0% |
| Qwen3-30B-A3B | none | 47.5% | 24.1% | 0.320 | 16.3% | 80.1% |
| | full | 97.6% | 26.1% | 0.412 | 30.2% | 72.6% |
| | LoRA | 97.1% | 43.2% | **0.598** | 13.9% | 87.2% |
| *always YES* | | 0% | n/a | 0 | 0% | 90.2% |

### Findings

1. **SFT teaches the switch decision.** NO-recall rises to 94–97% for every model and tuning method. The untrained models miss 45–69% of switches.
2. **LoRA beats full-parameter tuning on every model.** At equal data and steps it has higher F1 (+0.01 on the 4B, +0.08 to +0.19 on the larger models) and fewer false alarms. Full-parameter tuning swings further toward predicting NO, worst on the 30B MoE (30% false alarms). With about 7K examples, LoRA's lower capacity looks like useful regularization.
3. **Bigger isn't better here.** The best F1 comes from the 9B (0.633) and 8B (0.620) with LoRA. The 30B-A3B doesn't beat them, and the 4B with LoRA comes within 0.04–0.05 F1 at a fraction of the serving cost.
4. **Thinking-tuned models are miscalibrated before training.** Untrained Qwen3-8B and Qwen3-30B-A3B raise 14–16% false alarms, while the instruct-style 4B and Qwen3.5-9B raise about 4%.
5. **The remaining error is the class prior.** Training at 50/50 against a 10% test prior biases every tuned model toward NO. Precision tops out around 47%, and that's what holds F1 down.
6. **Our checkpoints are drop-in TACO routers.** TACO's router (`taco/router.py`) uses the same system prompt and Question/Answer format. It forks when `logit(NO) − logit(YES) > τ`, with τ calibrated on the alignment set, so in deployment the false-alarm rate is a threshold choice rather than a fixed property of the checkpoint. Reporting AUC and the false-alarm rate at fixed recall needs those logits, which is the next eval change.

## TACO public benchmark (locked1–locked3)

To report numbers anyone can reproduce, we generated TACO's three public benchmark sets (`locked1`–`locked3`, 79 tasks each) through the same Cortex pipeline as the synthetic training data, with the same models: Sonnet 4.5 for every TACO role and Haiku 5.5 for the replies. The training sets (`train1`–`train4`) used different seeds, so every benchmark task is unseen. 198 of 237 tasks built; the 39 failures (Sonnet output errors) are spread across all lengths, from T=4 to T=80. That gave 7,884 router decisions within the 32,768-token limit: **48% switches**, much more balanced than real traffic, made up of `same_goal_new_entity` 1,368, `same_entity_new_goal` 1,289 and `plain` 1,132 switches, plus 2,414 ordinary and 1,681 hard continuations. On this set, always answering YES scores 51.9% accuracy.

| Model | Training | NO recall | NO precision | NO F1 | False alarms | Accuracy |
|---|---|---|---|---|---|---|
| Qwen3-4B-Instruct-2507 | none | 45.4% | 87.0% | 0.597 | 6.2% | 70.5% |
| | internal-data LoRA | 74.0% | 83.5% | 0.785 | 13.5% | 80.5% |
| | **TACO synthetic LoRA** | **92.2%** | 95.9% | **0.940** | 3.7% | **94.4%** |
| Qwen3-8B | none | 32.6% | 69.5% | 0.444 | 13.2% | 60.7% |
| | internal-data LoRA | 54.1% | 91.9% | 0.681 | 4.4% | 75.7% |
| | **TACO synthetic LoRA** | **90.2%** | 92.9% | **0.915** | 6.3% | **92.0%** |
| Qwen3.5-9B | none | 47.9% | 90.3% | 0.627 | 4.7% | 72.5% |
| | internal-data LoRA | 63.4% | 88.3% | 0.738 | 7.7% | 78.4% |
| | **TACO synthetic LoRA** | **92.0%** | **97.6%** | **0.947** | **2.1%** | **95.1%** |
| Qwen3-30B-A3B | none | 28.9% | 81.5% | 0.427 | 6.1% | 62.7% |
| | internal-data LoRA | 61.2% | 92.1% | 0.735 | 4.8% | 78.8% |
| | **TACO synthetic LoRA** | **89.9%** | 93.3% | **0.916** | 6.0% | **92.0%** |

**Accuracy by decision type** (switch types: share predicted NO; continuations: share predicted YES):

| Model | Training | plain switch | same goal, new entity | same entity, new goal | hard continuation | continuation |
|---|---|---|---|---|---|---|
| Qwen3-4B | none | 0.78 | 0.37 | 0.26 | 0.91 | 0.96 |
| | synthetic | 0.96 | 0.96 | **0.84** | 0.95 | 0.97 |
| Qwen3-8B | none | 0.53 | 0.20 | 0.28 | 0.85 | 0.88 |
| | synthetic | 0.96 | 0.96 | **0.79** | 0.92 | 0.95 |
| Qwen3.5-9B | none | 0.90 | 0.41 | 0.19 | 0.93 | 0.97 |
| | internal-data | 0.93 | 0.70 | 0.31 | 0.89 | 0.94 |
| | synthetic | 0.95 | 0.94 | **0.87** | 0.97 | 0.98 |
| Qwen3-30B-A3B | none | 0.45 | 0.27 | 0.17 | 0.92 | 0.95 |
| | internal-data | 0.92 | 0.65 | 0.30 | 0.92 | 0.97 |
| | synthetic | 0.96 | 0.96 | **0.78** | 0.91 | 0.96 |

**Findings on the public benchmark:**
- **Every tuned model improves on every base model.** That holds across all 8 tuned configurations, and no tuning method lowered F1.
- **Synthetic training makes small models strong TACO routers.** With 4,201 rows and one epoch, the 4B reaches **F1 0.940 / 94.4% accuracy**, about level with the 9B (0.947 / 95.1%). On the internal-data test the 4B didn't transfer, so data that matches the benchmark's style matters more than model size here.
- **The hard switch types are where training pays.** "Same entity, new goal" switches (for example a new question about the *same* contract) go from 17–28% correct untrained to **78–87%** after synthetic training. Internal-data training only reaches 26–55% on them. "Same goal, new entity" goes from 20–41% to 94–96%. Hard continuations stay at 91–97%, so the gains don't come from breaking more often.
- **Internal-data training transfers to TACO too.** F1 rises by 0.11–0.31 over untrained on every model. It mostly helps plain and same-goal switches; same-entity switches stay hard.
- **Caveat:** the benchmark sets and the synthetic training sets come from the same generator and answer models, so the synthetic numbers are in-distribution, though on unseen tasks. The internal-data held-out test above is the out-of-domain check.

**Eval compute:** 12 `generate` jobs on 7,884 prompts each. Running a dozen clients in parallel OOM-killed 4 of them on the 32 GiB CPU machine, so those 4 were rerun one at a time.

## Compute and scaling

GPUs per job, from the model-catalog configs:

| Model | Training (full / LoRA) | Inference |
|---|---|---|
| Qwen3-4B-Instruct-2507 | 1 / 1 | 1 |
| Qwen3-8B | 4 / 4 | 2 |
| Qwen3.5-9B | 4 / 8 | 2 |
| Qwen3-30B-A3B | 8 / 8 | 8 (TP=4) |

Measured times. Training time is wall-clock from launch, including queueing; GPU-h is step time × GPUs.

| Run | Wall-clock (min) | Step time (min) | GPU-h |
|---|---|---|---|
| 4B full | 46.4 | 44.5 | 0.74 |
| 4B LoRA | 33.3 | 31.1 | 0.52 |
| 8B full | 33.9 | 31.4 | 2.09 |
| 8B LoRA | 20.4 | 17.6 | 1.17 |
| 9B full | 34.4 | 32.0 | 2.13 |
| 9B LoRA | 21.3 | 18.3 | 2.44 |
| 30B-A3B full | 25.8 | 23.3 | 3.11 |
| 30B-A3B LoRA | 22.4 | 19.9 | 2.65 |
| **Training total** | | | **≈14.9** |
| 12 inference jobs (4,587 prompts each) | 3–5 min of generation after a 4–14 min wait for workers | | **≈2.4** |

- **Peak concurrency:** 51 H200s (8 training jobs plus 4 baselines), all launched by one script.
- **End to end:** launch to the last training checkpoint took about 47 minutes. The sweep's wall-clock time equals its slowest run, not the sum of all runs.
- The 4B ran on 1 GPU, so it was the slowest training job despite being the smallest model. More GPUs per job is a one-field change in the catalog file.
- Waiting for workers (4–14 min, longest for the 8-GPU MoE jobs) is the largest overhead after training itself.

## Ablations

| Axis | Values | Status |
|---|---|---|
| Model family and size | 4B, 8B, 9B, 30B-A3B (MoE) | done |
| Tuning method | untrained, full-parameter, LoRA | done |
| Class ratio in training | 1:1 (`balanced`), 2:1, 3:1, natural | **next**: addresses the false-alarm finding |
| Data source | internal-data vs TACO synthetic | done: synthetic-only Qwen3.5-9B is the best router on both test sets |
| Test set | internal-data held-out vs TACO public benchmark (locked1–3) | done: 4 untrained, 4 internal-LoRA and 4 synthetic-LoRA on both |

That's 12 configurations evaluated so far. Each one comes from a single command-line change in the same sweep script.

## Issues hit and fixes

| Issue | Fix |
|---|---|
| `generate` scored only `messages[0]` (the system prompt) | Patched it to render the full chat and drop the trailing reference answer. Included in this PR |
| Model catalog had no LoRA config for 4B and 30B-A3B | Added `h200-{training,inference}-lora.json` (MoE: attention-only). Included in this PR |
| Estimating tokens as characters ÷ 4 undercounted code-heavy rows (34K tokens estimated as under 28K), which failed a whole `generate` run | Filter with every model's real tokenizer |
| `*-Instruct-2507` needs an explicit renderer | `renderer_name=qwen3_instruct` |
| TACO synthetic generation through Cortex truncated 5 of 10 tasks | Two-argument `COMPLETE` caps output at about 4.1K tokens and ignored `max_tokens`. The wrapper also dropped the system prompt. Fixing both: see TACO section |

## TACO synthetic data (in progress)

The alternative data route generates conversations from scratch with the TACO generator, using Cortex `COMPLETE` as the LLM. First validation: 5 of 10 tasks failed with `Unterminated string`.

Root cause, measured: two-argument `COMPLETE(model, prompt)` stops at about 4.1K output tokens. The options form `COMPLETE(model, messages, {'max_tokens': N})` returned 8,004 tokens. TACO requests 8K tokens for JSON documents, so long document strings were being cut mid-string. The adapter also discarded TACO's system prompt.

**Fix:** the adapter now calls the options form with a messages array (system prompt included, passed through `PARSE_JSON`) and forwards `max_tokens` and `temperature`. It reports real token usage and sets `stop_reason="max_tokens"` when the cap is hit, so truncation is visible instead of surfacing as a JSON parse error. **Result:** 4 of the 5 failing tasks now build and pass TACO's difficulty gate, so validation is at 9 of 10. The remaining failure (T10) is a different, repeatable error: the planner proposes 10 topics where 9 are required, and TACO's structure check rejects it.

**Synthetic router data pipeline:**

| Step | Detail |
|---|---|
| Sets | 4 new TACO sets `train1`–`train4` (seeds 20261301–4), disjoint from the benchmark seeds so TACO-Bench (`alignment`, `locked1`–`3`) stays uncontaminated |
| Sampling | 40% of each set, stratified by TACO's length bins (4/6/10/12 tasks): 128 tasks, about 5K router decisions |
| Generator | TACO `generate` through Cortex `claude-sonnet-4-5` for every role: generator, judge and difficulty-gate agent. **This is a deviation from the paper:** TACO configures `claude-opus-5-5` (generator and judge) and `claude-sonnet-5-5` (agent). An adapter bug ignored the per-call model, and it's now fixed. We kept the Sonnet 4.5 packets to save cost. 107 of 128 sampled tasks built and passed the gate; the other 21 failed on Sonnet output errors (malformed JSON in long document batches, or miscounted skeleton topics). One change for the training sets: a segment that comes back with extra turns is trimmed to the planned length instead of discarding the whole task. Off-by-one counts (for example 44 turns where 43 were planned) were failing T=80 tasks, which biased the sample toward short conversations. Segments with too few turns still fail |
| Labels | turn k is NO if it opens a topic not seen in turns 1..k−1, else YES. About 40% of continuations are TACO "hard continuations"; switches use three boundary types (`same_goal_new_entity`, `same_entity_new_goal`, `plain`) |
| Answers | packets carry no assistant turns, so `claude-haiku-5-5` writes each answer from the question, the previous 2 turns, and that topic's non-distractor documents (without documents it answered "I don't have access to your files") |
| Format | identical to the internal data (same system prompt, `build_qa_text`), so synthetic-trained routers are scored on the **same internal test set** (synthetic → real transfer) |

**Resulting synthetic set:** 107 packets → 4,203 router rows. 4,201 fit the 32,768-token limit under all 4 tokenizers.

| | Count |
|---|---|
| NO (topic switch) | 2,145 (51%): `same_goal_new_entity` 786, `same_entity_new_goal` 720, `plain` 639 |
| YES (continuation) | 2,056 (49%): ordinary 1,269, TACO hard continuations 787 |
| Answer fallbacks to Haiku 4.5 | 0 (Haiku 5.5 answered every turn with a 4,000-token budget) |

**Training:** the same 4 models and LoRA settings as the internal runs (r=32, attention-only, lr 1e-4, batch 32), for one epoch (132 steps) on the synthetic rows. Scored on the **same internal test set** (4,587 rows). Untrained baselines are shared with the internal sweep.

### Synthetic → real transfer (LoRA, internal test set, 4,587 rows)

| Model | Training data | NO recall | NO precision | NO F1 | False-alarm rate | Accuracy | Final train NLL |
|---|---|---|---|---|---|---|---|
| Qwen3-4B-Instruct-2507 | none | 30.8% | 46.0% | 0.369 | 3.9% | 89.6% | n/a |
| | TACO synthetic | 31.7% | 46.6% | 0.377 | 4.0% | 89.7% | 0.07 |
| | internal | 96.7% | 41.6% | 0.581 | 14.8% | 86.3% | 0.09 |
| Qwen3-8B | none | 55.4% | 29.8% | 0.388 | 14.2% | 82.8% | n/a |
| | TACO synthetic | 51.2% | 44.1% | 0.474 | **7.1%** | 88.8% | 0.03 |
| | internal | 96.0% | 45.7% | **0.620** | 12.4% | 88.4% | 0.03 |
| Qwen3.5-9B | none | 50.3% | 61.0% | 0.552 | 3.5% | 92.0% | n/a |
| | TACO synthetic | 79.6% | **56.1%** | **0.658** | **6.8%** | 91.9% | 0.06 |
| | internal | 96.2% | 47.2% | 0.633 | 11.8% | 89.0% | n/a |
| Qwen3-30B-A3B | none | 47.5% | 24.1% | 0.320 | 16.3% | 80.1% | n/a |
| | TACO synthetic | **80.9%** | 43.2% | **0.563** | 11.6% | 87.5% | 0.03 |
| | internal | 97.1% | 43.2% | 0.598 | 13.9% | 87.2% | 0.03 |

**Findings:**
- **A router trained only on synthetic data can beat one trained on real data.** Qwen3.5-9B with LoRA on 4,201 TACO synthetic rows reaches **F1 0.658 on real traffic, against 0.633 when trained on 6,867 real internal rows**, with about half the false alarms (6.8% vs 11.8%). That's the best F1 of all 20 configurations in this study, and the only tuned model that matches the always-YES accuracy (91.9%).
- **Transfer depends on the base model, and not monotonically on size.** All 4 models fit the synthetic task (training NLL 0.03–0.07 at the end), but on real traffic:
  - **Qwen3.5-9B:** transfers best (F1 0.552 → 0.658).
  - **Qwen3-30B-A3B:** transfers well (0.320 → 0.563, 94% of its internal-data F1, fewer false alarms).
  - **Qwen3-8B:** learns restraint only. False alarms halve (14.2% → 7.1%), while recall stays at about 51%.
  - **Qwen3-4B:** no change (0.369 → 0.377).

  The two models that transfer, Qwen3.5-9B and Qwen3-30B-A3B, aren't simply the largest. Qwen3.5-9B was also the best-calibrated model before training (3.5% false alarms), which suggests a good prior makes synthetic supervision easier to generalize.
- **Synthetic data fixes the class-prior problem as a side effect.** The internal `balanced` split pushes every tuned model toward NO (12–15% false alarms). The synthetic set is also about 50/50, yet its switches are explicit and structured, so the models learn *when* a switch is warranted rather than lowering the bar. The resulting false-alarm rates (6.8–11.6%) are lower than with internal data on every model that transfers.
- **Interpretation:** TACO conversations are synthetic RAG workflows with explicit topic structure (new entity, new goal), while real switches are ordinary assistant follow-ups with different cues. Models that already have a good notion of "relatedness" learn a transferable rule from the clean synthetic signal; weaker ones fit TACO's surface patterns.
- **Implication for practitioners:** with no labeled traffic, generate TACO-style synthetic data and LoRA-tune a capable mid-size base (here Qwen3.5-9B). The result can match or beat a real-data router. For small models, use real data or distil from the synthetic-tuned 9B.
- **Caveats:** one seed and one epoch per configuration; the generator was Sonnet 4.5 rather than TACO's configured Opus 5.5; scores are hard labels, not threshold-calibrated margins. 0.13% of the 30B-A3B synthetic completions didn't parse as YES/NO and count as errors; every other run parsed 100%.

**Pipeline bugs fixed along the way** (all in our Cortex adapter, not in TACO):
1. Two-argument `COMPLETE` stops at about 4.1K output tokens: use the options form with `max_tokens`.
2. The system prompt was dropped: send it as a system message.
3. `snow sql` templating tried to render generated text: pass `--enable-templating NONE`.
4. A 300 s subprocess timeout killed long generations: 1,200 s, plus 3 retries with backoff.
5. **The per-call model was ignored**, so every TACO role ran on the adapter's default. A keyword heuristic that swapped "labeling-like" prompts to Haiku was also removed. Calls now use the model TACO names; all `claude-*-5-5` names are native on Cortex.
6. Reasoning models (Haiku 5.5, Opus 5.5) return an empty completion when hidden reasoning uses the whole `max_tokens`: give them a larger budget, with a non-reasoning fallback. This now raises a clear error instead of "No RESPONSE field".

## Next steps

1. Class-ratio ablation on the best two models (9B and 8B LoRA): `ratio2`, `ratio3`, `natural`.
2. TACO synthetic data: generate a training set (running), train the same 4 LoRA configs, and evaluate on the same internal test set (synthetic → real transfer).
3. Add logprob scoring for AUC and threshold tuning (generate currently returns text only).
