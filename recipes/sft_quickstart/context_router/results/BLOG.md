# Context Decision Models: teaching small models when to forget

*Fine-tuning topic-switch routers on Snowflake Cortex Training*

Long-running AI assistants have a memory problem, and it isn't the one you'd
expect. Context windows are big. The trouble is that **everything in them gets
read, every turn**. When a user finishes debugging a slow query and then asks
about something unrelated, the assistant keeps dragging the old query, the old
error messages and the old answers into every new response. That costs tokens
and latency, and it hurts quality: stale context distracts the model.

The fix sounds simple: notice when the conversation has moved on, and start the
new topic with a clean slate. That decision, **continue or break**, is what we
call a *context decision*. It's made at every user turn, so the model making it
has to be fast and cheap, and it has to be right.

This post shows how we trained small open-weight models to make that decision
using [Cortex Training](https://www.snowflake.com/en/product/features/cortex-training/).
It follows the TACO / SessionBreak approach
([GitHub](https://github.com/Snowflake-AI-Research/SessionBreak); paper coming
soon on arXiv).

---

## The objective in one picture

At each new user message, a small *router* model reads the conversation so far
and answers one word:

```mermaid
flowchart LR
    Q[New user question] --> R{Router:<br/>related to earlier turns?}
    R -->|YES: continue| K[Keep the current context<br/>answer with full history]
    R -->|NO: break| F[Start a fresh branch<br/>drop the stale topic]
    K --> A[Main assistant model]
    F --> A
```

The router is not the assistant. It never answers the user. It only decides
what the assistant should *see*. So it can be a 4B–9B model that answers in a
single token, in front of a much larger model.

Over a conversation, those decisions slice the history into topics:

```text
 turn:    1        2        3        4          5
         ┌────────────────────────┐ ┌─────────┐ ┌──────────┐
 topic:  │ slow query on table A  │ │ dbt     │ │ dbt      │
         │ (debug → partitions →  │ │ model X │ │ model Y  │
         │  recommendations)      │ │ stats   │ │ stats    │
         └────────────────────────┘ └─────────┘ └──────────┘
 router:  —       YES      YES       NO          NO
                continue  continue  break       break
```

Turns 2 and 3 keep everything. At turn 4 the router breaks, so turns 1–3 no
longer go into every prompt.

## Why this is harder than it looks

The easy cases are easy: "thanks! now, unrelated question…" is obviously a
break. The hard cases are the ones that *sound* like follow-ups and aren't, or
*sound* new and aren't:

| User says | Sounds like | Actually |
|---|---|---|
| "**Also**, what's the materialization type for the `fct_subscription_renewals` model?" | a follow-up ("also") | **a new topic**: different object, different task |
| "**OK, and** what about `fct_subscription_cancellations`?" | a follow-up | **a new topic**: same kind of question, different object |
| "With that 50-instance ceiling in mind, what base delay should I expect?" | a new question | **a continuation**: it builds on the previous answer |

The TACO benchmark builds these traps in deliberately, with "same goal, new
entity" and "same entity, new goal" switches, plus *hard continuations*. An
off-the-shelf model either breaks too eagerly and throws away useful context,
or too rarely and drags stale context along. Both are expensive.

## A worked example

Here is one conversation from TACO's public synthetic data (`align_T05`), a
user debugging a data warehouse. We walk through what the router sees and
decides at each turn.

**Turn 1.** *"The query against `customer_lifetime_metrics` keeps timing out
after 60 seconds. Can you check what might be causing this?"*
→ First turn, nothing to decide.

**Turn 2.** *"What columns are being scanned most frequently, and how is the
partitioning currently set up?"*
→ **YES (continue).** It's still about the same slow table. Dropping turn 1
would lose the table name.

**Turn 3.** *"Based on what you found, what specific changes would help the
dashboards that query this table?"*
→ **YES (continue).** "Based on what you found" and "this table" only make
sense with the earlier answers.

**Turn 4.** *"Also, what's the current materialization type and last run stats
for the `fct_subscription_renewals` dbt model?"*
→ **NO (break).** The "Also" is a trap: it's a different object and a
different task. Nothing about the slow query helps answer it.

This is exactly what the router sees at turn 4. It's the same format at every
turn, with the answers shortened here:

```text
SYSTEM: Decide whether the LAST question is RELATED to any of the previous turns
        ... Answer with a single word: YES or NO.

USER:   Question 1: The query against ...customer_lifetime_metrics keeps timing out ...
        Answer 1: The timeouts are most likely full scans: the table has no clustering ...
        Question 2: What columns are being scanned most frequently ...
        Answer 2: The most-scanned columns are customer_id, event_date ...
        Question 3: Based on what you found, what specific changes would help ...
        Answer 3: Cluster on event_date, add a materialized rollup for the dashboards ...
        Question 4: Also, what's the current materialization type and last run
                    stats for the fct_subscription_renewals dbt model?

        Does the last question have relation to any of the previous turns?

ASSISTANT (router): NO
```

**Turn 5.** *"OK, and what's the current materialization type and last run
stats for `fct_subscription_cancellations`?"*
→ **NO (break).** It's the same *kind* of question as turn 4 but about a
different model, so turn 4's details would only mislead.

Each training example is one of these decisions. The loss is on the single
answer token, so the model learns exactly one thing: *is this turn related?*

## How we built it on Cortex Training

```mermaid
flowchart LR
    subgraph Data
        D1[internal-data<br/>labeled conversations] --> S1[6.9K balanced rows]
        D2[TACO generator<br/>via Cortex COMPLETE] --> S2[4.2K synthetic rows]
    end
    subgraph "Cortex Training (serverless H200s)"
        S1 --> T[SFT sweep<br/>4 models × full / LoRA]
        S2 --> T
        T --> C[checkpoints]
    end
    C --> E1[TACO public benchmark<br/>7,884 decisions, unseen tasks]
    C --> E2[internal-data held-out<br/>4,587 real conversations]
    E1 --> M[switch recall · precision · F1 · false alarms]
    E2 --> M
```

The whole pipeline ran from **one CPU machine**. That machine doesn't train
anything: it submits jobs, and Cortex Training places them on GPUs.

- **Data.** We used two sources. *internal-data* is real multi-turn assistant
  conversations, already labeled YES/NO, which we don't release. *Synthetic
  data* came from the TACO generator: 107 synthetic conversations. Since TACO
  conversations have no assistant replies, we wrote them with Cortex `COMPLETE`
  (Claude Haiku), grounded in each topic's documents. That gave 4,201 router
  examples, about half breaks.
- **Models.** Qwen3-4B-Instruct, Qwen3-8B, Qwen3.5-9B and Qwen3-30B-A3B (a
  mixture-of-experts with about 3B active parameters), each picked from the
  Cortex Training model catalog by name.
- **Training.** We trained each model full-parameter and with LoRA (rank 32,
  attention layers), with the same data, steps and batch size. Each job is one
  command; the sweep is a loop over those commands.
- **Scale.** The first sweep launched **12 jobs at once** (8 trainings and 4
  untrained baselines) and peaked at **51 H200 GPUs**. The last training run
  finished about **47 minutes** after launch, for **about 17 GPU-hours** in
  total. No cluster to set up, no drivers, no scheduling code: the
  sweep's wall-clock time is its slowest job, not the sum of all of them.

Evaluation used the recipe's `generate` step on two held-out test sets: TACO's
public benchmark, where about half the decisions are switches, and 4,587 real
conversations, where only about **10% are topic switches**. That imbalance
matters: on real traffic, a model that always says "continue" scores 90%
accuracy and catches zero switches. So we report **recall on breaks** (how many real switches it
catches), **precision**, **F1** and the **false-alarm rate** (how often it
breaks a conversation that should have continued).

## Results on the public TACO benchmark

First, numbers anyone can reproduce. We generated TACO's three public
benchmark sets (`locked1`–`locked3`) and held them out entirely: our synthetic
training sets used different seeds, so every benchmark conversation is new to
every model. That gives **7,884 router decisions**, about half of them
switches, including all of TACO's deliberately tricky cases.

Accuracy before and after training (each block is 5%):

```text
                       untrained → trained on TACO synthetic data
Qwen3.5-9B    72.5% → 95.1%   ██████████████▌    → ███████████████████
Qwen3-4B      70.5% → 94.4%   ██████████████     → ██████████████████▉
Qwen3-8B      60.7% → 92.0%   ████████████▏      → ██████████████████▍
Qwen3-30B-A3B 62.7% → 92.0%   ████████████▌      → ██████████████████▍
```

| Model | Training | Switches caught | Precision | False alarms | F1 |
|---|---|---|---|---|---|
| Qwen3.5-9B | untrained | 48% | 90% | 4.7% | 0.627 |
| | **synthetic LoRA** | **92%** | **98%** | **2.1%** | **0.947** |
| Qwen3-4B-Instruct | untrained | 45% | 87% | 6.2% | 0.597 |
| | **synthetic LoRA** | **92%** | 96% | 3.7% | **0.940** |
| Qwen3-8B | untrained | 33% | 70% | 13.2% | 0.444 |
| | **synthetic LoRA** | **90%** | 93% | 6.3% | **0.915** |
| Qwen3-30B-A3B | untrained | 29% | 82% | 6.1% | 0.427 |
| | **synthetic LoRA** | **90%** | 93% | 6.0% | **0.916** |

**The 4B router is nearly as good as the 9B.** With 4,201 synthetic examples
and a single pass over them, a 4B model gets 94.4% of decisions right on unseen
conversations. A router this small can sit in front of every turn of a large
assistant without adding noticeable latency or cost.

**The gains are on the hard cases, not the easy ones.** Accuracy by kind of
decision, for Qwen3.5-9B:

```text
                                 untrained   trained
plain switch                        90%  →  95%   ████████████████████
"same goal, new entity" switch      41%  →  94%   ████████▏ → ██████████████████▊
"same entity, new goal" switch      19%  →  87%   ███▊      → █████████████████▍
hard continuation                   93%  →  97%   ███████████████████▍
ordinary continuation               97%  →  98%   ███████████████████▋
```

Untrained models already handle obvious switches and continuations. What they
miss are the switches that *look* like follow-ups: "Also, pull up the Q4
budget" (same goal, new entity), or a brand-new question about the *same*
contract (same entity, new goal). Training lifts those from 19–41% to 87–94%,
while continuations stay at 97–98%. The model learned to tell the cases apart,
not just to break more often.

## Results on real conversations (internal-data)

The public benchmark comes from the same generator as the synthetic training
data, so it is in-distribution. The tougher test is real traffic. We trained
the same four models on *internal-data* (6,900 labeled real conversations,
which we don't release) and scored every model on 4,587 held-out real
conversations, where only about 10% of turns are switches.

F1 on topic switches, before and after training (each block is 0.05):

```text
                          before → after
Qwen3.5-9B  + synthetic   0.552 → 0.658  ███████████▏ → █████████████▏   best overall
Qwen3.5-9B  + LoRA        0.552 → 0.633  ███████████▏ → ████████████▋
Qwen3-8B    + LoRA        0.388 → 0.620  ███████▊     → ████████████▍
Qwen3-30B   + LoRA        0.320 → 0.598  ██████▍      → ███████████▉
Qwen3-4B    + LoRA        0.369 → 0.581  ███████▍     → ███████████▋
Qwen3-30B   + synthetic   0.320 → 0.563  ██████▍      → ███████████▎
```

| Model and training | Switches caught, before | Switches caught, after | False alarms, after |
|---|---|---|---|
| Qwen3-4B, LoRA on internal-data | 31% | **97%** | 14.8% |
| Qwen3-8B, LoRA on internal-data | 55% | **96%** | 12.4% |
| Qwen3.5-9B, LoRA on internal-data | 50% | **96%** | 11.8% |
| Qwen3-30B-A3B, LoRA on internal-data | 48% | **97%** | 13.9% |
| **Qwen3.5-9B, LoRA on synthetic only** | 50% | 80% | **6.8%** |
| Qwen3-30B-A3B, LoRA on synthetic only | 48% | 81% | 11.6% |

Four things stood out.

**1. A few thousand examples teach the decision.** With about 6,900 labeled
real examples and one pass over the data, every model went from missing half
of the real topic switches to catching **96–97%** of them. The same models
also improved on the public TACO benchmark (F1 up 0.11 to 0.31), so what they
learned isn't tied to one dataset.

**2. LoRA beat full fine-tuning, on every model.** With the same data and
steps, LoRA always scored higher F1 with fewer false alarms. Full-parameter
tuning swung harder toward "break", worst on the 30B mixture-of-experts. With a
dataset this small, LoRA's lower capacity looks like the right regularizer. It's
also cheaper to train and to serve.

**3. Synthetic data alone produced the best router, on both test sets.**
Qwen3.5-9B trained only on TACO's synthetic conversations, never seeing a real
labeled example, was the top model on the public benchmark (F1 0.947). It was
also the top model on *real* held-out conversations (F1 0.658, against 0.633
when trained on real data), with half the false alarms (6.8% vs 11.8%).

**4. Real-traffic transfer from synthetic data depends on the base model.**
Every model learned the TACO benchmark from synthetic data (F1 0.915–0.947).
On real conversations, though, Qwen3.5-9B and Qwen3-30B-A3B carried that skill
over, while Qwen3-8B only became more conservative and Qwen3-4B didn't change.
If you train on synthetic data alone, test a few base models on a small labeled
sample of your own traffic.

## What the router is still bad at

With real-data training, the remaining weakness is **false alarms**, at 12–15%.
We trained on a 50/50 mix of breaks and continuations, while real traffic is
about 10% breaks, so the tuned models break more often than they should.

Two fixes are on deck:

- **Class-ratio ablations:** train on 2:1 or 3:1 continue/break mixes instead of 50/50.
- **Threshold calibration:** the TACO router doesn't take the argmax. It breaks
  only when `logit(NO) − logit(YES)` passes a threshold tuned on a calibration
  set, which turns false alarms into a dial rather than a fixed property.

## Lessons for your own fine-tuning

- **Pick the metric before the model.** On imbalanced decisions, accuracy is a
  trap. Our weakest untrained model had 80% accuracy *and* broke 1 in 6
  conversations that should have continued.
- **Start with LoRA.** It won here on quality, cost and serving.
- **Run the sweep, not the experiment.** On Cortex Training, adding a model or
  a training method is one more command in a loop. The 12 configurations here
  took about as long as the slowest one.
- **Synthetic data is a real option.** If you don't have labeled traffic, a
  generator like TACO plus a strong base model can get you a production-grade
  router. Check transfer on a small labeled sample before trusting it.
- **Watch shared capacity.** On an account without a GPU reservation, big
  sweeps compete for a shared pool. Set a generous `poll_timeout`, and cancel
  jobs your client gave up on.

## Try it

The training and scoring code is a Cortex Training recipe, proposed in
[snowflakedb/cortex-training#405](https://github.com/snowflakedb/cortex-training/pull/405)
as `recipes/sft_quickstart/context_router/`. It takes you from TACO's synthetic
conversations to router training rows, a fine-tuned router and the metrics
above, with one command per step.

---

*Results use one training run per configuration (one seed, one epoch) and hard
YES/NO predictions without threshold calibration. internal-data results are
measured on held-out conversations that aren't released. Synthetic data was
generated with Claude Sonnet 4.5 through Cortex.*
