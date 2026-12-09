# Copyright 2025 Snowflake Inc.
# SPDX-License-Identifier: Apache-2.0

"""Paint-with-code GRPO on Inkling 2 Small (LoRA), text-only.

The loop follows recipes/rl_quickstart/runner.py, with two
differences that runner.py cannot express without changing math_grpo's
behaviour: prompts come from Inkling's own tokenizer chat template (there is no
tinker renderer for Inkling), and a sample whose scoring hit an infrastructure
failure (reward None) is dropped from its group, with the advantage mean and
std taken over the kept samples only.
"""

from __future__ import annotations

import itertools
import logging
import statistics
import time

import chz

from recipes.logging import setup_logging
from recipes.rl_quickstart.paint_with_code.probe import HPSv3Probe
from recipes.rl_quickstart.paint_with_code.task import PaintTask
from recipes.rl_quickstart.paint_with_code.task import group_advantages
from recipes.rl_quickstart.paint_with_code.task import render_sketch
from recipes.rl_quickstart.paint_with_code.task import setup_renderer
from recipes.rl_quickstart.runner import job_body
from recipes.rl_quickstart.runner import processing_block
from recipes.rl_quickstart.runner import write_job_record
from recipes.utils import TrainSequence
from recipes.utils import bootstrap_router_replay
from recipes.utils import collate
from recipes.utils import discard_router_replay
from recipes.utils import example_connection_args
from recipes.utils import forward_backward_step
from recipes.utils import inference_job_args
from recipes.utils import log_saved_checkpoints
from recipes.utils import make_client
from recipes.utils import router_replay_stop_params
from recipes.utils import running_job
from recipes.utils import sampling_params_with_sample_ids
from recipes.utils import save_example_checkpoints
from recipes.utils import sequence_from_rollout
from recipes.utils import stop_params_for
from recipes.utils import sync_weights

logger = logging.getLogger(__name__)


@chz.chz
class Config:
    # Legacy JSON connection file. Omit it to use `connection` or the default profile.
    config: str | None = None
    # Snowflake connection profile name (connections.toml). Use config or connection, not both.
    connection: str | None = None
    job_id: str | None = None

    # The job comes from model-catalog/models/; job_config= replaces it with a file.
    model: str = "thinkingmachines/Inkling-2-Small-MXFP8"
    context: str = "standard"
    hardware: str = "h200"
    lora: bool = True
    job_config: str | None = None
    # None keeps the job's value.
    lr: float | None = None
    train_batch_size: int | None = None
    max_seq_len: int | None = None
    # Tokenizer to build prompts with; None uses the job's model name (HF cache, offline).
    tokenizer: str | None = None
    # Inkling chat-template thinking effort; the published recipe runs with thinking off.
    reasoning_effort: str = "none"
    # CPU threads for the HPSv3 probe; None reads PAINT_PROBE_THREADS, else torch's default.
    probe_threads: int | None = None
    # Sketches rendered at once (one headless chromium each).
    render_workers: int = 8
    # Pairwise judge: "none" (wins scores 0, as published for the first live run) or "cortex"
    # (AI_COMPLETE on a vision model; see the README's "Cortex pairwise judge").
    judge: str = "none"
    judge_model: str = "qwen3-vl-235b-a22b"
    # Snowflake connection profile for the judge; None uses `connection`, then the default profile.
    judge_connection: str | None = None
    # Stage the images are PUT to, e.g. @DB.SCHEMA.PAINT_JUDGE; None creates a temporary stage.
    judge_stage: str | None = None
    judge_concurrency: int = 16
    judge_timeout_s: float = 120.0
    # Reply budget per judge call (model_parameters max_tokens; the answer is one letter).
    judge_max_tokens: int = 8
    # The model's AI_COMPLETE rate, to log judge/credits per step; None logs tokens only.
    judge_credits_per_million_tokens: float | None = None

    problems_per_batch: int = 8
    group_size: int = 8
    max_tokens: int = 8192
    temperature: float = 1.0
    top_p: float = 1.0

    max_steps: int | None = 100
    eps_clip: float = 0.2
    loss_agg_mode: str = "token-mean"
    entropy_coeff: float = 0.0
    remove_constant_reward_groups: bool = True
    # Beyond the published recipe (README "Beyond the published recipe"); the defaults are the port.
    # Prompts: "published" (one species, 8 palettes) or "varied" (46 subjects, 20% held out for eval).
    prompt_set: str = "published"
    # Probe term: "sigmoid" (sigmoid(mu/4), published) or "group_rank" (rank of mu within its group).
    probe_shaping: str = "sigmoid"
    # Drop a group whose kept rewards have a sample std below this (0.0 drops none).
    min_group_reward_std: float = 0.0
    # Weight of the colour-adherence term (0.0 = off); the reward's maximum is 1 + color_weight.
    color_weight: float = 0.0
    # Sample and score the eval prompts every this many steps, without a gradient; None never does.
    eval_every: int | None = None

    debug_image_tag: str | None = None
    weight_sync_format: str | None = None
    weight_sync_bucket_size: int | None = None

    log_path: str = "/tmp/cortex-training-recipes/paint-with-code"
    wandb_project: str | None = None
    wandb_name: str | None = None
    sf_tracking: bool = False


def load_tokenizer(name: str):
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(name)


def train_batches(problems: list, problems_per_batch: int, max_steps: int | None) -> list[list]:
    """``max_steps`` batches of ``problems_per_batch``, cycling the problems in order (the published
    run is 100 batches over the 224 prompts); one pass when ``max_steps`` is None."""
    if not problems or problems_per_batch <= 0:
        return []
    n_batches = len(problems) // problems_per_batch if max_steps is None else max_steps
    stream = itertools.cycle(problems)
    return [list(itertools.islice(stream, problems_per_batch)) for _ in range(n_batches)]


def score_batch(task, results: list[dict], answers: list, max_tokens: int | None) -> list[tuple[float | None, dict]]:
    """Score every rollout of a batch: ``task.score_many`` (parallel renders, one probe call) when
    the task has it, else ``score_response`` one by one."""
    many = getattr(task, "score_many", None)
    if callable(many):
        texts = [result.get("text") or "" for result in results]
        # The answers (palettes) are passed only when some are set, as the colour term needs them.
        return many(texts, answers=answers) if any(answer is not None for answer in answers) else many(texts)
    return [
        task.score_response(result.get("text") or "", answer, result=result, max_tokens=max_tokens)
        for result, answer in zip(results, answers)
    ]


def shape_group(task, scored: list[tuple[float | None, dict]]) -> list[tuple[float | None, dict]]:
    shape = getattr(task, "shape_group", None)
    return shape(scored) if callable(shape) else scored


def low_std_group(rewards: list[float | None], min_std: float) -> bool:
    """True when ``min_std`` is set and the group's kept rewards have a sample std below it
    (a group with fewer than two kept rewards has std 0)."""
    if min_std <= 0.0:
        return False
    kept = [reward for reward in rewards if reward is not None]
    return (statistics.stdev(kept) if len(kept) > 1 else 0.0) < min_std


def eval_metrics(task, client, job_id: str, test_problems: list, tokenizer, config, sampling_params) -> dict:
    """One sample per eval prompt from the loop's sampler (no gradient), scored with the training
    reward: ``eval/reward_mean`` and ``eval/mu_mean`` over the kept samples, ``eval/gate_pass``
    over all samples, and the eval's judge counts as ``eval/judge/``."""
    prompts = [
        task.build_prompt(problem, tokenizer, reasoning_effort=config.reasoning_effort) for problem, _ in test_problems
    ]
    request_id = client.generate(job_id, prompts=prompts, sampling_params=sampling_params)
    results = client.poll_request(job_id, request_id)["results"]
    if len(results) != len(prompts):
        raise RuntimeError(f"asked for {len(prompts)} eval rollouts, got {len(results)} results")
    scored = score_batch(task, results, [answer for _, answer in test_problems], config.max_tokens)
    # The eval's judge calls are logged as eval/judge/, so the next step's judge/ counts stay its own.
    usage: dict[str, float] = {}
    take_usage = getattr(getattr(task, "judge", None), "take_usage", None)
    if callable(take_usage):
        usage = {f"eval/judge/{name}": float(value) for name, value in take_usage().items()}
    # Each eval prompt is a group of one.
    scored = [shape_group(task, [item])[0] for item in scored]
    rewards = [reward for reward, _ in scored if reward is not None]
    mus = [meta["mu"] for reward, meta in scored if reward is not None and "mu" in meta]
    nan = float("nan")
    return {
        "eval/reward_mean": sum(rewards) / len(rewards) if rewards else nan,
        "eval/mu_mean": sum(mus) / len(mus) if mus else nan,
        "eval/gate_pass": sum(meta.get("gate") == "ok" for _, meta in scored) / len(scored) if scored else nan,
        "eval/dropped": len(scored) - len(rewards),
        **usage,
    }


def run(config: Config, task: PaintTask) -> None:
    body = job_body(config)
    if config.job_config is None and config.job_id is None:
        try:
            write_job_record(config, body)
        except OSError as err:
            logger.warning("Could not record this run's job (%s); continuing", err)
    subs = {sub.get("job_type"): sub for sub in body.get("sub_job_configs") or ()}
    training_sub = subs.get("training") or {}
    sampling_sub = subs.get("sampling") or {}
    training = training_sub.get("training_config") or {}
    sampling = sampling_sub.get("inference_config") or {}
    learning_rate = float((training.get("optimizer") or {}).get("lr"))
    max_seq_len = int(training.get("max_seq_len") or sampling.get("max_seq_len"))
    lora_rank = int((training.get("peft_config") or sampling.get("peft_config") or {}).get("r") or 0)
    router_replay = bool(
        (training.get("router_replay") or {}).get("enabled")
        or (sampling.get("router_replay") or {}).get("enabled")
    )
    model_name = training_sub.get("model_name") or sampling_sub.get("model_name") or config.model
    seed = training_sub.get("seed", sampling_sub.get("seed", 42))
    seed = 42 if seed is None else int(seed)

    tokenizer = load_tokenizer(config.tokenizer or model_name)
    pad_token_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    stop_ids = [int(tokenizer.eos_token_id)]
    stop_params = router_replay_stop_params(stop_ids, tokenizer) if router_replay else stop_params_for(stop_ids)
    sampling_params = {
        "max_tokens": config.max_tokens,
        "temperature": config.temperature,
        "top_p": config.top_p,
        **stop_params,
    }

    dataset = task.load(seed=seed)
    train_problems = dataset.train
    batches = train_batches(train_problems, config.problems_per_batch, config.max_steps)
    total_steps = len(batches)

    client = make_client(config.config, config.connection)
    with running_job(client, body, job_id=config.job_id) as job_id:
        ml_logger = setup_logging(config, client=client, job_id=job_id)
        sampling_job_id: str | None = None
        if router_replay:
            bootstrap_router_replay(
                client, job_id, max_cache_bytes=(training.get("router_replay") or {}).get("max_cache_bytes")
            )
            sampling_job_id = f"{job_id}:sampling:0"

        for batch_idx in range(total_steps):
            t_start = time.time()
            metrics: dict[str, float] = {
                "progress/batch": batch_idx,
                "progress/done_frac": (batch_idx + 1) / max(total_steps, 1),
                "optim/lr": learning_rate,
            }
            batch = batches[batch_idx]
            prompt_tokens_P = [
                task.build_prompt(problem, tokenizer, reasoning_effort=config.reasoning_effort) for problem, _ in batch
            ]
            prompts_D = [tokens for tokens in prompt_tokens_P for _ in range(config.group_size)]
            sample_ids_D = [f"rl-{batch_idx}-{i}" for i in range(len(prompts_D))]
            generate_params = (
                sampling_params_with_sample_ids(sampling_params, sample_ids_D) if router_replay else sampling_params
            )
            request_id = client.generate(job_id, prompts=prompts_D, sampling_params=generate_params)
            results_D = client.poll_request(job_id, request_id)["results"]
            if len(results_D) != len(prompts_D):
                raise RuntimeError(f"asked for {len(prompts_D)} rollouts, got {len(results_D)} results")

            scored_D = score_batch(task, results_D, [answer for _, answer in batch for _ in range(config.group_size)], config.max_tokens)
            take_usage = getattr(getattr(task, "judge", None), "take_usage", None)
            if callable(take_usage):
                metrics.update({f"judge/{name}": float(value) for name, value in take_usage().items()})
            kept_rewards: list[float] = []
            n_dropped = 0
            n_low_std = 0
            task_metrics: dict[str, list[float]] = {}
            datums_D: list[TrainSequence] = []
            trained_sample_ids: list[str] = []
            for problem_idx, (prompt_tokens, (_, answer)) in enumerate(zip(prompt_tokens_P, batch)):
                group_slice = slice(problem_idx * config.group_size, (problem_idx + 1) * config.group_size)
                group = results_D[group_slice]
                scored = shape_group(task, scored_D[group_slice])
                rewards_G = [reward for reward, _ in scored]
                for _, meta in scored:
                    for name, value in meta.items():
                        if isinstance(value, (int, float)) and not isinstance(value, bool):
                            task_metrics.setdefault(name, []).append(float(value))
                kept_rewards.extend(reward for reward in rewards_G if reward is not None)
                n_dropped += sum(reward is None for reward in rewards_G)
                advantages_G = group_advantages(rewards_G)
                kept_advantages = [advantage for advantage in advantages_G if advantage is not None]
                if not kept_advantages:
                    continue
                if config.remove_constant_reward_groups and all(advantage == 0.0 for advantage in kept_advantages):
                    continue
                if low_std_group(rewards_G, config.min_group_reward_std):
                    n_low_std += 1
                    continue
                for result, advantage, sample_id in zip(group, advantages_G, sample_ids_D[group_slice]):
                    if advantage is None:
                        continue
                    sampled_tokens = [int(token) for token in (result.get("token_ids") or [])]
                    if not sampled_tokens:
                        continue
                    datums_D.append(sequence_from_rollout(prompt_tokens, sampled_tokens, advantage=advantage))
                    trained_sample_ids.append(sample_id)

            train_loss = float("nan")
            if not datums_D:
                logger.warning("Batch %d: no rollouts to train on, skipping the optimizer step", batch_idx)
            else:
                kwargs, context = collate(
                    datums_D, pad_token_id=pad_token_id, max_seq_len=max_seq_len, temperature=config.temperature
                )
                fwd_bwd_result, step_result = forward_backward_step(
                    client,
                    job_id,
                    kwargs,
                    context=context,
                    learning_rate=learning_rate,
                    processing=processing_block(config, global_batch_size=len(datums_D)),
                    rr_sample_ids=(trained_sample_ids if router_replay else None),
                    router_replay_sampling_job_id=sampling_job_id,
                )
                train_loss = float(fwd_bwd_result["avg_loss"])
                metrics.update(fwd_bwd_result.get("metrics") or {})
                metrics.update(step_result.get("metrics") or {})
                sync_weights(
                    client,
                    job_id,
                    weight_format="lora" if lora_rank > 0 else config.weight_sync_format,
                    bucket_size=config.weight_sync_bucket_size,
                )
            if router_replay:
                trained = set(trained_sample_ids)
                unused = [sample_id for sample_id in sample_ids_D if sample_id not in trained]
                if unused:
                    discard_router_replay(client, job_id, unused)

            metrics.update(
                {
                    "reward/mean": (sum(kept_rewards) / len(kept_rewards)) if kept_rewards else float("nan"),
                    "reward/std": statistics.pstdev(kept_rewards) if len(kept_rewards) > 1 else 0.0,
                    "rollouts/total": len(results_D),
                    "rollouts/dropped": n_dropped,
                    "rollouts/trained": len(datums_D),
                    "train/avg_loss": train_loss,
                    "time/total": time.time() - t_start,
                }
            )
            if config.min_group_reward_std > 0.0:
                metrics["groups/dropped_low_std"] = n_low_std
            metrics.update({f"env/all/{name}": sum(v) / len(v) for name, v in task_metrics.items()})
            if config.eval_every and (batch_idx + 1) % config.eval_every == 0 and dataset.test:
                metrics.update(
                    eval_metrics(task, client, job_id, dataset.test, tokenizer, config, sampling_params)
                )
            ml_logger.log_metrics(metrics, step=batch_idx)

        saved = save_example_checkpoints(client, job_id)
        log_saved_checkpoints(
            connection_args=example_connection_args(config.config, config.connection),
            job_id=job_id,
            saved=saved,
            sampling_command="evaluate",
            job_args=inference_job_args(body, context=config.context if config.job_config is None else None),
            temperature=config.temperature,
            max_tokens=config.max_tokens,
            top_p=config.top_p,
            max_examples=None,
            renderer_name=None,
        )
    ml_logger.close()


def preflight(probe) -> None:
    """Render and probe one sketch before any job is submitted, so a missing browser or probe
    Python fails here instead of dropping every sample of a running job."""
    from recipes.rl_quickstart.paint_with_code.bench_probe import BENCH_SKETCH

    png, meta = render_sketch(BENCH_SKETCH)
    if png is None:
        raise SystemExit(f"the renderer cannot paint a known-good sketch: {meta}")
    if probe(png) is None:
        raise SystemExit(
            "the HPSv3 probe failed (see the warning above); set PAINT_PROBE_PYTHON to a Python with hpsv3==1.0.0, "
            "matplotlib and tensorboard"
        )


def judge_preflight(judge) -> None:
    """One tiny AI_COMPLETE call before any job is submitted, so a connection without a warehouse,
    an unusable stage or an unavailable model fails here instead of dropping every sample."""
    from recipes.rl_quickstart.paint_with_code.judge import JudgePreflightError

    try:
        judge.preflight()
    except JudgePreflightError as err:
        raise SystemExit(str(err)) from err


def open_judge_connection(name: str | None):
    import snowflake.connector

    return snowflake.connector.connect(connection_name=name) if name else snowflake.connector.connect()


def make_judge(config: Config, connection):
    """``(judge, references)`` for ``PaintTask``: both None unless ``judge=cortex``."""
    if config.judge == "none":
        return None, None
    if config.judge != "cortex":
        raise SystemExit(f"judge must be none or cortex, not {config.judge!r}")
    from recipes.rl_quickstart.paint_with_code.judge import CortexPairwiseJudge
    from recipes.rl_quickstart.paint_with_code.references import ReferencePool

    judge = CortexPairwiseJudge(
        connection,
        model=config.judge_model,
        stage=config.judge_stage,
        max_concurrency=config.judge_concurrency,
        timeout_s=config.judge_timeout_s,
        credits_per_million_tokens=config.judge_credits_per_million_tokens,
        max_tokens=config.judge_max_tokens,
    )
    return judge, ReferencePool()


def main(config: Config) -> None:
    # By default (judge=none) the first live run: gates, length and HPSv3 on CPU; no pairwise
    # judge, so its 0.60 weight scores 0. judge=cortex scores it with AI_COMPLETE.
    # npm-installs the pinned renderer packages into PAINT_RENDER_HOME unless they are there.
    if config.judge not in ("none", "cortex"):
        raise SystemExit(f"judge must be none or cortex, not {config.judge!r}")
    setup_renderer()
    connection = None
    if config.judge == "cortex":
        connection = open_judge_connection(config.judge_connection or config.connection)
    probe = HPSv3Probe(threads=config.probe_threads)
    try:
        preflight(probe)
        judge, references = make_judge(config, connection)
        if judge is not None:
            judge_preflight(judge)
        task = PaintTask(
            probe=probe,
            judge=judge,
            references=references,
            render_workers=config.render_workers,
            prompt_set=config.prompt_set,
            probe_shaping=config.probe_shaping,
            color_weight=config.color_weight,
        )
        run(config, task)
    finally:
        probe.close()
        if connection is not None:
            connection.close()


if __name__ == "__main__":
    chz.nested_entrypoint(main)
