# Copyright 2025 Snowflake Inc.
# SPDX-License-Identifier: Apache-2.0

"""Reusable GRPO workflow runner."""

from __future__ import annotations

import inspect
import json
import logging
import statistics
import time
from pathlib import Path
from typing import Any
from typing import Protocol

import torch

from cortex_training.client import media_processing_from_job
from recipes.logging import setup_logging
from recipes.rl_quickstart import mismatch
from recipes.utils import MediaPrompt
from recipes.utils import TrainSequence
from recipes.utils import bootstrap_router_replay
from recipes.utils import build_renderer
from recipes.utils import collate
from recipes.utils import derive_dp_size
from recipes.utils import discard_router_replay
from recipes.utils import build_job
from recipes.utils import encoded_media_batch
from recipes.utils import forward
from recipes.utils import forward_backward_step
from recipes.utils import generate_results
from recipes.utils import inference_job_args
from recipes.utils import log_saved_checkpoints
from recipes.utils import model_slug
from recipes.utils import make_client
from recipes.utils import media_batch_inputs
from recipes.utils import example_connection_args
from recipes.utils import router_replay_stop_params
from recipes.utils import running_job
from recipes.utils import sampled_token_logprobs
from recipes.utils import sampling_params_with_sample_ids
from recipes.utils import save_checkpoint
from recipes.utils import save_example_checkpoints
from recipes.utils import sequence_from_rollout
from recipes.utils import shifted_rollout_logprobs
from recipes.utils import shifted_tensor
from recipes.utils import stop_params_for
from recipes.utils import sync_weights

logger = logging.getLogger(__name__)
logging.getLogger("httpx").setLevel(logging.WARN)
logging.getLogger("urllib3").setLevel(logging.WARN)
logging.getLogger("tinker_cookbook.renderers.base").setLevel(logging.ERROR)

_EXAMPLE_DIR = Path(__file__).resolve().parent
# Each run writes the job it built here (the folder is not committed).
CONFIGS_DIR = _EXAMPLE_DIR / "configs"


class Config(Protocol):
    # Legacy JSON connection file. Omit it to use `connection` or the default profile.
    config: str | None = None
    # Snowflake connection profile name (connections.toml). Use config or connection, not both.
    connection: str | None = None
    job_id: str | None
    model: str
    context: str
    hardware: str
    lora: bool
    job_config: str | None
    lr: float | None
    train_batch_size: int | None
    max_seq_len: int | None
    problems_per_batch: int
    group_size: int
    max_tokens: int
    temperature: float
    top_p: float
    max_steps: int | None
    eps_clip: float
    loss_agg_mode: str
    entropy_coeff: float
    remove_constant_reward_groups: bool
    debug_image_tag: str | None
    eval_every: int
    save_every: int
    n_test: int | None
    eval_temperature: float | None
    eval_max_tokens: int | None
    use_sampler_logprobs: bool
    # Opt-in mismatch measurement and correction (see the README's "Trainer and sampler mismatch").
    mismatch_metrics: bool = False
    correction: str = "none"
    tis_cap: float = 2.0
    geo_mask_low: float = 0.99
    geo_mask_high: float = 1.01
    resume: bool = False
    # Opt-in: every N steps, a resumable checkpoint (weights and optimizer state); 0 = off.
    resumable_every: int = 0
    poll_timeout: float | None
    idle_timeout_seconds: int | None
    weight_sync_format: str | None
    weight_sync_bucket_size: int | None
    renderer_name: str | None


class Task(Protocol):
    name: str
    evaluation_name: str

    def load(self, *, seed: int): ...

    # Token ids, or a MediaPrompt for a prompt that holds an image or a video.
    def build_prompt(self, problem: Any, renderer) -> list[int] | MediaPrompt: ...

    def score_response(
        self,
        response: str,
        answer: Any,
        *,
        result: dict,
        max_tokens: int | None,
    ) -> tuple[float, dict[str, float]]: ...

    def make_evaluator(
        self,
        test_problems,
        renderer,
        *,
        sampling_params: dict,
        n_test: int | None,
    ): ...


def job_body(config: Config) -> dict:
    """The RL job: the catalog's training and inference files, rl/overrides.json,
    rl/overrides-full.json for a full-weight run, the example's own overrides.json
    (see :func:`_example_overrides`), then ``config``, with router replay filled in
    using the fixed default caps for an MoE model. A ``job_config`` file is used as
    is instead, plus ``config``'s settings. With ``use_sampler_logprobs`` at a
    training temperature other than 1.0, the sampling sub-job also gets
    ``logprobs_mode=processed_logprobs`` and ``top_p < 1`` is refused (see
    :func:`sampler_logprobs_mode`).
    """
    body = build_job(
        "rl",
        model=config.model,
        context=config.context,
        hardware=config.hardware,
        lora=config.lora,
        job_config=config.job_config,
        example_dir=_EXAMPLE_DIR,
        search_dirs=(_EXAMPLE_DIR, CONFIGS_DIR),
        overrides=(*(() if config.lora else (_EXAMPLE_DIR / "overrides-full.json",)), *_example_overrides(config)),
        lr=config.lr,
        train_batch_size=config.train_batch_size,
        max_seq_len=config.max_seq_len,
        rollout_batch_size=config.problems_per_batch * config.group_size,
        idle_timeout_seconds=config.idle_timeout_seconds,
        debug_image_tag=config.debug_image_tag,
    )
    if sampler_logprobs_mode(config):
        set_processed_logprobs_mode(body)
    return body


# vLLM returns logprobs before temperature (``raw_logprobs``) unless the engine is told otherwise. The trainer
# recomputes them at the run's temperature, so away from temperature 1.0 they must be the processed ones.
PROCESSED_LOGPROBS_MODE = "processed_logprobs"


def sampler_logprobs_mode(config: Config) -> bool:
    """Whether the job's sampler must return ``processed_logprobs`` for ``config`` to train on them.

    The trainer recomputes logprobs over the full vocabulary at the training ``temperature``. vLLM's default,
    ``raw_logprobs``, is taken before temperature and top_p, so it matches at temperature 1.0 (with any top_p) and
    the job is left as is there. At another temperature, ``processed_logprobs`` matches when ``top_p`` is 1; with
    ``top_p < 1`` it is renormalised over the kept tokens, so neither mode matches and the run is refused.
    ``eval_temperature`` does not count: eval samples train nothing.

    Returns:
        ``True`` when ``use_sampler_logprobs`` is on and the temperature is not 1.0.

    Raises:
        ValueError: ``use_sampler_logprobs`` at a temperature other than 1.0 with ``top_p`` below 1.
    """
    if not getattr(config, "use_sampler_logprobs", False) or config.temperature == 1.0:
        return False
    top_p = getattr(config, "top_p", 1.0)
    if top_p is not None and top_p < 1.0:
        raise ValueError(
            f"top_p={top_p} with use_sampler_logprobs=True at temperature={config.temperature} is not supported: "
            "the trainer recomputes logprobs over the full vocabulary at the temperature, and neither vLLM "
            "logprobs mode returns those (raw_logprobs is before the temperature, processed_logprobs is "
            "renormalised over the tokens top_p keeps). Use top_p=1.0, temperature=1.0, or "
            "use_sampler_logprobs=False."
        )
    return True


def _logprobs_mode_problem(mode: Any) -> str:
    """Why ``mode`` doesn't give the trainer's logprobs."""
    if isinstance(mode, str) and mode.endswith("_logits"):
        return f"{mode!r} returns logits, not logprobs"
    if mode == "raw_logprobs":
        return f"{mode!r} returns logprobs before the temperature"
    return f"{mode!r} is not a mode that returns them at that temperature"


def warn_attached_logprobs_mode(config: Config) -> None:
    """Warn that an attached job (``job_id=``) keeps the logprobs mode it was created with.

    The job body is not submitted on attach, so a job created without ``processed_logprobs`` still returns raw
    logprobs at a training temperature other than 1.0.
    """
    if config.job_id is not None and sampler_logprobs_mode(config):
        logger.warning(
            "Attaching to job %s: it keeps the logprobs_mode it was created with. use_sampler_logprobs=True at "
            "temperature=%s needs the sampling sub-job's vllm_config.extra_engine_kwargs.logprobs_mode=%r; a job "
            "created without it returns logprobs before the temperature.",
            config.job_id,
            config.temperature,
            PROCESSED_LOGPROBS_MODE,
        )


def set_processed_logprobs_mode(body: dict) -> dict:
    """Set the sampling sub-job's ``vllm_config.extra_engine_kwargs.logprobs_mode`` to ``processed_logprobs``.

    vLLM's default, ``raw_logprobs``, is taken before temperature scaling, but the trainer recomputes logprobs at
    the run's ``temperature``, so at a temperature other than 1.0 the importance ratios, clipping and mismatch
    metrics would compare two different distributions. A body that already sets ``processed_logprobs``, under
    ``extra_engine_kwargs`` or at the top of ``vllm_config``, is left as is, so the engine never gets the key twice.
    Otherwise ``body`` is edited in place.

    Returns:
        ``body``.

    Raises:
        ValueError: The sampling sub-job sets another ``logprobs_mode``, under ``extra_engine_kwargs`` or at the
            top of ``vllm_config``.
    """
    for sub in body.get("sub_job_configs") or ():
        if not isinstance(sub, dict) or sub.get("job_type") != "sampling":
            continue
        inference_config = sub.setdefault("inference_config", {})
        vllm_config = inference_config.get("vllm_config")
        if vllm_config is None:
            vllm_config = inference_config["vllm_config"] = {}
        extra = vllm_config.get("extra_engine_kwargs") or {}
        modes = [
            (where, mapping["logprobs_mode"])
            for where, mapping in (("vllm_config.extra_engine_kwargs", extra), ("vllm_config", vllm_config))
            if mapping.get("logprobs_mode") is not None
        ]
        for where, mode in modes:
            if mode != PROCESSED_LOGPROBS_MODE:
                raise ValueError(
                    f"the sampling sub-job sets {where}.logprobs_mode={mode!r}, but use_sampler_logprobs=True at a "
                    f"temperature other than 1.0 needs {PROCESSED_LOGPROBS_MODE!r}: the trainer recomputes "
                    f"logprobs at the run's temperature, and {_logprobs_mode_problem(mode)}. Remove the key, set it "
                    f"to {PROCESSED_LOGPROBS_MODE!r}, or use use_sampler_logprobs=False."
                )
        if modes:
            # Already processed_logprobs (at either level): keep the body, so the engine never sees two keys.
            continue
        vllm_config.setdefault("extra_engine_kwargs", {})["logprobs_mode"] = PROCESSED_LOGPROBS_MODE
    return body


def _example_overrides(config: Config) -> list[Path]:
    """The ``overrides.json`` next to the entry point that defines ``config``'s class.

    It applies after ``rl/overrides.json`` and ``rl/overrides-full.json`` to that
    example only, for example ``rl/geometry_grpo/overrides.json``. An example
    without one gets none.
    """
    path = Path(inspect.getfile(type(config))).resolve().parent / "overrides.json"
    return [path] if path.is_file() else []


def job_record_path(config: Config) -> Path:
    """Where a run records the job it built: ``<slug>-<context>-<hw>-<lora|full>.json``."""
    mode = "lora" if config.lora else "full"
    return CONFIGS_DIR / f"{model_slug(config.model)}-{config.context}-{config.hardware.lower()}-{mode}.json"


def write_job_record(config: Config, body: dict) -> Path:
    """Write the job this run generated, over the previous record for the same selection.

    ``train`` calls it before the job is submitted, so the file is the body the
    run built -- a reproducible starting point whose router-replay caps match
    this run's settings, not whatever last reached ``running``. It keeps the
    debug image tag, but passing the file back with ``job_config=`` does not
    re-enable debug on its own: loading a body never opens the internal-only
    gate, so to replay on that image you re-authorize debug explicitly (pass
    ``debug_image_tag=`` again, or set ``CORTEX_TRAINING_ENABLE_DEBUG_OPTIONS``
    yourself). The folder is gitignored, so the tag is never committed.
    """
    path = job_record_path(config)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(body, indent=2) + "\n", encoding="utf-8")
    logger.info("Wrote this run's job to %s; edit it and pass it back with job_config=%s", path, path)
    return path


def processing_block(config: Config, global_batch_size: int) -> dict:
    return {
        "loss_fn": "grpo",
        "post": ["compute_logprobs"],
        "config": {
            "eps_clip": config.eps_clip,
            "loss_agg_mode": config.loss_agg_mode,
            "entropy_coeff": config.entropy_coeff,
            "global_batch_size": global_batch_size,
        },
    }


def generate_prompt(prompt: list[int] | MediaPrompt):
    """What generate takes for a task's prompt."""
    return prompt.model_input if isinstance(prompt, MediaPrompt) else prompt


def rollout_prompt_tokens(prompt: list[int] | MediaPrompt, result: dict) -> list[int]:
    """The prompt ids a rollout trains on: the sampler's expansion for a media prompt."""
    if not isinstance(prompt, MediaPrompt):
        return prompt
    expanded = result.get("prompt_token_ids")
    if not expanded:
        raise RuntimeError("a media prompt's generate result has no prompt_token_ids to train on")
    return [int(token) for token in expanded]


def pad_to_data_parallel(datums, media, sample_ids, spare, dp_size: int) -> int:
    """Pad a step with fewer rows than data-parallel ranks from *spare* rollouts that carry no loss.

    The trainer gives every rank at least one row. A padding row is a rollout of a group dropped for equal
    rewards, with advantage 0 and an all-zero loss mask, so it adds nothing to the loss or the gradient; it keeps
    its own sample id for router replay. Appends to *datums*, *media* and *sample_ids* in place and returns how
    many rows it added. A step still short (too few spare rollouts) goes to the trainer, which refuses it.
    """
    added = 0
    for prompt, result, sample_id in spare:
        if not datums or len(datums) >= dp_size:
            break
        sampled_tokens = [int(token) for token in (result.get("token_ids") or [])]
        if not sampled_tokens:
            continue
        padding = sequence_from_rollout(rollout_prompt_tokens(prompt, result), sampled_tokens, advantage=0.0)
        padding.loss_mask = [0.0] * len(padding.loss_mask)
        datums.append(padding)
        media.append(prompt if isinstance(prompt, MediaPrompt) else None)
        sample_ids.append(sample_id)
        added += 1
    return added


def should_eval(step: int, total_steps: int, eval_every: int) -> bool:
    return eval_every > 0 and (step % eval_every == 0 or step == total_steps - 1)


def should_save(step: int, total_steps: int, save_every: int) -> bool:
    return save_every > 0 and (step + 1) % save_every == 0 and step + 1 < total_steps


_OPTION_DEFAULTS: dict[str, Any] = {
    "use_sampler_logprobs": False,
    "mismatch_metrics": False,
    "correction": "none",
    "tis_cap": 2.0,
    "geo_mask_low": 0.99,
    "geo_mask_high": 1.01,
    "resume": False,
    "resumable_every": 0,
}


class NoResumableCheckpointError(RuntimeError):
    """``resume=True`` found no resumable checkpoint (or no data cursor for it) to restore."""


def run_options(config: Config) -> dict[str, Any]:
    """The mismatch, correction, and resume settings of ``config``, checked.

    Raises:
        ValueError: An unknown ``correction``, a correction without ``use_sampler_logprobs``, a bad
            cap or band, or ``resume`` without ``job_id``.
    """
    options = {name: getattr(config, name, default) for name, default in _OPTION_DEFAULTS.items()}
    if options["correction"] not in mismatch.CORRECTIONS:
        raise ValueError(f"correction must be one of {', '.join(mismatch.CORRECTIONS)}, got {options['correction']!r}")
    if not options["use_sampler_logprobs"]:
        if options["correction"] != "none":
            raise ValueError(f"correction={options['correction']} needs use_sampler_logprobs=True")
        if options["mismatch_metrics"]:
            logger.warning("use_sampler_logprobs=False, so the run logs no mismatch metrics")
    if options["correction"] == "tis" and not options["tis_cap"] > 0:
        raise ValueError(f"tis_cap must be positive, got {options['tis_cap']}")
    if options["correction"] == "geo_mask" and not 0 < options["geo_mask_low"] <= 1 <= options["geo_mask_high"]:
        raise ValueError(
            f"geo_mask needs 0 < geo_mask_low <= 1 <= geo_mask_high, got "
            f"[{options['geo_mask_low']}, {options['geo_mask_high']}]"
        )
    if not isinstance(options["resumable_every"], int) or options["resumable_every"] < 0:
        raise ValueError(f"resumable_every must be a non-negative integer, got {options['resumable_every']!r}")
    if options["resume"] and config.job_id is None:
        raise ValueError("resume=True needs job_id, the job whose resumable checkpoint to restore")
    return options


def check_router_replay_options(options: dict[str, Any], router_replay: bool) -> None:
    """Refuse a correction with router replay.

    ``tis`` and ``geo_mask`` need pi_old under the routing the trained pass replays, and the training
    forward can't replay the sampler's routing yet. Metrics only (``correction=none``) is allowed: its
    forward runs under the trainer's own routing.

    Raises:
        ValueError: ``router_replay`` is on and ``correction`` is ``tis`` or ``geo_mask``.
    """
    if router_replay and options["correction"] != "none":
        raise ValueError(
            f"correction={options['correction']} is not supported with router replay: pi_old must be computed "
            "under the trained pass's routing, and the training forward can't replay the sampler's routing yet. "
            "Use correction=none (mismatch_metrics=true logs the mismatch under the trainer's own routing) or "
            "turn router replay off"
        )


def prompt_image_count(prompt: Any) -> int:
    """How many images a rollout's prompt holds (0 for a text prompt)."""
    if not isinstance(prompt, MediaPrompt):
        return 0
    return sum(1 for chunk in getattr(prompt.model_input, "chunks", ()) if type(chunk).__name__ == "ImageChunk")


def mismatch_and_correct(
    client,
    job_id: str,
    kwargs: dict,
    context: dict,
    sampler_shifted,
    image_counts: list[int],
    *,
    trained_rows: int,
    media_processing: dict | None,
    options: dict[str, Any],
    router_replay: bool = False,
) -> dict[str, float]:
    """Score the batch's sampled tokens with the trainer, log mismatch metrics, and apply the correction.

    With ``correction`` ``none`` (metrics only), a forward result without usable logprobs logs one
    warning per run, and the step goes on with no metrics. With a correction, it raises.

    The forward sends no router replay fields, even with ``router_replay``: the training forward
    can't replay the sampler's routing yet, and a forward that names the sampling job would make the
    sampler wait for a replay that never comes. With router replay the metrics therefore compare the
    trainer under its own routing with the sampler (``mismatch/trainer_routing`` is 1.0), and the
    trained pass's replay entries are left for it untouched. :func:`check_router_replay_options`
    refuses a correction with router replay, since pi_old must be computed under the trained routing.

    Updates ``context`` in place (with a correction, ``old_log_probs_shifted`` becomes the trainer's own
    log-probabilities; ``advantages`` for ``tis``, ``loss_mask`` for ``geo_mask``) and returns the step's ``mismatch/*`` and ``correction/*`` metrics.

    Raises:
        RuntimeError: A correction is on and the forward returned no usable logprobs (missing or of the
            wrong shape), so the step can't be corrected.
    """
    loss_mask = context["loss_mask"]
    labels = mismatch.next_token_labels(kwargs["input_ids"], loss_mask)
    result = forward(
        client,
        job_id,
        {**kwargs, "labels": labels},
        media_processing=media_processing,
    )
    try:
        trainer_shifted = mismatch.trainer_logprobs(result, tuple(loss_mask.shape))
    except ValueError as error:
        if options["correction"] != "none":
            raise RuntimeError(
                f"correction={options['correction']} needs the trainer's log-probabilities, but its forward "
                f"returned none usable ({error}); refusing to train this step without the correction"
            ) from error
        if not options.get("_warned_no_trainer_logprobs"):
            options["_warned_no_trainer_logprobs"] = True
            logger.warning(
                "The trainer's forward returned no usable logprobs (%s), so steps like this one log no mismatch "
                "metrics and apply no correction",
                error,
            )
        return {}
    trained_mask = loss_mask.clone()
    trained_mask[trained_rows:] = 0.0
    out: dict[str, float] = {}
    if options["mismatch_metrics"]:
        out.update(mismatch.mismatch_metrics(sampler_shifted, trainer_shifted, trained_mask, image_counts))
        if router_replay:
            # 1.0: the trainer scored the tokens under its own routing, not the sampler's replayed routing
            # (0.0 is for when the training forward can replay it).
            out["mismatch/trainer_routing"] = 1.0
    if options["correction"] != "none":
        # The correction accounts for the sampler, so the server's own ratio is taken against the trainer's
        # pi_old (1 at the start of the step) rather than counting the mismatch a second time.
        context["old_log_probs_shifted"] = torch.where(loss_mask > 0, trainer_shifted, torch.zeros_like(trainer_shifted))
    if options["correction"] == "tis":
        context["advantages"], stats = mismatch.apply_tis(
            context["advantages"], sampler_shifted, trainer_shifted, trained_mask, options["tis_cap"]
        )
        out.update(stats)
    elif options["correction"] == "geo_mask":
        context["loss_mask"], stats = mismatch.apply_geo_mask(
            loss_mask,
            sampler_shifted,
            trainer_shifted,
            options["geo_mask_low"],
            options["geo_mask_high"],
            trained_rows,
        )
        context["advantages"] = context["advantages"] * (context["loss_mask"] > 0)
        out.update(stats)
    return out


class ResumeMismatchError(NoResumableCheckpointError):
    """``resume=True`` found a checkpoint saved with another ``problems_per_batch`` or dataset seed."""


def resume_cursor_path(config: Config, job_id: str) -> Path:
    """Where a run records, per resumable checkpoint, the step to continue from."""
    log_path = getattr(config, "log_path", None)
    folder = Path(log_path) if log_path else CONFIGS_DIR
    return folder / f"resume-{job_id}.json"


def _read_cursors(path: Path) -> dict[str, dict[str, Any]]:
    try:
        cursors = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}
    except (OSError, ValueError):
        return {"checkpoints": {}, "global_steps": {}}
    return {"checkpoints": dict(cursors.get("checkpoints") or {}), "global_steps": dict(cursors.get("global_steps") or {})}


def record_resume_cursor(
    path: Path,
    cursor: dict[str, int],
    *,
    checkpoint_id: str | None = None,
    global_steps: int | None = None,
) -> None:
    """Record ``cursor`` (``next_step``, ``problems_per_batch``, ``seed``) for a resumable checkpoint.

    The entry is keyed by ``checkpoint_id`` and, when the job's optimizer step count is known, by
    ``global_steps`` (so a run stopped during the save still finds the checkpoint it took).
    """
    cursors = _read_cursors(path)
    if global_steps is not None:
        cursors["global_steps"][str(global_steps)] = dict(cursor)
    if checkpoint_id:
        cursors["checkpoints"][checkpoint_id] = dict(cursor)
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(cursors, indent=2) + "\n", encoding="utf-8")
    except OSError as error:
        logger.warning("Couldn't record the resume step in %s: %s", path, error)


def _newest_resumable(client, job_id: str) -> dict | None:
    resumable = [
        checkpoint
        for checkpoint in client.list_checkpoints(job_id) or ()
        if checkpoint.get("checkpoint_type") == "resumable" and checkpoint.get("checkpoint_id")
    ]
    if not resumable:
        return None
    return max(
        enumerate(resumable),
        key=lambda item: (str(item[1].get("created_at") or ""), _int_or(item[1].get("global_steps"), -1), item[0]),
    )[1]


def _int_or(value: Any, default: int) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


def _reported_global_steps(step_result: dict) -> int | None:
    """The job's optimizer step count from a ``/step`` result, if it reports one."""
    for source in (step_result.get("metrics") or {}, step_result):
        value = _int_or(source.get("global_steps"), -1)
        if value >= 0:
            return value
    return None


def resume_from_checkpoint(
    client, job_id: str, cursor_path: Path, *, problems_per_batch: int, seed: int
) -> tuple[int, int | None]:
    """Load the job's newest resumable checkpoint (weights and optimizer state).

    Returns:
        The batch to run next and the checkpoint's optimizer step count (``None`` if unknown).

    Raises:
        NoResumableCheckpointError: The job has no resumable checkpoint, or ``log_path`` holds no
            step for the newest one.
        ResumeMismatchError: The checkpoint was saved by a run with another ``problems_per_batch``
            or dataset seed, so its step is a different data position.
    """
    newest = _newest_resumable(client, job_id)
    if newest is None:
        raise NoResumableCheckpointError(
            f"resume=True but job {job_id} has no resumable checkpoint; run with resumable_every > 0 first"
        )
    checkpoint_id = str(newest["checkpoint_id"])
    global_steps = _int_or(newest.get("global_steps"), -1)
    cursors = _read_cursors(cursor_path)
    if checkpoint_id in cursors["checkpoints"]:
        cursor = cursors["checkpoints"][checkpoint_id]
    elif global_steps >= 0 and str(global_steps) in cursors["global_steps"]:
        cursor = cursors["global_steps"][str(global_steps)]
    else:
        raise NoResumableCheckpointError(
            f"resume=True but {cursor_path} records no step for job {job_id}'s newest resumable checkpoint "
            f"{checkpoint_id}; resume with the log_path of the run that saved it"
        )
    if not isinstance(cursor, dict) or "next_step" not in cursor:
        raise ResumeMismatchError(
            f"resume=True but {cursor_path} records no problems_per_batch or seed for checkpoint {checkpoint_id}"
        )
    recorded = (cursor.get("problems_per_batch"), cursor.get("seed"))
    if recorded != (problems_per_batch, seed):
        raise ResumeMismatchError(
            f"resume=True but checkpoint {checkpoint_id} was saved with problems_per_batch={recorded[0]} and "
            f"seed={recorded[1]}, and this run has problems_per_batch={problems_per_batch} and seed={seed}; "
            "its step would be a different data position"
        )
    next_step = int(cursor["next_step"])
    request_id = client.load(job_id, checkpoint_id)
    client.poll_request(job_id, request_id)
    logger.info("Resumed job %s from checkpoint %s at step %d", job_id, checkpoint_id, next_step)
    return next_step, (global_steps if global_steps >= 0 else None)


def train(config: Config, task: Task) -> None:
    body = job_body(config)
    warn_attached_logprobs_mode(config)
    if config.job_id is not None and config.idle_timeout_seconds is not None:
        logger.warning(
            "Ignoring idle_timeout_seconds=%s when attaching to existing job %s",
            config.idle_timeout_seconds,
            config.job_id,
        )
    if (
        config.job_config is not None
        and config.job_id is None
        and config.idle_timeout_seconds is None
        and "idle_timeout_seconds" in body
    ):
        logger.info(
            "Loaded job_config %s sets idle_timeout_seconds=%s",
            config.job_config,
            body["idle_timeout_seconds"],
        )
    # Record the body this run generated, before submitting it. A job_config run
    # uses its file as is, and an attach submits nothing, so neither writes.
    if config.job_config is None and config.job_id is None:
        write_job_record(config, body)
    subs = {sub.get("job_type"): sub for sub in body.get("sub_job_configs") or ()}
    training_sub = subs.get("training") or {}
    sampling_sub = subs.get("sampling") or {}
    training = training_sub.get("training_config") or {}
    sampling = sampling_sub.get("inference_config") or {}
    learning_rate = float((training.get("optimizer") or {}).get("lr"))
    # Rollouts are collated at the training window, so a larger sampling window
    # would admit a rollout that overflows it at collation (build_job also rejects
    # this; the guard here also covers a body reached another way).
    training_window = training.get("max_seq_len")
    sampling_window = sampling.get("max_seq_len")
    if isinstance(training_window, int) and isinstance(sampling_window, int) and sampling_window > training_window:
        raise ValueError(
            f"the RL job's sampling max_seq_len {sampling_window} exceeds its training max_seq_len "
            f"{training_window}; lower the sampling window to at most the training window"
        )
    max_seq_len = int(training_window or sampling_window)
    # The trainer gives each data-parallel rank at least one row, so a step needs this many.
    dp_size = derive_dp_size(training_gpus=training.get("n_gpus"), sp_size=training.get("sp_size"))
    lora_rank = int(
        (training.get("peft_config") or sampling.get("peft_config") or {}).get("r") or 0
    )
    router_replay = bool(
        (training.get("router_replay") or {}).get("enabled")
        or (sampling.get("router_replay") or {}).get("enabled")
    )
    router_replay_max_cache_bytes = (training.get("router_replay") or {}).get(
        "max_cache_bytes"
    )
    model_name = training_sub.get("model_name") or sampling_sub.get("model_name")
    seed = training_sub.get("seed", sampling_sub.get("seed", 42))
    seed = 42 if seed is None else int(seed)

    options = run_options(config)
    check_router_replay_options(options, router_replay)
    want_sampler_logprobs = options["use_sampler_logprobs"]
    need_trainer_logprobs = (options["mismatch_metrics"] and want_sampler_logprobs) or options["correction"] != "none"
    # Training on sampler logprobs or correcting with them needs them on every rollout, as on main: a rollout
    # without them raises. Only a run that asked for metrics only tolerates one: that rollout's row is not
    # trained on, the other rows keep their sampler logprobs, and the step logs no mismatch metrics.
    strict_sampler_logprobs = not (options["mismatch_metrics"] and options["correction"] == "none")

    tokenizer, renderer, renderer_name = build_renderer(model_name, config.renderer_name)
    # tinker-cookbook's tml-renderers tokenizers (Inkling, Qwen4) have no pad_token_id.
    pad_token_id = getattr(tokenizer, "pad_token_id", None) or tokenizer.eos_token_id
    logger.info("Using renderer: %s", renderer_name)

    logger.info("Loading %s dataset...", task.name)
    task_dataset = task.load(seed=seed)
    train_problems = task_dataset.train

    n_train_batches = len(train_problems) // config.problems_per_batch
    total_steps = (
        n_train_batches
        if config.max_steps is None
        else min(n_train_batches, config.max_steps)
    )
    logger.info(
        "Training for %d rollout batches (%d problems, %d per batch, group_size=%d)",
        total_steps,
        len(train_problems),
        config.problems_per_batch,
        config.group_size,
    )

    stop_params = (
        router_replay_stop_params(renderer.get_stop_sequences(), tokenizer)
        if router_replay
        else stop_params_for(renderer.get_stop_sequences())
    )
    sampling_params = {
        "max_tokens": config.max_tokens,
        "temperature": config.temperature,
        "top_p": config.top_p,
        **stop_params,
    }
    if want_sampler_logprobs:
        sampling_params["logprobs"] = 0
        sampling_params["return_sampled_logprobs_only"] = True

    evaluator = None
    if config.eval_every > 0:
        if task_dataset.test is None:
            logger.warning(
                "eval_every=%d but %s has no held-out split, so no benchmark will be reported",
                config.eval_every,
                task.name,
            )
        else:
            eval_temperature = (
                config.temperature
                if config.eval_temperature is None
                else config.eval_temperature
            )
            evaluator = task.make_evaluator(
                task_dataset.test,
                renderer,
                sampling_params={
                    "max_tokens": config.eval_max_tokens or config.max_tokens,
                    "temperature": eval_temperature,
                    "top_p": config.top_p,
                    **stop_params,
                },
                n_test=config.n_test,
            )
            logger.info(
                "Held-out %s on %d problems",
                task.evaluation_name,
                len(evaluator.prompts),
            )
        logger.info(
            "After save, also run recipes.inference.evaluate (%s)",
            task.evaluation_name,
        )

    client_overrides: dict[str, Any] = {}
    if config.poll_timeout is not None:
        client_overrides["poll_timeout"] = config.poll_timeout
    client = make_client(config.config, config.connection, **client_overrides)

    with (
        running_job(client, body, job_id=config.job_id) as job_id,
        setup_logging(config, client=client, job_id=job_id) as ml_logger,
    ):
        if config.job_id is not None:
            logger.info("Attached to job %s, so this run writes no job record", job_id)
        sampling_job_id: str | None = None
        if router_replay:
            logger.info("Bootstrapping router replay for job %s", job_id)
            bootstrap_router_replay(
                client,
                job_id,
                max_cache_bytes=router_replay_max_cache_bytes,
            )
            sampling_job_id = f"{job_id}:sampling:0"
        # Read on the first batch with encoded media.
        sampler_media_processing: dict | None = None

        cursor_path = resume_cursor_path(config, job_id)
        start_step = 0
        # Optimizer steps taken on this job (the checkpoint list's global_steps). A new job starts at 0; an
        # attached job's count is unknown until a /step result or the resumed checkpoint reports it, and
        # until then cursors are keyed by checkpoint id only.
        optimizer_steps: int | None = 0 if config.job_id is None else None
        if options["resume"]:
            start_step, optimizer_steps = resume_from_checkpoint(
                client, job_id, cursor_path, problems_per_batch=config.problems_per_batch, seed=seed
            )
            sync_weights(
                client,
                job_id,
                weight_format="lora" if lora_rank > 0 else config.weight_sync_format,
                bucket_size=config.weight_sync_bucket_size,
            )
            if start_step >= total_steps:
                logger.warning(
                    "Resumed at step %d, which is already past the run's %d steps",
                    start_step,
                    total_steps,
                )

        for batch_idx in range(start_step, total_steps):
            t_start = time.time()
            metrics: dict[str, float] = {
                "progress/batch": batch_idx,
                "progress/done_frac": (batch_idx + 1) / max(n_train_batches, 1),
                "optim/lr": learning_rate,
            }

            if evaluator is not None and should_eval(
                batch_idx,
                total_steps,
                config.eval_every,
            ):
                eval_start = time.time()
                metrics.update(evaluator(client, job_id))
                metrics["time/eval"] = time.time() - eval_start

            batch_start = batch_idx * config.problems_per_batch
            batch = train_problems[
                batch_start : batch_start + config.problems_per_batch
            ]

            prompts_D: list = []
            prompts_P: list[list[int] | MediaPrompt] = []
            for problem, _ in batch:
                prompt = task.build_prompt(problem, renderer)
                prompts_P.append(prompt)
                prompts_D.extend([generate_prompt(prompt)] * config.group_size)

            sample_ids_D = [
                f"rl-{batch_idx}-{rollout_idx}" for rollout_idx in range(len(prompts_D))
            ]
            generate_params: dict | list[dict] = sampling_params
            if router_replay:
                generate_params = sampling_params_with_sample_ids(
                    sampling_params,
                    sample_ids_D,
                )

            results_D = generate_results(
                client,
                job_id,
                prompts_D,
                generate_params,
            )

            rewards_P: list[float] = []
            task_metrics_P: dict[str, list[float]] = {}
            datums_D: list[TrainSequence] = []
            media_D: list[MediaPrompt | None] = []
            trained_sample_ids: list[str] = []
            sampler_logprobs_D: list[list[float]] = []
            image_counts_D: list[int] = []
            missing_sampler_rows: list[int] = []
            # Rollouts of groups whose rewards are all equal: no signal, but rows to pad a short step with.
            spare_D: list[tuple] = []
            for problem_idx, (
                prompt,
                (_, answer),
            ) in enumerate(zip(prompts_P, batch)):
                group_slice = slice(
                    problem_idx * config.group_size,
                    (problem_idx + 1) * config.group_size,
                )
                group = results_D[group_slice]
                group_sample_ids = sample_ids_D[group_slice]
                scored = [
                    task.score_response(
                        result.get("text") or "",
                        answer,
                        result=result,
                        max_tokens=config.max_tokens,
                    )
                    for result in group
                ]
                rewards_G = [reward for reward, _ in scored]
                mean_reward = sum(rewards_G) / len(rewards_G)
                rewards_P.append(mean_reward)
                group_metrics: dict[str, list[float]] = {}
                for _, item in scored:
                    for name, value in item.items():
                        group_metrics.setdefault(name, []).append(value)
                for name, values in group_metrics.items():
                    task_metrics_P.setdefault(name, []).append(
                        sum(values) / len(values)
                    )
                advantages_G = [reward - mean_reward for reward in rewards_G]

                if config.remove_constant_reward_groups and all(
                    advantage == 0.0 for advantage in advantages_G
                ):
                    spare_D.extend((prompt, result, sample_id) for result, sample_id in zip(group, group_sample_ids))
                    continue

                for result, advantage, sample_id in zip(
                    group,
                    advantages_G,
                    group_sample_ids,
                ):
                    sampled_tokens = [
                        int(token) for token in (result.get("token_ids") or [])
                    ]
                    if not sampled_tokens:
                        continue
                    prompt_tokens = rollout_prompt_tokens(prompt, result)
                    datums_D.append(
                        sequence_from_rollout(
                            prompt_tokens,
                            sampled_tokens,
                            advantage=advantage,
                        )
                    )
                    if want_sampler_logprobs:
                        if not strict_sampler_logprobs and result.get("logprobs") is None:
                            missing_sampler_rows.append(len(datums_D) - 1)
                            row_logprobs = [0.0] * len(sampled_tokens)
                        else:
                            row_logprobs = sampled_token_logprobs(result)
                        sampler_logprobs_D.append(shifted_rollout_logprobs(len(prompt_tokens), row_logprobs))
                    media_D.append(prompt if isinstance(prompt, MediaPrompt) else None)
                    image_counts_D.append(prompt_image_count(prompt))
                    trained_sample_ids.append(sample_id)

            trained_rows = len(datums_D)
            padding_rows = pad_to_data_parallel(datums_D, media_D, trained_sample_ids, spare_D, dp_size)
            image_counts_D.extend(prompt_image_count(media) for media in media_D[trained_rows:])
            if want_sampler_logprobs and padding_rows:
                # Padding rows carry an all-zero loss_mask, so their old_log_probs_shifted rows are zeros.
                for padding in datums_D[trained_rows:]:
                    sampler_logprobs_D.append([0.0] * len(padding.input_ids))
            train_loss = float("nan")
            if not datums_D:
                logger.warning(
                    "Batch %d: no rollouts to train on, skipping the optimizer step",
                    batch_idx,
                )
            else:
                kwargs, context = collate(
                    datums_D,
                    pad_token_id=pad_token_id,
                    max_seq_len=max_seq_len,
                    temperature=config.temperature,
                )
                with_mask = "loss_mask" in context
                sampler_shifted = (
                    shifted_tensor(sampler_logprobs_D, context["loss_mask"])
                    if want_sampler_logprobs and with_mask
                    else None
                )
                if sampler_shifted is not None and missing_sampler_rows:
                    if len(missing_sampler_rows) == trained_rows:
                        raise RuntimeError(
                            f"Batch {batch_idx}: no rollout came back with sampler logprobs, but "
                            "use_sampler_logprobs=True needs them for the importance ratio"
                        )
                    logger.warning(
                        "Batch %d: %d of %d rollouts came back without sampler logprobs; this step doesn't train "
                        "on them and logs no mismatch metrics",
                        batch_idx,
                        len(missing_sampler_rows),
                        trained_rows,
                    )
                    rows = torch.tensor(missing_sampler_rows)
                    context["loss_mask"][rows] = 0.0
                    if "advantages" in context:
                        context["advantages"] = context["advantages"] * (context["loss_mask"] > 0)
                if sampler_shifted is not None:
                    context["old_log_probs_shifted"] = sampler_shifted
                if any(media is not None for media in media_D):
                    kwargs.update(media_batch_inputs(kwargs["input_ids"], media_D))
                # Encoded media is preprocessed on the training job with the sampler's media settings, so
                # training sees what the sampler saw. An attached job's sampler runs with its own, which
                # need not be the body's.
                media_processing = None
                if encoded_media_batch(kwargs):
                    if sampler_media_processing is None:
                        sampler_media_processing = (
                            client.sampling_media_processing(job_id)
                            if config.job_id is not None
                            else media_processing_from_job(body)
                        )
                    media_processing = sampler_media_processing
                if need_trainer_logprobs and with_mask and not missing_sampler_rows:
                    metrics.update(
                        mismatch_and_correct(
                            client,
                            job_id,
                            kwargs,
                            context,
                            sampler_shifted,
                            image_counts_D,
                            trained_rows=trained_rows,
                            media_processing=media_processing,
                            options=options,
                            router_replay=router_replay,
                        )
                    )
            if (
                datums_D
                and options["correction"] == "geo_mask"
                and "loss_mask" in context
                and not bool((context["loss_mask"] > 0).any())
            ):
                logger.warning(
                    "Batch %d: geo_mask masked every sequence, skipping the optimizer step",
                    batch_idx,
                )
                trained_sample_ids = []
            elif datums_D:
                fwd_bwd_result, step_result = forward_backward_step(
                    client,
                    job_id,
                    kwargs,
                    context=context,
                    learning_rate=learning_rate,
                    processing=processing_block(
                        config,
                        global_batch_size=trained_rows,
                    ),
                    rr_sample_ids=(trained_sample_ids if router_replay else None),
                    router_replay_sampling_job_id=sampling_job_id,
                    media_processing=media_processing,
                )
                reported_steps = _reported_global_steps(step_result)
                if reported_steps is not None:
                    optimizer_steps = reported_steps
                elif optimizer_steps is not None:
                    optimizer_steps += 1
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
                trained_id_set = set(trained_sample_ids)
                unused_sample_ids = [
                    sample_id
                    for sample_id in sample_ids_D
                    if sample_id not in trained_id_set
                ]
                if unused_sample_ids:
                    discard_router_replay(
                        client,
                        job_id,
                        unused_sample_ids,
                    )

            if should_save(batch_idx, total_steps, options["resumable_every"]):
                save_start = time.time()
                cursor = {"next_step": batch_idx + 1, "problems_per_batch": config.problems_per_batch, "seed": seed}
                # Recorded first, so a run stopped during the save still finds its step.
                record_resume_cursor(cursor_path, cursor, global_steps=optimizer_steps)
                resumable = save_checkpoint(client, job_id, checkpoint_type="resumable")
                checkpoint_id = resumable.get("checkpoint_id")
                if checkpoint_id:
                    record_resume_cursor(cursor_path, cursor, checkpoint_id=checkpoint_id, global_steps=optimizer_steps)
                metrics["time/save_resumable"] = time.time() - save_start
                logger.info(
                    "Saved resumable checkpoint at step %d: job_id=%s checkpoint_id=%s",
                    batch_idx + 1,
                    job_id,
                    checkpoint_id,
                )

            if should_save(batch_idx, total_steps, config.save_every):
                save_start = time.time()
                periodic = save_example_checkpoints(client, job_id)
                metrics["time/save"] = time.time() - save_start
                logger.info(
                    "Saved periodic weights-only checkpoint at step %d: job_id=%s checkpoint_id=%s",
                    batch_idx + 1,
                    job_id,
                    (periodic.get("weights-only") or {}).get("checkpoint_id"),
                )

            metrics.update(
                {
                    "reward/mean": sum(rewards_P) / len(rewards_P),
                    "reward/std": (
                        statistics.pstdev(rewards_P) if len(rewards_P) > 1 else 0.0
                    ),
                    "rollouts/total": len(results_D),
                    "rollouts/trained": trained_rows,
                    "rollouts/padding": padding_rows,
                    "train/avg_loss": train_loss,
                    "time/total": time.time() - t_start,
                }
            )
            metrics.update(
                {
                    f"env/all/{name}": sum(values) / len(values)
                    for name, values in task_metrics_P.items()
                }
            )
            ml_logger.log_metrics(metrics, step=batch_idx)

        saved = save_example_checkpoints(client, job_id)
        log_saved_checkpoints(
            connection_args=example_connection_args(config.config, config.connection),
            job_id=job_id,
            saved=saved,
            sampling_command="evaluate",
            job_args=inference_job_args(
                body,
                context=config.context if config.job_config is None else None,
            ),
            temperature=(
                config.temperature
                if config.eval_temperature is None
                else config.eval_temperature
            ),
            max_tokens=config.eval_max_tokens or config.max_tokens,
            top_p=config.top_p,
            max_examples=config.n_test,
            renderer_name=config.renderer_name,
        )

    logger.info("Training completed")
