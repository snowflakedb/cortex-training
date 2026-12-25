"""CAD tool RL entrypoint: a multi-turn GRPO loop whose tool renders the policy's program (experimental).

The default task (``renderer="cadquery"``) has the policy write CadQuery programs, scored by volume IoU with a
seeded target part; it needs the ``cad`` extra (``pip install 'cortex-training[cad]'``). ``renderer="stub"`` is the
toy box/circle/line language scored by pixel IoU, with no CAD package.

The shared single-turn loop in ``recipes/rl_quickstart/runner.py`` samples once per problem, so this recipe runs
its own turn loop (``loop.run_episodes``) and reuses the runner's public ``job_body`` and ``processing_block`` and
the helpers in ``recipes/utils.py`` for the job, the batch and the step.
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import logging
import os
import secrets
import subprocess
import sys
import time
from pathlib import Path

import chz
from cortex_training.client import media_processing_from_job
from cortex_training.model_input import EncodedTextChunk, ImageChunk, ModelInput
from recipes.logging import setup_logging
from recipes.rl_quickstart.runner import (
    job_body,
    processing_block,
    should_eval,
    should_save,
    warn_attached_logprobs_mode,
)
from recipes.utils import (
    build_renderer,
    collate,
    derive_dp_size,
    encoded_media_batch,
    forward_backward_step,
    make_client,
    media_batch_inputs,
    running_job,
    save_example_checkpoints,
    shifted_tensor,
    stop_params_for,
    sync_weights,
)

from recipes.cad_tool_rl import loop
from recipes.cad_tool_rl.task import make_problem, new_episode
from recipes.cad_tool_rl.targets import TARGET_TEXTS
from recipes.cad_tool_rl.trajectory import ROWS_MERGED, ROWS_NEW_FALLBACK, trajectory_to_rows

# The same models, renderers and media-capable serving image as the single-turn image recipe (Geometry3K GRPO);
# see its README for why the image is a per-job debug image for now.
from recipes.rl_quickstart.geometry_grpo.train import EXAMPLE_IMAGE_TAG, EXAMPLE_MODELS, QWEN3_6_35B_A3B, RENDERERS

logger = logging.getLogger(__name__)



@chz.chz
class Config:
    # Legacy JSON connection file. Omit it to use `connection` or the default profile.
    config: str | None = None
    # Snowflake connection profile name (connections.toml). Use config or connection, not both.
    connection: str | None = None
    job_id: str | None = None

    model: str = QWEN3_6_35B_A3B
    context: str = "standard"
    hardware: str = "h200"
    lora: bool = True
    job_config: str | None = None
    # None uses the model's renderer in RENDERERS, and tinker-cookbook's top recommended renderer for another model.
    renderer_name: str | None = None
    lr: float | None = None
    train_batch_size: int | None = None
    max_seq_len: int | None = None

    # Tool loop: turns per episode, and how many turns a tool render stays in the context (None keeps every image;
    # the target views in the first user message always stay).
    max_turns: int = 5
    drop_images_older_than: int | None = None
    # The server's own caps. A turn's prompts are split into requests under max_images_per_request; a config under
    # which one prompt could overrun a cap (views per kept render, over max_turns) raises before a request is sent.
    max_images_per_prompt: int = 64
    max_images_per_request: int = 256
    # Target views per problem, and the most views a tool render shows (a program drawing more is clamped).
    # Stub task only: the CadQuery task always shows its four views.
    views: int = 1

    # The task: "cadquery" (the default: the policy writes CadQuery programs, scored by volume IoU with a seeded
    # target part; needs `pip install 'cortex-training[cad]'`) or "stub" (the toy box/circle/line language scored by
    # pixel IoU, no CAD package). Not to be confused with renderer_name, the chat-template renderer.
    renderer: str = "cadquery"
    # CadQuery task only: seconds per program (from its fork; CadQuery is imported once) and pixels per view. Whether
    # to run programs with no OS sandbox at all (no file, network or process isolation) where none works is
    # allow_unsandboxed below (see cadquery_render.py).
    cadquery_timeout_s: float = 20.0
    cadquery_image_size: int = 256
    # CadQuery task only: seconds to score and draw one program's solid (a timeout is logged as
    # cadquery/scorer_timeouts and scores 0).
    cadquery_score_timeout_s: float = 120.0
    # CadQuery task: what the prompt says about the target besides its views. "bbox" (the default): only the
    # bounding box's X, Y and Z extents and whether each axis is centred on 0 or starts at 0; the policy reads the
    # features from the views. "none": nothing. "full": every feature and dimension (the text alone gives the part).
    target_text: str = "bbox"
    # CadQuery task: a file whose contents are the secret that keys the target generator. Empty (the default): each
    # run draws a fresh secret, so its eval set differs from every other run's. Give the same file to runs whose
    # eval numbers should compare. Only the trainer reads it; the path, not the secret, goes in config.json.
    target_salt_file: str = ""
    # CadQuery task: run programs with no OS sandbox (full file, network and process access) where none works on the
    # host, instead of stopping at startup. Only for trusted policies; it warns once.
    allow_unsandboxed: bool = False
    # CadQuery task: write every program the tool ran (its text, result kind, reward and error) as one JSON line to
    # <log_path>/cadquery_programs.jsonl, with the step and split, so a sandbox hole found later can be checked
    # against what actually ran. False: write nothing.
    cadquery_program_log: bool = True
    # CadQuery task: the program log stops growing at this size (in MB; a warning says so once). 0: no cap. Each
    # line is about the program's size plus 200 bytes, so 256 MB holds about 250k programs of 1 kB.
    cadquery_program_log_max_mb: float = 256.0
    # CadQuery task only: programs run at once within a turn (0: min(8, CPU count)).
    tool_workers: int = 0

    n_train: int = 1024
    n_test: int | None = None
    problems_per_batch: int = 4
    group_size: int = 4
    max_tokens: int = 1024
    temperature: float = 1.0
    top_p: float = 1.0

    max_steps: int = 20
    eps_clip: float = 0.2
    loss_agg_mode: str = "token-mean"
    entropy_coeff: float = 0.0
    remove_constant_reward_groups: bool = True

    # None uses EXAMPLE_IMAGE_TAG for a model in EXAMPLE_MODELS, and the image the service picks for another model.
    debug_image_tag: str | None = None
    eval_every: int = 0
    save_every: int = 0
    eval_temperature: float | None = 0.0
    eval_max_tokens: int | None = None
    # Request per-token sampler logprobs and send them as old_log_probs_shifted, so the server logs
    # trainer-vs-sampler agreement and applies GRPO importance weighting and clipping.
    use_sampler_logprobs: bool = True
    poll_timeout: float | None = None
    idle_timeout_seconds: int | None = None
    weight_sync_format: str | None = None
    weight_sync_bucket_size: int | None = None

    log_path: str = "/tmp/cortex-training-recipes/cad-tool-rl"
    wandb_project: str | None = None
    wandb_name: str | None = None
    sf_tracking: bool = False


def _template_messages(messages):
    """Messages for a chat template: image parts become ``{"type": "image"}`` markers."""
    out = []
    for message in messages:
        content = message["content"]
        if isinstance(content, list):
            content = [{"type": "image"} if part["type"] == "image" else part for part in content]
        out.append({**message, "content": content})
    return out


def _message_images(messages) -> list[bytes]:
    return [
        part["data"]
        for message in messages
        if isinstance(message.get("content"), list)
        for part in message["content"]
        if part.get("type") == "image"
    ]


_SENTINEL = "\u2063CAD-REPLY\u2063"


class ProcessorPromptBuilder:
    """Builds generate prompts with the model's Hugging Face processor: chat-template text with inline PNG chunks.

    The sampler writes each image's placeholder tokens. A later turn extends the last prompt with the sampled action
    and the new messages' rendering, so its sampled ``prompt_token_ids`` start with the last turn's observation plus
    action and the turns merge into one row; when the template can't be extended that way, the prompt is rendered
    afresh (and the row takes the logged fallback).
    """

    def __init__(self, processor):
        self.processor = processor
        self.tokenizer = processor.tokenizer
        self.placeholder_token_id = int(processor.image_token_id)

    def _text(self, messages, *, generation: bool) -> str:
        return self.processor.apply_chat_template(
            _template_messages(messages), add_generation_prompt=generation, tokenize=False, enable_thinking=False
        )

    def _chunks(self, text: str, images: list[bytes]) -> tuple:
        pieces = text.split(self.processor.image_token)
        if len(pieces) != len(images) + 1:
            raise ValueError(f"the chat template wrote {len(pieces) - 1} image markers for {len(images)} images")
        chunks: list = []
        for index, piece in enumerate(pieces):
            if piece:
                chunks.append(EncodedTextChunk(tokens=tuple(self.tokenizer.encode(piece, add_special_tokens=False))))
            if index < len(images):
                chunks.append(ImageChunk(data=images[index], format="png"))
        return tuple(chunks)

    def build(self, messages):
        return ModelInput(chunks=self._chunks(self._text(messages, generation=True), _message_images(messages)))

    def extend(self, prompt, action, messages, rendered: int):
        """``prompt`` (which rendered ``messages[:rendered]``) plus ``action`` and the rest, or None."""
        if rendered >= len(messages) or messages[rendered]["role"] != "assistant":
            return None
        content = messages[rendered]["content"]
        if not isinstance(content, str):
            return None
        # Render the conversation with a sentinel for the reply's text: what follows the sentinel is the template's
        # end of the assistant turn and the new messages, however it renders earlier turns (some templates drop an
        # empty thinking block once a reply is no longer the last message).
        marked = [*messages[:rendered], {**messages[rendered], "content": _SENTINEL}, *messages[rendered + 1:]]
        pieces = self._text(marked, generation=True).split(_SENTINEL)
        if len(pieces) != 2:
            return None
        after = pieces[1]
        # The sampled action may already hold the end-of-turn marker (a stop token the sampler kept).
        action_text = self.tokenizer.decode(list(action))
        if not action_text.startswith(content) or not after.startswith(action_text[len(content):]):
            return None
        suffix = after[len(action_text) - len(content):]
        tail = self._chunks(suffix, _message_images(messages[rendered + 1:]))
        return ModelInput(chunks=(*prompt.chunks, EncodedTextChunk(tokens=tuple(int(t) for t in action)), *tail))

    def decode(self, tokens):
        return self.tokenizer.decode(list(tokens))


class TokenizerProcessor:
    """What the prompt builder needs from a processor, from a tokenizer alone: its chat template and image token.

    Loading a vision-language model's full processor can need packages the prompt builder never uses (a video
    processor's), so :func:`load_processor` falls back to this.
    """

    def __init__(self, tokenizer, image_token: str = "<|image_pad|>", chat_template: str | None = None):
        self.tokenizer = tokenizer
        self.image_token = image_token
        self.image_token_id = int(tokenizer.convert_tokens_to_ids(image_token))
        self.chat_template = chat_template

    def apply_chat_template(self, messages, *, add_generation_prompt: bool, tokenize: bool, enable_thinking: bool):
        return self.tokenizer.apply_chat_template(
            messages,
            chat_template=self.chat_template,
            add_generation_prompt=add_generation_prompt,
            tokenize=tokenize,
            enable_thinking=enable_thinking,
        )


def load_processor(model_name: str):
    """The model's Hugging Face processor (its chat template, tokenizer and image token).

    Falls back to a :class:`TokenizerProcessor` when the full processor can't load (for example, a missing
    optional package).
    """
    from transformers import AutoProcessor, AutoTokenizer

    try:
        processor = AutoProcessor.from_pretrained(model_name, trust_remote_code=True)
    except (ImportError, OSError, ValueError) as exc:
        logger.info("Loading %s's processor failed (%s); using its tokenizer and chat template", model_name, exc)
        tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
        return TokenizerProcessor(tokenizer, chat_template=_chat_template_file(model_name))
    if getattr(processor, "image_token", None) is None:
        raise ValueError(f"{model_name}'s processor has no image token")
    return processor


def _chat_template_file(model_name: str) -> str | None:
    """The chat template a vision-language model ships beside its processor, when its tokenizer has none."""
    import json

    from huggingface_hub import hf_hub_download

    for filename in ("chat_template.jinja", "chat_template.json"):
        try:
            path = hf_hub_download(model_name, filename)
        except Exception:  # noqa: BLE001 - a missing optional file
            continue
        text = Path(path).read_text(encoding="utf-8")
        return json.loads(text)["chat_template"] if filename.endswith(".json") else text
    return None


# Held-out problems use seeds from here, so they never overlap the training problems.
EVAL_SEED_OFFSET = 1_000_000


RENDERERS_TASK = ("stub", "cadquery")
# Built CadQuery problems by (seed, image size, salt): building a target runs its program, so each is built once.
# Kept for the life of the process: four PNGs and a BREP of a few KB each, times n_train + n_test.
_CADQUERY_PROBLEMS: dict[tuple[int, int, str], dict] = {}
# The CadQuery task's per-run secret that keys the target generator (set by train(); only its hash is logged).
_TARGET_SALT = {"salt": ""}


def _new_target_salt() -> str:
    return secrets.token_hex(16)


def _target_salt(config: Config) -> str:
    """The run's target salt: the contents of ``target_salt_file`` (stripped) if given, else a fresh secret."""
    if not config.target_salt_file:
        return _new_target_salt()
    with open(os.path.expanduser(config.target_salt_file), encoding="utf-8") as handle:
        salt = handle.read().strip()
    if not salt:
        raise ValueError(f"target_salt_file {config.target_salt_file!r} is empty")
    return salt


def _problem(config: Config, seed: int) -> dict:
    if config.renderer != "cadquery":
        return make_problem(seed, config.views)
    salt = _TARGET_SALT["salt"]
    key = (int(seed), int(config.cadquery_image_size), salt)
    if key not in _CADQUERY_PROBLEMS:
        from recipes.cad_tool_rl import cadquery_task

        _CADQUERY_PROBLEMS[key] = cadquery_task.make_problem(
            seed, image_size=config.cadquery_image_size, allow_unsandboxed=config.allow_unsandboxed, salt=salt
        )
    return _CADQUERY_PROBLEMS[key]


def _problems(config: Config, start: int, count: int, *, offset: int = 0) -> list[dict]:
    return [_problem(config, offset + (start + index) % max(config.n_train, 1)) for index in range(count)]


def _episode(config: Config, problem: dict):
    if config.renderer != "cadquery":
        return new_episode(problem)
    from recipes.cad_tool_rl import cadquery_task

    return cadquery_task.new_episode(
        problem,
        timeout_s=config.cadquery_timeout_s,
        image_size=config.cadquery_image_size,
        score_timeout_s=config.cadquery_score_timeout_s,
        allow_unsandboxed=config.allow_unsandboxed,
        target_text_mode=config.target_text,
    )


def _max_views(config: Config) -> int:
    if config.renderer != "cadquery":
        return config.views
    from recipes.cad_tool_rl import cadquery_render

    return len(cadquery_render.VIEWS)


def _tool_workers(config: Config) -> int:
    if config.renderer != "cadquery":
        return 1
    return config.tool_workers if config.tool_workers > 0 else min(8, os.cpu_count() or 1)


def _cadquery_metrics(episodes, prefix: str) -> dict[str, float]:
    from recipes.cad_tool_rl import cadquery_task

    return {f"{prefix}{name}": value for name, value in cadquery_task.episode_stats(episodes).items()}


PROGRAM_LOG = "cadquery_programs.jsonl"
_PROGRAM_LOG_FULL: set[str] = set()  # logs that hit their cap (warned once)


def _log_programs(config: Config, episodes, step: int, split: str) -> None:
    """Append the programs the episodes' tools ran to ``<log_path>/cadquery_programs.jsonl`` (if enabled), up to
    ``cadquery_program_log_max_mb``."""
    if config.renderer != "cadquery" or not config.cadquery_program_log:
        return
    from recipes.cad_tool_rl import cadquery_task

    records = cadquery_task.program_records(episodes)
    if not records:
        return
    path = Path(config.log_path) / PROGRAM_LOG
    lines = [(json.dumps({"step": step, "split": split, **record}) + "\n").encode() for record in records]
    if config.cadquery_program_log_max_mb > 0:
        room = int(config.cadquery_program_log_max_mb * 2**20) - (path.stat().st_size if path.exists() else 0)
        kept = []
        for line in lines:
            if len(line) > room:
                break
            kept.append(line)
            room -= len(line)
        if len(kept) < len(lines) and str(path) not in _PROGRAM_LOG_FULL:
            _PROGRAM_LOG_FULL.add(str(path))
            logger.warning(
                "%s reached cadquery_program_log_max_mb=%s; later programs are not logged",
                path,
                config.cadquery_program_log_max_mb,
            )
        lines = kept
    if lines:
        with open(path, "ab") as log:
            log.writelines(lines)


def _run(client, job_id: str, episodes, builder, sampling_params: dict, config: Config) -> None:
    loop.run_episodes(
        client,
        job_id,
        episodes,
        builder,
        sampling_params,
        max_turns=config.max_turns,
        drop_images_older_than=config.drop_images_older_than,
        max_images_per_prompt=config.max_images_per_prompt,
        max_images_per_request=config.max_images_per_request,
        max_views=_max_views(config),
        tool_workers=_tool_workers(config),
    )


def evaluate(client, job_id: str, builder, sampling_params: dict, config: Config, step: int = 0) -> dict[str, float]:
    """Mean reward on ``n_test`` held-out problems, one episode each (and the CadQuery task's program metrics)."""
    n_test = config.n_test or 8
    episodes = [_episode(config, problem) for problem in _problems(config, 0, n_test, offset=EVAL_SEED_OFFSET)]
    _run(client, job_id, episodes, builder, sampling_params, config)
    _log_programs(config, episodes, step, "eval")
    rewards = [loop.episode_reward(episode) for episode in episodes]
    metrics = {"eval/reward_mean": sum(rewards) / len(rewards)}
    if config.renderer == "cadquery":
        metrics.update(_cadquery_metrics(episodes, "eval/cadquery/"))
    return metrics


def train(config: Config) -> None:
    body = job_body(config)
    warn_attached_logprobs_mode(config)
    subs = {sub.get("job_type"): sub for sub in body.get("sub_job_configs") or ()}
    training_sub, sampling_sub = subs.get("training") or {}, subs.get("sampling") or {}
    training = training_sub.get("training_config") or {}
    sampling = sampling_sub.get("inference_config") or {}
    learning_rate = float((training.get("optimizer") or {}).get("lr"))
    max_seq_len = int(training.get("max_seq_len") or sampling.get("max_seq_len"))
    # The trainer gives each data-parallel rank at least one row, so a step needs this many.
    dp_size = derive_dp_size(training_gpus=training.get("n_gpus"), sp_size=training.get("sp_size"))
    model_name = training_sub.get("model_name") or sampling_sub.get("model_name") or config.model
    tokenizer, renderer, _ = build_renderer(model_name, config.renderer_name)
    builder = ProcessorPromptBuilder(load_processor(model_name))
    pad_token_id = getattr(tokenizer, "pad_token_id", None) or tokenizer.eos_token_id
    stop_params = stop_params_for(renderer.get_stop_sequences())
    sampling_params = {
        "max_tokens": config.max_tokens,
        "temperature": config.temperature,
        "top_p": config.top_p,
        **stop_params,
    }
    if config.use_sampler_logprobs:
        sampling_params["logprobs"] = 0
        sampling_params["return_sampled_logprobs_only"] = True
    eval_params = {
        "max_tokens": config.eval_max_tokens or config.max_tokens,
        "temperature": config.temperature if config.eval_temperature is None else config.eval_temperature,
        "top_p": config.top_p,
        **stop_params,
    }
    client_overrides = {} if config.poll_timeout is None else {"poll_timeout": config.poll_timeout}
    client = make_client(config.config, config.connection, **client_overrides)
    Path(config.log_path).mkdir(parents=True, exist_ok=True)
    with (
        running_job(client, body, job_id=config.job_id) as job_id,
        setup_logging(config, client=client, job_id=job_id) as ml_logger,
    ):
        media_processing = None
        cadquery = config.renderer == "cadquery"
        if cadquery:
            # A secret keys the targets, so a policy that knows the generator can't rebuild a target from its seed
            # or bounding box: fresh per run unless target_salt_file gives one. It is kept in memory only (never in
            # config.json, the prompt or the workers), and only its hash is logged.
            _TARGET_SALT["salt"] = _target_salt(config)
            salt_hash = hashlib.sha256(_TARGET_SALT["salt"].encode()).hexdigest()[:16]
            logger.info("CadQuery task: target_text=%s, target salt sha256 %s", config.target_text, salt_hash)
        for step in range(config.max_steps):
            t_start = time.time()
            metrics: dict[str, float] = {"progress/batch": step, "optim/lr": learning_rate}
            if cadquery:
                metrics["task/renderer_cadquery"] = 1.0
                metrics[f"task/target_text_{config.target_text}"] = 1.0
            # The CadQuery task always evaluates before the first step (and after the last, below).
            if should_eval(step, config.max_steps, config.eval_every) or (cadquery and step == 0):
                metrics.update(evaluate(client, job_id, builder, eval_params, config, step))
            problems = _problems(config, step * config.problems_per_batch, config.problems_per_batch)
            episodes = [_episode(config, problem) for problem in problems for _ in range(config.group_size)]
            _run(client, job_id, episodes, builder, sampling_params, config)
            if cadquery:
                metrics.update(_cadquery_metrics(episodes, "cadquery/"))
                _log_programs(config, episodes, step, "train")

            metrics.update({ROWS_MERGED: 0, ROWS_NEW_FALLBACK: 0})
            sequences, media, sampler_logprobs, spare = [], [], [], []
            rewards_all: list[float] = []
            for start in range(0, len(episodes), config.group_size):
                group = episodes[start:start + config.group_size]
                rewards = [loop.episode_reward(episode) for episode in group]
                rewards_all.extend(rewards)
                # Every episode's rows count toward the metrics; a constant-reward group trains on none of them.
                group_rows = [
                    trajectory_to_rows(
                        episode.turns, drop_images_older_than=config.drop_images_older_than, metrics=metrics
                    )
                    for episode in group
                ]
                constant = config.remove_constant_reward_groups and len(set(rewards)) == 1
                for rows, advantage in zip(group_rows, loop.group_advantages(rewards)):
                    for row in rows:
                        if constant:
                            spare.append(row)
                            continue
                        sequence, row_media = loop.row_sequence(row, advantage, builder.placeholder_token_id)
                        sequences.append(sequence)
                        media.append(row_media)
                        sampler_logprobs.append(loop.row_logprobs(row))
            trained_rows = len(sequences)
            # Pad a short step with rows of dropped groups that carry no loss (zero mask, zero advantage).
            for row in spare:
                if not sequences or len(sequences) >= dp_size:
                    break
                sequence, row_media = loop.row_sequence(row, 0.0, builder.placeholder_token_id)
                sequence.loss_mask = [0.0] * len(sequence.loss_mask)
                sequences.append(sequence)
                media.append(row_media)
                sampler_logprobs.append(loop.row_logprobs(row))
            metrics.update(
                {
                    "reward/mean": sum(rewards_all) / max(len(rewards_all), 1),
                    "rows/trained": trained_rows,
                    "rows/padding": len(sequences) - trained_rows,
                }
            )
            if sequences:
                kwargs, context = collate(
                    sequences, pad_token_id=pad_token_id, max_seq_len=max_seq_len, temperature=config.temperature
                )
                if config.use_sampler_logprobs:
                    context["old_log_probs_shifted"] = shifted_tensor(sampler_logprobs, context["loss_mask"])
                if any(item is not None for item in media):
                    kwargs.update(media_batch_inputs(kwargs["input_ids"], media))
                # Encoded images are preprocessed by the training job with the sampler's media settings; an
                # attached job's sampler runs with its own.
                if encoded_media_batch(kwargs) and media_processing is None:
                    media_processing = (
                        client.sampling_media_processing(job_id)
                        if config.job_id is not None
                        else media_processing_from_job(body)
                    )
                fwd_bwd, step_result = forward_backward_step(
                    client,
                    job_id,
                    kwargs,
                    context=context,
                    learning_rate=learning_rate,
                    processing=processing_block(config, global_batch_size=trained_rows),
                    media_processing=media_processing if encoded_media_batch(kwargs) else None,
                )
                metrics["train/avg_loss"] = float(fwd_bwd.get("avg_loss", float("nan")))
                metrics.update(fwd_bwd.get("metrics") or {})
                metrics.update(step_result.get("metrics") or {})
                sync_weights(
                    client,
                    job_id,
                    weight_format="lora" if config.lora else config.weight_sync_format,
                    bucket_size=config.weight_sync_bucket_size,
                )
            else:
                logger.warning("Step %d: every group had a constant reward, skipping the optimizer step", step)
            if should_save(step, config.max_steps, config.save_every):
                saved = save_example_checkpoints(client, job_id)
                logger.info("Saved a checkpoint at step %d: %s", step + 1, saved)
            metrics["time/total"] = time.time() - t_start
            ml_logger.log_metrics(metrics, step=step)
        if cadquery and config.max_steps > 0:
            # An eval-only line: no progress/batch or training keys, so readers that count a line with
            # progress/batch as a training step don't count it; logged at step max_steps.
            final = {
                "task/renderer_cadquery": 1.0,
                f"task/target_text_{config.target_text}": 1.0,
            }
            final.update(evaluate(client, job_id, builder, eval_params, config, config.max_steps))
            ml_logger.log_metrics(final, step=config.max_steps)
        saved = save_example_checkpoints(client, job_id)
        logger.info("Training completed; saved %s for job %s", saved, job_id)


def _has_cadquery() -> bool:
    return importlib.util.find_spec("cadquery") is not None


def _ocp_load_error() -> str | None:
    """Why CadQuery's OpenCascade bindings (OCP) can't load, or None: installed is not enough (libGL on Linux)."""
    try:
        done = subprocess.run([sys.executable, "-c", "import OCP"], capture_output=True, text=True, timeout=300,
                              check=False)
    except (OSError, subprocess.SubprocessError) as exc:
        return str(exc)
    if done.returncode == 0:
        return None
    lines = [line for line in done.stderr.strip().splitlines() if line.strip()]
    return lines[-1] if lines else f"exit code {done.returncode}"


def main(config: Config) -> None:
    if config.renderer not in RENDERERS_TASK:
        raise ValueError(f"renderer must be one of {RENDERERS_TASK}, got {config.renderer!r}")
    if config.target_text not in TARGET_TEXTS:
        raise ValueError(f"target_text must be one of {TARGET_TEXTS}, got {config.target_text!r}")
    if config.tool_workers < 0:
        raise ValueError(f"tool_workers must be 0 (automatic) or more, got {config.tool_workers}")
    if config.cadquery_program_log_max_mb < 0:
        raise ValueError(
            f"cadquery_program_log_max_mb must be 0 (no cap) or more, got {config.cadquery_program_log_max_mb}"
        )
    if config.target_salt_file and not os.path.isfile(os.path.expanduser(config.target_salt_file)):
        raise ValueError(f"target_salt_file {config.target_salt_file!r} is not a file")
    if config.renderer == "cadquery" and not _has_cadquery():
        raise ImportError(
            "renderer=cadquery (the default) needs the cadquery package: pip install 'cortex-training[cad]', "
            "or pass renderer=stub for the toy task without it"
        )
    if config.renderer == "cadquery" and (error := _ocp_load_error()):
        hint = ""
        if "libGL" in error:
            hint = " (OCP needs libGL.so.1: install your distribution's libGL / mesa-libGL package)"
        raise ImportError(f"cadquery is installed but its OpenCascade bindings (OCP) don't load: {error}{hint}")
    if config.renderer == "cadquery" and not config.allow_unsandboxed:
        from recipes.cad_tool_rl import cadquery_render

        cadquery_render.require_sandbox()  # before any job: names the cause (no bwrap, user namespaces) and the fix
    config = chz.replace(config, renderer_name=config.renderer_name or RENDERERS.get(config.model))
    if config.model in EXAMPLE_MODELS:
        config = chz.replace(config, debug_image_tag=config.debug_image_tag or EXAMPLE_IMAGE_TAG)
    train(config)


if __name__ == "__main__":
    chz.nested_entrypoint(main)
