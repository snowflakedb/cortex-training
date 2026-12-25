"""The multi-turn tool loop: sample a program, render it, return the images in a tool message, repeat.

Each turn, every live episode's conversation becomes one generate prompt; a turn's prompts are split into requests
under ``max_images_per_request``. The policy's output never overruns a cap: renders are clamped to ``max_views``, a
config under which a prompt could overrun one raises a named error before anything is sent, and without a view limit
a render past a cap is withheld
(:class:`TooManyImagesPerPrompt`, :class:`TooManyImagesPerRequest`). After a request returns, the loop checks that
each result's ``prompt_token_ids`` holds as many image placeholder runs as the prompt had images
(:class:`PlaceholderMismatch`). A turn's :class:`~recipes.cad_tool_rl.trajectory.Turn` records what the sampler saw.
"""

from __future__ import annotations

import logging
from collections.abc import Callable, Sequence
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Any, Protocol

from recipes.cad_tool_rl import render as cad_render
from recipes.cad_tool_rl.trajectory import Turn, count_placeholders

logger = logging.getLogger(__name__)

# The server's own caps (docs/reference/rest-api.md): image chunks per prompt and per generate request.
DEFAULT_MAX_IMAGES_PER_PROMPT = 64
DEFAULT_MAX_IMAGES_PER_REQUEST = 256


class PlaceholderMismatch(RuntimeError):
    """A sampled prompt's image placeholder count differs from the images the row carries."""


class ImageCapExceeded(ValueError):
    """A request would carry more images than a cap allows; raised before anything is sent."""


class TooManyImagesPerPrompt(ImageCapExceeded):
    """One prompt holds more than ``max_images_per_prompt`` images."""


class TooManyImagesPerRequest(ImageCapExceeded):
    """One generate request holds more than ``max_images_per_request`` images."""


def check_image_caps(
    image_counts: Sequence[int],
    *,
    max_images_per_prompt: int = DEFAULT_MAX_IMAGES_PER_PROMPT,
    max_images_per_request: int = DEFAULT_MAX_IMAGES_PER_REQUEST,
) -> None:
    """Refuse a request whose prompts (with ``image_counts[i]`` images each) overrun a cap.

    Raises:
        TooManyImagesPerPrompt: A prompt holds more than ``max_images_per_prompt`` images.
        TooManyImagesPerRequest: The prompts hold more than ``max_images_per_request`` images together.
    """
    for index, count in enumerate(image_counts):
        if count > max_images_per_prompt:
            raise TooManyImagesPerPrompt(
                f"prompt {index} holds {count} images, over max_images_per_prompt={max_images_per_prompt}; "
                "set drop_images_older_than or lower max_turns"
            )
    total = sum(image_counts)
    if total > max_images_per_request:
        raise TooManyImagesPerRequest(
            f"the request holds {total} images, over max_images_per_request={max_images_per_request}; "
            "sample fewer episodes per request or set drop_images_older_than"
        )


def worst_case_prompt_images(
    target_images: int, *, max_turns: int, max_views: int, drop_images_older_than: int | None
) -> int:
    """The most images a prompt can hold: the target views plus ``max_views`` per render the context keeps."""
    renders = max_turns - 1 if drop_images_older_than is None else min(max_turns - 1, drop_images_older_than)
    return target_images + max_views * max(renders, 0)


def check_config_caps(
    target_images: Sequence[int],
    *,
    max_turns: int,
    max_views: int,
    drop_images_older_than: int | None,
    max_images_per_prompt: int = DEFAULT_MAX_IMAGES_PER_PROMPT,
    max_images_per_request: int = DEFAULT_MAX_IMAGES_PER_REQUEST,
) -> None:
    """Refuse a config under which a prompt could overrun a cap; raised before any request is sent.

    The policy can't push past this: renders are clamped to ``max_views`` views, and a turn's prompts are split
    into requests, so only one prompt larger than a request is a request-level overrun.

    Raises:
        TooManyImagesPerPrompt: A prompt could hold more than ``max_images_per_prompt`` images.
        TooManyImagesPerRequest: A prompt could hold more than ``max_images_per_request`` images on its own.
    """
    for index, count in enumerate(target_images):
        worst = worst_case_prompt_images(
            count, max_turns=max_turns, max_views=max_views, drop_images_older_than=drop_images_older_than
        )
        if worst > max_images_per_prompt:
            raise TooManyImagesPerPrompt(
                f"prompt {index} can reach {worst} images ({count} target views plus up to {max_views} per kept "
                f"render over {max_turns} turns), over max_images_per_prompt={max_images_per_prompt}; "
                "set drop_images_older_than, lower max_turns or views"
            )
        if worst > max_images_per_request:
            raise TooManyImagesPerRequest(
                f"prompt {index} can reach {worst} images on its own, over max_images_per_request="
                f"{max_images_per_request}; set drop_images_older_than, lower max_turns or views"
            )


def check_placeholders(prompt_token_ids: Sequence[int], images: Sequence[bytes], placeholder_token_id: int) -> None:
    """Refuse a sampled prompt whose placeholder runs don't number the row's images.

    Raises:
        PlaceholderMismatch: The counts differ.
    """
    found = count_placeholders(prompt_token_ids, placeholder_token_id)
    if found != len(images):
        raise PlaceholderMismatch(
            f"the sampler's prompt_token_ids hold {found} image placeholder runs but the row has {len(images)} images"
        )


class PromptBuilder(Protocol):
    """Builds a generate prompt from a conversation and decodes sampled tokens."""

    placeholder_token_id: int

    def build(self, messages: Sequence[dict]) -> Any:
        """A ``ModelInput`` for ``messages``; an image part is ``{"type": "image", "data": png_bytes}``."""

    def decode(self, tokens: Sequence[int]) -> str:
        """The text of sampled tokens."""


@dataclass
class Episode:
    """One CAD problem's conversation and the turns sampled for it."""

    problem: dict
    messages: list[dict]
    turns: list[Turn] = field(default_factory=list)
    # Per image, in order: the turn whose action drew it (0 for the target views).
    image_turns: list[int] = field(default_factory=list)
    done: bool = False
    last_images: list[bytes] = field(default_factory=list)
    # The last prompt sent, how many messages it rendered, and whether images were dropped since.
    prompt: Any = None
    prompt_messages: int = 0
    dropped: bool = False
    last_action: list[int] = field(default_factory=list)
    # The episode's own tool, when it has one (the CadQuery task): ``tool.render(program)`` replaces the run's
    # renderer for this episode, ``tool.reward()`` is its reward, and ``tool.note()`` is added to a render's text.
    tool: Any = None

    def images(self) -> list[bytes]:
        return [part["data"] for message in self.messages for part in _parts(message) if part.get("type") == "image"]


def _parts(message: dict) -> list[dict]:
    content = message.get("content")
    return content if isinstance(content, list) else []


def _first_user_index(messages: Sequence[dict]) -> int | None:
    return next((index for index, message in enumerate(messages) if message.get("role") == "user"), None)


def drop_old_images(episode: Episode, turn: int, drop_images_older_than: int | None) -> None:
    """Replace tool renders drawn more than ``drop_images_older_than`` turns before ``turn`` with a text note.

    With ``drop_images_older_than=K`` the prompt of turn ``T`` keeps the renders drawn at turns ``T-K`` to ``T-1``.
    The first user message's images (the target views, the task specification) are never dropped.
    """
    if drop_images_older_than is None:
        return
    protected = _first_user_index(episode.messages)
    index = 0
    kept_turns = []
    for message_index, message in enumerate(episode.messages):
        parts = _parts(message)
        for position, part in enumerate(parts):
            if part.get("type") != "image":
                continue
            entered = episode.image_turns[index]
            index += 1
            if message_index != protected and turn - entered > drop_images_older_than:
                parts[position] = {"type": "text", "text": "[image dropped]"}
                episode.dropped = True
            else:
                kept_turns.append(entered)
    episode.image_turns = kept_turns


def images_kept_at(episode: Episode, turn: int, drop_images_older_than: int | None) -> int:
    """How many of the episode's images the prompt of ``turn`` will hold once old renders are dropped."""
    if drop_images_older_than is None:
        return len(episode.image_turns)
    protected = _first_user_index(episode.messages)
    first = 0 if protected is None else sum(1 for p in _parts(episode.messages[protected]) if p.get("type") == "image")
    later = episode.image_turns[first:]
    return first + sum(1 for entered in later if turn - entered <= drop_images_older_than)


def request_chunks(image_counts: Sequence[int], max_images_per_request: int) -> list[list[int]]:
    """Split prompts (by index, in order) into consecutive chunks of at most ``max_images_per_request`` images.

    Raises:
        TooManyImagesPerRequest: One prompt alone holds more than ``max_images_per_request`` images.
    """
    chunks: list[list[int]] = []
    total = 0
    for index, count in enumerate(image_counts):
        if count > max_images_per_request:
            raise TooManyImagesPerRequest(
                f"prompt {index} alone holds {count} images, over max_images_per_request={max_images_per_request}; "
                "raise max_images_per_request or lower max_images_per_prompt / views"
            )
        if not chunks or total + count > max_images_per_request:
            chunks.append([])
            total = 0
        chunks[-1].append(index)
        total += count
    return chunks


def tool_message(images: Sequence[bytes], error: str | None, *, note: str = "") -> dict:
    """The tool's reply: the render's images (``note`` appended to its text), or the render error as text."""
    if error is not None:
        return {"role": "tool", "content": [{"type": "text", "text": f"render error: {error}"}]}
    parts: list[dict] = [{"type": "text", "text": f"rendered {len(images)} view(s){note}"}]
    parts.extend({"type": "image", "data": image} for image in images)
    return {"role": "tool", "content": parts}


def tool_reply(
    episode: Episode,
    turn: int,
    program: str,
    renderer: Callable[[str], list[bytes]],
    *,
    max_views: int | None,
    max_images_per_prompt: int,
    drop_images_older_than: int | None,
) -> tuple[dict, list[bytes], list[bytes]]:
    """The tool message for ``program``, the images it shows, and the (clamped) render the scorer sees.

    The model's output never overruns a cap.

    A program drawing more than ``max_views`` views shows only its first ``max_views``. A render that would put the
    next prompt over ``max_images_per_prompt`` is withheld and the policy is told why, in a render error.
    """
    try:
        rendered = renderer(program)
    except cad_render.RenderError as exc:
        return tool_message([], str(exc)), [], []
    note = ""
    if max_views is not None and len(rendered) > max_views:
        note = f"; the program drew {len(rendered)} views, only the first {max_views} are shown"
        rendered = rendered[:max_views]
    held = images_kept_at(episode, turn + 1, drop_images_older_than)
    if rendered and held + len(rendered) > max_images_per_prompt:
        error = (
            f"{len(rendered)} view(s) would put the conversation at {held + len(rendered)} images, over the "
            f"{max_images_per_prompt}-image cap per prompt; the render is not shown"
        )
        return tool_message([], error), [], rendered
    return tool_message(rendered, None, note=note), rendered, rendered


def extract_program(text: str) -> str | None:
    """The program in a ``<program>...</program>`` block, or ``None`` when the reply has none (the episode ends)."""
    start = text.find("<program>")
    end = text.find("</program>", start + 1)
    if start < 0 or end < 0:
        return None
    return text[start + len("<program>"):end]


def _prompt(builder: PromptBuilder, episode: Episode) -> Any:
    """Extend the last prompt with the action and the new messages when the builder can, else render afresh."""
    prompt = None
    extend = getattr(builder, "extend", None)
    if extend is not None and episode.prompt is not None and not episode.dropped:
        prompt = extend(episode.prompt, episode.last_action, episode.messages, episode.prompt_messages)
    if prompt is None:
        prompt = builder.build(episode.messages)
    episode.prompt, episode.prompt_messages, episode.dropped = prompt, len(episode.messages), False
    return prompt


def run_episodes(
    client: Any,
    job_id: str,
    episodes: Sequence[Episode],
    builder: PromptBuilder,
    sampling_params: dict,
    *,
    max_turns: int,
    drop_images_older_than: int | None = None,
    max_images_per_prompt: int = DEFAULT_MAX_IMAGES_PER_PROMPT,
    max_images_per_request: int = DEFAULT_MAX_IMAGES_PER_REQUEST,
    renderer: Callable[[str], list[bytes]] = cad_render.render,
    max_views: int | None = None,
    tool_workers: int = 1,
) -> None:
    """Run every episode for up to ``max_turns`` turns, filling ``episode.turns``.

    A turn's prompts go out in as many generate requests as ``max_images_per_request`` needs (consecutive chunks).
    What the policy writes never stops the run: with ``max_views`` set, renders are clamped to it and a config under
    which a prompt could overrun a cap raises before anything is sent (:func:`check_config_caps`); a render that would
    still overrun ``max_images_per_prompt`` is withheld (with a render error). Only config-level overruns raise.

    Episodes with their own ``tool`` run a turn's programs on up to ``tool_workers`` threads at once (the tool must be
    safe to call from several threads); the stub renderer always runs one program at a time.

    Raises:
        TooManyImagesPerPrompt: The config lets a prompt overrun ``max_images_per_prompt`` (or the target views
            alone do); nothing is sent.
        TooManyImagesPerRequest: The config lets one prompt alone overrun ``max_images_per_request``; nothing is sent.
        PlaceholderMismatch: A result's ``prompt_token_ids`` doesn't hold one placeholder run per image.
        RuntimeError: A result has no ``prompt_token_ids`` or no sampled tokens, or the result count is wrong.
    """
    if max_turns < 1:
        raise ValueError(f"max_turns must be at least 1, got {max_turns}")
    if max_views is not None:
        check_config_caps(
            [len(episode.images()) for episode in episodes],
            max_turns=max_turns,
            max_views=max_views,
            drop_images_older_than=drop_images_older_than,
            max_images_per_prompt=max_images_per_prompt,
            max_images_per_request=max_images_per_request,
        )
    for turn in range(max_turns):
        live = [episode for episode in episodes if not episode.done]
        if not live:
            return
        for episode in live:
            drop_old_images(episode, turn, drop_images_older_than)
        images = [episode.images() for episode in live]
        counts = [len(item) for item in images]
        # Per prompt only here: the request cap is met by chunking, and request_chunks refuses a prompt over it alone.
        check_image_caps(counts, max_images_per_prompt=max_images_per_prompt, max_images_per_request=sum(counts))
        chunks = request_chunks(counts, max_images_per_request)
        prompts = [_prompt(builder, episode) for episode in live]
        request_ids = [
            client.generate(job_id, prompts=[prompts[index] for index in chunk], sampling_params=dict(sampling_params))
            for chunk in chunks
        ]
        results = []
        for chunk, request_id in zip(chunks, request_ids):
            chunk_results = client.poll_request(job_id, request_id)["results"]
            if len(chunk_results) != len(chunk):
                raise RuntimeError(f"generate returned {len(chunk_results)} results for {len(chunk)} prompts")
            results.extend(chunk_results)
        texts = [
            result.get("text") or builder.decode([int(token) for token in result.get("token_ids") or []])
            for result in results
        ]
        prepared = _run_tools(live, texts, tool_workers)
        for index, (episode, episode_images, result) in enumerate(zip(live, images, results)):
            observation = [int(token) for token in (result.get("prompt_token_ids") or [])]
            action = [int(token) for token in (result.get("token_ids") or [])]
            if not observation or not action:
                raise RuntimeError("a generate result needs prompt_token_ids and token_ids for a multi-turn row")
            check_placeholders(observation, episode_images, builder.placeholder_token_id)
            logprobs = None
            if "logprobs" in sampling_params:
                from recipes.utils import sampled_token_logprobs

                logprobs = sampled_token_logprobs(result, where=f"turn {turn}")
            episode.turns.append(Turn(observation=observation, action=action, images=episode_images, logprobs=logprobs))
            episode.last_action = action
            text = texts[index]
            episode.messages.append({"role": "assistant", "content": text})
            program = extract_program(text)
            if program is None:
                episode.done = True
                continue
            message, shown, rendered = tool_reply(
                episode,
                turn,
                program,
                renderer if episode.tool is None else prepared.get(index, episode.tool.render),
                max_views=max_views,
                # A prompt must also fit one request on its own, or no chunking could send it.
                max_images_per_prompt=min(max_images_per_prompt, max_images_per_request),
                drop_images_older_than=drop_images_older_than,
            )
            if episode.tool is not None and shown:
                message["content"][0]["text"] += episode.tool.note()
            episode.last_images = rendered
            episode.messages.append(message)
            # A render is as old as the turn whose action drew it: K=1 keeps only the latest render.
            episode.image_turns.extend([turn] * len(shown))


def _run_tools(live: Sequence[Episode], texts: Sequence[str], workers: int) -> dict[int, Callable[[str], list[bytes]]]:
    """Start this turn's tool programs on ``workers`` threads; each value hands back its episode's outcome."""
    jobs = [
        (index, episode, program)
        for index, (episode, text) in enumerate(zip(live, texts))
        if episode.tool is not None and (program := extract_program(text)) is not None
    ]
    if workers <= 1 or len(jobs) <= 1:
        return {}
    with ThreadPoolExecutor(max_workers=min(workers, len(jobs)), thread_name_prefix="cad-tool") as pool:
        futures = {index: pool.submit(episode.tool.render, program) for index, episode, program in jobs}
    return {index: _outcome(future) for index, future in futures.items()}


def _outcome(future: Future) -> Callable[[str], list[bytes]]:
    def renderer(_program: str) -> list[bytes]:
        return future.result()  # the render's images, or its exception raised here

    return renderer


def episode_reward(episode: Episode) -> float:
    """The scorer's reward: the last render compared with the problem's target views (or the episode's tool's).

    A tool's reward comes from its own last result (for the CadQuery task, the solid itself), so a render withheld
    by the image cap still counts.
    """
    if episode.tool is not None:
        return float(episode.tool.reward())
    return cad_render.score(episode.last_images, episode.problem["target"])


def row_sequence(row: Any, advantage: float, image_token_id: int) -> tuple[Any, Any]:
    """A row as a ``TrainSequence`` (loss mask shifted to the predicting position) and its ``RowMedia``, or None.

    A row with several images uses ``RowMedia``, which holds any number of items; ``MediaPrompt`` holds one.
    :func:`row_logprobs` gives the matching sampler logprobs.

    Raises:
        PlaceholderMismatch: The row's placeholder runs don't number its images.
    """
    from recipes.utils import RowMedia, TrainSequence

    check_placeholders(row.tokens, row.images, image_token_id)
    # TrainSequence.loss_mask[i] weights the logits at i that predict token i + 1.
    mask = [float(weight) for weight in row.loss_mask[1:]] + [0.0]
    sequence = TrainSequence(input_ids=list(row.tokens), loss_mask=mask, advantage=advantage)
    media = RowMedia(kind="image", token_id=image_token_id, items=tuple(row.images)) if row.images else None
    return sequence, media


def group_advantages(rewards: Sequence[float]) -> list[float]:
    """GRPO advantages: each reward minus its group's mean."""
    mean = sum(rewards) / len(rewards) if rewards else 0.0
    return [reward - mean for reward in rewards]


def row_logprobs(row: Any) -> list[float] | None:
    """The row's sampler logprobs aligned with :func:`row_sequence`'s shifted loss mask, or None without them."""
    if row.logprobs is None:
        return None
    return [float(value) for value in row.logprobs[1:]] + [0.0]
