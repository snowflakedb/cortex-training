"""Sampler/trainer logprob parity probe for vision-language prompts.

Three steps, each its own subcommand (see README.md):

- ``freeze``: one rollout per prompt from a sampling job, with the sampler's logprobs, written to a
  frozen-rollouts JSONL.
- ``rescore``: the trainer's logprobs of the same tokens, from no-grad forward passes on a training
  job, written next to the frozen file under an arm label.
- ``report``: metrics of ``d = trainer - sampler`` over policy tokens, a pure function of the frozen
  file and the arm files.
"""

from __future__ import annotations

import hashlib
import json
import logging
import math
import sys
from collections.abc import Callable
from collections.abc import Iterable
from collections.abc import Mapping
from collections.abc import Sequence
from dataclasses import dataclass
from dataclasses import field
from pathlib import Path
from typing import Any

import chz
import numpy as np

from recipes.utils import make_client

logger = logging.getLogger(__name__)

FROZEN_FORMAT = "vision_parity_probe/frozen/v1"
ARM_FORMAT = "vision_parity_probe/arm/v1"

# Caps from docs/reference/rest-api.md (section 6.6, chunked prompts, and section 10.6, media in
# training batches). The defaults are the service defaults; a stricter limit can be passed in.
MAX_IMAGES_PER_PROMPT = 64
MAX_IMAGE_BYTES = 64 * 1024 * 1024
MAX_GENERATE_IMAGES_PER_REQUEST = 256
MAX_GENERATE_MEDIA_BYTES_PER_REQUEST = 512 * 1024 * 1024
MAX_FORWARD_IMAGES_PER_BATCH = 1024

DEFAULT_PROMPTS_PER_GENERATE = 32
DEFAULT_ROWS_PER_FORWARD = 8
DEFAULT_TOKENS_PER_FORWARD = 65536

CLIP_LOW = 0.8
CLIP_HIGH = 1.2
BUCKET_TOKENS = 50
FIRST_WINDOW_TOKENS = 300
DEFAULT_BOOTSTRAP = 1000
DEFAULT_SEED = 0
METRICS = ("k3_kl", "ratio_std", "clip_fraction", "abs_d_p99", "abs_d_p999")

_PNG = b"\x89PNG\r\n\x1a\n"
_JPEG = b"\xff\xd8\xff"


# ─── Prompts ─────────────────────────────────────────────────────────────────


@dataclass(frozen=True)
class ProbePrompt:
    """One input row: chat ``messages`` and the image files it shows, in order."""

    prompt_id: str
    messages: list[dict[str, Any]]
    images: list[str] = field(default_factory=list)


def image_format(data: bytes, where: str) -> str:
    if data.startswith(_PNG):
        return "png"
    if data.startswith(_JPEG):
        return "jpeg"
    raise ValueError(f"{where}: only PNG and JPEG images are accepted")


def load_prompts(path: str | Path) -> list[ProbePrompt]:
    """Read a prompts JSONL: ``{"id"?, "messages": [...], "images"?: [path, ...]}`` per line.

    Image paths are relative to the JSONL's folder unless absolute.
    """
    path = Path(path)
    prompts: list[ProbePrompt] = []
    seen: set[str] = set()
    for line_no, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        row = json.loads(line)
        where = f"{path}:{line_no}"
        messages = row.get("messages")
        if not isinstance(messages, list) or not messages:
            raise ValueError(f"{where}: 'messages' must be a non-empty list")
        images = row.get("images") or []
        if not isinstance(images, list) or not all(isinstance(image, str) for image in images):
            raise ValueError(f"{where}: 'images' must be a list of paths")
        resolved = [str(Path(image) if Path(image).is_absolute() else path.parent / image) for image in images]
        prompt_id = str(row.get("id", line_no))
        if prompt_id in seen:
            raise ValueError(f"{where}: duplicate prompt id {prompt_id!r}")
        seen.add(prompt_id)
        prompts.append(ProbePrompt(prompt_id=prompt_id, messages=messages, images=resolved))
    if not prompts:
        raise ValueError(f"{path}: no prompts")
    return prompts


def read_image(path: str, expected_sha256: str | None = None) -> bytes:
    data = Path(path).read_bytes()
    if len(data) > MAX_IMAGE_BYTES:
        raise ValueError(f"{path}: {len(data)} bytes is over the {MAX_IMAGE_BYTES}-byte per-image limit")
    image_format(data, path)
    if expected_sha256 is not None and hashlib.sha256(data).hexdigest() != expected_sha256:
        raise ValueError(f"{path}: the image changed since it was frozen (sha256 differs)")
    return data


def check_prompt_caps(prompt: ProbePrompt) -> None:
    if len(prompt.images) > MAX_IMAGES_PER_PROMPT:
        raise ValueError(
            f"prompt {prompt.prompt_id}: {len(prompt.images)} images is over the {MAX_IMAGES_PER_PROMPT}-image "
            "per-prompt limit"
        )


# A renderer turns a prompt and its image bytes into what generate takes: a list of token ids for a
# text-only prompt, or a ModelInput whose chunks hold the images.
Renderer = Callable[[ProbePrompt, list[bytes]], Any]


def with_image_parts(messages: list[dict[str, Any]], n_images: int) -> list[dict[str, Any]]:
    """Messages whose content has one ``{"type": "image"}`` part per image.

    Images go, in order, at the messages' own image parts. A prompt with images and no image part
    gets them at the start of its first user message.
    """
    parts = sum(
        1
        for message in messages
        if isinstance(message.get("content"), list)
        for part in message["content"]
        if isinstance(part, dict) and part.get("type") == "image"
    )
    if parts == n_images:
        return messages
    if parts:
        raise ValueError(f"messages have {parts} image parts for {n_images} images")
    out = [dict(message) for message in messages]
    for message in out:
        if message.get("role") == "user":
            content = message.get("content")
            text_parts = [{"type": "text", "text": content}] if isinstance(content, str) else list(content or [])
            message["content"] = [{"type": "image"}] * n_images + text_parts
            return out
    raise ValueError("a prompt with images needs a user message")


def processor_renderer(model: str) -> Renderer:
    """Render with the model's Hugging Face processor: chat template, then text and image chunks."""
    from transformers import AutoConfig
    from transformers import AutoProcessor
    from transformers import AutoTokenizer

    from cortex_training.model_input import EncodedTextChunk
    from cortex_training.model_input import ImageChunk
    from cortex_training.model_input import ModelInput

    try:
        processor = AutoProcessor.from_pretrained(model, trust_remote_code=True)
    except (OSError, ValueError) as error:
        # Only the tokenizer and chat template are needed: the sampler expands the images itself.
        logger.info("No processor for %s (%s); rendering with its tokenizer", model, error)
        processor = AutoTokenizer.from_pretrained(model, trust_remote_code=True)
    tokenizer = getattr(processor, "tokenizer", processor)
    image_token = getattr(processor, "image_token", None)
    image_token_id = getattr(processor, "image_token_id", None)
    if image_token_id is None:
        try:
            image_token_id = getattr(AutoConfig.from_pretrained(model, trust_remote_code=True), "image_token_id", None)
        except (OSError, ValueError):
            image_token_id = None
    if image_token is None and image_token_id is not None:
        image_token = tokenizer.convert_ids_to_tokens(int(image_token_id))
    if image_token_id is None and image_token is not None:
        image_token_id = tokenizer.convert_tokens_to_ids(image_token)

    def render(prompt: ProbePrompt, images: list[bytes]) -> Any:
        messages = with_image_parts(prompt.messages, len(images))
        text = processor.apply_chat_template(messages, add_generation_prompt=True, tokenize=False)
        if not images:
            return [int(token) for token in tokenizer.encode(text, add_special_tokens=False)]
        if image_token is None:
            raise ValueError(f"{model} has no image token")
        pieces = text.split(image_token)
        if len(pieces) != len(images) + 1:
            raise ValueError(f"prompt {prompt.prompt_id}: chat template has {len(pieces) - 1} image markers")
        chunks: list[Any] = []
        for index, piece in enumerate(pieces):
            tokens = tokenizer.encode(piece, add_special_tokens=False)
            if tokens:
                chunks.append(EncodedTextChunk(tokens=tuple(int(t) for t in tokens)))
            if index < len(images):
                chunks.append(ImageChunk(data=images[index], format=image_format(images[index], prompt.prompt_id)))
        return ModelInput(chunks=tuple(chunks))

    render.image_token_id = int(image_token_id) if image_token_id is not None else -1  # type: ignore[attr-defined]
    return render


# ─── Planning (shared by --dry-run and the real run) ─────────────────────────


def plan_generate_requests(
    image_counts: Sequence[int],
    image_bytes: Sequence[int],
    max_prompts: int = DEFAULT_PROMPTS_PER_GENERATE,
    max_images: int = MAX_GENERATE_IMAGES_PER_REQUEST,
    max_media_bytes: int = MAX_GENERATE_MEDIA_BYTES_PER_REQUEST,
) -> list[tuple[int, int]]:
    """Consecutive ``[start, end)`` prompt slices, each within the generate request caps."""
    return _greedy_slices(
        len(image_counts),
        [(1, max_prompts)],
        [(image_counts, max_images, "images"), (image_bytes, max_media_bytes, "media bytes")],
    )


def plan_forward_batches(
    token_counts: Sequence[int],
    image_counts: Sequence[int],
    max_rows: int = DEFAULT_ROWS_PER_FORWARD,
    max_tokens: int = DEFAULT_TOKENS_PER_FORWARD,
    max_images: int = MAX_FORWARD_IMAGES_PER_BATCH,
) -> list[tuple[int, int]]:
    """Consecutive ``[start, end)`` row slices, each within the forward batch caps.

    ``max_tokens`` bounds rows x the longest row, the padded batch size.
    """
    if max_rows <= 0 or max_tokens <= 0 or max_images <= 0:
        raise ValueError("forward batch caps must be positive")
    slices: list[tuple[int, int]] = []
    start = 0
    longest = 0
    images = 0
    for index, (tokens, count) in enumerate(zip(token_counts, image_counts)):
        if tokens > max_tokens:
            raise ValueError(f"row {index} has {tokens} tokens, over the {max_tokens}-token batch cap")
        if count > max_images:
            raise ValueError(f"row {index} has {count} images, over the {max_images}-image batch cap")
        rows = index - start + 1
        if index > start and (
            rows > max_rows or rows * max(longest, tokens) > max_tokens or images + count > max_images
        ):
            slices.append((start, index))
            start, longest, images = index, 0, 0
        longest = max(longest, tokens)
        images += count
    if len(token_counts):
        slices.append((start, len(token_counts)))
    return slices


def _greedy_slices(
    n: int, counters: list[tuple[int, int]], weighted: list[tuple[Sequence[int], int, str]]
) -> list[tuple[int, int]]:
    for _, cap in counters:
        if cap <= 0:
            raise ValueError("request caps must be positive")
    slices: list[tuple[int, int]] = []
    start = 0
    totals = [0] * len(weighted)
    for index in range(n):
        for (values, cap, name) in weighted:
            if values[index] > cap:
                raise ValueError(f"prompt {index} has {values[index]} {name}, over the {cap} per-request cap")
        rows = index - start + 1
        full = any(rows > cap for _, cap in counters) or any(
            totals[k] + values[index] > cap for k, (values, cap, _) in enumerate(weighted)
        )
        if index > start and full:
            slices.append((start, index))
            start = index
            totals = [0] * len(weighted)
        for k, (values, _, _) in enumerate(weighted):
            totals[k] += values[index]
    if n:
        slices.append((start, n))
    return slices


# ─── Freeze ──────────────────────────────────────────────────────────────────


def _sampled_logprobs(result: Mapping[str, Any], where: str) -> list[float]:
    from recipes.utils import sampled_token_logprobs

    return sampled_token_logprobs(result, where)


def freeze(
    client: Any,
    sampling_job_id: str,
    prompts: Sequence[ProbePrompt],
    render: Renderer,
    out_path: str | Path,
    sampling_params: Mapping[str, Any],
    *,
    image_token_id: int | None = None,
    max_prompts_per_request: int = DEFAULT_PROMPTS_PER_GENERATE,
    job_config: Mapping[str, Any] | None = None,
) -> list[dict[str, Any]]:
    """Generate one rollout per prompt and write the frozen-rollouts JSONL."""
    for prompt in prompts:
        check_prompt_caps(prompt)
    images = [[read_image(path) for path in prompt.images] for prompt in prompts]
    if any(images) and (image_token_id is None or image_token_id < 0):
        raise ValueError("image prompts need the model's image placeholder token id (image_token_id)")
    params = dict(sampling_params)
    params["logprobs"] = 0
    params["return_sampled_logprobs_only"] = True
    params.setdefault("n", 1)
    if params["n"] != 1:
        raise ValueError("the probe takes one rollout per prompt (n=1)")
    rendered = [render(prompt, data) for prompt, data in zip(prompts, images)]
    slices = plan_generate_requests(
        [len(data) for data in images],
        [sum(len(item) for item in data) for data in images],
        max_prompts=max_prompts_per_request,
    )
    request_ids = [
        client.generate(sampling_job_id, prompts=rendered[start:end], sampling_params=dict(params))
        for start, end in slices
    ]
    results: list[dict[str, Any]] = []
    for (start, end), request_id in zip(slices, request_ids):
        chunk = client.poll_request(sampling_job_id, request_id)["results"]
        if len(chunk) != end - start:
            raise RuntimeError(f"asked for {end - start} rollouts in [{start}:{end}], got {len(chunk)}")
        results.extend(chunk)
    media_processing = client.sampling_media_processing(sampling_job_id) if any(images) else None

    rows: list[dict[str, Any]] = []
    for prompt, data, rendered_prompt, result in zip(prompts, images, rendered, results):
        where = f"prompt {prompt.prompt_id}"
        completion = [int(token) for token in result.get("token_ids") or []]
        if not completion:
            raise RuntimeError(f"{where}: the rollout generated no tokens")
        expanded = result.get("prompt_token_ids")
        if expanded:
            prompt_tokens = [int(token) for token in expanded]
        elif data:
            raise RuntimeError(f"{where}: an image prompt's generate result has no prompt_token_ids")
        else:
            prompt_tokens = [int(token) for token in rendered_prompt]
        rows.append(
            {
                "format": FROZEN_FORMAT,
                "id": prompt.prompt_id,
                "messages": prompt.messages,
                "images": prompt.images,
                "image_sha256": [hashlib.sha256(item).hexdigest() for item in data],
                "image_token_id": image_token_id if data else None,
                "prompt_token_ids": prompt_tokens,
                "token_ids": completion,
                "sampler_logprobs": _sampled_logprobs(result, where),
                "finish_reason": result.get("finish_reason"),
                "sampler": {
                    "job_id": sampling_job_id,
                    "sampling_params": params,
                    "media_processing": media_processing,
                    "job_config": dict(job_config) if job_config else None,
                },
            }
        )
    write_jsonl(out_path, rows)
    return rows


def write_jsonl(path: str | Path, rows: Iterable[Mapping[str, Any]]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row) + "\n")


def read_jsonl(path: str | Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]


def read_frozen(path: str | Path) -> list[dict[str, Any]]:
    """Frozen rows. Beyond ``id``, ``prompt_token_ids``, ``token_ids`` and ``sampler_logprobs``, every field is optional.

    Relative image paths are resolved against the frozen file's folder when they don't exist as given.
    """
    path = Path(path)
    rows = read_jsonl(path)
    if not rows:
        raise ValueError(f"{path}: no rollouts")
    seen: set[str] = set()
    for row in rows:
        if row.get("format", FROZEN_FORMAT) != FROZEN_FORMAT:
            raise ValueError(f"{path}: not a frozen-rollouts file (format {row.get('format')!r})")
        missing = [key for key in ("id", "prompt_token_ids", "token_ids", "sampler_logprobs") if key not in row]
        if missing:
            raise ValueError(f"{path}: a row has no {', '.join(missing)}")
        row["id"] = str(row["id"])
        if row["id"] in seen:
            raise ValueError(f"{path}: duplicate id {row['id']!r}")
        seen.add(row["id"])
        images = row.get("images") or []
        row["images"] = [
            image if Path(image).is_absolute() or Path(image).exists() else str(path.parent / image) for image in images
        ]
        if not row["token_ids"]:
            raise ValueError(f"{path}: prompt {row['id']} has no sampled tokens")
        if not row["prompt_token_ids"]:
            raise ValueError(f"{path}: prompt {row['id']} has no prompt tokens")
        if len(row["token_ids"]) != len(row["sampler_logprobs"]):
            raise ValueError(f"{path}: prompt {row['id']} has mismatched tokens and logprobs")
    return rows


# ─── Re-score ────────────────────────────────────────────────────────────────


def arm_path(frozen_path: str | Path, arm: str) -> Path:
    """Where an arm's trainer logprobs go: next to the frozen file."""
    if not arm or not all(ch.isalnum() or ch in "-_." for ch in arm):
        raise ValueError(f"arm label {arm!r} must be letters, digits, '-', '_' or '.'")
    frozen_path = Path(frozen_path)
    return frozen_path.with_name(f"{frozen_path.stem}.{arm}.jsonl")


def sampling_params_of(row: Mapping[str, Any]) -> Mapping[str, Any]:
    return (row.get("sampler") or {}).get("sampling_params") or {}


def forward_batch(
    rows: Sequence[Mapping[str, Any]], pad_token_id: int, image_token_id: int | None = None
) -> tuple[dict[str, Any], Any, list[int]]:
    """A no-grad forward batch for frozen rows: kwargs, the policy-token mask, and each row's prompt length.

    ``labels[i]`` is ``input_ids[i + 1]`` at the positions predicting a sampled token, ``-100``
    elsewhere; the server gathers ``logits[i]`` at ``labels[i]`` without shifting.
    """
    import torch

    from recipes.utils import RowMedia
    from recipes.utils import media_batch_inputs

    width = max(len(row["prompt_token_ids"]) + len(row["token_ids"]) for row in rows)
    input_ids, attention, labels, mask = [], [], [], []
    for row in rows:
        tokens = [*row["prompt_token_ids"], *row["token_ids"]]
        prompt_len = len(row["prompt_token_ids"])
        pad = width - len(tokens)
        input_ids.append(tokens + [pad_token_id] * pad)
        attention.append([1] * len(tokens) + [0] * pad)
        row_labels = [-100] * width
        row_mask = [0.0] * width
        for j, token in enumerate(row["token_ids"]):
            row_labels[prompt_len - 1 + j] = int(token)
            row_mask[prompt_len - 1 + j] = 1.0
        labels.append(row_labels)
        mask.append(row_mask)
    kwargs: dict[str, Any] = {
        "input_ids": torch.tensor(input_ids, dtype=torch.long),
        "attention_mask": torch.tensor(attention, dtype=torch.long),
        "position_ids": torch.arange(width, dtype=torch.long).expand(len(rows), -1).contiguous(),
        "labels": torch.tensor(labels, dtype=torch.long),
        "use_cache": False,
    }
    temperature = sampling_params_of(rows[0]).get("temperature")
    if temperature is not None and float(temperature) != 1.0:
        kwargs["temperature"] = torch.full((len(rows), width), float(temperature), dtype=torch.float32)
    media = []
    for row in rows:
        if not row["images"]:
            media.append(None)
            continue
        hashes = row.get("image_sha256") or [None] * len(row["images"])
        items = tuple(read_image(path, sha) for path, sha in zip(row["images"], hashes))
        token_id = row.get("image_token_id")
        if token_id is None:
            token_id = image_token_id
        if token_id is None or int(token_id) < 0:
            raise ValueError(
                f"prompt {row['id']} has images but no image placeholder token id: set model= so it can be read"
            )
        media.append(RowMedia(kind="image", token_id=int(token_id), items=items))
    if any(item is not None for item in media):
        kwargs.update(media_batch_inputs(kwargs["input_ids"], media))
    return kwargs, torch.tensor(mask, dtype=torch.float32), [len(row["prompt_token_ids"]) for row in rows]


def rescore(
    client: Any,
    training_job_id: str,
    frozen_path: str | Path,
    arm: str,
    *,
    pad_token_id: int = 0,
    max_rows: int = DEFAULT_ROWS_PER_FORWARD,
    max_tokens: int = DEFAULT_TOKENS_PER_FORWARD,
    max_images: int = MAX_FORWARD_IMAGES_PER_BATCH,
    job_config: Mapping[str, Any] | None = None,
    image_token_id: int | None = None,
) -> Path:
    """Score the frozen tokens on a training job, one no-grad forward per batch; write the arm file."""
    from recipes.utils import forward

    rows = read_frozen(frozen_path)
    temperatures = {sampling_params_of(row).get("temperature", 1.0) for row in rows}
    if len(temperatures) > 1:
        raise ValueError(f"{frozen_path}: rows were sampled at different temperatures {sorted(map(str, temperatures))}")
    out = arm_path(frozen_path, arm)
    slices = plan_forward_batches(
        [len(row["prompt_token_ids"]) + len(row["token_ids"]) for row in rows],
        [len(row["images"]) for row in rows],
        max_rows=max_rows,
        max_tokens=max_tokens,
        max_images=max_images,
    )
    arm_rows: list[dict[str, Any]] = []
    for start, end in slices:
        batch = rows[start:end]
        kwargs, mask, prompt_lens = forward_batch(batch, pad_token_id, image_token_id)
        media_processing = None
        if "image_bytes" in kwargs:
            media_processing = (batch[0].get("sampler") or {}).get("media_processing") or {}
        logprobs = forward(client, training_job_id, kwargs, media_processing=media_processing)["logprobs"]
        if tuple(logprobs.shape) != tuple(mask.shape):
            raise RuntimeError(f"forward returned logprobs {tuple(logprobs.shape)} for a {tuple(mask.shape)} batch")
        for i, row in enumerate(batch):
            begin = prompt_lens[i] - 1
            values = [float(v) for v in logprobs[i, begin : begin + len(row["token_ids"])].float().tolist()]
            arm_rows.append(
                {
                    "format": ARM_FORMAT,
                    "arm": arm,
                    "id": row["id"],
                    "trainer_logprobs": values,
                    "trainer": {"job_id": training_job_id, "job_config": dict(job_config) if job_config else None},
                }
            )
    write_jsonl(out, arm_rows)
    return out


# ─── Report ──────────────────────────────────────────────────────────────────


@dataclass(frozen=True)
class PromptDiffs:
    """One prompt's ``d = trainer - sampler`` per policy token, and its image count."""

    prompt_id: str
    image_count: int
    d: np.ndarray


def paired_diffs(frozen: Sequence[Mapping[str, Any]], arm_rows: Sequence[Mapping[str, Any]]) -> list[PromptDiffs]:
    by_id = {str(row["id"]): row for row in arm_rows}
    out: list[PromptDiffs] = []
    for row in frozen:
        arm_row = by_id.get(row["id"])
        if arm_row is None:
            raise ValueError(f"arm has no logprobs for prompt {row['id']}")
        trainer = np.asarray(arm_row["trainer_logprobs"], dtype=np.float64)
        sampler = np.asarray(row["sampler_logprobs"], dtype=np.float64)
        if trainer.shape != sampler.shape:
            raise ValueError(
                f"prompt {row['id']}: {trainer.size} trainer logprobs for {sampler.size} sampled tokens"
            )
        if not (np.isfinite(trainer).all() and np.isfinite(sampler).all()):
            raise ValueError(f"prompt {row['id']}: non-finite logprob")
        out.append(PromptDiffs(str(row["id"]), len(row.get("images") or []), trainer - sampler))
    if len(by_id) != len(frozen):
        raise ValueError("arm file has prompts the frozen file does not")
    return out


def token_metrics(d: np.ndarray) -> dict[str, float | int | None]:
    """The metrics of one pooled set of per-token ``d``; ``None`` for an empty set."""
    d = np.asarray(d, dtype=np.float64)
    if d.size == 0:
        return {"tokens": 0, **{name: None for name in METRICS}}
    ratio = np.exp(d)
    abs_d = np.abs(d)
    return {
        "tokens": int(d.size),
        "k3_kl": float(np.mean(ratio - 1.0 - d)),
        "ratio_std": float(np.std(ratio)),
        "clip_fraction": float(np.mean((ratio < CLIP_LOW) | (ratio > CLIP_HIGH))),
        "abs_d_p99": float(np.percentile(abs_d, 99)),
        "abs_d_p999": float(np.percentile(abs_d, 99.9)),
    }


def bucket_of(position: int) -> tuple[int, int]:
    start = (position // BUCKET_TOKENS) * BUCKET_TOKENS
    return start, start + BUCKET_TOKENS


def _select(prompts: Sequence[PromptDiffs], window: tuple[int, int] | None) -> list[np.ndarray]:
    if window is None:
        return [p.d for p in prompts]
    lo, hi = window
    return [p.d[lo:hi] for p in prompts]


def cluster_bootstrap(
    per_prompt: Sequence[np.ndarray], n_boot: int = DEFAULT_BOOTSTRAP, seed: int = DEFAULT_SEED, level: float = 0.95
) -> dict[str, list[float | None]]:
    """Percentile interval per metric, resampling prompts (whole clusters) with replacement."""
    n = len(per_prompt)
    if n == 0 or n_boot <= 0:
        return {name: [None, None] for name in METRICS}
    rng = np.random.default_rng(seed)
    draws: dict[str, list[float]] = {name: [] for name in METRICS}
    for _ in range(n_boot):
        picks = rng.integers(0, n, size=n)
        pooled = np.concatenate([per_prompt[i] for i in picks])
        metrics = token_metrics(pooled)
        for name in METRICS:
            if metrics[name] is not None:
                draws[name].append(float(metrics[name]))
    alpha = (1.0 - level) / 2.0
    return {
        name: (
            [float(np.quantile(values, alpha)), float(np.quantile(values, 1.0 - alpha))] if values else [None, None]
        )
        for name, values in draws.items()
    }


def window_summary(
    prompts: Sequence[PromptDiffs], window: tuple[int, int] | None, n_boot: int, seed: int
) -> dict[str, Any]:
    per_prompt = _select(prompts, window)
    pooled = np.concatenate(per_prompt) if per_prompt else np.zeros(0)
    summary = token_metrics(pooled)
    summary["prompts"] = len(prompts)
    summary["ci95"] = cluster_bootstrap([d for d in per_prompt if d.size], n_boot=n_boot, seed=seed)
    return summary


def split_summary(prompts: Sequence[PromptDiffs], n_boot: int, seed: int) -> dict[str, Any]:
    longest = max((p.d.size for p in prompts), default=0)
    buckets = {}
    for start in range(0, longest, BUCKET_TOKENS):
        buckets[f"{start}-{start + BUCKET_TOKENS}"] = window_summary(
            prompts, (start, start + BUCKET_TOKENS), n_boot, seed
        )
    return {
        "all": window_summary(prompts, None, n_boot, seed),
        f"first_{FIRST_WINDOW_TOKENS}": window_summary(prompts, (0, FIRST_WINDOW_TOKENS), n_boot, seed),
        "buckets": buckets,
    }


def report_arm(
    frozen: Sequence[Mapping[str, Any]],
    arm_rows: Sequence[Mapping[str, Any]],
    n_boot: int = DEFAULT_BOOTSTRAP,
    seed: int = DEFAULT_SEED,
) -> dict[str, Any]:
    """Every split's metrics for one arm. A pure function of the two files' rows."""
    prompts = paired_diffs(frozen, arm_rows)
    splits: dict[str, list[PromptDiffs]] = {
        "all": list(prompts),
        "images": [p for p in prompts if p.image_count > 0],
        "text": [p for p in prompts if p.image_count == 0],
    }
    for count in sorted({p.image_count for p in prompts}):
        splits[f"images={count}"] = [p for p in prompts if p.image_count == count]
    return {name: split_summary(members, n_boot, seed) for name, members in splits.items()}


def _fmt(value: Any) -> str:
    if value is None:
        return "-"
    if isinstance(value, int):
        return str(value)
    return f"{value:.4g}"


def _cell(summary: Mapping[str, Any], name: str) -> str:
    low, high = summary["ci95"][name]
    return f"{_fmt(summary[name])} [{_fmt(low)}, {_fmt(high)}]"


def markdown_table(report: Mapping[str, Mapping[str, Any]]) -> str:
    header = "| arm | split | window | prompts | tokens | " + " | ".join(METRICS) + " |"
    lines = [header, "|" + "---|" * (5 + len(METRICS))]
    for arm, splits in report.items():
        for split, summary in splits.items():
            windows = [("all", summary["all"]), (f"first_{FIRST_WINDOW_TOKENS}", summary[f"first_{FIRST_WINDOW_TOKENS}"])]
            windows += list(summary["buckets"].items())
            for window, values in windows:
                cells = " | ".join(_cell(values, name) for name in METRICS)
                lines.append(f"| {arm} | {split} | {window} | {values['prompts']} | {values['tokens']} | {cells} |")
    return "\n".join(lines)


def _is_arm_row(row: Mapping[str, Any], arm: str) -> bool:
    return (
        row.get("format", ARM_FORMAT) == ARM_FORMAT
        and str(row.get("arm", arm)) == arm
        and "trainer_logprobs" in row
        and "id" in row
    )


def find_arms(frozen_path: str | Path) -> list[str]:
    """The arms scored for a frozen file: each ``<frozen stem>.<arm>.jsonl`` beside it that is an arm file."""
    frozen_path = Path(frozen_path)
    arms = []
    for path in sorted(frozen_path.parent.glob(f"{frozen_path.stem}.*.jsonl")):
        arm = path.name[len(frozen_path.stem) + 1 : -len(".jsonl")]
        rows = read_jsonl(path)
        if rows and all(_is_arm_row(row, arm) for row in rows):
            arms.append(arm)
        else:
            logger.warning("Skipping %s: not an arm file of %s", path, frozen_path.name)
    return arms


def report(
    frozen_path: str | Path,
    arms: Sequence[str] | None = None,
    n_boot: int = DEFAULT_BOOTSTRAP,
    seed: int = DEFAULT_SEED,
) -> dict[str, Any]:
    """Every arm's splits (default: every arm file beside the frozen file)."""
    frozen = read_frozen(frozen_path)
    if arms is None:
        arms = find_arms(frozen_path)
    if not arms:
        raise ValueError(f"no arm files beside {frozen_path}; run rescore first")
    out: dict[str, Any] = {}
    for arm in arms:
        arm_rows = read_jsonl(arm_path(frozen_path, arm))
        for row in arm_rows:
            if not _is_arm_row(row, arm):
                raise ValueError(f"{arm_path(frozen_path, arm)}: not the arm file of {arm!r}")
        out[arm] = report_arm(frozen, arm_rows, n_boot=n_boot, seed=seed)
    return out


# Report JSON metric names, from the token_metrics names.
JSON_METRICS = {
    "k3_kl": "k3_kl",
    "ratio_std": "ratio_std",
    "clip_fraction": "clip_frac",
    "abs_d_p99": "abs_d_p99",
    "abs_d_p999": "abs_d_p999",
}


def _json_group(summary: Mapping[str, Any]) -> dict[str, Any] | None:
    if not summary["tokens"]:
        return None
    group: dict[str, Any] = {"prompts": summary["prompts"], "tokens": summary["tokens"]}
    for name, key in JSON_METRICS.items():
        low, high = summary["ci95"][name]
        group[key] = {"value": summary[name], "lo": low, "hi": high}
    return group


def report_json(report_by_arm: Mapping[str, Mapping[str, Any]]) -> dict[str, Any]:
    """``{"arms": {arm: {"groups": {group: {metric: {"value", "lo", "hi"}}}}}}``; empty groups are left out.

    Groups: ``all``, ``depth_<s>_<s+50>`` and ``first300`` over every prompt, then ``images``, ``text`` and
    ``images_<n>`` over their prompts' tokens.
    """
    arms: dict[str, Any] = {}
    for arm, splits in report_by_arm.items():
        overall = splits["all"]
        groups: dict[str, Any] = {"all": _json_group(overall["all"])}
        for window, summary in overall["buckets"].items():
            low, high = window.split("-")
            groups[f"depth_{low}_{high}"] = _json_group(summary)
        groups["first300"] = _json_group(overall[f"first_{FIRST_WINDOW_TOKENS}"])
        for split, summary in splits.items():
            if split == "all":
                continue
            name = split.replace("images=", "images_")
            groups[name] = _json_group(summary["all"])
        arms[arm] = {"groups": {name: group for name, group in groups.items() if group is not None}, "splits": splits}
    return {"arms": arms}


# ─── Command line ────────────────────────────────────────────────────────────


def _image_bytes(prompt: ProbePrompt) -> int:
    return sum(Path(path).stat().st_size for path in prompt.images)


def freeze_plan(prompts: Sequence[ProbePrompt], max_prompts_per_request: int) -> str:
    for prompt in prompts:
        check_prompt_caps(prompt)
    counts = [len(p.images) for p in prompts]
    slices = plan_generate_requests(counts, [_image_bytes(p) for p in prompts], max_prompts=max_prompts_per_request)
    lines = [
        f"freeze: {len(prompts)} prompts ({sum(1 for c in counts if c)} with images, "
        f"{sum(1 for c in counts if not c)} text-only), {sum(counts)} images, "
        f"{len(slices)} generate requests"
    ]
    for start, end in slices:
        lines.append(f"  generate prompts [{start}:{end}]: {end - start} prompts, {sum(counts[start:end])} images")
    return "\n".join(lines)


def rescore_plan(frozen: Sequence[Mapping[str, Any]], max_rows: int, max_tokens: int, max_images: int) -> str:
    tokens = [len(row["prompt_token_ids"]) + len(row["token_ids"]) for row in frozen]
    counts = [len(row["images"]) for row in frozen]
    slices = plan_forward_batches(tokens, counts, max_rows=max_rows, max_tokens=max_tokens, max_images=max_images)
    lines = [
        f"rescore: {len(frozen)} rollouts, {sum(len(row['token_ids']) for row in frozen)} policy tokens, "
        f"{sum(counts)} images, {len(slices)} forward batches"
    ]
    for start, end in slices:
        lines.append(
            f"  forward rows [{start}:{end}]: {end - start} rows, {max(tokens[start:end])} tokens wide, "
            f"{sum(counts[start:end])} images"
        )
    return "\n".join(lines)


@chz.chz
class Config:
    """One probe step. ``mode`` is ``freeze``, ``rescore`` or ``report`` (see README.md)."""

    mode: str = "report"
    # The sampling job (freeze) or the training job (rescore).
    job_id: str | None = None
    # The model whose processor renders the prompts (freeze).
    model: str | None = None
    prompts: str | None = None
    frozen: str | None = None
    arm: str = "base"
    max_tokens: int = 512
    temperature: float = 1.0
    max_prompts_per_request: int = DEFAULT_PROMPTS_PER_GENERATE
    max_rows_per_forward: int = DEFAULT_ROWS_PER_FORWARD
    max_tokens_per_forward: int = DEFAULT_TOKENS_PER_FORWARD
    max_images_per_forward: int = MAX_FORWARD_IMAGES_PER_BATCH
    pad_token_id: int | None = None
    seed: int = DEFAULT_SEED
    n_bootstrap: int = DEFAULT_BOOTSTRAP
    # Report JSON path; default: <frozen stem>.report.json beside the frozen file.
    out: str | None = None
    dry_run: bool = False
    config: str | None = None
    connection: str | None = None


def _require(value: Any, name: str, mode: str) -> Any:
    if value is None:
        raise ValueError(f"mode={mode} needs {name}=")
    return value


def _client(config: Config) -> Any:
    return make_client(config.config, config.connection)


def main(config: Config, *, render: Renderer | None = None) -> dict[str, Any] | Path | list[dict[str, Any]] | str:
    """Run one probe step; returns the report, the arm file path, the frozen rows, or the dry-run plan."""
    if config.mode not in ("freeze", "rescore", "report"):
        raise ValueError(f"mode must be freeze, rescore or report, got {config.mode!r}")
    frozen = _require(config.frozen, "frozen", config.mode)
    if config.mode == "freeze":
        prompts = load_prompts(_require(config.prompts, "prompts", "freeze"))
        if config.dry_run:
            plan = freeze_plan(prompts, config.max_prompts_per_request)
            print(plan)
            return plan
        job_id = _require(config.job_id, "job_id", "freeze")
        if render is None:
            render = processor_renderer(_require(config.model, "model", "freeze"))
        client = _client(config)
        rows = freeze(
            client,
            job_id,
            prompts,
            render,
            frozen,
            {"max_tokens": config.max_tokens, "temperature": config.temperature},
            image_token_id=getattr(render, "image_token_id", None),
            max_prompts_per_request=config.max_prompts_per_request,
            job_config={"model": config.model},
        )
        logger.info("Froze %d rollouts to %s", len(rows), frozen)
        return rows
    if config.mode == "rescore":
        frozen_rows = read_frozen(frozen)
        arm_path(frozen, config.arm)
        if config.dry_run:
            plan = rescore_plan(
                frozen_rows, config.max_rows_per_forward, config.max_tokens_per_forward, config.max_images_per_forward
            )
            print(plan)
            return plan
        job_id = _require(config.job_id, "job_id", "rescore")
        pad = config.pad_token_id
        if pad is None:
            pad = pad_token_for(config.model)
        out = rescore(
            _client(config),
            job_id,
            frozen,
            config.arm,
            pad_token_id=pad,
            max_rows=config.max_rows_per_forward,
            max_tokens=config.max_tokens_per_forward,
            max_images=config.max_images_per_forward,
            image_token_id=image_token_for(config.model, frozen_rows),
        )
        logger.info("Wrote arm %s to %s", config.arm, out)
        return out
    result = report_json(report(frozen, None, n_boot=config.n_bootstrap, seed=config.seed))
    json_out = Path(config.out) if config.out else Path(frozen).with_name(f"{Path(frozen).stem}.report.json")
    json_out.parent.mkdir(parents=True, exist_ok=True)
    json_out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(markdown_table({arm: body["splits"] for arm, body in result["arms"].items()}))
    print(f"\nwrote {json_out}")
    return result


def image_token_for(model: str | None, rows: Sequence[Mapping[str, Any]]) -> int | None:
    """The model's image placeholder id, read only when an image row was frozen without one."""
    if model is None or not any(row["images"] and row.get("image_token_id") is None for row in rows):
        return None
    from transformers import AutoConfig

    token_id = getattr(AutoConfig.from_pretrained(model, trust_remote_code=True), "image_token_id", None)
    if token_id is None:
        token_id = getattr(processor_renderer(model), "image_token_id", None)
    return None if token_id is None or int(token_id) < 0 else int(token_id)


def pad_token_for(model: str | None) -> int:
    """The model tokenizer's pad id (masked out of attention and labels, so any id works); 0 without a model."""
    if model is None:
        return 0
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model, trust_remote_code=True)
    pad = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    return int(pad or 0)


if __name__ == "__main__":
    chz.nested_entrypoint(main)
