"""Media rows for Cosmos3-Nano LoRA: encoded clips and stills, the prompts that carry them, and training batches.

A row is sent as encoded bytes, never as pixels the client prepared. The sampling sub-job expands each item's
placeholder into the model's media tokens (``prompt_token_ids`` of a /generate result), and the training sub-job
decodes and processes the same bytes with the sampling sub-job's media settings (``media_processing``), so both
sides see the same tokens and the same pixels.
"""

from __future__ import annotations

import io
import os
import tempfile
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from fractions import Fraction
from typing import Any

import torch

# ``mm_token_type_ids`` values: text, image and video tokens.
TEXT_TOKEN_TYPE = 0
TOKEN_TYPES = {"image": 1, "video": 2}
FORMATS = {"image": "png", "video": "mp4"}
BYTES_KEYS = {"image": "image_bytes", "video": "video_bytes"}
ROW_IDS_KEYS = {"image": "image_row_ids", "video": "video_row_ids"}
# The sampler's media engine settings the trainer takes as ``media_processing``.
MEDIA_PROCESSING_KEYS = ("media_io_kwargs", "mm_processor_kwargs", "hf_overrides", "video_pruning_rate")

VIDEO_FPS = 4


def transcode_clip(source: str, *, fps: int = VIDEO_FPS, max_edge: int = 640) -> bytes:
    """``source`` re-encoded as a non-fragmented MP4: H.264 High, yuv420p, ``fps`` frames per second.

    Frames are kept at ``fps`` by their timestamps (the nearest earlier frame fills each slot) and scaled so the
    longer edge is at most ``max_edge`` pixels, both edges even.
    """
    with tempfile.TemporaryDirectory() as folder:
        target = os.path.join(folder, "clip.mp4")
        _encode_clip(source, target, fps, max_edge)
        with open(target, "rb") as encoded:
            return encoded.read()


def _encode_clip(source: str, target: str, fps: int, max_edge: int) -> None:
    import av

    with av.open(source) as src:
        stream = src.streams.video[0]
        width, height = stream.codec_context.width, stream.codec_context.height
        scale = min(1.0, max_edge / max(width, height))
        width, height = max(2, int(width * scale) // 2 * 2), max(2, int(height * scale) // 2 * 2)
        # faststart puts the moov box first and rewrites the file in place, so it needs a real file.
        with av.open(target, mode="w", format="mp4", options={"movflags": "+faststart"}) as dst:
            video = dst.add_stream("libx264", rate=fps)
            video.width, video.height, video.pix_fmt = width, height, "yuv420p"
            video.options = {"profile": "high", "preset": "medium", "crf": "20"}
            video.codec_context.profile = "High"
            written = 0
            for frame in src.decode(stream):
                if frame.time is None:
                    continue
                # Write every slot up to this frame's time with it, so the clip keeps its duration.
                while written / fps <= frame.time:
                    image = frame.reformat(width=width, height=height, format="yuv420p")
                    image.pts, image.time_base = written, Fraction(1, fps)
                    dst.mux(video.encode(image))
                    written += 1
            if written == 0:
                raise ValueError(f"{source} has no video frames")
            dst.mux(video.encode(None))


def still_frame(clip: bytes) -> bytes:
    """The middle frame of an MP4 ``clip``, as PNG bytes."""
    import av

    with av.open(io.BytesIO(clip)) as src:
        frames = [frame.to_image() for frame in src.decode(video=0)]
    if not frames:
        raise ValueError("the clip has no frames")
    out = io.BytesIO()
    frames[len(frames) // 2].save(out, format="PNG")
    return out.getvalue()


@dataclass(frozen=True)
class MediaRow:
    """One training row: a question about one image or video, and its answer."""

    kind: str  # "image" or "video"
    media: bytes
    question: str
    answer: str

    def __post_init__(self) -> None:
        if self.kind not in TOKEN_TYPES:
            raise ValueError(f"kind must be one of {sorted(TOKEN_TYPES)}, got {self.kind!r}")


def as_uint8(data: bytes) -> torch.Tensor:
    """``data`` as the 1-D ``uint8`` tensor the wire carries media bytes in."""
    return torch.frombuffer(bytearray(data), dtype=torch.uint8)


def chunked_prompt(before: Sequence[int], kind: str, media: bytes, after: Sequence[int]) -> dict[str, Any]:
    """A ``{"chunks": [...]}`` prompt: the tokens ``before``, one image or video, then the tokens ``after``."""
    chunks: list[dict[str, Any]] = []
    if before:
        chunks.append({"type": "encoded_text", "tokens": list(before)})
    chunks.append({"type": kind, "data": as_uint8(media), "format": FORMATS[kind]})
    if after:
        chunks.append({"type": "encoded_text", "tokens": list(after)})
    return {"chunks": chunks}


def media_processing(job: Mapping[str, Any]) -> dict[str, Any]:
    """The sampling sub-job's media settings, from a create-job body's ``sub_job_configs``.

    Read from its ``inference_config.vllm_config``, top level or ``extra_engine_kwargs`` (which the engine applies
    last). Empty when the sampling sub-job sets none, so both sides use the processor's defaults. Only
    ``sub_job_configs`` is read, not a job record's ``sub_jobs``: with ``job_id=``, the settings come from the body
    this run built, not from the attached job, so keep them matching the attached job.
    """
    for sub in job.get("sub_job_configs") or ():
        if isinstance(sub, Mapping) and sub.get("job_type") == "sampling":
            vllm_config = (sub.get("inference_config") or {}).get("vllm_config") or {}
            extra = vllm_config.get("extra_engine_kwargs") or {}
            settings = {key: vllm_config[key] for key in MEDIA_PROCESSING_KEYS if key in vllm_config}
            settings.update({key: extra[key] for key in MEDIA_PROCESSING_KEYS if key in extra})
            return settings
    raise ValueError("the job has no sampling sub-job to read media settings from")


def training_batch(
    rows: Sequence[MediaRow],
    prompt_token_ids: Sequence[Sequence[int]],
    answer_token_ids: Sequence[Sequence[int]],
    placeholder_ids: Mapping[str, int],
    pad_token_id: int,
) -> tuple[dict[str, Any], torch.Tensor]:
    """The /fwd-bwd ``kwargs`` for ``rows`` and the loss mask over their tokens.

    Each row is its expanded prompt (the sampler's ``prompt_token_ids``) then its answer; only the answer is
    trained. ``mm_token_type_ids`` types the placeholder tokens of each row's item, and the item travels as
    encoded bytes under ``image_bytes`` or ``video_bytes`` with its row id.
    """
    if not (len(rows) == len(prompt_token_ids) == len(answer_token_ids)) or not rows:
        raise ValueError("training_batch needs one prompt and one answer per row, and at least one row")
    sequences = [list(prompt) + list(answer) for prompt, answer in zip(prompt_token_ids, answer_token_ids)]
    width = max(len(sequence) for sequence in sequences)
    input_ids = torch.full((len(rows), width), pad_token_id, dtype=torch.long)
    attention_mask = torch.zeros((len(rows), width), dtype=torch.long)
    token_types = torch.zeros((len(rows), width), dtype=torch.long)
    loss_mask = torch.zeros((len(rows), width), dtype=torch.float32)
    items: dict[str, list[torch.Tensor]] = {kind: [] for kind in TOKEN_TYPES}
    row_ids: dict[str, list[int]] = {kind: [] for kind in TOKEN_TYPES}
    for index, (row, prompt, sequence) in enumerate(zip(rows, prompt_token_ids, sequences)):
        ids = torch.tensor(sequence, dtype=torch.long)
        input_ids[index, : len(sequence)] = ids
        attention_mask[index, : len(sequence)] = 1
        placeholder = placeholder_ids[row.kind]
        typed = ids == placeholder
        if not bool(typed[: len(prompt)].any()):
            raise ValueError(f"row {index}: its prompt holds no {row.kind} placeholder token ({placeholder})")
        if bool(typed[len(prompt) :].any()):
            raise ValueError(f"row {index}: its answer holds the {row.kind} placeholder token ({placeholder})")
        token_types[index, : len(sequence)] = typed.long() * TOKEN_TYPES[row.kind]
        # loss_mask[i] weights the prediction of token i + 1: the answer's tokens.
        loss_mask[index, len(prompt) - 1 : len(sequence) - 1] = 1.0
        items[row.kind].append(as_uint8(row.media))
        row_ids[row.kind].append(index)
    labels = input_ids.roll(-1, dims=-1).masked_fill(loss_mask <= 0, -100)
    kwargs: dict[str, Any] = {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "labels": labels,
        "mm_token_type_ids": token_types,
        "use_cache": False,
    }
    for kind in TOKEN_TYPES:
        if items[kind]:
            kwargs[BYTES_KEYS[kind]] = items[kind]
            kwargs[ROW_IDS_KEYS[kind]] = torch.tensor(row_ids[kind], dtype=torch.long)
    return kwargs, loss_mask
