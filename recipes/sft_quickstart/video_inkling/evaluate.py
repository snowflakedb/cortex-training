"""Exact-match accuracy on the held-out clips, by sampling Inkling 2 with each clip as it is served at sampling time.

Each held-out row's user turn (the clip, then the question) becomes a sampling prompt in one of two layouts:

- ``mode=images`` (the default): the ids the row trains on, up to its answer, with each frame sent as an image chunk
  in its marker's place, so the prompt is the frame layout ``video_as_frames`` gives (timestamp text, then the frame);
- ``mode=video``: the clip itself, encoded as MP4 with OpenCV, in a video chunk where the frames go, for a sampler
  that expands video chunks into frames itself.

The reply is parsed strictly (``clips.parse_answer``): a reply that is not one text answer of the question's form
counts as wrong.

    PYTHONPATH=src:. python -m recipes.sft_quickstart.video_inkling.evaluate job_id=JOB_ID \\
        data=data/heldout.jsonl image_root=data

``main`` returns the metrics (``accuracy``, the exact-match rate, with ``n``, ``by_qtype`` and ``unparsed``) and
writes them, with each row's reply, to ``log_path``/``metrics.json``.
"""

from __future__ import annotations

import json
import logging
from collections import Counter
from collections.abc import Callable
from typing import Any

import chz
from cortex_training.model_input import EncodedTextChunk
from cortex_training.model_input import ImageChunk
from cortex_training.model_input import ModelInput
from cortex_training.model_input import VideoChunk
from recipes import inkling_chat
from recipes.sft_quickstart.inkling_sft.train import INKLING_2_SMALL
from recipes.sft_quickstart.video_inkling import clips
from recipes.sft_quickstart.video_inkling.task import VideoInklingTask
from recipes.sft_quickstart.video_inkling.task import frame_block
from recipes.sft_quickstart.video_inkling.task import row_messages

logger = logging.getLogger(__name__)

MODES = ("images", "video")
GenerateFn = Callable[[list[dict], dict], list[dict]]


def prompt_chunks(
    row: dict, pngs: list[bytes], fps: float, tokenizer: Any, *, mode: str = "images", reasoning_effort: str = "none"
) -> list[dict]:
    """The row's user turn as sampling chunks: its training ids before the answer, the frames as image chunks
    (``mode=images``) or the clip as one MP4 video chunk (``mode=video``)."""
    if mode not in MODES:
        raise ValueError(f"mode must be one of {MODES}, got {mode!r}")
    user = row_messages(row)[:1]
    block = frame_block(pngs, fps, tokenizer)
    ids = inkling_chat.training_ids_with_frames(user, tokenizer, [block], reasoning_effort=reasoning_effort)
    if mode == "video":
        start = next(i for i in range(len(ids)) if ids[i : i + len(block)] == block)
        return [
            {"type": "encoded_text", "tokens": ids[:start]},
            {"type": "video", "data": mp4(pngs, fps), "format": "mp4"},
            {"type": "encoded_text", "tokens": ids[start + len(block) :]},
        ]
    chunks: list[dict] = []
    text: list[int] = []
    position = 0
    frame = 0
    while position < len(ids):
        if ids[position] == inkling_chat.IMAGE_MARKER_ID:
            if text:
                chunks.append({"type": "encoded_text", "tokens": text})
                text = []
            chunks.append({"type": "image", "data": pngs[frame], "format": "png"})
            position += 1 + inkling_chat.tiles(pngs[frame])
            frame += 1
        else:
            text.append(ids[position])
            position += 1
    if frame != len(pngs):
        raise ValueError(f"the prompt placed {frame} of {len(pngs)} frames")
    chunks.append({"type": "encoded_text", "tokens": text})
    return chunks


def mp4(pngs: list[bytes], fps: float) -> bytes:
    """The frames as an MP4 clip at ``fps`` (OpenCV, ``opencv-python-headless``)."""
    import io
    import os
    import tempfile

    import numpy as np
    from PIL import Image

    try:
        import cv2
    except ImportError as error:
        raise ImportError("mode=video encodes the clip with OpenCV: pip install opencv-python-headless") from error
    frames = [np.asarray(Image.open(io.BytesIO(png)).convert("RGB")) for png in pngs]
    height, width = frames[0].shape[:2]
    with tempfile.TemporaryDirectory() as directory:
        path = os.path.join(directory, "clip.mp4")
        writer = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), float(fps), (width, height))
        try:
            for frame in frames:
                writer.write(cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))
        finally:
            writer.release()
        with open(path, "rb") as handle:
            return handle.read()


def reply_text(result: Any, tokenizer: Any) -> str | None:
    """A sampled result's reply text (its ``token_ids``, else its ``text``), for the strict parser.

    The ids are read as an assistant span (``<|message_model|> ... <|content_model_end_sampling|>``, the end token
    added when the sampler stopped on it without returning it): its one text answer, or None for a tool call or several
    text parts. Ids that are not such a span are decoded without special tokens.
    """
    if not isinstance(result, dict):
        result = {"token_ids": result}
    ids = [int(t) for t in (result.get("token_ids") or result.get("tokens") or [])]
    if not ids:
        text = result.get("text")
        return text if isinstance(text, str) else None
    span = ids if ids[-1] == inkling_chat.EOS_ID else ids + [inkling_chat.EOS_ID]
    try:
        message = inkling_chat.parse_assistant(span, tokenizer)
    except ValueError:
        return tokenizer.decode(ids, skip_special_tokens=True)
    if message.get("tool_calls") or not isinstance(message.get("content"), str):
        return None
    return message["content"]


def model_input(chunks: list[dict]) -> ModelInput:
    """The chunks as the sampler's ``ModelInput``; an image chunk states its expanded length (marker and pads)."""
    out = []
    for chunk in chunks:
        if chunk["type"] == "encoded_text":
            out.append(EncodedTextChunk(tokens=tuple(chunk["tokens"])))
        elif chunk["type"] == "image":
            out.append(
                ImageChunk(
                    data=chunk["data"], format=chunk["format"], expected_tokens=1 + inkling_chat.tiles(chunk["data"])
                )
            )
        else:
            out.append(VideoChunk(data=chunk["data"], format=chunk["format"]))
    return ModelInput(chunks=tuple(out))


def make_client(config: str | None, connection: str | None) -> Any:
    """The service client (``recipes.utils.make_client``)."""
    from recipes import utils

    return utils.make_client(config, connection)


def evaluate(
    rows: list[dict],
    generate_fn: GenerateFn,
    tokenizer: Any,
    *,
    sampling_params: dict,
    frames: Callable[[dict], tuple[list[bytes], float]] | None = None,
    mode: str = "images",
    batch_size: int = 16,
    reasoning_effort: str = "none",
) -> dict[str, Any]:
    """Sample each row's answer and score it by exact match; ``generate_fn(prompts, params)`` returns one result
    (``token_ids``, or ``text``) per ``ModelInput`` prompt. ``frames(row)`` gives the row's PNG frames and fps (by
    default the generator's clip)."""
    frames = frames or _generated_frames
    records = []
    for start in range(0, len(rows), batch_size):
        batch = rows[start : start + batch_size]
        prompts = []
        for row in batch:
            pngs, fps = frames(row)
            prompts.append(
                model_input(prompt_chunks(row, pngs, fps, tokenizer, mode=mode, reasoning_effort=reasoning_effort))
            )
        results = generate_fn(prompts, dict(sampling_params))
        if len(results) != len(batch):
            raise RuntimeError(f"asked for {len(batch)} replies, got {len(results)} results")
        for row, result in zip(batch, results):
            text = reply_text(result, tokenizer)
            records.append(
                {
                    "id": row["id"],
                    "qtype": row["qtype"],
                    "answer": row["answer"],
                    "reply": text,
                    "correct": clips.is_correct(text, row["qtype"], row["answer"]),
                }
            )
    by_qtype: dict[str, list[bool]] = {}
    for record in records:
        by_qtype.setdefault(record["qtype"], []).append(record["correct"])
    return {
        "accuracy": sum(record["correct"] for record in records) / len(records) if records else 0.0,
        "n": len(records),
        "by_qtype": {qtype: sum(marks) / len(marks) for qtype, marks in sorted(by_qtype.items())},
        "unparsed": dict(
            Counter(
                record["qtype"] for record in records if clips.parse_answer(record["reply"], record["qtype"]) is None
            )
        ),
        "records": records,
    }


def _generated_frames(row: dict) -> tuple[list[bytes], float]:
    clip = clips.make_clip(*clips.parse_clip_id(row["clip_id"]))
    return [clips.png(frame) for frame in clips.frames(clip)], float(clip.fps)


def heldout_rows() -> list[dict]:
    """The held-out split's rows (its 128 clips)."""
    return clips.split_rows("heldout")


@chz.chz
class Config:
    # The clips CLI's held-out JSONL and the directory its relative frame paths are under; without data, the
    # held-out split's rows and frames are generated in memory.
    data: str | None = None
    image_root: str | None = None
    # Legacy JSON connection file. Omit it to use `connection` or the default profile.
    config: str | None = None
    connection: str | None = None
    # A running job that samples the model to evaluate (with this example's adapter loaded).
    job_id: str | None = None
    # The metrics and each row's reply go to log_path/metrics.json.
    log_path: str = "/tmp/cortex-training-recipes/video-inkling-eval"
    model: str = INKLING_2_SMALL
    # Inkling 2's tokenizer and chat template (model id or directory); None uses `model`.
    tokenizer: str | None = None
    reasoning_effort: str = "none"
    mode: str = "images"
    batch_size: int = 16
    max_tokens: int = 32


def main(config: Config) -> dict[str, Any]:
    if not config.job_id:
        raise SystemExit("job_id= is required: a running job that samples the model to evaluate")
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    from pathlib import Path

    from recipes import utils

    task = VideoInklingTask(
        tokenizer_path=config.tokenizer or config.model, data=config.data, image_root=config.image_root
    )
    rows = task.rows() if config.data is not None else heldout_rows()
    tokenizer = task.tokenizer()
    client = make_client(config.config, config.connection)
    stop = utils.stop_params_for([inkling_chat.EOS_ID])

    def generate_fn(prompts: list[ModelInput], params: dict) -> list[dict]:
        request_id = client.generate(config.job_id, prompts=prompts, sampling_params={**params, **stop})
        polled = client.poll_request(config.job_id, request_id)
        return polled["results"] if isinstance(polled, dict) else list(polled)

    report = evaluate(
        rows,
        generate_fn,
        tokenizer,
        sampling_params={"max_tokens": config.max_tokens, "temperature": 0.0},
        frames=task.frame_pngs if config.data is not None else None,
        mode=config.mode,
        batch_size=config.batch_size,
        reasoning_effort=config.reasoning_effort,
    )
    logger.info(
        "held-out exact match %.3f over %d questions; by qtype %s", report["accuracy"], report["n"], report["by_qtype"]
    )
    out = Path(config.log_path).expanduser()
    out.mkdir(parents=True, exist_ok=True)
    (out / "metrics.json").write_text(json.dumps(report, indent=2))
    return report


if __name__ == "__main__":
    chz.nested_entrypoint(main)
