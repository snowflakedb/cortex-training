"""Synthetic video QA on Inkling 2 Small, for the shared SFT runner: each clip as the timestamped frames sampling sees.

Inkling 2 takes a video at sampling time as frames (``cortex_training.media.video_as_frames``): per frame its
timestamp text ``<{t:.1f} seconds>`` (t = the frame's index / the clip's fps), then the frame as an image, its marker
``<|content_image|>`` and one pad ``<|unused_200054|>`` per 40x40 tile. A training batch has no video kind for this
model, so a row here carries the frames as images, in that layout:

- the user turn is the clip's video part, then the question; the video renders where an image part would, its role
  token, then the clip's frame block exactly as ``video_as_frames`` lays it out, then ``<|end_message|>``
  (``inkling_chat.training_ids_with_frames``);
- the assistant turn is the answer, supervised from its role token ``<|message_model|>`` through its
  ``<|content_model_end_sampling|>``, next-token aligned;
- the frames' PNG bytes travel as the row's image media, in order.

Rows come from a JSONL file the clips CLI wrote (``clips.py``; frame paths relative to ``image_root`` or absolute),
or, without a file, straight from the generator's train split. A row is refused (``RowRefused``, naming it) when it
encodes past the job's ``max_seq_len`` or has more frames than sampling takes (``num_frames``). The job lets an
Inkling 2 image (here, a frame) cross sequence-parallel windows, so no step is refused for where its frames fall.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from dataclasses import field
from pathlib import Path
from typing import Any

import datasets
from recipes import inkling_chat
from recipes.sft_quickstart.inkling_sft import task as inkling_sft
from recipes.sft_quickstart.inkling_sft.task import RowRefused
from recipes.sft_quickstart.video_inkling import clips
from recipes.utils import RowMedia
from recipes.utils import TrainSequence
from recipes.utils import next_token_loss_mask

__all__ = ["RowRefused", "VideoInklingTask", "frame_block", "row_messages"]

logger = logging.getLogger(__name__)

# Sampling's default frame count (the engine's num_frames): a clip with fewer frames is served whole.
NUM_FRAMES = 32
# A training batch carries at most this many media items; a row is at most num_frames of them, so a step takes at
# most MAX_BATCH_MEDIA // num_frames rows (32 at NUM_FRAMES).
MAX_BATCH_MEDIA = 1024

_ROW_ERRORS = (ValueError, OSError, KeyError, TypeError, AttributeError)


def frame_block(pngs: list[bytes], fps: float, tokenizer: Any) -> list[int]:
    """The ids ``video_as_frames`` gives a clip whose frames are ``pngs`` at ``fps``: per frame, its timestamp text,
    the image marker, then one pad per tile."""
    ids: list[int] = []
    for index, png in enumerate(pngs):
        ids.extend(int(t) for t in tokenizer.encode(f"<{index / fps:.1f} seconds>", add_special_tokens=False))
        ids.append(inkling_chat.IMAGE_MARKER_ID)
        ids.extend([inkling_chat.IMAGE_PAD_ID] * inkling_chat.tiles(png))
    return ids


def row_messages(row: dict) -> list[dict]:
    """The row as a chat: the user turn's video (its frames at its fps), then the question; the answer."""
    return [
        {
            "role": "user",
            "content": [
                {"type": "video", "video": list(row["frames"]), "fps": row["fps"]},
                {"type": "text", "text": row["question"]},
            ],
        },
        {"role": "assistant", "content": row["answer"]},
    ]


@dataclass
class VideoInklingTask:
    # Inkling 2's tokenizer and chat template: a model id or a directory.
    tokenizer_path: str
    # The clips CLI's JSONL file, its frame paths relative to image_root; None generates the train split's rows.
    data: str | None = None
    image_root: str | None = None
    # Clips of the train split to generate when data is None.
    train_clips: int = 4096
    # The template's thinking effort, the same for every row.
    reasoning_effort: str = "none"
    # The job's sequence-parallel size, data-parallel size (n_gpus // sp_size) and micro-batch token budget
    # (mb_spec.max_tokens_per_mb): inkling_sft's step rule packs a step's rows into calls with them.
    sp_size: int = 1
    dp_size: int = 1
    max_tokens_per_mb: int = inkling_sft.DEFAULT_MAX_TOKENS_PER_MB
    num_frames: int = NUM_FRAMES
    name: str = "video-inkling"
    _rows: list[dict] | None = field(default=None, init=False, repr=False)
    _tokenizer: Any = field(default=None, init=False, repr=False)

    def __post_init__(self) -> None:
        if self.sp_size < 1:
            raise ValueError(f"sp_size must be at least 1, got {self.sp_size}")
        if self.dp_size < 1:
            raise ValueError(f"dp_size must be at least 1, got {self.dp_size}")
        if self.data is None and self.train_clips < 1:
            raise ValueError(f"train_clips must be at least 1, got {self.train_clips}")

    def tokenizer(self) -> Any:
        """Inkling 2's tokenizer; the runner pads with its pad id."""
        if self._tokenizer is None:
            from transformers import AutoTokenizer

            self._tokenizer = AutoTokenizer.from_pretrained(self.tokenizer_path)
        return self._tokenizer

    def rows(self) -> list[dict]:
        """The clips CLI's rows from ``data``, else the train split's first ``train_clips`` clips' rows."""
        if self._rows is None:
            self._rows = (
                inkling_sft.load_rows(self.data)
                if self.data is not None
                else clips.split_rows("train", self.train_clips)
            )
        return self._rows

    def load_dataset(self, *, n_train: int) -> datasets.Dataset:
        """Row indices in order, repeated for as many epochs as ``n_train`` rows take."""
        n_rows = len(self.rows())
        return datasets.Dataset.from_dict({"index": [index % n_rows for index in range(n_train)]})

    def frame_pngs(self, row: dict) -> tuple[list[bytes], float]:
        """The row's frames as PNG bytes, in order, and its fps: its files (relative to ``image_root`` or absolute),
        or the generator's clip for generated rows."""
        fps = float(row["fps"])
        if not fps > 0:
            raise ValueError(f"fps must be positive, got {row['fps']!r}")
        paths = row["frames"]
        if not isinstance(paths, list) or not paths or not all(isinstance(path, str) and path for path in paths):
            raise ValueError("frames must be a list of frame paths")
        if self.data is None:
            clip = clips.make_clip(*clips.parse_clip_id(row["clip_id"]))
            return [clips.png(frame) for frame in clips.frames(clip)], fps
        root = Path(self.image_root).expanduser() if self.image_root else None
        return [(Path(p) if root is None or Path(p).is_absolute() else root / p).read_bytes() for p in paths], fps

    def encode(self, index: int, *, max_seq_len: int) -> TrainSequence:
        """Row ``index`` as a sequence, or ``RowRefused`` naming it."""
        row = self.rows()[index]
        try:
            return self._encode(row, max_seq_len=max_seq_len)
        except _ROW_ERRORS as error:
            reason = str(error) if type(error) is ValueError else f"{type(error).__name__}: {error}"
            raise RowRefused(f"{inkling_sft.row_name(row, index)}: {reason}") from None

    def _encode(self, row: dict, *, max_seq_len: int) -> TrainSequence:
        messages = row_messages(row)
        pngs, fps = self.frame_pngs(row)
        if self.num_frames != -1 and len(pngs) > self.num_frames:
            raise ValueError(f"has {len(pngs)} frames, more than sampling takes (num_frames={self.num_frames})")
        tokenizer = self.tokenizer()
        block = frame_block(pngs, fps, tokenizer)
        ids = inkling_chat.training_ids_with_frames(
            messages, tokenizer, [block], reasoning_effort=self.reasoning_effort
        )
        if len(ids) > max_seq_len:
            raise ValueError(f"encodes to {len(ids)} tokens, more than the job's max_seq_len={max_seq_len}")
        spans = inkling_sft.assistant_spans(ids)
        if len(spans) != 1:
            raise ValueError(f"renders {len(spans)} assistant spans, not 1")
        start, end = spans[0]
        token_weights = [0.0] * len(ids)
        token_weights[start:end] = [1.0] * (end - start)
        media = RowMedia(kind="image", token_id=inkling_chat.IMAGE_PAD_ID, items=tuple(pngs))
        return TrainSequence(input_ids=ids, loss_mask=next_token_loss_mask(token_weights), media=media)

    def preflight(self, *, n_train: int, max_seq_len: int, train_batch_size: int) -> None:
        """Before any job: refuse a step of too many frames, then encode every distinct row the first ``n_train`` rows
        use; raise listing the refused rows. No step is refused for a frame across sequence-parallel windows."""
        check_batch(train_batch_size, self.num_frames)
        n_rows = min(n_train, len(self.rows()))
        failures = []
        for index in range(n_rows):
            try:
                self.encode(index, max_seq_len=max_seq_len)
            except RowRefused as error:
                failures.append(str(error))
            if (index + 1) % 1000 == 0:
                logger.info("preflight: %d of %d rows encoded", index + 1, n_rows)
        if failures:
            raise RowRefused(f"{len(failures)} of {n_rows} rows would be refused:\n" + "\n".join(failures[:20]))
        logger.info("preflight: all %d rows encode within max_seq_len=%d", n_rows, max_seq_len)

    def build_sequence(self, row: dict, renderer: Any, *, max_seq_len: int) -> TrainSequence:
        del renderer  # Rendered with the task's own tokenizer (the runner passes None).
        return self.encode(int(row["index"]), max_seq_len=max_seq_len)

    def sample_prompt(self) -> str | None:
        return None


def max_rows_per_step(num_frames: int = NUM_FRAMES) -> int:
    """The rows a step takes when each has up to ``num_frames`` frames (-1: NUM_FRAMES): ``MAX_BATCH_MEDIA`` items."""
    return MAX_BATCH_MEDIA // (NUM_FRAMES if num_frames == -1 else num_frames)


def check_batch(train_batch_size: int, num_frames: int = NUM_FRAMES) -> None:
    """Refuse a step whose rows could carry more media items than a training batch does."""
    frames = NUM_FRAMES if num_frames == -1 else num_frames
    if train_batch_size > max_rows_per_step(frames):
        raise ValueError(
            f"train_batch_size={train_batch_size}: at most {max_rows_per_step(frames)} rows a step at {frames} "
            f"frames a row ({MAX_BATCH_MEDIA} media items a batch)"
        )
