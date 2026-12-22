"""Chat SFT rows with images on Inkling 2 Small, for the shared SFT runner.

The rows are JSONL chats: ``messages`` (system, user, assistant and tool turns; a user or tool turn's content may be a
list of ``{"type": "text"}`` and ``{"type": "image", "image": <path>}`` parts), optional ``tools``, an optional
``images`` list (the image parts' own paths, in order) and an optional ``meta``. Each row renders with Inkling 2's
chat template (``recipes/inkling_chat.py``):

- each image is the marker ``<|content_image|>`` then ``ceil(H/40) * ceil(W/40)`` pads ``<|unused_200054|>`` (H, W
  the image's own size), and its file's bytes travel in the batch, in order of appearance, for the training job to
  preprocess;
- an assistant turn is supervised from its role token ``<|message_model|>`` through its
  ``<|content_model_end_sampling|>``; ``meta.supervise_turns`` (0-based assistant turns) picks the turns, every turn
  otherwise, and ``meta.loss_weight`` (1.0 otherwise) weights them.

A row is refused (``RowRefused``, naming it by its ``id`` or ``row <i>``) when it puts an image in an assistant
message, lists ``images`` that are not its image parts' own paths, or encodes past the job's ``max_seq_len``: no row
is truncated or substituted. The job lets an Inkling 2 image cross sequence-parallel windows, so no step is refused
for where its images fall.
"""

from __future__ import annotations

import io
import json
import logging
from dataclasses import dataclass
from dataclasses import field
from pathlib import Path
from typing import Any

import datasets
from jinja2 import TemplateError
from recipes import inkling_chat
from recipes.utils import RowMedia
from recipes.utils import TrainSequence
from recipes.utils import next_token_loss_mask

logger = logging.getLogger(__name__)

# The job's micro-batch token budget when its training config has no ``mb_spec.max_tokens_per_mb``.
DEFAULT_MAX_TOKENS_PER_MB = 10240

# Image files whose bytes go to the job as they are (when RGB); any other image goes as a PNG of its RGB pixels.
ENCODED_IMAGE_FORMATS = ("PNG", "JPEG")

# What a malformed row raises while it is rendered: bad values, unreadable images, missing keys (no messages), wrong
# types (an image part without a path) and template errors (an unknown role, tool arguments that are not an object).
_ROW_ERRORS = (ValueError, OSError, KeyError, TypeError, AttributeError, TemplateError)


class RowRefused(ValueError):
    """A row the training job would refuse; the message starts with the row's name."""


def load_rows(path: str | Path) -> list[dict]:
    """The JSONL file's rows, one per non-blank line."""
    rows = []
    with Path(path).expanduser().open() as handle:
        for line in handle:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def row_name(row: dict, index: int) -> str:
    """The row's ``id``, or ``row <index>`` (0-based) when it has none."""
    row_id = row.get("id") if isinstance(row, dict) else None
    return str(row_id) if row_id not in (None, "") else f"row {index}"


def image_bytes(path: Path) -> bytes:
    """``path``'s bytes when they are an RGB PNG or JPEG, else a PNG of the image's RGB pixels."""
    from PIL import Image

    data = path.read_bytes()
    with Image.open(io.BytesIO(data)) as image:
        if image.format in ENCODED_IMAGE_FORMATS and image.mode == "RGB":
            return data
        buffer = io.BytesIO()
        image.convert("RGB").save(buffer, format="PNG")
    return buffer.getvalue()


def _image_parts(messages: list[dict]) -> list[dict]:
    return [
        part
        for message in messages
        if isinstance(message.get("content"), list)
        for part in message["content"]
        if inkling_chat.is_image_part(part)
    ]


def assistant_spans(ids: list[int]) -> list[tuple[int, int]]:
    """``[start, end)`` of each assistant turn: its first ``<|message_model|>`` through its ``<|content_model_end_sampling|>``."""
    spans = []
    position = 0
    while position < len(ids):
        if ids[position] == inkling_chat.MESSAGE_MODEL_ID:
            try:
                end = ids.index(inkling_chat.EOS_ID, position)
            except ValueError:
                raise ValueError("an assistant turn has no <|content_model_end_sampling|>") from None
            spans.append((position, end + 1))
            position = end + 1
        else:
            position += 1
    return spans


def supervised_spans(spans: list[tuple[int, int]], meta: dict) -> list[tuple[int, int]]:
    """The turns ``meta.supervise_turns`` names (0-based), else every turn."""
    if meta.get("supervise_turns") is not None:
        want = sorted({int(turn) for turn in meta["supervise_turns"]})
        if not want or want[0] < 0 or want[-1] >= len(spans):
            raise ValueError(f"supervise_turns {want} vs {len(spans)} assistant turns")
        return [spans[turn] for turn in want]
    return spans


def row_weight(meta: dict) -> float:
    """``meta.loss_weight`` if set, else 1.0."""
    if meta.get("loss_weight") is not None:
        return float(meta["loss_weight"])
    return 1.0


def image_runs(ids: list[int]) -> list[tuple[int, int]]:
    """``[start, end)`` of each image's pads."""
    runs = []
    position = 0
    while position < len(ids):
        if ids[position] == inkling_chat.IMAGE_PAD_ID and position > 0 and ids[position - 1] == inkling_chat.IMAGE_MARKER_ID:
            end = position
            while end < len(ids) and ids[end] == inkling_chat.IMAGE_PAD_ID:
                end += 1
            runs.append((position, end))
            position = end
        else:
            position += 1
    return runs


@dataclass
class InklingSFTTask:
    data: str
    # Image paths in the rows are relative to this directory; None reads them as given.
    image_root: str | None
    # Inkling 2's tokenizer and chat template: a model id or a directory.
    tokenizer_path: str
    # The template's thinking effort, the same for every row.
    reasoning_effort: str = "none"
    # The job's sequence-parallel size, data-parallel size (n_gpus // sp_size) and micro-batch token budget
    # (``mb_spec.max_tokens_per_mb``). preflight refuses a step of fewer rows than dp_size; the job lets Inkling 2
    # images cross sequence-parallel windows, so none of them refuses a step for where its images fall.
    sp_size: int = 1
    dp_size: int = 1
    max_tokens_per_mb: int = DEFAULT_MAX_TOKENS_PER_MB
    name: str = "inkling-sft"
    _rows: list[dict] | None = field(default=None, init=False, repr=False)
    _tokenizer: Any = field(default=None, init=False, repr=False)

    def __post_init__(self) -> None:
        if self.sp_size < 1:
            raise ValueError(f"sp_size must be at least 1, got {self.sp_size}")
        if self.dp_size < 1:
            raise ValueError(f"dp_size must be at least 1, got {self.dp_size}")
        if self.max_tokens_per_mb < 1:
            raise ValueError(f"max_tokens_per_mb must be at least 1, got {self.max_tokens_per_mb}")

    def tokenizer(self) -> Any:
        """Inkling 2's tokenizer; the runner pads with its pad id."""
        if self._tokenizer is None:
            from transformers import AutoTokenizer

            self._tokenizer = AutoTokenizer.from_pretrained(self.tokenizer_path)
        return self._tokenizer

    def rows(self) -> list[dict]:
        if self._rows is None:
            self._rows = load_rows(self.data)
        return self._rows

    def load_dataset(self, *, n_train: int) -> datasets.Dataset:
        """Row indices in file order, repeated for as many epochs as ``n_train`` rows take."""
        n_rows = len(self.rows())
        return datasets.Dataset.from_dict({"index": [index % n_rows for index in range(n_train)]})

    def image_paths(self, row: dict) -> list[Path]:
        """The row's image files in order of appearance: ``images``, else the image parts' own paths."""
        own = [part.get("image") for part in _image_parts(row["messages"])]
        paths = row.get("images")
        if paths is None:
            paths = own
        elif isinstance(paths, list) and len(paths) == len(own):
            for image, (listed, path) in enumerate(zip(paths, own)):
                if isinstance(path, str) and path and listed != path:
                    raise ValueError(f"images[{image}] is {listed!r} but image part {image} is {path!r}")
        root = Path(self.image_root).expanduser() if self.image_root else None
        out = []
        for image, path in enumerate(paths):
            if not isinstance(path, str) or not path:
                raise ValueError(f"image {image} has no file path")
            path = Path(path)
            out.append(path if root is None or path.is_absolute() else root / path)
        return out

    def encode(self, index: int, *, max_seq_len: int) -> TrainSequence:
        """Row ``index`` as a sequence, or ``RowRefused`` naming it."""
        row = self.rows()[index]
        name = row_name(row, index)
        # Outside the row's error handling: a tokenizer that does not load fails with its own error, not as a row.
        tokenizer = self.tokenizer()
        try:
            return self._encode(row, tokenizer, max_seq_len=max_seq_len)
        except _ROW_ERRORS as error:
            reason = str(error) if type(error) is ValueError else f"{type(error).__name__}: {error}"
            raise RowRefused(f"{name}: {reason}") from None

    def _encode(self, row: dict, tokenizer: Any, *, max_seq_len: int) -> TrainSequence:
        from PIL import Image

        messages = row["messages"]
        parts = _image_parts(messages)
        paths = self.image_paths(row)
        if len(paths) != len(parts):
            raise ValueError(f"lists {len(paths)} images but its messages have {len(parts)} image parts")
        tiles = []
        for path in paths:
            with Image.open(path) as image:
                width, height = image.size
            tiles.append(inkling_chat.tile_count(width, height))
        ids = inkling_chat.training_ids_with_tiles(
            messages,
            tokenizer,
            tiles,
            tools=row.get("tools") or None,
            reasoning_effort=self.reasoning_effort,
        )
        if len(ids) > max_seq_len:
            raise ValueError(f"encodes to {len(ids)} tokens, more than the job's max_seq_len={max_seq_len}")
        n_assistant = sum(1 for message in messages if message.get("role") == "assistant")
        spans = assistant_spans(ids)
        if len(spans) != n_assistant:
            raise ValueError(f"renders {len(spans)} assistant spans for {n_assistant} assistant messages")
        meta = row.get("meta") or {}
        weight = row_weight(meta)
        token_weights = [0.0] * len(ids)
        for start, end in supervised_spans(spans, meta):
            token_weights[start:end] = [weight] * (end - start)
        loss_mask = next_token_loss_mask(token_weights)
        if not any(loss_mask):
            raise ValueError("has no supervised next-token targets")
        media = None
        if paths:
            media = RowMedia(
                kind="image",
                token_id=inkling_chat.IMAGE_PAD_ID,
                items=tuple(image_bytes(path) for path in paths),
            )
        return TrainSequence(input_ids=ids, loss_mask=loss_mask, media=media)

    def preflight(self, *, n_train: int, max_seq_len: int, train_batch_size: int = 1) -> None:
        """Before any job: encode every distinct row the first ``n_train`` rows use; raise listing the refused rows.

        No step is refused for an image across sequence-parallel windows: the job lets Inkling 2 images cross them.
        """
        if train_batch_size < self.dp_size:
            raise ValueError(
                f"train_batch_size={train_batch_size} is less than the job's data-parallel size n_gpus // sp_size = "
                f"{self.dp_size}: the job refuses every step; set train_batch_size to at least {self.dp_size}"
            )
        n_rows = min(n_train, len(self.rows()))
        # Load the tokenizer once, before the rows: one that does not load fails here with its own error.
        self.tokenizer()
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
