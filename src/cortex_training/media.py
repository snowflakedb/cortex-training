"""Media helpers for building training data from the same media sampling takes.

``video_as_frames`` turns a video clip into what Inkling 2 (which takes images, not video) sees when sampling is sent
that clip: per frame, its timestamp text then its image tokens, and the frames as PNG images. OpenCV
(``opencv-python-headless``) decodes the clip; it is imported only when a clip is converted.
"""

from __future__ import annotations

import math
import os
import tempfile
from typing import Any, List, NamedTuple

__all__ = ["VideoFrames", "video_as_frames"]

# Inkling 2's image convention: 40x40 tiles; each image is its marker <|content_image|> (200005), then one pad
# (200054) per tile, as Hugging Face's processor gives it and the inference engine expands a sampling prompt's marker.
_INKLING2_TILE_SIZE = 40
_INKLING2_IMAGE_MARKER_ID = 200005
_INKLING2_IMAGE_TOKEN_ID = 200054


class VideoFrames(NamedTuple):
    """A video clip as timestamped frames.

    Attributes:
        input_ids: The clip's tokens: per frame, its timestamp text ``<{t:.1f} seconds>``, the image marker
            ``<|content_image|>`` (200005), then one image pad (200054) per 40x40 tile of the frame.
        images: Each frame encoded as PNG, in order, one per frame; usable as a training batch's image bytes.
    """

    input_ids: List[int]
    images: List[bytes]

    def __getitem__(self, key: Any) -> Any:
        """Index by position, or by field name (``frames["input_ids"]``)."""
        if isinstance(key, str):
            return getattr(self, key)
        return tuple.__getitem__(self, key)


def _frame_indices(total: int, num_frames: int) -> List[int]:
    """The frames vLLM's OpenCV video loader picks: all of a clip shorter than ``num_frames``, else evenly spread."""
    import numpy as np

    if num_frames == -1 or total < num_frames:
        return list(range(total))
    return [int(i) for i in np.linspace(0, total - 1, num_frames, dtype=int)]


def _decode(data: bytes, num_frames: int) -> "tuple[list, list, float]":
    """The picked frames (RGB arrays), their indices and the clip's fps; ``ValueError`` when the clip does not decode."""
    try:
        import cv2
    except ImportError as error:
        raise ImportError(
            "video_as_frames decodes with OpenCV: pip install opencv-python-headless"
        ) from error

    with tempfile.TemporaryDirectory() as directory:
        path = os.path.join(directory, "clip")
        with open(path, "wb") as out:
            out.write(data)
        capture = cv2.VideoCapture(path)
        try:
            if not capture.isOpened():
                raise ValueError("the video does not decode")
            total = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
            fps = float(capture.get(cv2.CAP_PROP_FPS))
            if total <= 0 or not fps > 0:
                raise ValueError("the video has no frames or no frame rate")
            indices = _frame_indices(total, num_frames)
            wanted = set(indices)
            frames = []
            for index in range(max(indices) + 1):
                if not capture.grab():
                    break
                if index in wanted:
                    ok, frame = capture.retrieve()
                    if not ok:
                        break
                    frames.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        finally:
            capture.release()
    if len(frames) != len(indices):
        raise ValueError(f"the video does not decode: {len(frames)} of {len(indices)} frames read")
    return frames, indices, fps


def _png(frame: Any) -> bytes:
    import cv2

    ok, encoded = cv2.imencode(".png", cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))
    if not ok:
        raise ValueError("a frame could not be encoded as PNG")
    return encoded.tobytes()


def video_as_frames(
    data: bytes, tokenizer: Any, *, model_type: str = "inkling2", num_frames: int = 32
) -> VideoFrames:
    """Convert a video clip to timestamped frames, as sampling serves it to Inkling 2.

    The frames are those the inference engine's video loader picks: ``num_frames`` of them spread evenly over the
    clip, or every frame of a clip with fewer. Each frame is its timestamp text ``<{t:.1f} seconds>`` (t = the
    frame's index in the clip / the clip's fps), tokenized with ``tokenizer`` without special tokens, followed by the
    frame as an image: its marker ``<|content_image|>`` (200005), then one image pad (200054) per 40x40 tile of the
    frame. The ids equal those sampling returns for the same clip with the same ``num_frames``.

    Args:
        data: The encoded clip (for example MP4 bytes).
        tokenizer: The model's tokenizer; its ``encode(text, add_special_tokens=False)`` gives token ids.
        model_type: The model the frames are for. Only ``"inkling2"`` takes video as frames.
        num_frames: How many frames to take; -1 takes every frame. Use the engine's ``num_frames`` (32 by default).

    Returns:
        The clip's ``input_ids`` and its frames as PNG ``images``, in order.

    Raises:
        ValueError: The model does not take video as frames, ``num_frames`` is not positive or -1, or the clip
            does not decode.
        ImportError: OpenCV (``opencv-python-headless``, the ``video`` extra) is not installed.
    """
    if model_type != "inkling2":
        raise ValueError(f"model_type {model_type!r} does not take video as frames; only 'inkling2' does")
    if num_frames != -1 and num_frames < 1:
        raise ValueError(f"num_frames must be positive or -1, got {num_frames}")
    frames, indices, fps = _decode(bytes(data), num_frames)
    input_ids: List[int] = []
    images: List[bytes] = []
    for frame, index in zip(frames, indices):
        input_ids.extend(int(t) for t in tokenizer.encode(f"<{index / fps:.1f} seconds>", add_special_tokens=False))
        height, width = frame.shape[:2]
        tiles = math.ceil(height / _INKLING2_TILE_SIZE) * math.ceil(width / _INKLING2_TILE_SIZE)
        input_ids.append(_INKLING2_IMAGE_MARKER_ID)
        input_ids.extend([_INKLING2_IMAGE_TOKEN_ID] * tiles)
        images.append(_png(frame))
    return VideoFrames(input_ids, images)
