"""video_as_frames on a real MP4 against the ids the server side gives for it.

``fixtures/video_frames_clip.mp4`` is a generated clip (40 frames of 120x80 at 10 fps). Its golden file
``fixtures/video_frames_clip.golden.json`` holds what the serving path gives for it at ``num_frames=32``, with the
reduced Inkling 2 tokenizer in ``fixtures/inkling-2-small-tokenizer``: the frames vLLM 0.35.0's video loader picks,
the clip's fps, and the prompt ids as the server lays out a video served as timestamped frames, each frame's marker
expanded to the marker and its pads as the engine does.
"""

from __future__ import annotations

import io
import json
from pathlib import Path

import pytest

from cortex_training import media

pytest.importorskip("cv2")

FIXTURES = Path(__file__).resolve().parent / "fixtures"
CLIP = FIXTURES / "video_frames_clip.mp4"
GOLDEN = json.loads((FIXTURES / "video_frames_clip.golden.json").read_text())


@pytest.fixture(scope="module")
def tokenizer():
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(FIXTURES / "inkling-2-small-tokenizer")


def test_a_real_clips_ids_and_frames_are_the_servers(tokenizer):
    out = media.video_as_frames(CLIP.read_bytes(), tokenizer, num_frames=GOLDEN["num_frames"])

    assert len(out.images) == GOLDEN["frame_count"] == 32
    assert out.input_ids == GOLDEN["input_ids"]


def test_a_real_clips_frames_are_its_own_size():
    from PIL import Image

    out = media.video_as_frames(CLIP.read_bytes(), _Characters(), num_frames=GOLDEN["num_frames"])

    assert {Image.open(io.BytesIO(png)).size for png in out.images} == {(120, 80)}


class _Characters:
    def encode(self, text, add_special_tokens=False):
        return [ord(c) for c in text]
