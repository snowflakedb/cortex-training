"""Tests for cortex_training.media.video_as_frames: a clip as Inkling 2's timestamped frames."""

from __future__ import annotations

import sys
import types

import numpy as np
import pytest

from cortex_training import media

IMAGE_MARKER = 200005  # <|content_image|>, before each frame's pads
IMAGE_PAD = 200054


class _Tokenizer:
    """Each character is one token (its code point + 1000)."""

    def __init__(self):
        self.calls = []

    def encode(self, text, add_special_tokens=True):
        self.calls.append((text, add_special_tokens))
        return [1000 + ord(c) for c in text]


def _ts(text):
    return [1000 + ord(c) for c in text]


@pytest.fixture
def fake_cv2(monkeypatch):
    """OpenCV as far as video_as_frames uses it; a clip is looked up by its bytes, frame i filled with i (BGR)."""
    clips = {}
    module = types.ModuleType("cv2")
    module.CAP_PROP_FRAME_COUNT, module.CAP_PROP_FPS = 7, 5
    module.COLOR_BGR2RGB, module.COLOR_RGB2BGR = 4, 5
    module.opened = []

    class VideoCapture:
        def __init__(self, path):
            with open(path, "rb") as f:
                self.clip = clips.get(f.read())
            self.next = 0
            module.opened.append(self)

        def isOpened(self):
            return self.clip is not None

        def get(self, prop):
            frames, fps = self.clip
            return float(len(frames)) if prop == module.CAP_PROP_FRAME_COUNT else fps

        def grab(self):
            if self.next >= len(self.clip[0]):
                return False
            self.next += 1
            return True

        def retrieve(self):
            return True, self.clip[0][self.next - 1]

        def release(self):
            pass

    def imencode(ext, image):
        assert ext == ".png"
        return True, np.frombuffer(b"PNG" + image.tobytes(), dtype=np.uint8)

    module.VideoCapture = VideoCapture
    module.cvtColor = lambda image, code: image[..., ::-1].copy()
    module.imencode = imencode
    monkeypatch.setitem(sys.modules, "cv2", module)
    module.clips = clips
    return module


def _clip(total, height=50, width=85):
    return [np.stack([np.full((height, width), i, np.uint8), np.zeros((height, width), np.uint8),
                      np.full((height, width), 9, np.uint8)], axis=-1) for i in range(total)]


def test_a_clip_is_its_picked_frames_each_after_its_timestamp(fake_cv2):
    fake_cv2.clips[b"clip"] = (_clip(100), 10.0)
    tokenizer = _Tokenizer()

    out = media.video_as_frames(b"clip", tokenizer)

    picked = np.linspace(0, 99, 32, dtype=int).tolist()
    tiles = 2 * 3  # ceil(50 / 40) * ceil(85 / 40)
    expected = []
    for index in picked:
        expected += _ts(f"<{index / 10.0:.1f} seconds>") + [IMAGE_MARKER] + [IMAGE_PAD] * tiles
    assert out.input_ids == expected == out["input_ids"]
    assert len(out.images) == 32 == len(out["images"])
    assert all(add is False for _text, add in tokenizer.calls)
    # Encoded back to BGR for OpenCV's PNG writer, as the clip was: channel 0 carries the frame's index.
    first = np.frombuffer(out.images[1][3:], np.uint8).reshape(50, 85, 3)
    assert int(first[0, 0, 0]) == picked[1] and int(first[0, 0, 2]) == 9
    ids, images = out
    assert ids == out.input_ids and images == out.images


def test_a_short_clip_gives_every_frame(fake_cv2):
    fake_cv2.clips[b"short"] = (_clip(3, 40, 40), 2.0)
    out = media.video_as_frames(b"short", _Tokenizer(), num_frames=8)
    assert out.input_ids == sum((_ts(f"<{i / 2.0:.1f} seconds>") + [IMAGE_MARKER, IMAGE_PAD] for i in range(3)), [])
    assert len(out.images) == 3


def test_num_frames_spreads_over_the_clip(fake_cv2):
    fake_cv2.clips[b"clip"] = (_clip(10, 40, 40), 1.0)
    out = media.video_as_frames(b"clip", _Tokenizer(), num_frames=4)
    # np.linspace(0, 9, 4, dtype=int): frames 0, 3, 6 and 9.
    frame = [IMAGE_MARKER, IMAGE_PAD]
    assert out.input_ids == sum((_ts(f"<{float(i):.1f} seconds>") + frame for i in (0, 3, 6, 9)), [])


def test_each_frame_is_one_image_in_inklings_layout(fake_cv2):
    # Per frame: its timestamp, then <|content_image|> (200005) and its pads, as the engine expands a sampling
    # prompt's marker and as Hugging Face's processor lays out an image: no pad without its marker before it.
    fake_cv2.clips[b"two"] = (_clip(2, 80, 41), 1.0)
    ids = media.video_as_frames(b"two", _Tokenizer()).input_ids
    image = [IMAGE_MARKER] + [IMAGE_PAD] * 4  # ceil(80 / 40) * ceil(41 / 40)
    assert ids == _ts("<0.0 seconds>") + image + _ts("<1.0 seconds>") + image
    assert ids.count(IMAGE_MARKER) == 2
    assert all(ids[i - 1] in (IMAGE_MARKER, IMAGE_PAD) for i, t in enumerate(ids) if t == IMAGE_PAD)


@pytest.mark.parametrize("data", [b"not a video", b""])
def test_a_clip_that_does_not_decode_is_refused(fake_cv2, data):
    with pytest.raises(ValueError, match="does not decode"):
        media.video_as_frames(data, _Tokenizer())


def test_a_clip_with_no_frames_is_refused(fake_cv2):
    fake_cv2.clips[b"empty"] = ([], 30.0)
    with pytest.raises(ValueError, match="no frames"):
        media.video_as_frames(b"empty", _Tokenizer())


def test_only_inkling2_takes_video_as_frames(fake_cv2):
    fake_cv2.clips[b"clip"] = (_clip(2), 1.0)
    with pytest.raises(ValueError, match="qwen"):
        media.video_as_frames(b"clip", _Tokenizer(), model_type="qwen3_vl")
    assert fake_cv2.opened == []


def test_opencv_is_imported_lazily(monkeypatch):
    monkeypatch.setitem(sys.modules, "cv2", None)
    with pytest.raises(ImportError, match="opencv-python-headless"):
        media.video_as_frames(b"clip", _Tokenizer())
