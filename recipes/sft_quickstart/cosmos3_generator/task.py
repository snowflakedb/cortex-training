"""Video and image generation rows for Cosmos3-Nano's generation tower, on the shared SFT runner.

Each row is a caption and the encoded video or image the tower should generate from it (a
``recipes.sft_quickstart.runner.GenerationExample``). By default the rows come from RoboVQA (``recipes.robovqa``):
even pairs are the clip as a video, odd pairs its middle frame as an image, and the caption is the pair's question
followed by its answer's text. ``train_data=`` reads a JSON Lines file of your own rows instead.

Each time a row is trained on, it draws as NVIDIA's Cosmos3-Nano vision SFT does: a video row is text-to-video (no
conditioning frame) with probability 0.7, image-to-video (the first latent frame given) with 0.2 and video-to-video
(the first two) with 0.1; image rows are text-to-image; and the caption is dropped (emptied) with probability 0.1.
Every caption, a dropped one too, is sent as a Qwen chat user turn followed by the assistant's generation prompt,
with no system turn: ``<|im_start|>user\n{caption}<|im_end|>\n<|im_start|>assistant\n``.
The draws are seeded by the run's seed, the step and the row's position in it, so a run repeats exactly. A draw
that a short clip cannot hold (it needs at least one latent frame after the conditioning ones) is lowered to the
most the clip holds.
"""

from __future__ import annotations

import json
import logging
import random
from functools import cached_property
from pathlib import Path

from recipes import robovqa
from recipes.sft_quickstart.runner import GenerationExample
from recipes.sft_quickstart.runner import flow_matching_processing
from recipes.utils import MediaTokens
from recipes.utils import load_media_tokens

logger = logging.getLogger(__name__)

# NVIDIA's draw of a video row's conditioning latent frames (vision_sft_nano conditioning_config): 0 (text-to-video)
# 0.7, 1 (image-to-video) 0.2, 2 (video-to-video) 0.1.
CONDITIONING_WEIGHTS = {0: 0.7, 1: 0.2, 2: 0.1}
# NVIDIA's caption dropout (cfg_dropout_rate, with cfg_dropout_keep_metadata off: the whole caption is emptied).
CAPTION_DROPOUT_RATE = 0.1
# The VAE's temporal compression (latent frames = 1 + (frames - 1) // 4) and NVIDIA's frame-rate cap (max_30fps).
TEMPORAL_COMPRESSION = 4
MAX_FPS = 30.0
# The training resolutions the generation tower takes (its noise schedule has a shift for each).
RESOLUTIONS = ("256", "480", "720")
# NVIDIA's per-caption token cap.
MAX_CAPTION_TOKENS = 2048
# A caption's framing: the Qwen chat template's user turn and the generation prompt, no system turn. A dropped
# caption is the framing around an empty caption, so no row has zero caption tokens.
CAPTION_PREFIX = "<|im_start|>user\n"
CAPTION_SUFFIX = "<|im_end|>\n<|im_start|>assistant\n"
# RoboVQA rows by default, when num_rows is not set.
DEFAULT_ROBOVQA_ROWS = 16


def sample_rng(seed: int, step: int, position: int) -> random.Random:
    """The generator of one row's draws at ``step`` and ``position`` in it, the same on every run with ``seed``."""
    return random.Random(f"cosmos3-generator:{seed}:{step}:{position}")


def draw_num_cond_frames(rng: random.Random) -> int:
    """A video row's conditioning latent frames, drawn with ``CONDITIONING_WEIGHTS``."""
    values = list(CONDITIONING_WEIGHTS)
    return rng.choices(values, weights=[CONDITIONING_WEIGHTS[v] for v in values])[0]


def framed_caption(tokens: MediaTokens, caption: str) -> list[int]:
    """``caption``'s ids (at most ``MAX_CAPTION_TOKENS``) in its chat framing; an empty caption is the framing alone."""
    body = list(tokens.encode(caption))[:MAX_CAPTION_TOKENS] if caption else []
    return list(tokens.encode(CAPTION_PREFIX)) + body + list(tokens.encode(CAPTION_SUFFIX))


def sampled_fps(fps: float) -> float:
    """The rate a clip's frames are taken at: its own, at most 30 frames per second."""
    return min(fps, MAX_FPS)


def latent_frames(frames: int, fps: float) -> int:
    """The latent frames of a clip of ``frames`` frames at ``fps``, taken at no more than 30 frames per second."""
    if fps > MAX_FPS:
        frames = max(1, int(frames * MAX_FPS / fps))
    return 1 + (max(frames, 1) - 1) // TEMPORAL_COMPRESSION


def held_cond_frames(drawn: int, latent: int) -> int:
    """``drawn`` lowered to what a clip of ``latent`` latent frames holds: at least one frame must stay noisy."""
    return max(0, min(drawn, latent - 1))


def video_info(media: bytes) -> tuple[int, float]:
    """An encoded video's frame count and frame rate; a video with no frame rate is refused."""
    import io

    import av

    with av.open(io.BytesIO(media)) as container:
        stream = container.streams.video[0]
        fps = float(stream.average_rate or stream.guessed_rate or 0)
        frames = stream.frames or sum(1 for _ in container.decode(stream))
    if not fps > 0:
        raise ValueError("a video row needs a frame rate in its file; this one has none")
    return int(frames), fps


def robovqa_caption(pair: robovqa.QAPair) -> str:
    """A stand-in caption for a RoboVQA clip: its question, then its answer's text."""
    return f"{pair.question} {pair.options[pair.answer]}"


def read_rows(path: str) -> list[tuple[str, Path, str]]:
    """``(kind, media path, caption)`` rows from a JSON Lines file of ``{"video": path, "caption": text}`` or
    ``{"image": path, "caption": text}`` objects; relative media paths are taken from the file's folder. The media
    files are read when their rows are trained on."""
    folder = Path(path).resolve().parent
    rows = []
    for number, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        record = json.loads(line)
        kinds = [kind for kind in ("video", "image") if kind in record]
        caption = record.get("caption") if isinstance(record, dict) else None
        if len(kinds) != 1 or not isinstance(caption, str) or not caption.strip():
            raise ValueError(f"{path}:{number}: a row has one of video or image, and a non-empty caption")
        media = Path(record[kinds[0]])
        rows.append((kinds[0], media if media.is_absolute() else folder / media, caption))
    if not rows:
        raise ValueError(f"{path} holds no rows")
    return rows


class Cosmos3GenerationTask:
    name = "Cosmos3-Nano video and image generation"
    # The job comes from the catalog's generator files (<hardware>-training-generator-<lora|full>.json).
    catalog_variant = "generator"

    def __init__(
        self,
        model: str,
        *,
        num_rows: int | None,
        cache_dir: str,
        train_data: str | None = None,
        resolution: str = "256",
        seed: int = 0,
    ) -> None:
        if num_rows is not None and num_rows < 1:
            raise ValueError("num_rows must be at least 1")
        if resolution not in RESOLUTIONS:
            raise ValueError(f"resolution must be one of {RESOLUTIONS}, got {resolution!r}")
        self.model = model
        self.num_rows = num_rows
        self.cache_dir = cache_dir
        self.train_data = train_data
        self.resolution = resolution
        self.seed = seed
        self._video_info: dict[int, tuple[int, float]] = {}

    @cached_property
    def tokens(self) -> MediaTokens:
        return load_media_tokens(self.model)

    @property
    def pad_token_id(self) -> int:
        # Loaded with the tokenizer, on the first step.
        return self.tokens.pad_token_id

    @cached_property
    def rows(self) -> list[tuple[str, bytes | Path, str]]:
        """``(kind, encoded media or its file, caption)`` rows: every row of ``train_data``, or the first
        ``num_rows`` RoboVQA pairs (16 when unset); a set ``num_rows`` takes that many from the start."""
        if self.train_data is not None:
            rows = read_rows(self.train_data)
            wanted = self.num_rows if self.num_rows is not None else len(rows)
        else:
            wanted = self.num_rows if self.num_rows is not None else DEFAULT_ROBOVQA_ROWS
            qa_path, clips_dir = robovqa.download(self.cache_dir)
            pairs = robovqa.qa_pairs(qa_path)[:wanted]
            rows = []
            for index, pair in enumerate(pairs):
                kind = robovqa.row_kind(index)
                rows.append((kind, robovqa.encoded_item(clips_dir, pair, kind), robovqa_caption(pair)))
        if len(rows) < wanted:
            raise ValueError(f"the data has {len(rows)} rows, fewer than {wanted}")
        rows = rows[:wanted]
        logger.info(
            "Rows: %d video and %d image",
            sum(kind == "video" for kind, _, _ in rows),
            sum(kind == "image" for kind, _, _ in rows),
        )
        return rows

    def load_dataset(self, *, n_train: int) -> list[dict[str, int]]:
        """``n_train`` row indexes, cycling through the rows in order (read before the job starts)."""
        return [{"index": step % len(self.rows)} for step in range(n_train)]

    def generation_example(self, row, *, step: int, position: int) -> GenerationExample:
        """Row ``row["index"]`` at ``position`` in ``step``, with that use's conditioning and caption draws."""
        index = row["index"]
        kind, media, caption = self.rows[index]
        if isinstance(media, Path):
            media = media.read_bytes()
        rng = sample_rng(self.seed, step, position)
        drawn = draw_num_cond_frames(rng) if kind == "video" else 0
        dropped = rng.random() < CAPTION_DROPOUT_RATE
        cond, fps = 0, None
        if kind == "video":
            if index not in self._video_info:
                self._video_info[index] = video_info(media)
            frames, fps = self._video_info[index]
            cond = held_cond_frames(drawn, latent_frames(frames, fps))
            fps = sampled_fps(fps)
        return GenerationExample(
            caption_ids=framed_caption(self.tokens, "" if dropped else caption),
            kind=kind,
            media=media,
            num_cond_frames=cond,
            fps=fps,
        )

    def generation_loss(self) -> dict:
        # The Cosmos3-Nano SFT recipe's reduction (unit loss and image scales, mean over all latent elements), at the
        # run's training resolution.
        return flow_matching_processing(resolution=self.resolution)
