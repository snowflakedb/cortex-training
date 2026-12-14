"""Video and image generation rows for Cosmos3-Nano's generation tower, on the shared SFT runner.

Each row is a caption and the encoded video or image the tower should generate from it (a
``recipes.sft_quickstart.runner.GenerationExample``). By default the rows come from RoboVQA (``recipes.robovqa``):
even pairs are the clip as a video, odd pairs its middle frame as an image, and the caption is the pair's question
followed by its answer's text. ``train_data=`` reads a JSON Lines file of your own rows instead.

Each time a row is trained on, it draws as NVIDIA's Cosmos3-Nano vision SFT does: a video row is text-to-video (no
conditioning frame) with probability 0.7, image-to-video (the first latent frame given) with 0.2 and video-to-video
(the first two) with 0.1; image rows are text-to-image; and the caption is dropped (emptied) with probability 0.1.
Every caption, a dropped one too, is sent as a Qwen chat user turn followed by the assistant's generation prompt,
with no system turn: ``<|im_start|>user\n{caption}<|im_end|>\n<|im_start|>assistant\n``
(``recipes.utils.framed_generation_caption``, which the RL generation recipe uses too).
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
from recipes.utils import framed_generation_caption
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
# The server's limits on a generation batch's target media (its target decoder; REST reference, section 10.7): an
# item of at most 256 MiB, and a video of at most 253 frames (it stops decoding past 253 and refuses the clip). The
# recipe checks both, and that each media file exists, before the job is created.
MAX_ITEM_BYTES = 256 << 20
MAX_VIDEO_FRAMES = 253
# RoboVQA rows by default, when num_rows is not set.
DEFAULT_ROBOVQA_ROWS = 16


def sample_rng(seed: int, step: int, position: int) -> random.Random:
    """The generator of one row's draws at ``step`` and ``position`` in it, the same on every run with ``seed``."""
    return random.Random(f"cosmos3-generator:{seed}:{step}:{position}")


def draw_num_cond_frames(rng: random.Random) -> int:
    """A video row's conditioning latent frames, drawn with ``CONDITIONING_WEIGHTS``."""
    values = list(CONDITIONING_WEIGHTS)
    return rng.choices(values, weights=[CONDITIONING_WEIGHTS[v] for v in values])[0]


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


def video_info(media: bytes | Path) -> tuple[int, float]:
    """An encoded video's (its bytes, or its file's) frame count and frame rate; a video with no frame rate is refused.

    The count is the container header's (an MP4's sample table), or the decoded frames when the header has none."""
    import io

    import av

    with av.open(str(media) if isinstance(media, Path) else io.BytesIO(media)) as container:
        stream = container.streams.video[0]
        fps = float(stream.average_rate or stream.guessed_rate or 0)
        frames = stream.frames or sum(1 for _ in container.decode(stream))
    if not fps > 0:
        raise ValueError("a video row needs a frame rate in its file; this one has none")
    return int(frames), fps


def robovqa_caption(pair: robovqa.QAPair) -> str:
    """A stand-in caption for a RoboVQA clip: its question, then its answer's text."""
    return f"{pair.question} {pair.options[pair.answer]}"


def check_item_size(size: int, where: str) -> None:
    """Refuse a target item over the server's ``MAX_ITEM_BYTES``."""
    if size > MAX_ITEM_BYTES:
        raise ValueError(f"{where}: the file is {size} bytes, over the server's {MAX_ITEM_BYTES}-byte (256 MiB) limit")


def read_rows(path: str) -> list[tuple[str, Path, str]]:
    """``(kind, media path, caption)`` rows from a JSON Lines file of ``{"video": path, "caption": text}`` or
    ``{"image": path, "caption": text}`` objects; relative media paths are taken from the file's folder. Each media
    file must exist and hold at most 256 MiB; its bytes are read when its row is trained on."""
    folder = Path(path).resolve().parent
    rows = []
    for number, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        try:
            record = json.loads(line)
        except json.JSONDecodeError as error:
            raise ValueError(f"{path}:{number}: not valid JSON ({error.msg})") from error
        if not isinstance(record, dict):
            raise ValueError(f"{path}:{number}: a row is a JSON object, got {type(record).__name__}")
        kinds = [kind for kind in ("video", "image") if kind in record]
        caption = record.get("caption")
        if len(kinds) != 1 or not isinstance(caption, str) or not caption.strip():
            raise ValueError(f"{path}:{number}: a row has one of video or image, and a non-empty caption")
        if not isinstance(record[kinds[0]], str) or not record[kinds[0]]:
            raise ValueError(f"{path}:{number}: the {kinds[0]} is a file path")
        media = Path(record[kinds[0]])
        media = media if media.is_absolute() else folder / media
        if not media.is_file():
            raise ValueError(f"{path}:{number}: no such {kinds[0]} file: {media}")
        check_item_size(media.stat().st_size, f"{path}:{number}: {media}")
        rows.append((kinds[0], media, caption))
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
        # Loaded with the tokenizer, in load_dataset.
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
        """``n_train`` row indexes, cycling through the rows in order.

        Runs before the job is created, so a run that cannot train fails here: it loads the tokenizer, and checks
        every row's media against the server's limits (each item at most 256 MiB, each video at most 253 frames,
        read from its container header, with a frame rate). A row's media bytes are read when its step runs."""
        self.tokens  # noqa: B018 - load the tokenizer now, not on the first step
        for index, (kind, media, _) in enumerate(self.rows):
            where = f"row {index}" + (f" ({media})" if isinstance(media, Path) else "")
            if isinstance(media, bytes):
                check_item_size(len(media), where)
            if kind == "video" and index not in self._video_info:
                try:
                    frames, fps = self._video_info[index] = video_info(media)
                except ValueError as error:  # no frame rate
                    raise ValueError(f"{where}: {error}") from None
                if frames > MAX_VIDEO_FRAMES:
                    raise ValueError(
                        f"{where}: the video has {frames} frames, over the server's {MAX_VIDEO_FRAMES}-frame limit; "
                        "send it sampled to at most that many"
                    )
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
            caption_ids=framed_generation_caption(self.tokens.encode, "" if dropped else caption),
            kind=kind,
            media=media,
            num_cond_frames=cond,
            fps=fps,
        )

    def generation_loss(self) -> dict:
        # The Cosmos3-Nano SFT recipe's reduction (unit loss and image scales, mean over all latent elements), at the
        # run's training resolution.
        return flow_matching_processing(resolution=self.resolution)
