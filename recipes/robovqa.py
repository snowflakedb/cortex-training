"""RoboVQA questions from NVIDIA's Cosmos-Reason1 RL dataset, as image and video rows.

Dataset: ``nvidia/Cosmos-Reason1-RL-Dataset`` on Hugging Face, ``robovqa/`` training split (the multiple-choice
pairs in ``robovqa_rl_qa_pairs.json`` and their clips in ``clips.tar.gz``), CC-BY-4.0. It is downloaded at
``HF_REVISION``, and the commit read is logged. Pair ``i`` becomes a video row (its clip, re-encoded at 4 fps) for
even ``i`` and an image row (the clip's middle frame) for odd ``i``, so a run trains on both.

The Cosmos3-Nano SFT example (``sft_quickstart/cosmos3``) trains on these rows, and the media GRPO example's
``prepare_data.py`` writes them as its question file.
"""

from __future__ import annotations

import io
import json
import logging
import os
import tarfile
import tempfile
from collections.abc import Mapping
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path

logger = logging.getLogger(__name__)

HF_DATASET = "nvidia/Cosmos-Reason1-RL-Dataset"
# The dataset revision the rows are read at (a commit of the dataset repository).
HF_REVISION = "50955340d6372092b55ecdcb6785bfadee499fd4"
QA_FILE = "robovqa/robovqa_rl_qa_pairs.json"
CLIPS_FILE = "robovqa/clips.tar.gz"

VIDEO_FPS = 4


@dataclass(frozen=True)
class QAPair:
    """One multiple-choice question about one clip: its options by letter and the answer's letter."""

    question: str
    options: Mapping[str, str]
    answer: str
    clip: str


def download(cache_dir: str) -> tuple[Path, Path]:
    """The QA file and the extracted clips folder, downloaded once into ``cache_dir``."""
    from huggingface_hub import hf_hub_download

    def fetch(filename: str) -> Path:
        return Path(
            hf_hub_download(HF_DATASET, filename, repo_type="dataset", revision=HF_REVISION, cache_dir=cache_dir)
        )

    qa_path, archive = fetch(QA_FILE), fetch(CLIPS_FILE)
    # hf_hub_download keeps each file under snapshots/<commit sha>/: the commit the rows were read at.
    commit = qa_path.parent.parent.name if qa_path.parent.name == "robovqa" else HF_REVISION
    logger.info("Read %s at revision %s (commit %s), CC-BY-4.0", HF_DATASET, HF_REVISION, commit)
    clips_dir = Path(cache_dir) / f"robovqa-clips-{commit}"
    if not (clips_dir / ".done").is_file():
        clips_dir.mkdir(parents=True, exist_ok=True)
        extract_archive(archive, clips_dir)
        (clips_dir / ".done").touch()
    return qa_path, clips_dir


# tarfile's extraction filters came in Python 3.11.4; earlier 3.11 releases take no ``filter`` argument.
TAR_HAS_FILTERS = hasattr(tarfile, "data_filter")


def extract_archive(archive: Path, target: Path) -> None:
    """Extract ``archive`` into ``target``, refusing any member that would land outside it."""
    with tarfile.open(archive) as tar:
        if TAR_HAS_FILTERS:
            tar.extractall(target, filter="data")
            return
        root = Path(target).resolve()
        for member in tar.getmembers():
            path = (root / member.name).resolve()
            if not (member.isfile() or member.isdir()) or not path.is_relative_to(root):
                raise ValueError(f"{archive} member {member.name!r} is not a file or folder inside {target}")
        tar.extractall(target)


def qa_pairs(qa_path: Path) -> list[QAPair]:
    """The dataset's multiple-choice pairs, in file order.

    The file at ``HF_REVISION`` is a list of ``{"video": "clips/<id>.mp4", "qa_pairs": {"question": ...,
    "index2ans": {"A": ..., ...}, "answer": "A"}}``, one pair a clip. Any other shape is refused.
    """
    raw = json.loads(qa_path.read_text())
    if not isinstance(raw, list):
        raise ValueError(f"{qa_path} holds a {type(raw).__name__}, not the list of QA pairs read at {HF_REVISION}")
    pairs = []
    for index, entry in enumerate(raw):
        qa = entry.get("qa_pairs") if isinstance(entry, Mapping) else None
        clip = entry.get("video") if isinstance(entry, Mapping) else None
        choices = qa.get("index2ans") if isinstance(qa, Mapping) else None
        question = qa.get("question") if isinstance(qa, Mapping) else None
        answer = qa.get("answer") if isinstance(qa, Mapping) else None
        if not (
            isinstance(clip, str)
            and clip
            and isinstance(question, str)
            and question.strip()
            and isinstance(choices, Mapping)
            and choices
            and all(isinstance(text, str) for text in choices.values())
            and isinstance(answer, str)
            and answer in choices
        ):
            raise ValueError(
                f"QA pair {index} of {qa_path} is not the shape read at {HF_REVISION}: "
                '{"video": str, "qa_pairs": {"question": str, "index2ans": {letter: str}, "answer": letter}}'
            )
        pairs.append(QAPair(question=question.strip(), options=dict(choices), answer=answer, clip=clip))
    return pairs


def find_clip(clips_dir: Path, clip: str) -> Path:
    """The extracted file for a pair's ``clip`` (a path or a bare id)."""
    name = Path(clip).name
    candidates = [name] if name.endswith(".mp4") else [f"{name}.mp4", name]
    for candidate in candidates:
        found = sorted(clips_dir.rglob(candidate))
        if found:
            return found[0]
    raise FileNotFoundError(f"no clip {clip!r} under {clips_dir}")


def row_kind(index: int) -> str:
    """Pair ``index``'s row kind: ``"video"`` for even indexes, ``"image"`` for odd ones."""
    return "video" if index % 2 == 0 else "image"


def encoded_item(clips_dir: Path, pair: QAPair, kind: str) -> bytes:
    """``pair``'s clip as an MP4 (``kind="video"``) or its middle frame as a PNG (``kind="image"``)."""
    clip = transcode_clip(str(find_clip(clips_dir, pair.clip)))
    return clip if kind == "video" else still_frame(clip)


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
