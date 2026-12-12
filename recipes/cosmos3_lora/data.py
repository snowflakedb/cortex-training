"""RoboVQA rows from NVIDIA's Cosmos-Reason1 RL dataset, as image and video rows.

Dataset: ``nvidia/Cosmos-Reason1-RL-Dataset`` on Hugging Face, ``robovqa/`` training split (the question and
answer pairs in ``robovqa_rl_qa_pairs.json`` and their clips in ``clips.tar.gz``), CC-BY-4.0. It is downloaded at
``HF_REVISION``, and the commit read is logged. Each pair becomes a video row (its clip, re-encoded at 4 fps) or an image row (the clip's middle
frame), alternating, so a run trains on both.
"""

from __future__ import annotations

import json
import logging
import tarfile
from collections.abc import Iterator, Mapping, Sequence
from pathlib import Path

from recipes.cosmos3_lora.media import MediaRow, still_frame, transcode_clip

logger = logging.getLogger(__name__)

HF_DATASET = "nvidia/Cosmos-Reason1-RL-Dataset"
# The dataset revision the rows are read at (a commit of the dataset repository).
HF_REVISION = "50955340d6372092b55ecdcb6785bfadee499fd4"
QA_FILE = "robovqa/robovqa_rl_qa_pairs.json"
CLIPS_FILE = "robovqa/clips.tar.gz"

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
        with tarfile.open(archive) as tar:
            tar.extractall(clips_dir, filter="data")
        (clips_dir / ".done").touch()
    return qa_path, clips_dir


def qa_pairs(qa_path: Path) -> list[dict[str, str]]:
    """``[{"question", "answer", "clip"}]`` from the dataset's QA file, in file order.

    The file at ``HF_REVISION`` is a list of ``{"video": "clips/<id>.mp4", "qa_pairs": {"question": ...,
    "index2ans": {"A": ..., ...}, "answer": "A"}}``, one multiple-choice pair a clip. Each question gets its
    options listed after it, and each answer is its letter and option (``"B. no"``). Any other shape is refused.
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
        options = "\n".join(f"{key}. {text}" for key, text in choices.items())
        pairs.append(
            {"question": f"{question.strip()}\n{options}", "answer": f"{answer}. {choices[answer]}", "clip": clip}
        )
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


def media_rows(pairs: Sequence[Mapping[str, str]], clips_dir: Path, limit: int) -> Iterator[MediaRow]:
    """Up to ``limit`` rows: pair ``i`` is a video row for even ``i`` and an image row for odd ``i``."""
    for index, pair in enumerate(pairs[:limit]):
        clip = transcode_clip(str(find_clip(clips_dir, pair["clip"])))
        if index % 2 == 0:
            yield MediaRow("video", clip, pair["question"], pair["answer"])
        else:
            yield MediaRow("image", still_frame(clip), pair["question"], pair["answer"])
