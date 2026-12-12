"""Write RoboVQA questions as the media GRPO question files: train.jsonl, test.jsonl and their media.

    python -m recipes.rl_quickstart.media_grpo.prepare_data out_dir=data

Pair ``i`` of the RoboVQA training split (``recipes.robovqa``) is a video question (its clip, re-encoded at 4 fps,
as ``media/<i>.mp4``) for even ``i`` and an image question (the clip's middle frame, as ``media/<i>.png``) for odd
``i``. The first ``num_train`` pairs go to ``train.jsonl`` and the next ``num_test`` to ``test.jsonl``, one line a
question in the format ``task.load_questions`` reads. Existing files are not overwritten.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path

import chz
from recipes import robovqa
from recipes.utils import MEDIA_FORMATS

logger = logging.getLogger(__name__)


@chz.chz
class Config:
    out_dir: str
    num_train: int = 64
    num_test: int = 16
    cache_dir: str = "/tmp/cortex-training-recipes/robovqa"


def question_line(pair: robovqa.QAPair, kind: str, path: str) -> dict:
    return {"media": kind, "path": path, "question": pair.question, "options": dict(pair.options), "answer": pair.answer}


def main(config: Config) -> dict[str, Path]:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    out = Path(config.out_dir)
    files = {"train": out / "train.jsonl", "test": out / "test.jsonl"}
    existing = [str(path) for path in files.values() if path.exists()]
    if existing:
        raise FileExistsError(f"{', '.join(existing)} already exist; pick another out_dir")
    qa_path, clips_dir = robovqa.download(config.cache_dir)
    pairs = robovqa.qa_pairs(qa_path)
    if len(pairs) < config.num_train + config.num_test:
        raise ValueError(f"the split has {len(pairs)} pairs, fewer than {config.num_train + config.num_test}")
    (out / "media").mkdir(parents=True, exist_ok=True)
    lines: dict[str, list[str]] = {"train": [], "test": []}
    for index, pair in enumerate(pairs[: config.num_train + config.num_test]):
        kind = robovqa.row_kind(index)
        relative = f"media/{index}.{MEDIA_FORMATS[kind]}"
        with (out / relative).open("xb") as media:
            media.write(robovqa.encoded_item(clips_dir, pair, kind))
        split = "train" if index < config.num_train else "test"
        lines[split].append(json.dumps(question_line(pair, kind, relative)) + "\n")
    for split, path in files.items():
        with path.open("x", encoding="utf-8") as jsonl:
            jsonl.writelines(lines[split])
        logger.info("Wrote %d questions to %s", len(lines[split]), path)
    return files


if __name__ == "__main__":
    chz.nested_entrypoint(main)
