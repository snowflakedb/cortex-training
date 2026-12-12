"""RoboVQA image and video questions for Cosmos3-Nano on the shared SFT runner.

Each row is one RoboVQA question (``recipes.robovqa``) about a clip or one of its frames, its options listed after
it, and the answer's letter and option as the assistant's reply. The task builds each row's prompt by hand, a
Qwen-VL user turn around the encoded item (``recipes.utils.qwen_vl_media_prompt``), and gives it to the runner with
``media_example``: the runner has the job's sampling sub-job expand it, so the trained row starts with the
sampler's ``prompt_token_ids`` and its placeholder tokens are what the training job expands the same bytes to.
"""

from __future__ import annotations

import logging
from functools import cached_property

import datasets

from recipes import robovqa
from recipes.utils import QWEN_VL_TURN_END
from recipes.utils import MediaPrompt
from recipes.utils import MediaRow
from recipes.utils import MediaTokens
from recipes.utils import load_media_tokens
from recipes.utils import qwen_vl_media_prompt

logger = logging.getLogger(__name__)


def media_row(pair: robovqa.QAPair, kind: str, media: bytes) -> MediaRow:
    """``pair`` as a row: the question with one ``A. ...`` line per option, answered with ``"B. no"``-style text."""
    options = "\n".join(f"{letter}. {text}" for letter, text in pair.options.items())
    return MediaRow(
        kind=kind,
        media=media,
        question=f"{pair.question}\n{options}",
        answer=f"{pair.answer}. {pair.options[pair.answer]}",
    )


class Cosmos3MediaTask:
    name = "RoboVQA image and video questions"

    def __init__(self, model: str, *, num_rows: int, num_eval_rows: int, cache_dir: str) -> None:
        if num_rows < 1:
            raise ValueError("num_rows must be at least 1")
        self.model = model
        self.num_rows = num_rows
        self.num_eval_rows = num_eval_rows
        self.cache_dir = cache_dir

    @cached_property
    def tokens(self) -> MediaTokens:
        return load_media_tokens(self.model)

    @cached_property
    def rows(self) -> list[MediaRow]:
        """The first ``num_rows`` pairs for training, then ``num_eval_rows`` held out; even pairs are videos."""
        qa_path, clips_dir = robovqa.download(self.cache_dir)
        pairs = robovqa.qa_pairs(qa_path)[: self.num_rows + self.num_eval_rows]
        if len(pairs) < self.num_rows + self.num_eval_rows:
            raise ValueError(f"the split has {len(pairs)} pairs, fewer than {self.num_rows + self.num_eval_rows}")
        rows = []
        for index, pair in enumerate(pairs):
            kind = robovqa.row_kind(index)
            rows.append(media_row(pair, kind, robovqa.encoded_item(clips_dir, pair, kind)))
        train = rows[: self.num_rows]
        logger.info(
            "Rows: %d video and %d image for training, %d held out",
            sum(row.kind == "video" for row in train),
            sum(row.kind == "image" for row in train),
            self.num_eval_rows,
        )
        return rows

    def load_dataset(self, *, n_train: int) -> datasets.Dataset:
        """``n_train`` row indexes, cycling through the training rows in order."""
        self.rows  # download and encode before the job starts
        return datasets.Dataset.from_dict({"index": [step % self.num_rows for step in range(n_train)]})

    def load_eval_dataset(self) -> datasets.Dataset | None:
        if not self.num_eval_rows:
            return None
        return datasets.Dataset.from_dict({"index": list(range(self.num_rows, self.num_rows + self.num_eval_rows))})

    def media_example(self, row) -> tuple[MediaPrompt, list[int]]:
        """The row's prompt for the sampler to expand, and its answer's ids (the reply and the turn's end)."""
        item = self.rows[row["index"]]
        return qwen_vl_media_prompt(item, self.tokens), self.tokens.encode(item.answer + QWEN_VL_TURN_END)

    def sample_prompt(self) -> str | None:
        # A row's prompt holds an image or a video, which the printed text-only command cannot send.
        return None
