"""CaPtain robot-agent task adapter for the shared SFT runner.

CaPtain (Fan et al., 2026) post-trains Qwen3.5-4B as a code-as-policy robot
agent. Its SFT data, ``YijiaFan/CaPtain-SFT-Data`` on Hugging Face, holds 24,440
rows: per-request views of LIBERO manipulation episodes (chat turns with camera
images and tool calls, 2 to 40 images a row) and packed visual-QA rows.

The adapter imports ``RolloutSFTDataset`` from a CaPtain checkout
(``sft/train/train_sft.py``), so chat templating, image preprocessing,
assistant-only labels, prefix-packed ``supervise_turns``, the text-hint mask and
the per-row loss weights are CaPtain's own code, not a port. Each row becomes a
:class:`~recipes.utils.TrainSequence` whose ``media`` holds the row's images, in
the order their placeholder tokens appear.

The CaPtain code is MIT-licensed and the data carries its own terms (see the
data card); neither is part of this repository, and the adapter redistributes
neither.
"""

from __future__ import annotations

import importlib
import io
import logging
import random
import sys
from dataclasses import dataclass
from dataclasses import field
from pathlib import Path
from types import ModuleType
from typing import Any

import datasets
import torch
from recipes.sft_quickstart.runner import CausalCrossEntropy
from recipes.utils import MEDIA_PREPROCESSING
from recipes.utils import RowMedia
from recipes.utils import TrainSequence
from recipes.utils import next_token_loss_mask

logger = logging.getLogger(__name__)

CAPTAIN_REPO_URL = "https://github.com/waltstephen/CaPtain"
CAPTAIN_REVISION = "325342b41ca4049c5541f2c940ab674e2fbe476a"
HF_DATASET = "YijiaFan/CaPtain-SFT-Data"
IGNORE_INDEX = -100
# Formats the training job decodes as is; any other image is re-encoded as PNG.
ENCODED_IMAGE_FORMATS = ("PNG", "JPEG")


def import_captain_sft(repo: str | Path) -> ModuleType:
    """CaPtain's ``sft/train/train_sft.py`` module from the checkout at ``repo``."""
    train_dir = Path(repo).expanduser().resolve() / "sft" / "train"
    if not (train_dir / "train_sft.py").is_file():
        raise FileNotFoundError(
            f"{train_dir / 'train_sft.py'} not found; captain_repo= is a checkout of {CAPTAIN_REPO_URL}"
        )
    if str(train_dir) not in sys.path:
        sys.path.insert(0, str(train_dir))
    return importlib.import_module("train_sft")


def encoded_image(path: Path) -> bytes:
    """``path``'s bytes when they are an RGB PNG or JPEG, else a PNG of the RGB image CaPtain trains on."""
    from PIL import Image

    data = path.read_bytes()
    with Image.open(io.BytesIO(data)) as image:
        if image.format in ENCODED_IMAGE_FORMATS and image.mode == "RGB":
            return data
        buffer = io.BytesIO()
        image.convert("RGB").save(buffer, format="PNG")
    return buffer.getvalue()


@dataclass(frozen=True)
class ConstantNormalizedCrossEntropy:
    """``weighted_cross_entropy`` with ``logprob_weights_shifted = loss_mask / tokens_per_step``.

    The server sums ``weight * NLL`` over the whole request without normalizing, however it splits
    the rows across ranks, so every step's loss is ``sum(loss_mask * NLL) / tokens_per_step``:
    CaPtain's trainer divides every step by the same token count instead of by that step's own.
    """

    tokens_per_step: float

    def __post_init__(self) -> None:
        if not self.tokens_per_step > 0:
            raise ValueError(f"loss_tokens_per_step must be positive, got {self.tokens_per_step!r}")

    def processing(self) -> dict[str, Any]:
        return {"loss_fn": "weighted_cross_entropy", "post": ["compute_logprobs"]}

    def context(self, context: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        return {**context, "logprob_weights_shifted": context["loss_mask"] / float(self.tokens_per_step)}

    def metrics(self, result: dict[str, Any], loss_weight_sum: float) -> dict[str, float]:
        """``train_loss``, the loss the step trained on, and ``train_nll``, the token-weighted mean."""
        step_metrics = result.get("metrics") or {}
        if "weighted_cross_entropy_objective_sum" not in step_metrics:
            raise RuntimeError("the weighted_cross_entropy result has no weighted_cross_entropy_objective_sum")
        objective = float(step_metrics["weighted_cross_entropy_objective_sum"])
        return {
            "train_loss": objective,
            "train_nll": objective * self.tokens_per_step / max(loss_weight_sum, 1e-12),
        }


def freeze_vision_dropped(job: dict) -> bool:
    """Whether a running job's record shows a training sub-job config without ``freeze_vision``.

    Once a job runs, service versions that report it list each sub-job's effective config, without
    the keys the service did not use; the others echo the submitted config, which keeps the field.
    So a missing field means it was not applied, and a present one does not prove it was.
    """
    for sub in job.get("sub_jobs") or ():
        if sub.get("job_type") == "training":
            return not (sub.get("training_config") or {}).get("freeze_vision")
    return False


def labels_loss_mask(labels: torch.Tensor, weight: float) -> list[float]:
    """CaPtain's labels hold token ``i`` where token ``i`` is supervised; ``loss_mask[i]`` weights logits[i]."""
    return next_token_loss_mask([weight if int(label) != IGNORE_INDEX else 0.0 for label in labels.tolist()])


@dataclass
class CaptainTask:
    captain_repo: str
    data: str
    # Image paths in the rows are relative to this directory (the dataset's root); None reads them as given.
    image_root: str | None
    # The Hugging Face processor (model id or directory) that tokenizes the rows and their images.
    processor: str
    qa_loss_weight: float = 0.5
    mask_text_hints: float = 0.2
    mask_seed: int = 0
    media_preprocessing: str = "server"
    # CaPtain's constant normalizer C; None trains on each step's token-weighted mean.
    loss_tokens_per_step: float | None = None
    # A stage path to start the training sub-job from instead of the catalog model's weights.
    external_stage_path: str | None = None
    freeze_vision: bool = False
    name: str = "captain"
    _captain: ModuleType | None = field(default=None, init=False, repr=False)
    _dataset: Any = field(default=None, init=False, repr=False)

    def __post_init__(self) -> None:
        if self.media_preprocessing not in MEDIA_PREPROCESSING:
            raise ValueError(f"media_preprocessing must be one of {MEDIA_PREPROCESSING}, got {self.media_preprocessing!r}")
        if self.loss_tokens_per_step is not None:
            ConstantNormalizedCrossEntropy(self.loss_tokens_per_step)

    def step_loss(self) -> Any:
        """The runner's step loss: CaPtain's constant normalizer when set, else the runner's default."""
        if self.loss_tokens_per_step is None:
            return CausalCrossEntropy()
        return ConstantNormalizedCrossEntropy(self.loss_tokens_per_step)

    def adjust_job(self, body: dict) -> None:
        """Start the training sub-job from ``external_stage_path`` and send ``training_config.freeze_vision``.

        ``freeze_vision`` takes effect only on a server version whose trainer supports it (see
        docs/reference/rest-api.md); :meth:`job_started` checks what the running job reports.
        """
        for sub in body.get("sub_job_configs") or ():
            if sub.get("job_type") != "training":
                continue
            if self.external_stage_path:
                sub["source_checkpoint_info"] = {"external_stage_path": self.external_stage_path}
            if self.freeze_vision:
                sub.setdefault("training_config", {})["freeze_vision"] = True

    def job_started(self, client: Any, job_id: str) -> None:
        """Stop before the first step if the running job dropped ``freeze_vision``."""
        if not self.freeze_vision:
            return
        if freeze_vision_dropped(client.get_job(job_id)):
            raise RuntimeError(
                "the running job's training config has no freeze_vision: this service version ignores it and"
                " would train the vision tower too"
            )
        logger.warning(
            "freeze_vision sent; a service version that echoes the submitted config cannot confirm it was"
            " applied, so check the trainer's frozen-parameter count in the job's logs"
        )

    def source(self) -> Any:
        """CaPtain's ``RolloutSFTDataset`` over ``data``, built once."""
        if self._dataset is None:
            from transformers import AutoProcessor

            self._captain = import_captain_sft(self.captain_repo)
            processor = AutoProcessor.from_pretrained(self.processor)
            rows = self._captain.load_rows([Path(self.data).expanduser()])
            self._dataset = self._captain.RolloutSFTDataset(
                rows,
                processor,
                Path(self.image_root).expanduser() if self.image_root else None,
                # Replaced by the job's max_seq_len in build_sequence.
                max_length=2,
                mask_p=self.mask_text_hints,
                mask_seed=self.mask_seed,
                qa_loss_weight=self.qa_loss_weight,
            )
        return self._dataset

    def load_dataset(self, *, n_train: int) -> datasets.Dataset:
        """Row indices in file order, repeated for as many epochs as ``n_train`` rows take.

        The file's order is the step order, as with CaPtain's sequential sampling over a
        ``mix_order.py`` file.
        """
        n_rows = len(self.source())
        return datasets.Dataset.from_dict({"index": [index % n_rows for index in range(n_train)]})

    def preflight(self, *, n_train: int, max_seq_len: int) -> None:
        """Encode every distinct row the first ``n_train`` rows use, and raise listing the ones CaPtain rejects.

        A row longer than ``max_seq_len`` (CaPtain does not truncate) or otherwise malformed would
        otherwise fail at the step that reaches it, possibly hours into a run.
        """
        source = self.source()
        source.max_length = max_seq_len
        n_rows = min(n_train, len(source))
        failures = []
        for index in range(n_rows):
            try:
                source[index]
            except ValueError as error:
                failures.append(f"row {index}: {error}")
            if (index + 1) % 1000 == 0:
                logger.info("preflight: %d of %d rows encoded", index + 1, n_rows)
        if failures:
            raise ValueError(f"{len(failures)} of {n_rows} rows fail to encode:\n" + "\n".join(failures[:20]))
        logger.info("preflight: all %d rows encode within max_seq_len=%d", n_rows, max_seq_len)

    def build_sequence(self, row: dict, renderer: Any, *, max_seq_len: int) -> TrainSequence:
        del renderer  # CaPtain's processor renders the row, images included.
        source = self.source()
        source.max_length = max_seq_len
        index = int(row["index"])
        item = source[index]
        weight = float(item["loss_weight"]) if "loss_weight" in item else 1.0
        return TrainSequence(
            input_ids=item["input_ids"].tolist(),
            loss_mask=labels_loss_mask(item["labels"], weight),
            media=self.row_media(index, item),
        )

    def row_media(self, index: int, item: dict[str, Any]) -> RowMedia | None:
        """Row ``index``'s images, from the item ``RolloutSFTDataset`` built for it; None for a text-only row."""
        grid = item.get("image_grid_thw")
        if grid is None:
            return None
        processor = self.source().processor
        token_id = int(processor.tokenizer.convert_tokens_to_ids(processor.image_token))
        merge_size = int(processor.image_processor.merge_size)
        placeholders = int((item["input_ids"] == token_id).sum())
        expected = int(grid.prod(dim=-1).sum()) // merge_size**2
        if placeholders != expected:
            raise ValueError(f"row {index} has {placeholders} image placeholder tokens but its grid expands to {expected}")
        if self.media_preprocessing == "client":
            return RowMedia(
                kind="image",
                token_id=token_id,
                media={"pixel_values": item["pixel_values"], "image_grid_thw": grid},
            )
        paths = self.image_paths(index)
        if len(paths) != grid.shape[0]:
            raise ValueError(f"row {index} lists {len(paths)} images but the processor encoded {grid.shape[0]}")
        return RowMedia(kind="image", token_id=token_id, items=tuple(encoded_image(path) for path in paths))

    def image_paths(self, index: int) -> list[Path]:
        """The image files of row ``index`` as ``RolloutSFTDataset`` reads them, after its text-hint mask."""
        source = self.source()
        row = source.rows[index]
        if source.mask_p > 0:
            # The same draw RolloutSFTDataset.__getitem__ makes for this row, copied from CaPtain's private code at
            # CAPTAIN_REVISION: the two must change together. row_media's image-count check would not catch a
            # different set of images of the same size.
            row, _ = self._captain.maybe_mask_row(row, source.mask_p, random.Random(source.mask_seed * 1_000_003 + index))
        root = source.image_root
        paths = [Path(path) for path in row.get("images") or ()]
        return [path if root is None or path.is_absolute() else root / path for path in paths]

    def sample_prompt(self) -> str | None:
        return None
