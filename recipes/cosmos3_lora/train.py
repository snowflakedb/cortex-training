"""Fine-tune Cosmos3-Nano's reasoner on RoboVQA image and video rows, then sample with the trained weights.

``lora=true`` (the default) trains a LoRA adapter and syncs only the adapter; ``lora=false`` trains every weight of
the language model (the vision tower stays frozen, as in LoRA), syncs the full weights, and serves the full
checkpoint. Each mode builds its jobs from the catalog's files of that kind.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import chz
from recipes.cosmos3_lora import data
from recipes.cosmos3_lora.loop import Tokens, sample, train_steps
from recipes.utils import (
    build_job,
    make_client,
    running_job,
    save_example_checkpoints,
    source_checkpoint_info,
    sync_weights,
)

logger = logging.getLogger(__name__)

EXAMPLE_DIR = Path(__file__).resolve().parent
# A full-parameter run's SFT learning rate, over the catalog file's RL rate.
FULL_SFT_OVERRIDES = EXAMPLE_DIR / "overrides-full.json"
MODEL = "nvidia/Cosmos3-Nano"


@chz.chz
class Config:
    # Legacy JSON connection file. Omit it to use `connection` or the default profile.
    config: str | None = None
    # Snowflake connection profile name (connections.toml). Use config or connection, not both.
    connection: str | None = None
    job_id: str | None = None

    context: str = "standard"
    hardware: str = "h200"
    lr: float | None = None
    max_seq_len: int | None = None

    # Rows: the first num_rows QA pairs, even ones as videos and odd ones as images; the last is held back.
    num_rows: int = 9
    # None takes the training sub-job's train_batch_size.
    batch_size: int | None = None
    max_steps: int = 8
    max_tokens: int = 64
    cache_dir: str = "/tmp/cortex-training-recipes/cosmos3-lora/data"

    debug_image_tag: str | None = None

    # True trains a LoRA adapter (the catalog's LoRA files); False fine-tunes every language-model weight (the
    # catalog's full-parameter files), syncs the full weights to the sampler and serves the full checkpoint.
    lora: bool = True

    # metrics.jsonl (one line a step) and summary.json are written here.
    log_path: str = "/tmp/cortex-training-recipes/cosmos3-lora"


def load_tokens() -> Tokens:
    from huggingface_hub import hf_hub_download
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(MODEL)
    model_config = json.loads(Path(hf_hub_download(MODEL, "config.json")).read_text())
    return Tokens(
        encode=lambda text: tokenizer.encode(text, add_special_tokens=False),
        placeholder_ids={"image": int(model_config["image_token_id"]), "video": int(model_config["video_token_id"])},
        pad_token_id=int(tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id),
    )


def main(config: Config) -> dict[str, Any]:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    if config.num_rows < 2:
        raise ValueError("num_rows must be at least 2: one row is held back for sampling")
    qa_path, clips_dir = data.download(config.cache_dir)
    rows = list(data.media_rows(data.qa_pairs(qa_path), clips_dir, config.num_rows))
    train_rows, held_back = rows[:-1], rows[-1]
    logger.info(
        "Rows: %d video and %d image for training; one %s row held back",
        sum(row.kind == "video" for row in train_rows),
        sum(row.kind == "image" for row in train_rows),
        held_back.kind,
    )
    tokens = load_tokens()

    body = build_job(
        "rl",
        model=MODEL,
        context=config.context,
        hardware=config.hardware,
        lora=config.lora,
        example_dir=EXAMPLE_DIR,
        overrides=() if config.lora else (FULL_SFT_OVERRIDES,),
        lr=config.lr,
        max_seq_len=config.max_seq_len,
        debug_image_tag=config.debug_image_tag,
    )
    training = next(sub for sub in body["sub_job_configs"] if sub.get("job_type") == "training")
    batch_size = config.batch_size or int(training["training_config"]["train_batch_size"])
    log_dir = Path(config.log_path)
    log_dir.mkdir(parents=True, exist_ok=True)
    metrics_file = log_dir / "metrics.jsonl"
    metrics_file.write_text("")

    def log_metrics(metrics: dict[str, Any], step: int) -> None:
        with metrics_file.open("a") as out:
            out.write(json.dumps({"step": step, **metrics}) + "\n")

    client = make_client(config.config, config.connection)
    with running_job(client, body, job_id=config.job_id) as job_id:
        before = sample(client, job_id, held_back, tokens, max_tokens=config.max_tokens)
        losses = train_steps(
            client,
            job_id,
            body,
            train_rows,
            tokens,
            batch_size=batch_size,
            steps=config.max_steps,
            log=log_metrics,
        )
        logger.info("train_nll first=%.4f last=%.4f", losses[0], losses[-1])
        saved = save_example_checkpoints(client, job_id)
        checkpoint_id = saved["weights-only"].get("checkpoint_id")
        # LoRA syncs the adapter only; a full job syncs every weight in the client's default full-weight format.
        sync_weights(client, job_id, weight_format="lora" if config.lora else None)
        after_sync = sample(client, job_id, held_back, tokens, max_tokens=config.max_tokens)
        training_job_id = job_id

    inference_body = build_job(
        "inference",
        model=MODEL,
        context=config.context,
        hardware=config.hardware,
        lora=config.lora,
        source_checkpoint=source_checkpoint_info(training_job_id, checkpoint_id),
        debug_image_tag=config.debug_image_tag,
    )
    with running_job(client, inference_body) as inference_job_id:
        from_checkpoint = sample(client, inference_job_id, held_back, tokens, max_tokens=config.max_tokens)

    summary = {
        "job_id": training_job_id,
        "checkpoint_id": checkpoint_id,
        "inference_job_id": inference_job_id,
        "train_nll": losses,
        "question": held_back.question,
        "reference": held_back.answer,
        "base_answer": before,
    }
    if config.lora:
        summary.update(synced_adapter_answer=after_sync, checkpoint_adapter_answer=from_checkpoint)
    else:
        summary.update(synced_weights_answer=after_sync, checkpoint_answer=from_checkpoint)
    (log_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    logger.info("Summary (also in %s):\n%s", log_dir / "summary.json", json.dumps(summary, indent=2))
    return summary


if __name__ == "__main__":
    chz.nested_entrypoint(main)
