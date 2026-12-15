# Copyright 2025 Snowflake Inc.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Speak with a fine-tuned Qwen3-TTS voice, and check that it is intelligible.

Synthesizes the held-out transcripts ``prepare_data.py`` set aside (or ``text=``) with a downloaded custom-voice
checkpoint, writes one WAV per transcript, transcribes each with Whisper and reports the word error rate. Needs the
``qwen-tts`` package, like ``prepare_data.py``:

    python -m recipes.qwen3_tts.speak checkpoint=./voice data_path=/path/to/lj_speech.pt
"""

from __future__ import annotations

import json
import logging
import re
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import chz

logger = logging.getLogger(__name__)


@chz.chz
class Config:
    # The custom-voice checkpoint: the directory `cortex-training download-checkpoint` wrote, or the model directory.
    checkpoint: str
    # prepare_data.py's file, whose held-out transcripts are spoken; or one transcript with text=.
    data_path: str | None = None
    text: str | None = None
    max_texts: int = 16
    # The checkpoint's speaker when None; a fine-tuned checkpoint has one.
    speaker: str | None = None
    language: str = "English"
    out_dir: str = "voice_samples"
    # The speech recognizer that checks the audio; None skips the check.
    asr_model: str | None = "openai/whisper-small.en"
    device: str = "cpu"


def words(text: str) -> list[str]:
    return re.sub(r"[^a-z0-9' ]+", " ", text.lower()).split()


def word_error_rate(reference: str, hypothesis: str) -> float:
    """Word-level edit distance over the reference's word count, ignoring case and punctuation. Normalize both texts
    first (Whisper's English normalizer writes "fifteen" and "15" alike) to score words rather than spellings."""
    ref, hyp = words(reference), words(hypothesis)
    previous = list(range(len(hyp) + 1))
    for i, ref_word in enumerate(ref, 1):
        current = [i]
        for j, hyp_word in enumerate(hyp, 1):
            current.append(min(previous[j] + 1, current[j - 1] + 1, previous[j - 1] + (ref_word != hyp_word)))
        previous = current
    return previous[-1] / max(len(ref), 1)


def checkpoint_dir(path: str) -> Path:
    """The model directory in ``path``: ``path`` itself, or the one checkpoint directory ``download-checkpoint`` wrote
    in it (``global_step<N>/``)."""
    root = Path(path)
    if (root / "config.json").is_file():
        return root
    found = sorted(child for child in root.iterdir() if (child / "config.json").is_file()) if root.is_dir() else []
    if len(found) != 1:
        raise ValueError(f"{path} holds {len(found)} checkpoint directories {[p.name for p in found]}; pass one of them")
    return found[0]


def transcripts(config: Config) -> list[str]:
    if config.text:
        return [config.text]
    if not config.data_path:
        raise ValueError("pass data_path= (prepare_data.py's file) or text=")
    from recipes.qwen3_tts.task import SpeechData

    return SpeechData.load(config.data_path).heldout[: config.max_texts]


def speak(config: Config, texts: Sequence[str]) -> list[dict[str, Any]]:
    import soundfile as sf
    import torch
    from qwen_tts import Qwen3TTSModel

    tts = Qwen3TTSModel.from_pretrained(str(checkpoint_dir(config.checkpoint)), dtype=torch.float32, device_map=config.device)
    speakers = list(tts.model.supported_speakers or ())
    speaker = config.speaker or (speakers[0] if len(speakers) == 1 else None)
    if speaker is None:
        raise ValueError(f"the checkpoint has speakers {speakers}; pass speaker=")
    out_dir = Path(config.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    results = []
    for index, text in enumerate(texts):
        wavs, sr = tts.generate_custom_voice(text=text, speaker=speaker, language=config.language)
        path = out_dir / f"{index:03d}.wav"
        sf.write(path, wavs[0], sr)
        results.append({"text": text, "wav": str(path), "seconds": len(wavs[0]) / sr, "audio": (wavs[0], sr)})
        logger.info("%s: %.1fs  %s", path.name, results[-1]["seconds"], text)
    return results


def check_intelligibility(config: Config, results: list[dict[str, Any]]) -> float:
    from transformers import pipeline

    asr = pipeline("automatic-speech-recognition", model=config.asr_model, device=config.device)
    normalize = getattr(asr.tokenizer, "normalize", lambda text: text)
    for result in results:
        audio, sr = result["audio"]
        result["heard"] = asr({"raw": audio, "sampling_rate": sr})["text"].strip()
        result["wer"] = word_error_rate(normalize(result["text"]), normalize(result["heard"]))
    return sum(result["wer"] for result in results) / len(results)


def main(config: Config) -> dict[str, Any]:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    results = speak(config, transcripts(config))
    summary: dict[str, Any] = {"samples": len(results)}
    if config.asr_model:
        summary["wer"] = check_intelligibility(config, results)
        logger.info("word error rate over %d samples (%s): %.3f", len(results), config.asr_model, summary["wer"])
    with open(Path(config.out_dir) / "samples.jsonl", "w") as f:
        for result in results:
            f.write(json.dumps({key: value for key, value in result.items() if key != "audio"}) + "\n")
    return summary


if __name__ == "__main__":
    chz.nested_entrypoint(main)
