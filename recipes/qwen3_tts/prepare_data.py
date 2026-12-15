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
"""Prepare LJSpeech for the Qwen3-TTS recipe: transcripts as token ids, clips as Qwen3-TTS-Tokenizer-12Hz codes, and
the mel features of one reference clip, in one file for ``train.py``.

Needs the ``qwen-tts`` package, which pins its own transformers, so run it in an environment of its own:

    pip install qwen-tts chz
    python -m recipes.qwen3_tts.prepare_data out_path=/path/to/lj_speech.pt
"""

from __future__ import annotations

import io
import logging
from pathlib import Path

import chz
import torch
from recipes.qwen3_tts.task import MEL_BINS
from recipes.qwen3_tts.task import SAMPLE_RATE
from recipes.qwen3_tts.task import SpeechData
from recipes.qwen3_tts.task import Utterance
from recipes.qwen3_tts.task import transcript_ids

logger = logging.getLogger(__name__)

LJ_SPEECH = "keithito/lj_speech"
LJ_SPEECH_REVISION = "refs/convert/parquet"
LJ_SPEECH_SHARDS = [f"main/train/{index:04d}.parquet" for index in range(8)]


@chz.chz
class Config:
    out_path: str
    model: str = "Qwen/Qwen3-TTS-12Hz-0.6B-Base"
    n_train: int = 1500
    n_heldout: int = 16
    # Longer clips are skipped (LJSpeech clips run up to about 10 seconds).
    max_seconds: float = 10.0
    # The clip whose voice the model learns. LJSpeech has one speaker, so any clip works; it is kept out of training.
    ref_index: int = 0
    device: str = "cpu"
    encode_batch: int = 16


def iter_clips(max_seconds: float):
    """LJSpeech clips at 24 kHz with their normalized transcripts, in dataset order."""
    import librosa
    import pandas as pd
    import soundfile as sf
    from huggingface_hub import hf_hub_download

    for shard in LJ_SPEECH_SHARDS:
        path = hf_hub_download(LJ_SPEECH, shard, repo_type="dataset", revision=LJ_SPEECH_REVISION)
        for row in pd.read_parquet(path).itertuples():
            wav, sr = sf.read(io.BytesIO(row.audio["bytes"]), dtype="float32")
            if len(wav) > max_seconds * sr:
                continue
            yield row.normalized_text, librosa.resample(wav, orig_sr=sr, target_sr=SAMPLE_RATE)


def reference_mel(wav) -> torch.Tensor:
    """The speaker encoder's input for a 24 kHz clip: ``[frames, 128]`` mel features, as Qwen3-TTS computes them."""
    from qwen_tts.core.models.modeling_qwen3_tts import mel_spectrogram

    mel = mel_spectrogram(
        torch.from_numpy(wav).unsqueeze(0),
        n_fft=1024,
        num_mels=MEL_BINS,
        sampling_rate=SAMPLE_RATE,
        hop_size=256,
        win_size=1024,
        fmin=0,
        fmax=12000,
    )
    return mel.transpose(1, 2)[0].float()


def prepare(config: Config) -> SpeechData:
    from huggingface_hub import snapshot_download
    from qwen_tts import Qwen3TTSTokenizer
    from transformers import AutoTokenizer

    model_dir = Path(snapshot_download(config.model))
    tokenizer = AutoTokenizer.from_pretrained(model_dir)
    codec = Qwen3TTSTokenizer.from_pretrained(str(model_dir / "speech_tokenizer"), device_map=config.device)

    needed = config.ref_index + 1 + config.n_train + config.n_heldout
    clips = []
    for clip in iter_clips(config.max_seconds):
        clips.append(clip)
        if len(clips) == needed:
            break
    if len(clips) < needed:
        raise ValueError(f"LJSpeech has {len(clips)} clips of at most {config.max_seconds}s, {needed} needed")
    ref_text, ref_wav = clips.pop(config.ref_index)
    train_clips, heldout = clips[: config.n_train], [text for text, _ in clips[config.n_train :]]

    train = []
    with torch.inference_mode():
        for start in range(0, len(train_clips), config.encode_batch):
            chunk = train_clips[start : start + config.encode_batch]
            encoded = codec.encode([wav for _, wav in chunk], sr=SAMPLE_RATE)
            for (text, _), codes in zip(chunk, encoded.audio_codes):
                train.append(Utterance(text, transcript_ids(tokenizer, text), codes.cpu().long()))
            logger.info("encoded %d/%d clips", len(train), len(train_clips))
    return SpeechData(train=train, heldout=heldout, ref_mel=reference_mel(ref_wav), ref_text=ref_text)


def main(config: Config) -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    data = prepare(config)
    Path(config.out_path).parent.mkdir(parents=True, exist_ok=True)
    data.save(config.out_path)
    seconds = sum(u.seconds for u in data.train)
    logger.info(
        "wrote %s: %d training clips (%.1f minutes), %d held-out transcripts",
        config.out_path,
        len(data.train),
        seconds / 60,
        len(data.heldout),
    )


if __name__ == "__main__":
    chz.nested_entrypoint(main)
