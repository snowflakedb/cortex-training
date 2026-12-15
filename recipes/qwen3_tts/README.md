# Qwen3-TTS Custom Voice

Fine-tune [Qwen3-TTS-12Hz-0.6B-Base](https://huggingface.co/Qwen/Qwen3-TTS-12Hz-0.6B-Base) into a custom voice on Cortex Training.
The result is a weights-only checkpoint that is a Qwen3-TTS custom-voice model: it speaks as `lj_speech` with no reference clip, and the [`qwen-tts`](https://github.com/QwenLM/Qwen3-TTS) package loads it as it is.

## Defaults

| | |
|---|---|
| Model | `Qwen/Qwen3-TTS-12Hz-0.6B-Base` |
| Data | the first 1,500 [LJSpeech](https://huggingface.co/datasets/keithito/lj_speech) clips of up to 10 seconds, 16 held-out transcripts, and one reference clip for the voice |
| Training | 1 H200 GPU, 8 utterances per step, 2 epochs (374 steps), AdamW at lr 2e-5 with weight decay 0.01, clip 1.0 |
| Loss | the talker's cross-entropy on each frame's first code plus 0.3 × the code predictor's on the other 15 |

## Data

**The client prepares the audio.** `prepare_data.py` encodes each clip into Qwen3-TTS-Tokenizer-12Hz codes (16 codes per frame, 12.5 frames a second), tokenizes its transcript, and computes the mel features of one reference clip, from which the model takes the voice.
It needs the `qwen-tts` package, which pins its own `transformers`, so give it an environment of its own:

```bash
pip install qwen-tts chz
python -m recipes.qwen3_tts.prepare_data out_path=/path/to/lj_speech.pt
```

On a laptop CPU, encoding takes about a second per clip. Pass `device=cuda` to use a GPU.

## Run

Train, then save the voice:

```bash
python -m recipes.qwen3_tts.train data_path=/path/to/lj_speech.pt
```

At the end, the script logs the saved checkpoint's ID along with the two follow-up commands. The first downloads the checkpoint. The second runs in the `qwen-tts` environment, speaks the held-out transcripts, and checks them with Whisper:

```bash
cortex-training download-checkpoint JOB_ID CHECKPOINT_ID --output-dir ./voice
python -m recipes.qwen3_tts.speak checkpoint=./voice data_path=/path/to/lj_speech.pt
# writes voice_samples/000.wav ... and samples.jsonl, and logs the word error rate
```

For a smoke run of the whole path, prepare 32 clips and train for 2 steps:

```bash
python -m recipes.qwen3_tts.prepare_data out_path=/tmp/lj_small.pt n_train=32 n_heldout=2
python -m recipes.qwen3_tts.train data_path=/tmp/lj_small.pt max_steps=2
```

See [Run an example](../README.md#run-an-example) for the connection arguments.

## How it trains

The job sets `training_config.model_provider` to `qwen3_tts`. The voice its checkpoints speak as is `training_config.qwen3_tts.speaker_name`, which `overrides.json` sets.

Every step sends one forward/backward batch with `processing.loss_fn` set to `qwen3_tts_sft`. The batch holds a `text_ids` and an `audio_codes` entry per utterance, plus one shared `ref_mel`. The service lays each row out as the model's two-track prompt, and freezes the speaker encoder.

The loss conditions as generation does. Qwen3-TTS's own `finetuning/sft_12hz.py` doesn't: it shifts the talker's labels twice and gives the code predictor the wrong hidden state, so it trains at chance level on the real checkpoint.

## Results

A run with the defaults took about 8 minutes on one H200, at 1.2 seconds a step. The intelligibility check below uses the 16 held-out lines and Whisper small.en. Speaker similarity is the cosine between speaker-encoder embeddings of the generated speech and of the reference clip.

| Voice | Word error rate | Speaker similarity |
|---|---|---|
| Base model, reference voice inserted, untrained | 0.017 | 0.990 |
| Step 100 | 0.026 | 0.988 |
| Step 200 (end of epoch 1) | 0.040 | 0.988 |
| Step 374 (end of epoch 2) | 0.069 | 0.989 |
| Real LJSpeech recordings | | 0.989 |

The base model already clones LJSpeech's voice from the one reference clip, so fine-tuning has little to gain on this dataset. Speaker similarity stays at the level of real recordings, while intelligibility on new text drops the longer the run goes. In the second epoch the training loss falls sharply, which suggests the model is memorizing the 1,500 clips. Treat the defaults as a check that the path works, not as tuned settings. Decoding samples randomly, so 16 lines give a noisy word error rate.
