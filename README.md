# Zero-Sample Wake Word Engine

Specific wake word detection powered by mostly synthetic data. The pipeline covers text generation, TTS, acoustic augmentation, feature extraction, DS-CNN training, TFLite export, and real-time inference.

## Quick Start

1. Create and activate a virtual environment:

```bash
./scripts/setup_env.sh
```

2. Download resources:

```bash
python scripts/download_noise.py
python scripts/download_rir.py
python scripts/download_wordlist.py
```

3. Generate text lists:

```bash
python scripts/generate_text_lists.py "Hi Siri"
```

4. Generate TTS and augment:

```bash
python scripts/generate_tts_batch.py --variations 3
python scripts/augment_audio_batch.py
```

5. Organize dataset:

```bash
python scripts/organize_dataset.py
```

6. Train and export:

```bash
python scripts/train_model.py --epochs 30
python scripts/export_model.py --model-path models/wake_word.keras
```

7. Run inference:

```bash
python scripts/run_inference.py --model-path models/wake_word.tflite
```

## End-to-End Training (Optional)

Run the full pipeline (text lists, TTS, augmentation, dataset splits, training, evaluation) in one command:

```bash
python scripts/e2e_train.py "Hi Siri" --online-tts none
```

Notes:
- Requires `data/noise/`, `data/rir/`, and `data/wordlist.txt`.
- Outputs artifacts under `e2e_runs/<phrase-slug>/`.
- Use `--smoke` for a smaller, faster dry run.

## Online TTS Providers

Azure TTS is supported in both batch generation and end-to-end runs. Configure:

```bash
export AZURE_SPEECH_KEY=...
export AZURE_SPEECH_REGION=...
export AZURE_TTS_VOICE_NAMES="en-US-JennyNeural,en-US-GuyNeural"
```

Then run:

```bash
python scripts/e2e_train.py "Hi Siri" --online-tts azure
```

You can also set `AZURE_SPEECH_VOICE_NAMES` instead of `AZURE_TTS_VOICE_NAMES`.

## Configuration

Model defaults live in `src/config.py`. You can provide a JSON or YAML config file:

```bash
python scripts/train_model.py --config config.json
```

Example config:

```json
{
  "input_shape": [40, 98, 1],
  "num_classes": 1,
  "base_filters": 16,
  "num_blocks": 4,
  "dropout_rate": 0.2,
  "learning_rate": 0.001
}
```

## Dataset Downloads (Manual)

If you want to fetch datasets manually instead of using scripts:

- Background noise (Speech Commands v0.02):
  - Download: `http://download.tensorflow.org/data/speech_commands_v0.02.tar.gz`
  - Extract `_background_noise_/*.wav` into `data/noise/`
- RIR (Room Impulse Responses):
  - MIT IR Survey (zip): `https://mcdermottlab.mit.edu/Reverb/IR_Survey.html`
  - OpenSLR RIRs (zip): `https://www.openslr.org/28/`
  - Extract `.wav` files into `data/rir/`
- Word list:
  - `https://raw.githubusercontent.com/first20hours/google-10000-english/master/google-10000-english.txt`
  - Save as `data/wordlist.txt` (one word per line, lowercase)

You can validate the local files with:

```bash
python scripts/validate_acoustic_resources.py
```

## Fine-Tuning

After collecting failure samples:

```bash
python scripts/fine_tune_model.py \
  --model-path models/wake_word.keras \
  --failures-dir failures \
  --synthetic-dir dataset/train
```

## Validation Helpers

- `scripts/validate_acoustic_resources.py`
- `scripts/validate_data_pipeline.py`
- `scripts/visualize_augmentation.py`

Each script supports `--help` for usage details.
