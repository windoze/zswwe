# Repository Guidelines

## Project Structure & Module Organization
- `src/`: core library modules for audio processing, training, inference, and TTS.
- `scripts/`: CLI pipelines for downloading resources, generating TTS, augmentation, training, export, and e2e runs.
- `tests/`: unit and integration tests (unittest; files named `test_*.py`).
- `data/`: raw assets (noise, RIRs, word list). `dataset/` holds curated training data. `models/`, `e2e_runs/`, and `failures/` store outputs.

## Build, Test, and Development Commands
- `./scripts/setup_env.sh`: create/activate the Python environment.
- `python scripts/download_noise.py`, `python scripts/download_rir.py`, `python scripts/download_wordlist.py`: fetch acoustic resources.
- `python scripts/generate_text_lists.py "Hi Siri"`: produce phrase lists for training.
- `python scripts/generate_tts_batch.py --variations 3`: synthesize base audio; then `python scripts/augment_audio_batch.py` and `python scripts/organize_dataset.py`.
- `python scripts/train_model.py --epochs 30`: train a DS-CNN model; `python scripts/export_model.py --model-path models/wake_word.keras` and `python scripts/run_inference.py --model-path models/wake_word.tflite` for export/inference.
- `python scripts/e2e_train.py "Hi Siri" --online-tts none`: full end-to-end pipeline (use `--online-tts azure` for Azure TTS).
- `python scripts/verify_dependencies.py` and `python scripts/validate_acoustic_resources.py`: sanity checks.

## Coding Style & Naming Conventions
- Python with 4-space indentation; snake_case for functions/vars, PascalCase for classes.
- Keep modules focused; add type hints where helpful to match existing patterns.
- No formatter is enforced; follow the surrounding style and keep imports tidy.

## Testing Guidelines
- Framework: built-in `unittest`.
- Naming: `tests/test_*.py`, `Test*` classes, `test_*` methods.
- Run all tests with `python -m unittest discover -s tests`.

## Configuration & Data Resources
- Required assets live in `data/noise/`, `data/rir/`, and `data/wordlist.txt`.
- Online TTS uses environment variables such as `AWS_POLLY_VOICE_IDS`, `AZURE_SPEECH_KEY`, `AZURE_SPEECH_REGION`, and optional `AZURE_TTS_VOICE_NAMES` or `AZURE_SPEECH_VOICE_NAMES`.

## Commit & Pull Request Guidelines
- Commit messages are short, imperative, and sentence case (e.g., "Add smoke-run option to e2e training").
- PRs should include a concise summary, test commands run (or "not run"), and note any new env vars, data assets, or model outputs.
