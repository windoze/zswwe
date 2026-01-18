# Zero-Sample Wake Word Engine - Implementation Tasks

This document breaks down the implementation plan into granular, AI-implementable tasks. Each task is designed to be simple enough to implement without complex planning, and includes comprehensive tests and validations.

---

## Stage 1: Infrastructure & Resource Acquisition

### Task 1.1: Create Project Structure
**Description:** Create the basic project directory structure.
**Actions:**
- Create folders: `src/`, `data/`, `models/`, `tests/`, `scripts/`, `failures/`
- Create subfolders: `data/noise/`, `data/rir/`, `data/raw_tts/`, `data/augmented/`
- Create dataset folders: `dataset/train/wake_word/`, `dataset/train/not_wake_word/`, `dataset/val/wake_word/`, `dataset/val/not_wake_word/`, `dataset/test/wake_word/`, `dataset/test/not_wake_word/`

**Validation:**
- Script that verifies all directories exist
- Assert each directory is writable

---

### Task 1.2: Create Requirements File
**Description:** Create `requirements.txt` with all dependencies.
**Actions:**
- List all required packages: `tensorflow`, `librosa`, `g2p_en`, `audiomentations`, `pydub`, `soundfile`, `gTTS`, `pyttsx3`, `scikit-learn`, `pyaudio`, `numpy`, `scipy`, `matplotlib`
- Pin versions for reproducibility

**Validation:**
- File exists and is valid pip format
- All package names are spelled correctly

---

### Task 1.3: Create Virtual Environment Setup Script
**Description:** Create `scripts/setup_env.sh` to automate environment setup.
**Actions:**
- Script creates Python virtual environment
- Activates environment
- Installs requirements from `requirements.txt`

**Validation:**
- Script runs without errors
- Virtual environment is created successfully

---

### Task 1.4: Create Dependency Verification Script
**Description:** Create `scripts/verify_dependencies.py` to verify all imports work.
**Actions:**
- Import each library
- Print library version
- Return exit code 0 if all imports succeed, 1 otherwise

**Validation:**
- All libraries import successfully
- Versions are printed correctly
- Script returns appropriate exit code

---

### Task 1.5: Create Background Noise Download Script
**Description:** Create `scripts/download_noise.py` to download Google Speech Commands background noise.
**Actions:**
- Download `speech_commands_v0.02.tar.gz` from TensorFlow
- Extract only the `_background_noise_` folder
- Move files to `data/noise/`
- Clean up temporary files

**Validation:**
- At least 5 `.wav` files exist in `data/noise/`
- Each file has duration > 0 seconds
- Each file is readable by librosa

---

### Task 1.6: Create RIR (Room Impulse Response) Download Script
**Description:** Create `scripts/download_rir.py` to download reverb impulse responses.
**Actions:**
- Download RIR files from MIT IR Survey or OpenSLR
- Extract to `data/rir/`
- Handle multiple file formats if needed

**Validation:**
- At least 10 `.wav` RIR files exist in `data/rir/`
- Each file has duration > 0 seconds and < 5 seconds (typical RIR length)
- Each file is readable by librosa

---

### Task 1.7: Create Acoustic Resource Validation Script
**Description:** Create `scripts/validate_acoustic_resources.py` to verify all acoustic data.
**Actions:**
- Check `data/noise/` directory structure
- Check `data/rir/` directory structure
- Validate each audio file (readable, non-zero duration)
- Print summary report

**Validation:**
- Script runs without errors
- Reports accurate file counts
- Identifies any corrupted files

---

## Stage 2: Adversarial Text Generator

### Task 2.1: Create English Word List Downloader
**Description:** Create `scripts/download_wordlist.py` to get a large English word list.
**Actions:**
- Download `google-10000-english` or similar word list
- Save to `data/wordlist.txt`
- Clean and normalize words (lowercase, no special chars)

**Validation:**
- File exists with > 5000 words
- Each line contains one word
- No duplicate words

---

### Task 2.2: Implement G2P (Grapheme-to-Phoneme) Converter
**Description:** Create `src/phonetics.py` with G2P conversion functions.
**Actions:**
- Function `text_to_phonemes(text: str) -> List[str]` using `g2p_en`
- Handle multi-word phrases (e.g., "Hi Siri")
- Handle edge cases (unknown words, punctuation)

**Validation:**
- "Hi Siri" converts to expected phoneme sequence
- "Hello World" converts correctly
- Unknown words don't crash the function
- Unit tests in `tests/test_phonetics.py`

---

### Task 2.3: Implement Phoneme Levenshtein Distance Calculator
**Description:** Add `phoneme_distance(phonemes1, phonemes2)` to `src/phonetics.py`.
**Actions:**
- Implement Levenshtein distance algorithm for phoneme lists
- Return integer distance value

**Validation:**
- Identical phoneme sequences return 0
- Known pairs return expected distances
- Function handles empty lists
- Unit tests in `tests/test_phonetics.py`

---

### Task 2.4: Implement Hard Negative Word Finder
**Description:** Create `src/negative_mining.py` with phonetic similarity search.
**Actions:**
- Function `find_hard_negatives(target_phrase, wordlist, max_distance=2) -> List[str]`
- Convert target to phonemes
- Scan wordlist and compute phoneme distances
- Return words within distance threshold

**Validation:**
- "Hi Siri" returns "Hi Silly", "Hi Serious" etc. in results
- Results are sorted by distance (closest first)
- No duplicates in results
- Unit tests in `tests/test_negative_mining.py`

---

### Task 2.5: Implement Phrase Combination Generator
**Description:** Add `generate_phrase_combinations(words, target_syllable_count)` to `src/negative_mining.py`.
**Actions:**
- Combine words to match target phrase structure
- Generate 2-word combinations similar to "Hi Siri"
- Filter by phonetic similarity

**Validation:**
- Generates valid 2-word combinations
- Combinations are phonetically similar to target
- Unit tests included

---

### Task 2.6: Implement Easy Negative Generator
**Description:** Add `generate_easy_negatives(wordlist, count) -> List[str]` to `src/negative_mining.py`.
**Actions:**
- Randomly select words/phrases that are phonetically distant
- Include common phrases like "The weather", "Open door"
- Ensure diversity in selections

**Validation:**
- Returns requested number of negatives
- None are phonetically similar to "Hi Siri"
- Unit tests included

---

### Task 2.7: Create Text List Generator Script
**Description:** Create `scripts/generate_text_lists.py` as main entry point.
**Actions:**
- Accept wake word as command line argument
- Generate three output files:
  - `data/positives.txt` (wake word variations)
  - `data/hard_negatives.txt` (phonetically similar)
  - `data/easy_negatives.txt` (random phrases)
- Print statistics about each list

**Validation:**
- All three files created successfully
- "Hi Siri" input produces "Hi Serious" in hard_negatives
- Easy negatives are distinct from hard negatives
- Integration test verifies end-to-end flow

---

## Stage 3: Synthetic Audio Pipeline

### Task 3.1: Implement gTTS Audio Generator
**Description:** Create `src/tts_generator.py` with Google TTS function.
**Actions:**
- Function `generate_gtts(text: str, output_path: str) -> bool`
- Use gTTS library to generate audio
- Save as WAV format (convert from MP3 if needed)
- Handle rate limiting and errors

**Validation:**
- Generated file exists and is non-empty
- File has valid WAV header
- Audio duration is reasonable (0.5s - 5s for short phrases)
- Unit tests in `tests/test_tts_generator.py`

---

### Task 3.2: Implement pyttsx3 Offline TTS Generator
**Description:** Add offline TTS function to `src/tts_generator.py`.
**Actions:**
- Function `generate_pyttsx3(text: str, output_path: str, voice_id: int) -> bool`
- Support multiple voices (male/female)
- Save as WAV format

**Validation:**
- Generated file exists and is non-empty
- Different voice_ids produce different audio
- Audio duration is reasonable
- Unit tests included

---

### Task 3.3: Implement Azure TTS Generator
**Description:** Add Azure TTS function to `src/tts_generator.py`.
**Actions:**
- Function `generate_azure_tts(text: str, output_path: str, voice_name: Optional[str] = None) -> bool`
- Read `AZURE_SPEECH_KEY` and `AZURE_SPEECH_REGION` from the environment
- Support optional SSML prosody variants and voice selection
- Save as 16kHz mono WAV

**Validation:**
- Returns false when Azure credentials are missing
- Generated file exists and is non-empty
- Voice name selection works when provided
- Unit tests skip gracefully when Azure credentials are unavailable

---

### Task 3.4: Implement Voice Variation Generator
**Description:** Add `generate_with_variations(text, output_dir, count)` to `src/tts_generator.py`.
**Actions:**
- Generate multiple TTS outputs using different:
  - TTS engines (gTTS, pyttsx3, Azure when configured)
  - Voices (all available pyttsx3 voices, Azure voice names when set)
  - Speed variations (if supported)
- Save with unique filenames

**Validation:**
- Generates requested number of variations
- All files are valid audio
- Files sound different (different checksums)
- Unit tests included

---

### Task 3.5: Implement RIR Convolution Augmentation
**Description:** Create `src/audio_augmentation.py` with reverb function.
**Actions:**
- Function `apply_reverb(audio: np.ndarray, rir_path: str) -> np.ndarray`
- Load RIR file
- Convolve with input audio
- Normalize output

**Validation:**
- Output length is approximately same as input
- Output is not silent
- Spectrogram shows "smearing" effect
- Unit tests in `tests/test_audio_augmentation.py`

---

### Task 3.6: Implement Background Noise Mixing
**Description:** Add `add_background_noise(audio, noise_path, snr_db)` to `src/audio_augmentation.py`.
**Actions:**
- Load noise file (handle longer/shorter noise)
- Scale noise to achieve target SNR
- Mix with input audio
- Clip to valid range

**Validation:**
- Output has same length as input
- SNR is approximately as specified
- Output is not clipped (no extreme values)
- Unit tests included

---

### Task 3.7: Implement Air Absorption Simulation
**Description:** Add `apply_air_absorption(audio, distance_meters)` to `src/audio_augmentation.py`.
**Actions:**
- Simulate high-frequency attenuation
- Use simple low-pass filter based on distance
- Maintain overall volume

**Validation:**
- High frequencies are attenuated
- Low frequencies preserved
- Output is not silent
- Unit tests included

---

### Task 3.8: Implement Full Augmentation Pipeline
**Description:** Add `augment_audio(audio, config)` combining all augmentations.
**Actions:**
- Use `audiomentations` library for pipeline
- Configure probabilities: RIR (0.8), Noise (0.8), Air Absorption (0.5)
- SNR range: 5dB - 20dB
- Return augmented audio

**Validation:**
- Output shape matches input
- Pipeline runs without errors
- Augmented audio sounds different from clean
- Unit tests included

---

### Task 3.9: Create Spectrogram Comparison Visualizer
**Description:** Create `scripts/visualize_augmentation.py` for visual validation.
**Actions:**
- Load clean and augmented audio
- Generate spectrograms for both
- Create side-by-side comparison image
- Save to `data/augmentation_comparison.png`

**Validation:**
- Image is generated successfully
- Clean spectrogram shows clear speech patterns
- Augmented spectrogram shows reverb "smearing" and noise "static"
- Visual inspection confirms augmentation is working

---

### Task 3.10: Create Batch TTS Generation Script
**Description:** Create `scripts/generate_tts_batch.py` to process all text lists.
**Actions:**
- Read all three text lists (positives, hard_negatives, easy_negatives)
- Generate TTS for each with multiple variations
- Save to `data/raw_tts/{category}/`
- Print progress and statistics

**Validation:**
- All text entries have corresponding audio files
- No empty or corrupted files
- Progress is reported correctly
- Integration test verifies batch processing

---

### Task 3.11: Create Batch Augmentation Script
**Description:** Create `scripts/augment_audio_batch.py` to augment all TTS files.
**Actions:**
- Read all files from `data/raw_tts/`
- Apply augmentation pipeline with randomization
- Save to `data/augmented/`
- Track which files fail and why

**Validation:**
- All input files have augmented versions
- No silent or corrupted output files
- Statistics printed (total, success, failed)

---

### Task 3.12: Implement Dataset Balancing Logic
**Description:** Create `src/dataset_utils.py` with balancing functions.
**Actions:**
- Function `balance_dataset(positive_dir, negative_dirs, target_ratio)`
- Ensure 50% positive, 50% negative
- Within negatives: 50% hard, 50% easy/silence
- Handle over/under-sampling

**Validation:**
- Output counts match target ratios
- No data duplication (unless intentional upsampling)
- Unit tests in `tests/test_dataset_utils.py`

---

### Task 3.13: Implement Train/Val/Test Split
**Description:** Add `split_dataset(source_dir, output_dir, ratios)` to `src/dataset_utils.py`.
**Actions:**
- Split data: 80% train, 10% val, 10% test
- Stratified split (maintain class ratios)
- Copy/move files to appropriate directories
- Prevent data leakage (same text in train and test)

**Validation:**
- Split ratios are correct
- Class balance maintained in each split
- No file appears in multiple splits
- Unit tests included

---

### Task 3.14: Create Dataset Organization Script
**Description:** Create `scripts/organize_dataset.py` as main entry point.
**Actions:**
- Balance positive and negative samples
- Split into train/val/test
- Organize into final `dataset/` structure
- Generate manifest files listing all samples

**Validation:**
- Directory structure matches expected layout
- File counts match expected ratios
- Manifest files are accurate
- Integration test verifies organization

---

## Stage 4: Feature Engineering

### Task 4.1: Implement Audio Loading and Resampling
**Description:** Create `src/audio_processing.py` with load function.
**Actions:**
- Function `load_audio(path: str, target_sr: int = 16000) -> np.ndarray`
- Load audio file using librosa
- Resample to target sample rate
- Convert to mono if stereo

**Validation:**
- Output sample rate is always 16000
- Output is always 1D array
- Handles various input formats (wav, mp3)
- Unit tests in `tests/test_audio_processing.py`

---

### Task 4.2: Implement Fixed-Length Audio Padding/Cropping
**Description:** Add `fix_length(audio, target_samples)` to `src/audio_processing.py`.
**Actions:**
- If audio shorter than target: pad with zeros
- If audio longer than target: crop to target length
- Target: 1 second = 16000 samples at 16kHz

**Validation:**
- Output always has exactly target_samples
- Short audio is center-padded
- Long audio is center-cropped
- Unit tests included

---

### Task 4.3: Implement MFCC Extraction
**Description:** Add `extract_mfcc(audio, sr, n_mfcc, n_fft, hop_length)` to `src/audio_processing.py`.
**Actions:**
- Use librosa to extract MFCCs
- Parameters: 40 MFCCs, 30ms window (480 samples), 10ms hop (160 samples)
- Add channel dimension for CNN input

**Validation:**
- Output shape is consistent (40, 98, 1) for 1s audio
- No NaN or Inf values
- Values are in reasonable range
- Unit tests included

---

### Task 4.4: Implement Full Preprocessing Pipeline
**Description:** Add `preprocess_audio(path) -> np.ndarray` to `src/audio_processing.py`.
**Actions:**
- Combine: load -> resample -> fix_length -> extract_mfcc
- Return tensor ready for model input
- Handle errors gracefully

**Validation:**
- Output shape is always (40, 98, 1)
- Works for any valid audio file
- Returns None or raises exception for invalid files
- Unit tests included

---

### Task 4.5: Create TensorFlow Data Pipeline
**Description:** Create `src/data_pipeline.py` with tf.data Dataset.
**Actions:**
- Function `create_dataset(data_dir, batch_size, shuffle)` -> tf.data.Dataset
- Map preprocessing function to file paths
- Apply batching and prefetching
- Support train/val/test modes

**Validation:**
- Dataset yields batches of shape (batch_size, 40, 98, 1)
- Labels are correct (0 for not_wake_word, 1 for wake_word)
- Memory usage is stable (no leaks)
- Unit tests in `tests/test_data_pipeline.py`

---

### Task 4.6: Implement Dataset Performance Optimization
**Description:** Add caching, prefetching, and parallel processing to `src/data_pipeline.py`.
**Actions:**
- Add `.cache()` for small datasets
- Add `.prefetch(tf.data.AUTOTUNE)`
- Add `num_parallel_calls=tf.data.AUTOTUNE` to map
- Optional: save preprocessed data as TFRecords

**Validation:**
- Training throughput improves
- GPU utilization improves (if available)
- No memory errors during training
- Benchmark script confirms speedup

---

### Task 4.7: Create Data Pipeline Validation Script
**Description:** Create `scripts/validate_data_pipeline.py` to test the full pipeline.
**Actions:**
- Load dataset
- Iterate through batches
- Verify shapes and labels
- Print statistics and timing

**Validation:**
- All batches have correct shape
- Labels distribution matches expected
- No errors during iteration
- Performance metrics are acceptable

---

## Stage 5: Model Development

### Task 5.1: Implement Depthwise Separable Conv Block
**Description:** Create `src/model.py` with DS-Conv building block.
**Actions:**
- Function `depthwise_separable_block(x, filters, kernel_size)`
- DepthwiseConv2D + BatchNorm + ReLU
- PointwiseConv2D (1x1) + BatchNorm + ReLU
- Return output tensor

**Validation:**
- Output shape is correct
- Block is trainable
- Unit tests in `tests/test_model.py`

---

### Task 5.2: Implement Full DS-CNN Architecture
**Description:** Add `create_ds_cnn_model(input_shape, num_classes)` to `src/model.py`.
**Actions:**
- Input: (40, 98, 1)
- Initial Conv2D layer
- 4x Depthwise Separable blocks
- GlobalAveragePooling2D
- Dense output layer (sigmoid for binary)

**Validation:**
- Model compiles without errors
- `model.summary()` shows < 50,000 parameters
- Input/output shapes are correct
- Unit tests included

---

### Task 5.3: Create Model Configuration System
**Description:** Add `src/config.py` with hyperparameter configuration.
**Actions:**
- Define dataclass/dict for model config
- Include: input_shape, num_filters, num_blocks, dropout_rate
- Support loading from YAML/JSON file

**Validation:**
- Default config creates working model
- Config can be modified and saved
- Unit tests included

---

### Task 5.4: Implement Training Loop
**Description:** Create `src/training.py` with training function.
**Actions:**
- Function `train_model(model, train_ds, val_ds, config)`
- Compile with Adam optimizer, binary crossentropy loss
- Add callbacks: EarlyStopping, ModelCheckpoint, TensorBoard
- Return training history

**Validation:**
- Training runs without errors
- Loss decreases over epochs
- Checkpoints are saved
- Unit tests in `tests/test_training.py`

---

### Task 5.5: Implement Training Metrics and Logging
**Description:** Add custom metrics to `src/training.py`.
**Actions:**
- Track: accuracy, precision, recall, F1-score
- Log to TensorBoard
- Save training history to JSON

**Validation:**
- All metrics are computed correctly
- TensorBoard logs are readable
- History file is valid JSON
- Unit tests included

---

### Task 5.6: Implement Hard Negative Evaluation
**Description:** Add `evaluate_hard_negatives(model, hard_negative_dir)` to `src/training.py`.
**Actions:**
- Load model and hard negative test set
- Compute predictions
- Calculate false positive rate specifically for hard negatives
- Return detailed report

**Validation:**
- FPR is calculated correctly
- Report includes per-sample predictions
- Threshold can be adjusted
- Unit tests included

---

### Task 5.7: Create Training Script
**Description:** Create `scripts/train_model.py` as main entry point.
**Actions:**
- Parse command line arguments (config file, data dir, etc.)
- Load datasets
- Create and train model
- Evaluate on test set (including hard negatives)
- Save final model

**Validation:**
- Script runs end-to-end without errors
- Model achieves > 90% accuracy
- Hard negative FPR < 10%
- Final model is saved correctly

---

### Task 5.8: Implement TFLite Conversion
**Description:** Create `src/export.py` with TFLite conversion.
**Actions:**
- Function `convert_to_tflite(model_path, output_path, quantize=False)`
- Convert Keras model to TFLite
- Optional: apply integer quantization

**Validation:**
- TFLite file is created
- File size is reasonable (< 500KB for quantized)
- Unit tests in `tests/test_export.py`

---

### Task 5.9: Implement TFLite Validation
**Description:** Add `validate_tflite(tflite_path, test_data)` to `src/export.py`.
**Actions:**
- Load TFLite model
- Run inference on test samples
- Compare outputs with original Keras model
- Report accuracy difference

**Validation:**
- TFLite model produces similar outputs to Keras model
- Accuracy drop < 1% (or < 2% for quantized)
- Inference runs without errors
- Unit tests included

---

### Task 5.10: Create Export Script
**Description:** Create `scripts/export_model.py` as main entry point.
**Actions:**
- Load trained Keras model
- Convert to TFLite (with and without quantization)
- Validate both versions
- Save to `models/` directory

**Validation:**
- Both TFLite files created
- Validation passes for both
- Files saved with clear naming

---

## Stage 6: Real-Time Inference Engine

### Task 6.1: Implement Ring Buffer
**Description:** Create `src/ring_buffer.py` with audio buffer class.
**Actions:**
- Class `RingBuffer(capacity_samples)`
- Method `push(audio_chunk)` - adds new audio, removes old
- Method `get()` - returns current buffer contents
- Thread-safe implementation

**Validation:**
- Buffer maintains fixed size
- FIFO behavior verified
- Sine wave test: output matches expected shifted wave
- Unit tests in `tests/test_ring_buffer.py`

---

### Task 6.2: Implement Audio Input Stream
**Description:** Create `src/audio_input.py` with microphone capture.
**Actions:**
- Class `AudioInputStream(sample_rate, chunk_size)`
- Use PyAudio for microphone access
- Callback-based audio capture
- Method to get audio chunks

**Validation:**
- Captures audio from microphone
- Sample rate is correct
- No buffer overflows
- Unit tests with mock audio

---

### Task 6.3: Implement TFLite Inference Wrapper
**Description:** Create `src/inference.py` with TFLite inference class.
**Actions:**
- Class `WakeWordDetector(model_path)`
- Method `predict(mfcc_features) -> float`
- Load interpreter once, reuse for predictions
- Handle input/output tensor details

**Validation:**
- Loads TFLite model correctly
- Returns probability in [0, 1]
- Inference time < 50ms
- Unit tests in `tests/test_inference.py`

---

### Task 6.4: Implement Latency Benchmarking
**Description:** Add `benchmark_inference(detector, num_runs)` to `src/inference.py`.
**Actions:**
- Run inference multiple times
- Measure preprocessing time
- Measure inference time
- Report statistics (mean, std, max)

**Validation:**
- Total latency < 50ms on target hardware
- Results are consistent
- Report is clear and informative

---

### Task 6.5: Implement Smoothing/Debouncing Logic
**Description:** Create `src/smoothing.py` with detection smoother.
**Actions:**
- Class `DetectionSmoother(threshold, consecutive_required)`
- Method `update(score) -> bool`
- Only trigger if score > threshold for N consecutive windows
- Cooldown period after trigger

**Validation:**
- Single spike doesn't trigger
- Consistent high scores do trigger
- Cooldown prevents repeated triggers
- Unit tests in `tests/test_smoothing.py`

---

### Task 6.6: Implement Sliding Window Processor
**Description:** Create `src/sliding_window.py` combining all components.
**Actions:**
- Class `SlidingWindowProcessor(detector, buffer, smoother, window_interval_ms=100)`
- Method `process()` - extract buffer, preprocess, infer, smooth
- Callback on wake word detection

**Validation:**
- Processes at correct interval (every 100ms)
- Detection callback fires correctly
- No memory leaks over time
- Unit tests with mock components

---

### Task 6.7: Create Real-Time Inference Script
**Description:** Create `scripts/run_inference.py` as main entry point.
**Actions:**
- Initialize all components
- Start audio capture
- Process in sliding window fashion
- Print "WAKE WORD DETECTED!" when triggered
- Support graceful shutdown (Ctrl+C)

**Validation:**
- Script runs continuously without errors
- Detects wake word when spoken
- Does not trigger on silence or background noise
- Clean shutdown

---

### Task 6.8: Implement Performance Monitoring
**Description:** Add real-time performance stats to `scripts/run_inference.py`.
**Actions:**
- Track CPU usage
- Track inference latency
- Display stats periodically
- Warn if latency exceeds threshold

**Validation:**
- Stats are accurate
- No significant performance impact from monitoring
- Warnings appear when appropriate

---

## Stage 7: Sim2Real Calibration

### Task 7.1: Implement Failure Logging System
**Description:** Create `src/failure_logger.py` for collecting failures.
**Actions:**
- Class `FailureLogger(output_dir)`
- Method `log_false_negative(audio_buffer)` - wake word missed
- Method `log_false_positive(audio_buffer)` - false activation
- Save with timestamp and category

**Validation:**
- Audio files saved correctly
- Filenames include timestamp and category
- Files are valid WAV format
- Unit tests in `tests/test_failure_logger.py`

---

### Task 7.2: Add Keyboard Controls to Inference Script
**Description:** Modify `scripts/run_inference.py` to handle key presses.
**Actions:**
- 'F' key: log current buffer as false negative
- 'N' key: log current buffer as false positive
- Display instructions on startup
- Confirm when file is saved

**Validation:**
- Key presses are detected
- Correct audio is saved
- User feedback is clear

---

### Task 7.3: Implement Transfer Learning Module
**Description:** Create `src/fine_tuning.py` with transfer learning functions.
**Actions:**
- Function `prepare_for_fine_tuning(model, freeze_layers)`
- Freeze bottom layers (feature extractors)
- Keep top layers trainable
- Reduce learning rate

**Validation:**
- Frozen layers don't update during training
- Top layers are trainable
- Model still produces valid outputs
- Unit tests in `tests/test_fine_tuning.py`

---

### Task 7.4: Implement Fine-Tuning Data Loader
**Description:** Add `create_fine_tuning_dataset(failures_dir, synthetic_dir)` to `src/fine_tuning.py`.
**Actions:**
- Load failure samples
- Load subset of synthetic data (for regularization)
- Balance and combine datasets
- Return tf.data.Dataset

**Validation:**
- Dataset includes both failure and synthetic samples
- Class balance is appropriate
- Dataset is compatible with model
- Unit tests included

---

### Task 7.5: Create Fine-Tuning Script
**Description:** Create `scripts/fine_tune_model.py` as main entry point.
**Actions:**
- Load pre-trained model
- Prepare for fine-tuning
- Load failure + synthetic data
- Train for few epochs
- Evaluate and save

**Validation:**
- Script runs end-to-end
- Model improves on failure cases
- Original performance maintained (no catastrophic forgetting)
- New model saved correctly

---

### Task 7.6: Create Full Pipeline Integration Test
**Description:** Create `tests/test_integration.py` for end-to-end testing.
**Actions:**
- Test full flow: text -> TTS -> augmentation -> preprocessing -> training -> inference
- Use small subset of data for speed
- Verify all components work together

**Validation:**
- Integration test passes
- All stages produce expected outputs
- No errors in the pipeline

---

### Task 7.7: Create Project Documentation
**Description:** Update project documentation for users.
**Actions:**
- Update README.md with:
  - Project overview
  - Installation instructions
  - Usage examples
  - Configuration options
- Add inline documentation to key modules

**Validation:**
- README is clear and complete
- Instructions can be followed by new users
- All scripts have help messages (--help)

---

### Task 7.8: Create Demo Script
**Description:** Create `scripts/demo.py` for showcasing the system.
**Actions:**
- Generate sample wake word with TTS
- Show augmentation effects
- Run inference on sample
- Display visualizations

**Validation:**
- Demo runs without errors
- Output is informative and visual
- Demonstrates key capabilities

---

## Stage 8: End-to-End Automation

### Task 8.1: Create End-to-End Training Script
**Description:** Create `scripts/e2e_train.py` as the full automation entry point.
**Actions:**
- Accept target wake phrase and output root
- Mine hard/easy negatives from the wordlist
- Synthesize audio with offline TTS plus optional online providers (Azure/AWS)
- Apply augmentation and build train/val/test splits
- Train the DS-CNN model and report evaluation metrics
- Retry with additional data when target metrics are not met

**Validation:**
- `python scripts/e2e_train.py "Hi Siri" --online-tts none` completes a smoke run
- Artifacts land under `e2e_runs/<phrase-slug>/`
- Azure mode fails fast with a clear error if credentials are missing

---

## Summary

Total tasks: 62

**Stage 1 (Infrastructure):** 7 tasks
**Stage 2 (Text Generation):** 7 tasks
**Stage 3 (Audio Pipeline):** 14 tasks
**Stage 4 (Feature Engineering):** 7 tasks
**Stage 5 (Model Development):** 10 tasks
**Stage 6 (Real-Time Inference):** 8 tasks
**Stage 7 (Calibration & Docs):** 8 tasks
**Stage 8 (End-to-End Automation):** 1 task

Each task is designed to be:
- Self-contained with clear inputs/outputs
- Testable with specific validation criteria
- Small enough to implement in one focused session
- Building on previous tasks in sequence
