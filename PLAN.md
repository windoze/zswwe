# Master Implementation Plan for the **Zero-Sample Wake Word Engine**.

### **Project Architecture Overview**

* **Objective:** specific wake word detection (e.g., "Hi Siri") using 99% synthetic data.
* **Core Tech:** Synthetic Data Generation (TTS + RIR), Hard Negative Mining (Phonetic Embeddings), DS-CNN (Depthwise Separable CNN).
* **Target Output:** A `.tflite` model and a Python inference script.

---

### **Stage 1: Infrastructure & Resource Acquisition**

**Goal:** specific environment setup and downloading necessary "acoustic textures" (noise/reverb).

* **1.1. Dependency Installation**
* **Action:** Create a virtual environment and install core libraries.
* **Libs:** `tensorflow`, `librosa`, `g2p_en`, `audiomentations`, `pydub`, `soundfile`, `gTTS`, `scikit-learn`, `pyaudio`.
* **Validation:** Run a script to import all libraries and print their versions.


* **1.2. Acoustic Dataset Acquisition**
* **Action:** Write a script to download and unzip essential environmental sounds.
* **Resources:**
* *Background Noise:* [Google Speech Commands (background_noise folder)](https://www.google.com/search?q=http://download.tensorflow.org/data/speech_commands_v0.02.tar.gz)
* *Reverb (RIR):* [OpenSLR or MIT RIR Survey](https://mcdermottlab.mit.edu/Reverb/IR_Survey.html)


* **Validation:** Script checks directory structure and ensures `.wav` files exist and are readable (duration check > 0s).



---

### **Stage 2: The "Adversarial" Text Generator**

**Goal:** Generate the *text lists* needed for training. We cannot just use random words; we need phonetically similar words to force the model to be precise.

* **2.1. Phonetic Embedding Script**
* **Action:** Implement the G2P (Grapheme-to-Phoneme) search logic.
* **Logic:**

1. Convert Target Wake Word (e.g., "Hi Siri") to phonemes using `g2p_en`.
2. Scan a standard English word list (e.g., `google-10000-english`).
3. Calculate Levenshtein distance on *phonemes*.


* **Output:** Three lists:
* `positives`: ["Hi Siri"]
* `hard_negatives`: ["Hi Silly", "Hi Serious", "High Ceiling", "Hi Seele"] (Distance  2)
* `easy_negatives`: ["The weather", "Open door"] (Random words)


* **Validation:** Run the script with "Hi Siri" and assert that "Hi Serious" appears in the `hard_negatives` list.



---

### **Stage 3: Synthetic Audio Pipeline (The Data Factory)**

**Goal:** Convert text lists into "Sim2Real" audio files.

* **3.1. Clean TTS Generation**
* **Action:** Create a function `generate_clean_tts(text, filename)`.
* **Method:** Use `gTTS` (Google TTS) and `pyttsx3` (Offline TTS) to get voice variety. Iterate through the lists from Stage 2.
* **Validation:** Check that generated files are not empty and have valid audio headers.


* **3.2. Acoustic Simulation (The "Room" Effect)**
* **Action:** Implement the `audiomentations` pipeline.
* **Pipeline Config:**
* `ApplyImpulseResponse` (p=0.8): Convolve with MIT RIRs.
* `AddBackgroundNoise` (p=0.8): Mix with Google Background Noise (SNR 5dB - 20dB).
* `AirAbsorption` (p=0.5): Simulate distance.


* **Validation:** Generate a spectrogram comparison image: Top (Clean TTS) vs Bottom (Augmented). The Augmented one must show "smearing" (reverb) and "static" (noise).


* **3.3. Dataset Balancing & Splitting**
* **Action:** Organize files into folders: `dataset/train/wake_word`, `dataset/train/not_wake_word`.
* **Ratio Rule:** Ensure 50% Positive, 50% Negative (composed of 25% Hard Negatives + 25% Noise/Silence).
* **Validation:** Script counts files in each folder and asserts the ratio is correct. Split into Train (80%) / Val (10%) / Test (10%) to prevent leakage.



---

### **Stage 4: Feature Engineering (Pre-Processing)**

**Goal:** Prepare data for the Neural Network.

* **4.1. MFCC Extraction Pipeline**
* **Action:** specific function to load audio  resample (16kHz)  compute MFCC.
* **Params:** Sample Rate: 16000, MFCCs: 40, FFT Window: 30ms, Hop Length: 10ms.
* **Input shape:** Fix audio length to exactly 1 second (pad with zeros or crop).
* **Validation:** Assert output tensor shape is always `(40, 98, 1)` (or similar fixed dimensions) regardless of input audio length.


* **4.2. TF.Data Pipeline (High Performance)**
* **Action:** Create a `tf.data.Dataset` generator that loads files on the fly (mapping the MFCC function) to avoid running out of RAM.
* **Validation:** Benchmark the data loader; ensure it yields a batch of `(batch_size, 40, 98, 1)` tensors without crashing.



---

### **Stage 5: Model Development (DS-CNN)**

**Goal:** Build a model that is accurate but small enough for edge devices.

* **5.1. Architecture Definition**
* **Action:** Implement a **Depthwise Separable CNN** in Keras.
* **Structure:**

1. `Conv2D` (Standard)
2. `DepthwiseConv2D` + `PointwiseConv2D` (Separable blocks) x 4 layers.
3. `GlobalAveragePooling`
4. `Dense` (Softmax/Sigmoid)


* **Validation:** Print `model.summary()`. Assert total parameters < 50,000 (for efficiency).


* **5.2. Training & Evaluation**
* **Action:** Train for ~30-50 epochs. Use `EarlyStopping`.
* **Crucial Step:** Evaluate specifically on the `test_hard_negatives` set.
* **Validation:**
* Overall Accuracy > 90%.
* **False Positive Rate on "Hi Seele" must be < 10%.** If higher, return to Stage 3 and generate *more* hard negatives (Negative Weighting).




* **5.3. Quantization & Export**
* **Action:** Convert model to `.tflite`. Apply integer quantization (optional) for 4x speedup.
* **Validation:** Load the `.tflite` model back into Python and run inference on one sample to ensure the export didn't break the weights.



---

### **Stage 6: Real-Time Inference Engine**

**Goal:** The actual application that listens to the microphone.

* **6.1. Ring Buffer Implementation**
* **Action:** Create a class that holds the last 1 second of audio. New audio pushes old audio out.
* **Validation:** Feed a known sine wave into the buffer; ensure the output array matches the shifted sine wave.


* **6.2. Sliding Window Inference**
* **Action:** Every 0.1s (100ms), extract the buffer  MFCC  TFLite Interpreter  Score.
* **Validation:** Latency check. The whole process (Preprocessing + Inference) must take < 50ms on the target CPU.


* **6.3. Smoothing Logic**
* **Action:** Implement "Debouncing". Trigger only if `score > 0.8` for `2` consecutive windows.
* **Validation:** Play a recording of the wake word into the microphone; assert the "Wake" flag prints exactly once (not stuttering on/off).



---

### **Stage 7: Sim2Real Calibration (The Feedback Loop)**

**Goal:** User-specific fine-tuning.

* **7.1. Failure Collection Mode**
* **Action:** Add a key-press function to the inference script: "Press 'F' if I failed to hear you." "Press 'N' if I woke up accidentally."
* **Result:** Saves the raw 1-second audio buffer to a `failures/` folder.
* **Validation:** Verify audio files in `failures/` sound correct.


* **7.2. Retraining Script**
* **Action:** A script that loads the pre-trained model, freezes the bottom layers, and fine-tunes on the `failures/` folder + a subset of synthetic data.