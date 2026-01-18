#!/usr/bin/env python3
import argparse
import os
import random
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, Iterable, List, Tuple

import librosa
import numpy as np
import soundfile as sf

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in os.sys.path:
    os.sys.path.insert(0, str(ROOT))

from src.audio_augmentation import add_background_noise, apply_reverb
from src.audio_processing import fix_length, preprocess_audio
from src.model import create_ds_cnn_model
from src.training import train_model
from src.data_pipeline import create_dataset
from src.negative_mining import find_hard_negatives, generate_easy_negatives
from src.phonetics import phoneme_distance, text_to_phonemes
from src.tts_generator import generate_gtts, generate_pyttsx3


TARGET_SR = 16000
TARGET_SAMPLES = TARGET_SR


def _slugify(text: str) -> str:
    return "".join(ch.lower() if ch.isalnum() else "_" for ch in text).strip("_")


@dataclass
class Voice:
    name: str
    provider: str
    synthesize: Callable[[str], np.ndarray]


class VoiceSampler:
    def __init__(self, voices: List[Voice], rng: random.Random):
        self._voices = voices
        self._rng = rng
        self._pool: List[Voice] = []

    def next(self) -> Voice:
        if not self._pool:
            self._pool = self._voices[:]
            self._rng.shuffle(self._pool)
        return self._pool.pop()


def _load_audio(path: Path) -> np.ndarray:
    audio, _ = librosa.load(path, sr=TARGET_SR, mono=True)
    return audio.astype(np.float32)


def _random_segment(audio: np.ndarray, length: int, rng: random.Random) -> np.ndarray:
    if audio.size <= length:
        return fix_length(audio, length)
    start = rng.randint(0, audio.size - length)
    return audio[start : start + length]


def _apply_augmentations(
    audio: np.ndarray,
    rng: random.Random,
    noise_paths: List[Path],
    rir_paths: List[Path],
) -> np.ndarray:
    if rng.random() < 0.9:
        n_steps = rng.uniform(-3.0, 3.0)
        audio = librosa.effects.pitch_shift(audio, sr=TARGET_SR, n_steps=n_steps)
    if rng.random() < 0.9:
        rate = rng.uniform(0.85, 1.15)
        audio = librosa.effects.time_stretch(audio, rate=rate)
    if rir_paths and rng.random() < 0.8:
        audio = apply_reverb(audio, str(rng.choice(rir_paths)))
    if noise_paths and rng.random() < 0.9:
        audio = add_background_noise(audio, str(rng.choice(noise_paths)), snr_db=rng.uniform(0, 15))
    return fix_length(audio, TARGET_SAMPLES)


def _sample_noise_only(
    rng: random.Random, noise_paths: List[Path], rir_paths: List[Path]
) -> np.ndarray:
    noise_path = rng.choice(noise_paths)
    noise = _load_audio(noise_path)
    noise = _random_segment(noise, TARGET_SAMPLES, rng)
    if rir_paths and rng.random() < 0.5:
        noise = apply_reverb(noise, str(rng.choice(rir_paths)))
    return fix_length(noise, TARGET_SAMPLES)


def _tts_gtts_factory(tld: str) -> Callable[[str], np.ndarray]:
    def _synthesize(text: str) -> np.ndarray:
        tmp_path = Path(f".tmp_gtts_{tld}_{int(time.time() * 1000)}.wav")
        try:
            if not generate_gtts(text, str(tmp_path), tld=tld):
                raise RuntimeError("gTTS generation failed")
            audio = _load_audio(tmp_path)
            return fix_length(audio, TARGET_SAMPLES)
        finally:
            if tmp_path.exists():
                tmp_path.unlink()

    return _synthesize


def _tts_pyttsx3_factory(voice_id: int) -> Callable[[str], np.ndarray]:
    def _synthesize(text: str) -> np.ndarray:
        tmp_path = Path(f".tmp_pyttsx3_{voice_id}_{int(time.time() * 1000)}.wav")
        try:
            if not generate_pyttsx3(text, str(tmp_path), voice_id=voice_id):
                raise RuntimeError("pyttsx3 generation failed")
            audio = _load_audio(tmp_path)
            return fix_length(audio, TARGET_SAMPLES)
        finally:
            if tmp_path.exists():
                tmp_path.unlink()

    return _synthesize


def _tts_aws_factory(voice_id: str) -> Callable[[str], np.ndarray]:
    def _synthesize(text: str) -> np.ndarray:
        try:
            import boto3
        except ImportError as exc:
            raise ImportError("boto3 is required for AWS Polly") from exc
        polly = boto3.client("polly")
        response = polly.synthesize_speech(
            Text=text,
            VoiceId=voice_id,
            OutputFormat="pcm",
            SampleRate=str(TARGET_SR),
        )
        audio_stream = response.get("AudioStream")
        if audio_stream is None:
            raise RuntimeError("AWS Polly returned no audio stream")
        pcm = audio_stream.read()
        audio = np.frombuffer(pcm, dtype=np.int16).astype(np.float32) / 32768.0
        return fix_length(audio, TARGET_SAMPLES)

    return _synthesize


def _build_voice_pool(require_aws: bool) -> List[Voice]:
    voices: List[Voice] = []

    gtts_tlds = [
        "com",
        "co.uk",
        "com.au",
        "ca",
        "ie",
        "co.in",
        "co.za",
        "com.ng",
    ]
    for tld in gtts_tlds:
        voices.append(Voice(name=f"gtts-{tld}", provider="google", synthesize=_tts_gtts_factory(tld)))

    try:
        import pyttsx3

        engine = pyttsx3.init()
        engine_voices = engine.getProperty("voices") or []
        for idx, voice in enumerate(engine_voices):
            voices.append(
                Voice(name=f"pyttsx3-{voice.id}", provider="mac", synthesize=_tts_pyttsx3_factory(idx))
            )
    except Exception:
        pass

    aws_voice_ids = []
    env_voice_ids = os.environ.get("AWS_POLLY_VOICE_IDS")
    if env_voice_ids:
        aws_voice_ids = [voice.strip() for voice in env_voice_ids.split(",") if voice.strip()]

    if aws_voice_ids:
        for voice_id in aws_voice_ids:
            voices.append(Voice(name=f"polly-{voice_id}", provider="aws", synthesize=_tts_aws_factory(voice_id)))
    elif require_aws:
        raise RuntimeError(
            "AWS Polly voices required. Set AWS_ACCESS_KEY_ID/AWS_SECRET_ACCESS_KEY/"
            "AWS_DEFAULT_REGION and AWS_POLLY_VOICE_IDS (comma-separated) in .envrc."
        )

    unique = {(voice.provider, voice.name): voice for voice in voices}
    voices = list(unique.values())
    if len(voices) < 8:
        raise RuntimeError(f"Need at least 8 voices. Found {len(voices)}.")
    return voices


def _phrase_pool(
    phrase: str, wordlist: List[str], hard_min: int, easy_min: int
) -> Tuple[List[str], List[str]]:
    hard = find_hard_negatives(phrase, wordlist, max_distance=2)
    if len(hard) < hard_min:
        target_phonemes = text_to_phonemes(phrase)
        rng = random.Random(123)
        candidates = []
        for _ in range(2000):
            words = rng.sample(wordlist, 2)
            candidate = " ".join(words)
            distance = phoneme_distance(target_phonemes, text_to_phonemes(candidate))
            if distance <= 3:
                candidates.append(candidate)
        hard.extend(candidates)
    hard = hard or [phrase.replace(",", "") + "x"]

    easy = generate_easy_negatives(wordlist, count=max(easy_min, 20), target_phrase=phrase)
    if not easy:
        easy = [w for w in wordlist[:100] if w]
    return hard, easy


def _generate_samples(
    output_dir: Path,
    phrase_pool: Iterable[str],
    count: int,
    sampler: VoiceSampler,
    rng: random.Random,
    noise_paths: List[Path],
    rir_paths: List[Path],
    ambient_only: bool = False,
    ensure_total: bool = False,
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    phrase_pool = list(phrase_pool)
    cache: Dict[Tuple[str, str], np.ndarray] = {}

    existing = len(list(output_dir.glob("*.wav")))
    if ensure_total and existing >= count:
        return
    target = count - existing if ensure_total else count
    log_every = max(1, target // 10)
    if target:
        print(f"Generating {target} samples in {output_dir} (existing {existing})...")
    for idx in range(existing, existing + target):
        if ambient_only:
            audio = _sample_noise_only(rng, noise_paths, rir_paths)
            out_path = output_dir / f"ambient_{idx:06d}.wav"
            sf.write(out_path, audio, TARGET_SR)
            if (idx - existing + 1) % log_every == 0 or (idx + 1) == existing + target:
                print(f"  {idx - existing + 1}/{target} samples")
            continue

        phrase = rng.choice(phrase_pool)
        voice = sampler.next()
        key = (voice.name, phrase)
        if key not in cache:
            cache[key] = voice.synthesize(phrase)
        audio = _apply_augmentations(cache[key], rng, noise_paths, rir_paths)
        out_path = output_dir / f"{_slugify(phrase)}_{idx:06d}.wav"
        sf.write(out_path, audio, TARGET_SR)
        if (idx - existing + 1) % log_every == 0 or (idx + 1) == existing + target:
            print(f"  {idx - existing + 1}/{target} samples")


def _evaluate_model(model_path: Path, test_dir: Path, threshold: float = 0.5) -> Dict[str, float]:
    if model_path.suffix == ".tflite":
        from src.inference import WakeWordDetector

        detector = WakeWordDetector(model_path)

        def _predict(features: np.ndarray) -> float:
            return detector.predict(features)

    else:
        import tensorflow as tf
        from src.metrics import f1_score

        model = tf.keras.models.load_model(
            model_path, custom_objects={"f1_score": f1_score}
        )

        def _predict(features: np.ndarray) -> float:
            batch = np.expand_dims(features, axis=0)
            return float(model.predict(batch, verbose=0)[0][0])
    pos_files = list((test_dir / "wake_word").rglob("*.wav"))
    neg_files = list((test_dir / "not_wake_word").rglob("*.wav"))

    tp = fp = tn = fn = 0
    for path in pos_files:
        features = preprocess_audio(str(path))
        score = _predict(features)
        if score >= threshold:
            tp += 1
        else:
            fn += 1
    for path in neg_files:
        features = preprocess_audio(str(path))
        score = _predict(features)
        if score >= threshold:
            fp += 1
        else:
            tn += 1

    def safe_div(num: float, den: float) -> float:
        return num / den if den else 0.0

    precision_pos = safe_div(tp, tp + fp)
    recall_pos = safe_div(tp, tp + fn)
    f1_pos = safe_div(2 * precision_pos * recall_pos, precision_pos + recall_pos)
    accuracy_pos = safe_div(tp, tp + fn)

    precision_neg = safe_div(tn, tn + fn)
    recall_neg = safe_div(tn, tn + fp)
    f1_neg = safe_div(2 * precision_neg * recall_neg, precision_neg + recall_neg)
    accuracy_neg = safe_div(tn, tn + fp)

    overall_acc = safe_div(tp + tn, tp + tn + fp + fn)
    fpr = safe_div(fp, fp + tn)

    return {
        "overall_accuracy": overall_acc,
        "positive_accuracy": accuracy_pos,
        "positive_precision": precision_pos,
        "positive_recall": recall_pos,
        "positive_f1": f1_pos,
        "negative_accuracy": accuracy_neg,
        "negative_precision": precision_neg,
        "negative_recall": recall_neg,
        "negative_f1": f1_neg,
        "false_positive_rate": fpr,
        "tp": float(tp),
        "tn": float(tn),
        "fp": float(fp),
        "fn": float(fn),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="End-to-end training for a wake phrase.")
    parser.add_argument("phrase", help="Target wake phrase (e.g., 'Hi, Alexa').")
    parser.add_argument("--wordlist", default="data/wordlist.txt", help="Path to wordlist.")
    parser.add_argument("--output-root", default="e2e_runs", help="Output root for datasets/models.")
    parser.add_argument("--train-total", type=int, default=20000, help="Training sample count.")
    parser.add_argument("--test-total", type=int, default=2000, help="Test sample count.")
    parser.add_argument("--max-rounds", type=int, default=2, help="Max retraining rounds.")
    parser.add_argument(
        "--smoke",
        action="store_true",
        help="Run a small-scale flow for quick validation.",
    )
    parser.add_argument(
        "--allow-missing-aws",
        action="store_true",
        help="Allow running without AWS Polly voices (not recommended).",
    )
    parser.add_argument("--threshold", type=float, default=0.5, help="Detection threshold.")
    args = parser.parse_args()

    rng = random.Random(1337)
    phrase = args.phrase.strip()
    wordlist = [line.strip() for line in Path(args.wordlist).read_text().splitlines() if line.strip()]

    noise_paths = list(Path("data/noise").rglob("*.wav"))
    rir_paths = list(Path("data/rir").rglob("*.wav"))
    if not noise_paths or not rir_paths:
        raise RuntimeError("Noise/RIR resources missing. Check data/noise and data/rir.")

    voices = _build_voice_pool(require_aws=not args.allow_missing_aws)
    sampler = VoiceSampler(voices, rng)

    hard_phrases, easy_phrases = _phrase_pool(phrase, wordlist, hard_min=100, easy_min=100)

    if args.smoke:
        args.train_total = min(args.train_total, 2000)
        args.test_total = min(args.test_total, 200)
        args.max_rounds = 1

    train_counts = {
        "positive": int(args.train_total * 0.5),
        "hard": int(args.train_total * 0.25),
        "easy": int(args.train_total * 0.125),
        "ambient": args.train_total - int(args.train_total * 0.5) - int(args.train_total * 0.25) - int(args.train_total * 0.125),
    }
    test_counts = {
        "positive": int(args.test_total * 0.5),
        "hard": int(args.test_total * 0.25),
        "easy": int(args.test_total * 0.125),
        "ambient": args.test_total - int(args.test_total * 0.5) - int(args.test_total * 0.25) - int(args.test_total * 0.125),
    }

    run_slug = _slugify(phrase)
    output_root = Path(args.output_root) / run_slug
    dataset_dir = output_root / "dataset"
    model_dir = output_root / "models"
    dataset_dir.mkdir(parents=True, exist_ok=True)
    model_dir.mkdir(parents=True, exist_ok=True)

    for round_idx in range(1, args.max_rounds + 1):
        print(f"Round {round_idx}/{args.max_rounds}")
        print("Preparing datasets...")
        for split in ("train", "val"):
            (dataset_dir / split / "wake_word").mkdir(parents=True, exist_ok=True)
            (dataset_dir / split / "not_wake_word").mkdir(parents=True, exist_ok=True)

        (dataset_dir / "test" / "wake_word").mkdir(parents=True, exist_ok=True)
        (dataset_dir / "test" / "not_wake_word").mkdir(parents=True, exist_ok=True)

        # Generate train/val
        val_ratio = 0.1
        for split, ratio in (("train", 1 - val_ratio), ("val", val_ratio)):
            print(f"Generating {split} split...")
            split_counts = {k: int(v * ratio) for k, v in train_counts.items()}
            _generate_samples(
                dataset_dir / split / "wake_word",
                [phrase],
                split_counts["positive"],
                sampler,
                rng,
                noise_paths,
                rir_paths,
            )
            negatives = split_counts["hard"] + split_counts["easy"] + split_counts["ambient"]
            if negatives:
                _generate_samples(
                    dataset_dir / split / "not_wake_word",
                    hard_phrases,
                    split_counts["hard"],
                    sampler,
                    rng,
                    noise_paths,
                    rir_paths,
                )
                _generate_samples(
                    dataset_dir / split / "not_wake_word",
                    easy_phrases,
                    split_counts["easy"],
                    sampler,
                    rng,
                    noise_paths,
                    rir_paths,
                )
                _generate_samples(
                    dataset_dir / split / "not_wake_word",
                    ["ambient"],
                    split_counts["ambient"],
                    sampler,
                    rng,
                    noise_paths,
                    rir_paths,
                    ambient_only=True,
            )

        # Generate test
        print("Generating test split...")
        _generate_samples(
            dataset_dir / "test" / "wake_word",
            [phrase],
            test_counts["positive"],
            sampler,
            rng,
            noise_paths,
            rir_paths,
            ensure_total=True,
        )
        _generate_samples(
            dataset_dir / "test" / "not_wake_word",
            hard_phrases,
            test_counts["hard"],
            sampler,
            rng,
            noise_paths,
            rir_paths,
            ensure_total=True,
        )
        _generate_samples(
            dataset_dir / "test" / "not_wake_word",
            easy_phrases,
            test_counts["easy"],
            sampler,
            rng,
            noise_paths,
            rir_paths,
            ensure_total=True,
        )
        _generate_samples(
            dataset_dir / "test" / "not_wake_word",
            ["ambient"],
            test_counts["ambient"],
            sampler,
            rng,
            noise_paths,
            rir_paths,
            ambient_only=True,
            ensure_total=True,
        )

        print("Training model...")
        train_ds = create_dataset(dataset_dir, batch_size=32, subset="train", cache=False)
        val_ds = create_dataset(dataset_dir, batch_size=32, subset="val", cache=False)
        model = create_ds_cnn_model()
        train_model(model, train_ds, val_ds, epochs=15, output_dir=model_dir, run_name="wake_word")

        model_path = model_dir / "wake_word.keras"
        print("Evaluating model on test set...")
        metrics = _evaluate_model(model_path, dataset_dir / "test", threshold=args.threshold)
        print("Evaluation metrics:")
        for key, value in metrics.items():
            print(f"- {key}: {value:.4f}")

        if metrics["positive_accuracy"] >= 0.98 and metrics["false_positive_rate"] <= 0.01:
            print("Target metrics achieved.")
            return 0

        print("Target metrics not reached; generating additional data and retraining.")
        train_counts = {k: int(v * 1.2) for k, v in train_counts.items()}

    print("Max rounds reached without meeting target metrics.")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
