"""Pomiar RTF (jak w notebooku).   python -m benchmarks.measure_rtf"""
import time

import librosa
import torch

from speaker_id import config
from speaker_id.model import SpeakerEncoder

TEST_AUDIO = config.TEST_DATA_DIR / "Robert_Lewandowski" / "Robert_Lewandowski_test.wav"


def measure_rtf(encoder, audio_path):
    audio, _ = librosa.load(str(audio_path), sr=config.SAMPLE_RATE, mono=True)
    duration = len(audio) / config.SAMPLE_RATE
    if duration == 0:
        raise ValueError("Nagranie jest puste!")

    if encoder.device == "cuda":
        torch.cuda.synchronize()
    start = time.perf_counter()
    encoder.embed_file(audio_path)
    if encoder.device == "cuda":
        torch.cuda.synchronize()
    processing_time = time.perf_counter() - start

    rtf = processing_time / duration
    print(f"Długość nagrania: {duration:.2f} s")
    print(f"Czas przetwarzania: {processing_time:.3f} s")
    print(f"RTF: {rtf:.4f}")
    return rtf


if __name__ == "__main__":
    measure_rtf(SpeakerEncoder(), TEST_AUDIO)
