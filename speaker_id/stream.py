"""Bufor kołowy i identyfikacja strumieniowa. Bufor nie wymaga modeli (łatwy do testowania)."""
import time

import numpy as np
import librosa

from . import config


class CircularAudioBuffer:
    def __init__(self, sr=config.SAMPLE_RATE, window_sec=config.WINDOW_SEC,
                 step_sec=config.STEP_SEC, min_infer_sec=config.MIN_INFER_SEC):
        self.sr = sr
        self.capacity = int(window_sec * sr)
        self.step_samples = int(step_sec * sr)
        self.min_infer_samples = int(min_infer_sec * sr)
        self.reset()

    def reset(self):
        self.buffer = np.zeros(self.capacity, dtype=np.float32)
        self.write_ptr = 0
        self.samples_filled = 0
        self.samples_since_last_infer = 0

    def _preprocess(self, chunk, input_sr):
        data = np.asarray(chunk)
        if data.size == 0:
            return np.empty(0, dtype=np.float32)
        if np.issubdtype(data.dtype, np.integer):
            data = data.astype(np.float32) / float(np.iinfo(data.dtype).max)
        else:
            data = data.astype(np.float32)
        if data.ndim == 2:
            data = np.mean(data, axis=1 if data.shape[1] <= 2 else 0)
        else:
            data = data.reshape(-1)
        if input_sr != self.sr and len(data) > 0:
            data = librosa.resample(y=data, orig_sr=input_sr, target_sr=self.sr)
        return data.astype(np.float32)

    def add_chunk(self, chunk, input_sr=config.SAMPLE_RATE) -> bool:
        samples = self._preprocess(chunk, input_sr)
        n = len(samples)
        if n == 0:
            return False

        if n >= self.capacity:
            self.buffer[:] = samples[-self.capacity:]
            self.write_ptr = 0
            self.samples_filled = self.capacity
        else:
            end = self.write_ptr + n
            if end <= self.capacity:
                self.buffer[self.write_ptr:end] = samples
            else:
                first = self.capacity - self.write_ptr
                self.buffer[self.write_ptr:] = samples[:first]
                self.buffer[:n - first] = samples[first:]
            self.write_ptr = end % self.capacity
            self.samples_filled = min(self.capacity, self.samples_filled + n)

        self.samples_since_last_infer += n
        if self.samples_filled >= self.min_infer_samples and self.samples_since_last_infer >= self.step_samples:
            self.samples_since_last_infer %= self.step_samples
            return True
        return False

    def get_window(self):
        if self.samples_filled < self.capacity:
            return self.buffer[:self.samples_filled].copy()
        return np.concatenate((self.buffer[self.write_ptr:], self.buffer[:self.write_ptr]))


def process_stream_chunk(buf: CircularAudioBuffer, chunk, identifier, input_sr=config.SAMPLE_RATE) -> dict:
    """Zwraca status: 'buffering' | 'no_speech' | 'identified' oraz ranking."""
    from .model import NoSpeechError

    if not buf.add_chunk(chunk, input_sr=input_sr):
        return {"status": "buffering", "buffered_sec": buf.samples_filled / buf.sr, "results": []}

    window = buf.get_window()
    t0 = time.perf_counter()
    try:
        results = identifier.identify_array(window, sr=buf.sr)
    except NoSpeechError:
        return {"status": "no_speech", "buffered_sec": len(window) / buf.sr,
                "infer_time": time.perf_counter() - t0, "results": []}
    return {"status": "identified", "buffered_sec": len(window) / buf.sr,
            "infer_time": time.perf_counter() - t0, "results": results}
