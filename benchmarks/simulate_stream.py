"""Symulacja strumienia bez mikrofonu (jak w notebooku).   python -m benchmarks.simulate_stream"""
import librosa

from speaker_id import config
from speaker_id.model import SpeakerEncoder
from speaker_id.database import get_database
from speaker_id.identifier import SpeakerIdentifier
from speaker_id.stream import CircularAudioBuffer, process_stream_chunk
from benchmarks.measure_rtf import TEST_AUDIO

encoder = SpeakerEncoder()
identifier = SpeakerIdentifier(encoder, get_database(encoder))

test_signal, test_sr = librosa.load(TEST_AUDIO, sr=config.SAMPLE_RATE, mono=True)
chunk_size = int(0.25 * config.SAMPLE_RATE)  # paczki 250 ms
ring_buffer = CircularAudioBuffer()

for i in range(0, len(test_signal), chunk_size):
    chunk = test_signal[i:i + chunk_size]
    current_time_sec = (i + len(chunk)) / config.SAMPLE_RATE
    output = process_stream_chunk(ring_buffer, chunk, identifier, input_sr=test_sr)

    if output["status"] == "identified":
        top1 = output["results"][0]
        print(f"[t = {current_time_sec:5.2f} s | okno: {output['buffered_sec']:.1f} s | "
              f"czas inf.: {output['infer_time'] * 1000:.1f} ms] -> "
              f"{top1['speaker']} ({top1['similarity']:.4f})")
    elif output["status"] == "no_speech":
        print(f"[t = {current_time_sec:5.2f} s] -> Brak mowy (VAD)")
