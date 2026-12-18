"""Test identyfikacji (jak w notebooku).   python -m benchmarks.test_identification"""
from speaker_id.model import SpeakerEncoder
from speaker_id.database import get_database
from speaker_id.identifier import SpeakerIdentifier
from benchmarks.measure_rtf import TEST_AUDIO

encoder = SpeakerEncoder()
identifier = SpeakerIdentifier(encoder, get_database(encoder))

results = identifier.identify_file(TEST_AUDIO)
print("Wyniki identyfikacji:\n")
for r in results[:5]:
    print(f"{r['speaker']}: {r['similarity']:.4f}")
print("\nNajbardziej podobny mówca:")
print(results[0]["speaker"])
