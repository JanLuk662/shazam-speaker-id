"""Wszystkie ścieżki i parametry w jednym miejscu."""
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent

# Dane i baza
REPO_DIR = PROJECT_ROOT / "shazam-speaker-id"
DATA_DIR = REPO_DIR / "data"
TEST_DATA_DIR = REPO_DIR / "data_test"
DATABASE_PATH = REPO_DIR / "speaker_embeddings.npz"

# Model
WESPEAKER_REPO_DIR = PROJECT_ROOT / "wespeaker_repo"
MODEL_DIR = PROJECT_ROOT / "pretrained_models" / "campplus"
HF_REPO_ID = "Wespeaker/wespeaker-voxceleb-campplus"

# Audio
SAMPLE_RATE = 16000
MIN_SPEECH_SEC = 0.5

# Strumień
WINDOW_SEC = 5.0
STEP_SEC = 1.0
MIN_INFER_SEC = 2.0
