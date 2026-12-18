"""Budowa, zapis i odczyt bazy wzorców mówców."""
import numpy as np

from . import config


def build_database(encoder, data_dir=config.DATA_DIR, path=config.DATABASE_PATH) -> dict:
    if not data_dir.is_dir():
        raise FileNotFoundError(f"Nie znaleziono katalogu z nagraniami: {data_dir}")

    db = {}
    for speaker_dir in sorted(data_dir.iterdir()):
        if not speaker_dir.is_dir():
            continue
        embeddings = []
        for wav in sorted(speaker_dir.glob("*.wav")):
            try:
                embeddings.append(encoder.embed_file(wav))
                print(f"Przetworzono: {wav.name}")
            except Exception as e:
                print(f"Błąd {wav}: {e}")
        if not embeddings:
            continue
        mean = np.mean(embeddings, axis=0)
        norm = np.linalg.norm(mean)
        if norm == 0:
            continue
        db[speaker_dir.name] = mean / norm
        print(f"Wzorzec: {speaker_dir.name} ({len(embeddings)} nagrań)")

    if not db:
        raise ValueError("Nie udało się utworzyć żadnych wzorców.")
    np.savez(path, speaker_names=np.array(list(db.keys())), embeddings=np.array(list(db.values())))
    print(f"Zapisano bazę: {path}")
    return db


def load_database(path=config.DATABASE_PATH) -> dict:
    with np.load(path, allow_pickle=False) as data:
        return {str(n): e for n, e in zip(data["speaker_names"], data["embeddings"])}


def get_database(encoder=None, rebuild=False, path=config.DATABASE_PATH) -> dict:
    if path.exists() and not rebuild:
        return load_database(path)
    if encoder is None:
        raise ValueError("Do zbudowania bazy potrzebny jest encoder.")
    return build_database(encoder, path=path)
