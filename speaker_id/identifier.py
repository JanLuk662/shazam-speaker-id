"""Identyfikacja mówcy na podstawie podobieństwa kosinusowego."""
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity


class SpeakerIdentifier:
    def __init__(self, encoder, database: dict):
        if not database:
            raise ValueError("Baza mówców jest pusta!")
        self.encoder = encoder
        self.names = list(database.keys())
        self.database_embeddings = np.stack([database[n] for n in self.names])

    def _rank(self, query_embedding):
        similarities = cosine_similarity(query_embedding.reshape(1, -1), self.database_embeddings)[0]
        ranking = np.argsort(similarities)[::-1]
        return [{"speaker": self.names[i], "similarity": float(similarities[i])} for i in ranking]

    def identify_file(self, audio_path):
        return self._rank(self.encoder.embed_file(audio_path))

    def identify_array(self, signal, sr=16000):
        return self._rank(self.encoder.embed_array(signal, sr=sr))
