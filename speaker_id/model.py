"""Ładowanie modeli, VAD i ekstrakcja embeddingów."""
import numpy as np
import librosa
import torch

from . import _compat, config


class NoSpeechError(ValueError):
    """VAD nie wykrył mowy albo fragment jest zbyt krótki."""


class SpeakerEncoder:
    def __init__(self, device: str | None = None):
        _compat.apply()
        from huggingface_hub import snapshot_download
        from wespeaker.cli.speaker import Speaker
        from silero_vad import load_silero_vad, get_speech_timestamps
        import torchaudio.compliance.kaldi as kaldi

        self._kaldi = kaldi
        self._get_speech_timestamps = get_speech_timestamps
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")

        model_dir = snapshot_download(repo_id=config.HF_REPO_ID, local_dir=str(config.MODEL_DIR))
        self._ws = Speaker(model_dir)
        self._ws.set_device(self.device)
        self._ws.model.eval()
        self._vad = load_silero_vad()

    def remove_silence(self, signal, sr=config.SAMPLE_RATE, min_speech_sec=config.MIN_SPEECH_SEC):
        signal = np.asarray(signal, dtype=np.float32).reshape(-1)
        stamps = self._get_speech_timestamps(torch.from_numpy(signal), self._vad, sampling_rate=sr)
        if not stamps:
            raise NoSpeechError("Brak mowy w sygnale (cisza lub sam szum).")
        speech = np.concatenate([signal[t["start"]:t["end"]] for t in stamps])
        if len(speech) < int(min_speech_sec * sr):
            raise NoSpeechError(f"Mowa zbyt krótka ({len(speech) / sr:.2f} s).")
        return speech

    @torch.inference_mode()
    def embed_array(self, signal, sr=config.SAMPLE_RATE, use_vad=True,
                    min_speech_sec=config.MIN_SPEECH_SEC) -> np.ndarray:
        if len(signal) == 0:
            raise ValueError("Pusty sygnał audio.")
        if use_vad:
            signal = self.remove_silence(signal, sr, min_speech_sec)

        wav = torch.from_numpy(np.asarray(signal, dtype=np.float32)).unsqueeze(0).to(self.device)
        fbank = self._kaldi.fbank(wav * (1 << 15), num_mel_bins=80, frame_length=25,
                                  frame_shift=10, sample_frequency=sr)
        fbank = fbank - fbank.mean(dim=0, keepdim=True)
        out = self._ws.model(fbank.unsqueeze(0))
        emb = out[-1] if isinstance(out, tuple) else out
        emb = torch.nn.functional.normalize(emb.reshape(-1), p=2, dim=0)
        return emb.cpu().numpy()

    def embed_file(self, path, **kwargs) -> np.ndarray:
        signal, sr = librosa.load(str(path), sr=config.SAMPLE_RATE, mono=True)
        return self.embed_array(signal, sr=sr, **kwargs)
