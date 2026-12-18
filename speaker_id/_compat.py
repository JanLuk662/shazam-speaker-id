"""Obejścia problemów ze środowiskiem. Wywołaj apply() przed importem wespeakera."""
import sys
import types

from . import config

_applied = False


def apply():
    global _applied
    if _applied:
        return

    # Atrapa s3prl (nieużywanego przez CAM++) - zapobiega błędom importu
    for name in ("s3prl", "s3prl.nn"):
        sys.modules.setdefault(name, types.ModuleType(name))
    sys.modules["s3prl.nn"].Featurizer = None
    sys.modules["s3prl.nn"].S3PRLUpstream = None

    # Lokalna kopia wespeakera
    path = str(config.WESPEAKER_REPO_DIR)
    if path not in sys.path:
        sys.path.insert(0, path)

    # Silero VAD przez ONNX (omija problem z torch.jit.load)
    import silero_vad
    orig = silero_vad.load_silero_vad
    silero_vad.load_silero_vad = lambda *a, **k: orig(onnx=True)

    _applied = True
