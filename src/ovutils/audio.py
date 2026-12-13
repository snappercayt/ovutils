import importlib
from pathlib import Path


def load_audio(path: str | Path):
    try:
        librosa = importlib.import_module("librosa")
    except ImportError as error:
        raise ImportError(
            'Audio support requires: uvx "ovutils[audio]" ...'
        ) from error
    data, sample_rate = librosa.load(str(Path(path)), sr=None, mono=True)
    return data, sample_rate
