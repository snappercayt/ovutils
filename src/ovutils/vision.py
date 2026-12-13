import importlib
from pathlib import Path


def load_image(path: str | Path):
    try:
        image_module = importlib.import_module("PIL.Image")
    except ImportError as error:
        raise ImportError(
            'Vision support requires: uvx "ovutils[vision]" ...'
        ) from error
    return image_module.Image.open(Path(path)).convert("RGB")
