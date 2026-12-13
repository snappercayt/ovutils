from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path

from huggingface_hub import HfApi, snapshot_download
from huggingface_hub.utils import HfHubHTTPError

from .config import load_config

# Friendly aliases for commonly used OpenVINO-ready models.
ALIASES = {
    "lfm2": "LiquidAI/LFM2-1.2B",
    "lfm2.5": "LiquidAI/LFM2.5-1.2B-Instruct",
    "lfm2.5-1.2b": "LiquidAI/LFM2.5-1.2B-Instruct",
    "phi4-mini": "microsoft/Phi-4-mini-instruct",
    "qwen2.5": "Qwen/Qwen2.5-1.5B-Instruct",
    "qwen-coder": "OpenVINO/Qwen2.5-Coder-0.5B-Instruct-int4-ov",
}


def resolve_model_name(model: str) -> str:
    model = model.strip()
    aliases = {**ALIASES, **load_config().aliases}
    if model in aliases:
        return aliases[model]
    if model.startswith("hf:"):
        return model[3:]
    if model.startswith(("./", "/")) or os.path.isdir(model):
        return model
    if "/" in model:
        return model
    # A bare name is assumed to be a Hugging Face repo name.
    return model


def cache_path(repo_id: str) -> Path:
    root = Path(os.environ.get("HF_HOME", Path.home() / ".cache" / "huggingface"))
    name = repo_id.strip("/").replace("/", "--")
    return root / "ovutils" / name


def is_openvino_model(path: Path) -> bool:
    if path.is_file() and path.suffix.lower() == ".gguf":
        return True
    return (path / "openvino_model.xml").is_file() or any(path.glob("openvino_*.xml"))


def download_model(model: str, revision: str | None = None) -> Path:
    model = resolve_model_name(model)
    local = Path(model).expanduser()
    if local.exists():
        return local.resolve()

    repo_id = model
    allow = [
        "*.xml",
        "*.bin",
        "*.json",
        "*.safetensors",
        "*.model",
        "*.txt",
        "*.tiktoken",
        "tokenizer.model",
        "merges.txt",
        "vocab.json",
        "config.json",
        "generation_config.json",
    ]
    downloaded = None
    try:
        downloaded = Path(
            snapshot_download(
                repo_id=repo_id,
                revision=revision,
                allow_patterns=allow,
            )
        )
    except Exception as first_error:
        # Friendly names and newly released models may exist under an
        # OpenVINO-specific repository name rather than the original repo.
        candidates = list_openvino_candidates(repo_id)
        for candidate in candidates:
            if candidate == repo_id:
                continue
            try:
                downloaded = Path(
                    snapshot_download(
                        repo_id=candidate,
                        revision=revision,
                        allow_patterns=allow,
                    )
                )
                repo_id = candidate
                break
            except (HfHubHTTPError, OSError):
                continue
        if downloaded is None:
            raise RuntimeError(
                f"Could not download Hugging Face model: {repo_id}"
            ) from first_error
    if is_openvino_model(downloaded):
        return downloaded

    return convert_to_openvino(repo_id, downloaded)


def list_openvino_candidates(repo_id: str) -> list[str]:
    query = repo_id.split("/")[-1].replace("-Instruct", "")
    try:
        models = HfApi().list_models(
            search=f"{query} OpenVINO",
            pipeline_tag="text-generation",
            limit=20,
        )
        candidates = [model.id for model in models]
        candidates.sort(
            key=lambda item: (
                "openvino" not in item.lower(),
                "lfm" not in item.lower(),
            )
        )
        return candidates
    except (HfHubHTTPError, OSError):
        return []


def convert_to_openvino(repo_id: str, source: Path) -> Path:
    output = cache_path(repo_id)
    if is_openvino_model(output):
        return output
    output.mkdir(parents=True, exist_ok=True)

    optimum = shutil.which("optimum-cli")
    if optimum is None:
        raise ImportError(
            'This model requires conversion. Re-run with: uvx "ovutils[export]" <model>'
        )

    command = [
        optimum,
        "export",
        "openvino",
        "--model",
        str(source),
        "--task",
        "text-generation-with-past",
        str(output),
    ]
    print("Converting model to OpenVINO IR (first run only)...")
    subprocess.run(command, check=True)
    if not is_openvino_model(output):
        raise RuntimeError(f"Conversion did not produce an OpenVINO model in {output}")
    return output
