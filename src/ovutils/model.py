from __future__ import annotations

import os
import shutil
import subprocess
from dataclasses import dataclass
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
    "qwen3": "OpenVINO/Qwen3-0.6B-int4-ov",
    "qwen-coder": "OpenVINO/Qwen2.5-Coder-0.5B-Instruct-int4-ov",
    "distilgpt2": "Xenova/distilgpt2",
}


@dataclass(frozen=True)
class ModelSource:
    kind: str
    value: str
    revision: str | None = None


def get_hf_token(explicit: str | None = None) -> str | None:
    if explicit:
        return explicit
    env_token = os.environ.get("HF_TOKEN") or os.environ.get("HF_HUB_TOKEN")
    if env_token:
        return env_token
    config_token = load_config().hf_token
    if config_token:
        os.environ["HF_TOKEN"] = config_token
        return config_token
    return None


def parse_model_source(model: str) -> ModelSource:
    model = model.strip()
    alias = ALIASES.get(model)
    if alias:
        model = alias
    else:
        aliases = load_config().aliases
        if model in aliases:
            model = aliases[model]

    revision = None
    for prefix in ("hf:", "ov:", "gguf:", "file:", "url:"):
        if model.startswith(prefix):
            value = model[len(prefix):]
            if prefix != "file:" and "@" in value:
                value, revision = value.rsplit("@", 1)
            kind = "hf" if prefix == "hf:" else prefix[:-1]
            return ModelSource(kind, value, revision)

    local = Path(model).expanduser()
    if local.exists():
        kind = "gguf" if local.suffix.lower() == ".gguf" else "file"
        return ModelSource(kind, str(local.resolve()))
    if model.startswith(("./", "/")):
        return ModelSource("file", model)
    if "/" in model:
        value = model
        if "@" in value:
            value, revision = value.rsplit("@", 1)
        return ModelSource("hf", value, revision)
    if "@" in model:
        value, revision = model.rsplit("@", 1)
        return ModelSource("hf", value, revision)
    return ModelSource("hf", model, revision)


def resolve_model_name(model: str) -> str:
    source = parse_model_source(model)
    return source.value


def cache_path(repo_id: str) -> Path:
    root = Path(os.environ.get("HF_HOME", Path.home() / ".cache" / "huggingface"))
    name = repo_id.strip("/").replace("/", "--")
    return root / "ovutils" / name


def is_openvino_model(path: Path) -> bool:
    if path.is_file() and path.suffix.lower() == ".gguf":
        return True
    return (path / "openvino_model.xml").is_file() or any(path.glob("openvino_*.xml"))


def is_onnx_model(path: Path) -> bool:
    if path.is_file():
        return path.suffix.lower() == ".onnx"
    return any(path.rglob("*.onnx"))


def download_onnx_model(
    model: str,
    revision: str | None = None,
    *,
    token: str | None = None,
) -> Path:
    source = parse_model_source(model)
    if source.kind == "url":
        raise NotImplementedError(
            "URL model sources require a download implementation in this release"
        )
    model = source.value
    if source.revision:
        revision = source.revision

    local = Path(model).expanduser()
    if local.exists():
        return local.resolve()

    hf_token = get_hf_token(token)
    allow = [
        "onnx/model_fp16.onnx",
        "onnx/model_fp16.onnx_data",
        "onnx/model_fp16.onnx_data_*",
        "onnx/model.onnx",
        "onnx/model.onnx_data",
        "onnx/model.onnx_data_*",
        "onnx/model_int8.onnx",
        "onnx/model_int8.onnx_data",
        "onnx/model_int8.onnx_data_*",
        "onnx/model_quantized.onnx",
        "onnx/model_quantized.onnx_data",
        "onnx/model_quantized.onnx_data_*",
        "onnx/model_uint8.onnx",
        "onnx/model_uint8.onnx_data",
        "onnx/model_uint8.onnx_data_*",
        "onnx/model_q4.onnx",
        "onnx/model_q4.onnx_data",
        "onnx/model_q4.onnx_data_*",
        "onnx/model_q4f16.onnx",
        "onnx/model_q4f16.onnx_data",
        "onnx/model_q4f16.onnx_data_*",
        "config.json",
        "generation_config.json",
        "tokenizer.json",
        "tokenizer_config.json",
        "merges.txt",
        "vocab.json",
        "special_tokens_map.json",
        "added_tokens.json",
    ]
    try:
        downloaded = Path(
            snapshot_download(
                repo_id=model,
                revision=revision,
                allow_patterns=allow,
                token=hf_token,
            )
        )
    except (HfHubHTTPError, OSError, RuntimeError, ValueError) as error:
        raise RuntimeError(
            f"Could not download ONNX model '{model}'. "
            "Verify that the Hugging Face repository and revision exist."
        ) from error
    if not is_onnx_model(downloaded):
        raise RuntimeError(
            f"Hugging Face repository '{model}' does not contain an ONNX model"
        )
    return downloaded


def download_model(
    model: str,
    revision: str | None = None,
    *,
    token: str | None = None,
) -> Path:
    source = parse_model_source(model)
    if source.kind == "url":
        raise NotImplementedError(
            "URL model sources require a download implementation in this release"
        )
    model = source.value
    if source.revision:
        revision = source.revision
    if source.kind == "gguf":
        local = Path(model).expanduser()
        if local.is_file():
            return local.resolve()
        raise FileNotFoundError(f"GGUF model not found: {model}")
    local = Path(model).expanduser()
    if local.exists():
        return local.resolve()

    repo_id = model
    hf_token = get_hf_token(token)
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
                token=hf_token,
            )
        )
    except Exception as first_error:
        # Friendly names and newly released models may exist under an
        # OpenVINO-specific repository name rather than the original repo.
        candidates = list_openvino_candidates(repo_id, token=hf_token)
        for candidate in candidates:
            if candidate == repo_id:
                continue
            try:
                downloaded = Path(
                    snapshot_download(
                        repo_id=candidate,
                        revision=revision,
                        allow_patterns=allow,
                        token=hf_token,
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


def list_openvino_candidates(
    repo_id: str,
    *,
    token: str | None = None,
) -> list[str]:
    query = repo_id.split("/")[-1].replace("-Instruct", "")
    try:
        models = HfApi(token=get_hf_token(token)).list_models(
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


def search_models(
    query: str,
    *,
    limit: int = 20,
    openvino_only: bool = False,
    token: str | None = None,
) -> list[str]:
    hf_token = get_hf_token(token)
    search = f"{query} OpenVINO" if openvino_only else query
    try:
        models = HfApi(token=hf_token).list_models(
            search=search,
            pipeline_tag="text-generation",
            limit=limit,
        )
        return [model.id for model in models]
    except (HfHubHTTPError, OSError):
        raise RuntimeError(
            "Could not search Hugging Face models. "
            "Check your network connection and HF token."
        )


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
