from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class ModelInspection:
    model_id: str
    format: str
    architecture: str | None = None
    quantization: str | None = None
    estimated_size_bytes: int | None = None
    onnx_inputs: tuple[str, ...] = ()
    has_past_key_values: bool = False


@dataclass(frozen=True)
class ModelProfile:
    model_id: str
    format: str
    architecture: str
    engine: str
    devices: tuple[str, ...]
    status: str


MODEL_PROFILES = (
    ModelProfile(
        model_id="Xenova/distilgpt2",
        format="onnx",
        architecture="GPT2LMHeadModel",
        engine="iree",
        devices=("Vulkan", "rx7600", "gfx1102"),
        status="experimental",
    ),
    ModelProfile(
        model_id="OpenVINO/Qwen3-0.6B-int4-ov",
        format="onnx",
        architecture="Qwen3ForCausalLM",
        engine="iree",
        devices=("Vulkan", "rx7600", "gfx1102"),
        status="experimental",
    ),
)


def inspect_model(model_id: str, model_path: str | Path) -> ModelInspection:
    path = Path(model_path)
    format_name = "unknown"
    if path.is_file() and path.suffix.lower() == ".onnx":
        format_name = "onnx"
    elif path.is_file() and path.suffix.lower() == ".gguf":
        format_name = "gguf"
    elif path.is_dir():
        if (path / "openvino_model.xml").is_file() or any(path.glob("openvino_*.xml")):
            format_name = "openvino"
        elif any(path.rglob("*.onnx")):
            format_name = "onnx"
        elif any(path.rglob("*.gguf")):
            format_name = "gguf"

    architecture = None
    quantization = None
    root = path if path.is_dir() else path.parent
    config_path = root / "config.json"
    if config_path.is_file():
        try:
            config = json.loads(config_path.read_text(encoding="utf-8"))
            architectures = config.get("architectures")
            if isinstance(architectures, list) and architectures:
                architecture = str(architectures[0])
            elif isinstance(config.get("model_type"), str):
                architecture = str(config["model_type"])
            quantization = config.get("quantization_config")
            if isinstance(quantization, dict):
                quant_method = quantization.get("quant_method")
                quantization = str(quant_method) if quant_method else "configured"
        except (json.JSONDecodeError, OSError):
            pass

    onnx_inputs: tuple[str, ...] = ()
    has_past_key_values = False
    onnx_files = (
        [path]
        if path.is_file() and path.suffix.lower() == ".onnx"
        else sorted(path.rglob("*.onnx")) if path.is_dir() else []
    )
    if len(onnx_files) == 1:
        try:
            import onnx

            graph = onnx.load(str(onnx_files[0]), load_external_data=False)
            onnx_inputs = tuple(value.name for value in graph.graph.input)
            has_past_key_values = any(
                "past_key_values" in name for name in onnx_inputs
            )
        except (ImportError, AttributeError, RuntimeError, ValueError):
            pass

    size = 0
    if path.is_file():
        try:
            size = path.stat().st_size
        except OSError:
            size = 0
    elif path.is_dir():
        try:
            size = sum(item.stat().st_size for item in path.rglob("*") if item.is_file())
        except OSError:
            size = 0

    return ModelInspection(
        model_id=model_id,
        format=format_name,
        architecture=architecture,
        quantization=quantization,
        estimated_size_bytes=size or None,
        onnx_inputs=onnx_inputs,
        has_past_key_values=has_past_key_values,
    )


def find_profile(model_id: str, inspection: ModelInspection) -> ModelProfile | None:
    normalized = model_id.strip()
    for profile in MODEL_PROFILES:
        if (
            profile.model_id == normalized
            and (profile.format == inspection.format or inspection.format == "unknown")
            and (profile.architecture == inspection.architecture or inspection.architecture is None)
        ):
            return profile
    return None


def select_backend(
    model_id: str,
    model_path: str | Path,
    device: str,
) -> tuple[str, ModelInspection, ModelProfile | None]:
    inspection = inspect_model(model_id, model_path)
    profile = find_profile(model_id, inspection)
    if profile is not None:
        normalized_device = device.strip().lower()
        if (
            profile.engine == "iree"
            and normalized_device in {"vulkan", "rx7600", "7600", "gfx1102"}
        ):
            return "iree", inspection, profile
    return "openvino", inspection, profile
