from pathlib import Path

from ovutils.model import (
    download_model,
    download_onnx_model,
    is_onnx_model,
    is_openvino_model,
    parse_model_source,
    resolve_model_name,
    search_models,
)


def test_resolves_lfm_alias() -> None:
    assert resolve_model_name("lfm2.5") == "LiquidAI/LFM2.5-1.2B-Instruct"


def test_preserves_huggingface_id() -> None:
    assert resolve_model_name("Qwen/Qwen2.5-1.5B-Instruct") == (
        "Qwen/Qwen2.5-1.5B-Instruct"
    )


def test_resolves_hf_prefix() -> None:
    assert resolve_model_name("hf:org/model") == "org/model"


def test_local_gguf_is_supported(tmp_path: Path) -> None:
    gguf = tmp_path / "model.gguf"
    gguf.touch()
    assert is_openvino_model(gguf)


def test_explicit_huggingface_source() -> None:
    source = parse_model_source("hf:org/model@main")
    assert (source.kind, source.value, source.revision) == ("hf", "org/model", "main")


def test_explicit_openvino_source() -> None:
    source = parse_model_source("ov:org/model")
    assert (source.kind, source.value) == ("ov", "org/model")


def test_explicit_gguf_and_file_sources(tmp_path: Path) -> None:
    gguf = tmp_path / "model.gguf"
    gguf.touch()
    model_dir = tmp_path / "model"
    model_dir.mkdir()

    gguf_source = parse_model_source(f"gguf:{gguf}")
    file_source = parse_model_source(f"file:{model_dir}")

    assert (gguf_source.kind, gguf_source.value) == ("gguf", str(gguf))
    assert (file_source.kind, file_source.value) == ("file", str(model_dir))


def test_bare_model_defaults_to_huggingface() -> None:
    source = parse_model_source("qwen-coder")
    assert source.kind == "hf"
    assert source.value == "OpenVINO/Qwen2.5-Coder-0.5B-Instruct-int4-ov"


def test_distilgpt2_alias() -> None:
    assert resolve_model_name("distilgpt2") == "Xenova/distilgpt2"


def test_qwen3_alias() -> None:
    assert resolve_model_name("qwen3") == "OpenVINO/Qwen3-0.6B-int4-ov"


def test_onnx_model_file_is_detected(tmp_path: Path) -> None:
    onnx_file = tmp_path / "model.onnx"
    onnx_file.touch()
    assert is_onnx_model(onnx_file)


def test_onnx_model_directory_is_detected(tmp_path: Path) -> None:
    onnx_dir = tmp_path / "onnx"
    onnx_dir.mkdir()
    (onnx_dir / "model_fp16.onnx").touch()
    assert is_onnx_model(tmp_path)


def test_onnx_downloader_includes_quantized_patterns(
    tmp_path: Path,
    monkeypatch,
) -> None:
    captured: dict[str, object] = {}

    def fake_snapshot_download(**kwargs):
        captured.update(kwargs)
        return str(tmp_path)

    monkeypatch.setattr(
        "ovutils.model.snapshot_download",
        fake_snapshot_download,
    )
    monkeypatch.setattr(
        "ovutils.model.is_onnx_model",
        lambda path: True,
    )

    download_onnx_model("test/model")

    allow_patterns = captured["allow_patterns"]
    assert isinstance(allow_patterns, list)
    assert "onnx/model_int8.onnx" in allow_patterns
    assert "onnx/model_quantized.onnx" in allow_patterns


def test_local_gguf_download_returns_resolved_path(tmp_path: Path) -> None:
    gguf = tmp_path / "model.gguf"
    gguf.touch()

    assert download_model(f"gguf:{gguf}") == gguf.resolve()


def test_search_models_openvino_filter(monkeypatch) -> None:
    captured = {}

    class FakeHfApi:
        def __init__(self, token=None):
            captured["token"] = token

        def list_models(self, **kwargs):
            captured["kwargs"] = kwargs
            return [type("Model", (), {"id": "OpenVINO/test-model"})()]

    monkeypatch.setattr("ovutils.model.HfApi", FakeHfApi)

    result = search_models("qwen", openvino_only=True, token="test-token")

    assert result == ["OpenVINO/test-model"]
    assert captured["kwargs"]["search"] == "qwen OpenVINO"
