from pathlib import Path

from ovutils.model import (
    download_onnx_model,
    is_onnx_model,
    is_openvino_model,
    parse_model_source,
    resolve_model_name,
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


def test_bare_model_defaults_to_huggingface() -> None:
    source = parse_model_source("qwen-coder")
    assert source.kind == "hf"
    assert source.value == "OpenVINO/Qwen2.5-Coder-0.5B-Instruct-int4-ov"


def test_distilgpt2_alias() -> None:
    assert resolve_model_name("distilgpt2") == "Xenova/distilgpt2"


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
