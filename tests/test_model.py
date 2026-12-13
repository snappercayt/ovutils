from pathlib import Path

from ovutils.model import is_openvino_model, resolve_model_name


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
