import os

import pytest

from ovutils.engine import ChatEngine
from ovutils.model import download_model


@pytest.mark.skipif(
    os.environ.get("OVUTILS_RELEASE_SMOKE") != "1",
    reason="Real-model smoke test is only enabled during release validation",
)
def test_qwen3_openvino_model_smoke() -> None:
    model_id = "OpenVINO/Qwen3-0.6B-int4-ov"
    model_path = download_model(model_id)
    chat_engine = ChatEngine(model_path, "CPU")

    answer = chat_engine.generate(
        [{"role": "user", "content": "Reply with the word ready."}],
        max_new_tokens=8,
        temperature=0.0,
        top_p=1.0,
    )

    assert answer.strip()
