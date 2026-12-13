import os
import threading

from ovutils import engine


class FakePipeline:
    def __init__(self, model_path, device, **kwargs):
        self.model_path = model_path
        self.device = device

    def get_tokenizer(self):
        return None

    def generate(self, prompt, config, *args):
        if args:
            args[0].write("hello")
        return "hello"


def test_engine_uses_shared_lock_and_gguf_reader(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(engine.ov_genai, "LLMPipeline", FakePipeline)
    monkeypatch.setenv("OVUTILS_CACHE_DIR", str(tmp_path / "cl_cache"))
    gguf = tmp_path / "model.gguf"
    gguf.touch()

    chat_engine = engine.ChatEngine(gguf, "GPU")

    assert isinstance(chat_engine.lock, type(threading.Lock()))
    assert os.environ["GGUF_READER"] == "FRONTEND"
    assert os.environ["CACHE_DIR"] == str(tmp_path / "cl_cache")
