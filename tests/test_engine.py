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


def test_engine_uses_native_chat_template(tmp_path, monkeypatch) -> None:
    class Tokenizer:
        def apply_chat_template(self, messages, add_generation_prompt):
            assert add_generation_prompt is True
            return "|".join(
                f"{message['role']}:{message['content']}" for message in messages
            )

    class TemplatePipeline(FakePipeline):
        def get_tokenizer(self):
            return Tokenizer()

    monkeypatch.setattr(engine.ov_genai, "LLMPipeline", TemplatePipeline)
    chat_engine = engine.ChatEngine(tmp_path / "model.xml", "CPU")
    prompt = chat_engine.format_messages([{"role": "user", "content": "Hello"}])
    assert prompt == "user:Hello"


def test_root_shorthand_is_dispatched_as_run(monkeypatch) -> None:
    called: dict[str, str] = {}

    monkeypatch.setattr(
        "ovutils.cli.run_chat",
        lambda model, device, max_tokens: called.update(
            {"model": model, "device": device, "max_tokens": str(max_tokens)}
        ),
    )
    from ovutils.cli import main

    main(["lfm2.5"])

    assert called == {"model": "lfm2.5", "device": "CPU", "max_tokens": "512"}
