import importlib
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


class ConstructorCapturePipeline(FakePipeline):
    constructor_args: tuple[tuple[object, ...], dict[str, object]] | None = None

    def __init__(self, *args, **kwargs):
        type(self).constructor_args = (args, kwargs)
        super().__init__(*args, **kwargs)


def test_engine_uses_shared_lock_and_gguf_reader(tmp_path, monkeypatch) -> None:
    ConstructorCapturePipeline.constructor_args = None
    monkeypatch.setattr(
        engine.ov_genai,
        "LLMPipeline",
        ConstructorCapturePipeline,
    )
    monkeypatch.setenv("OVUTILS_CACHE_DIR", str(tmp_path / "cl_cache"))
    gguf = tmp_path / "model.gguf"
    gguf.touch()

    chat_engine = engine.ChatEngine(gguf, "GPU")

    assert isinstance(chat_engine.lock, type(threading.Lock()))
    assert os.environ["GGUF_READER"] == "FRONTEND"
    assert os.environ["CACHE_DIR"] == str(tmp_path / "cl_cache")
    assert ConstructorCapturePipeline.constructor_args is not None
    args, kwargs = ConstructorCapturePipeline.constructor_args
    assert args == (str(gguf), "GPU")
    assert kwargs == {}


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
        lambda model, device, max_tokens, **kwargs: called.update(
            {"model": model, "device": device, "max_tokens": str(max_tokens)}
        ),
    )
    from ovutils.cli import main

    main(["lfm2.5"])

    assert called == {"model": "lfm2.5", "device": "CPU", "max_tokens": "512"}


def test_basic_console_strips_rich_markup(monkeypatch, capsys) -> None:
    from ovutils.cli import terminal_console

    original_import_module = importlib.import_module

    def missing_rich(name):
        if name.startswith("rich"):
            raise ImportError(name)
        return original_import_module(name)

    monkeypatch.setattr("ovutils.cli.importlib.import_module", missing_rich)
    terminal_console().print("[bold]Loading[/bold] [cyan]model[/cyan]")

    assert capsys.readouterr().out == "Loading model\n"


def test_run_chat_prints_valid_assistant_markup(monkeypatch) -> None:
    from ovutils import cli

    printed: list[str] = []

    class FakeConsole:
        def print(self, *values, **kwargs) -> None:
            printed.extend(str(value) for value in values)

    class FakeEngine:
        def generate(self, messages, max_tokens):
            return "Hello!"

    answers = iter(["Hi", "/exit"])
    monkeypatch.setattr(cli, "terminal_console", lambda: FakeConsole())
    monkeypatch.setattr(cli, "ask", lambda prompt: next(answers))

    cli.run_chat(
        "test-model",
        "CPU",
        512,
        engine=FakeEngine(),
        model_name="test-model",
    )

    assert "[bold magenta]Assistant[/bold magenta]" in printed


def test_ask_adds_colon_for_prompt_toolkit(monkeypatch) -> None:
    from ovutils import cli

    captured: list[tuple[str, str]] = []

    class PromptToolkit:
        @staticmethod
        def prompt(text, default=""):
            captured.append((text, default))
            return "Hi"

    monkeypatch.setattr(
        cli.importlib,
        "import_module",
        lambda name: PromptToolkit if name == "prompt_toolkit" else None,
    )

    assert cli.ask("You") == "Hi"
    assert captured == [("You: ", "")]
