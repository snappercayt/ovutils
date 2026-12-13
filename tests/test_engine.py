import importlib
import os
import threading

import pytest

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

    chat_engine = engine.ChatEngine(gguf, "CPU")

    assert isinstance(chat_engine.lock, type(threading.Lock()))
    assert os.environ["GGUF_READER"] == "FRONTEND"
    assert os.environ["CACHE_DIR"] == str(tmp_path / "cl_cache")
    assert ConstructorCapturePipeline.constructor_args is not None
    args, kwargs = ConstructorCapturePipeline.constructor_args
    assert args == (str(gguf), "CPU")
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


@pytest.mark.parametrize("device", ["CPU", "GPU", "NPU", "GPU.0"])
def test_validate_supported_openvino_device(monkeypatch, device) -> None:
    monkeypatch.setattr(engine, "available_devices", lambda: ["CPU", "GPU", "GPU.0", "NPU"])
    assert engine.validate_device(device) == device


def test_validate_unavailable_openvino_device(monkeypatch) -> None:
    monkeypatch.setattr(engine, "available_devices", lambda: ["CPU"])
    monkeypatch.setattr(
        engine,
        "compatible_device_selectors",
        lambda: ["CPU"],
    )
    with pytest.raises(
        RuntimeError,
        match=r"Available devices: CPU.*Compatible local selectors: CPU",
    ):
        engine.validate_device("GPU")


@pytest.mark.parametrize("device", ["AUTO", "AUTO:GPU,CPU", "HETERO:GPU,CPU", "MULTI:CPU,GPU"])
def test_validate_aggregate_openvino_device(device) -> None:
    assert engine.validate_device(device) == device


def test_discover_devices_returns_compatible_local_options(monkeypatch) -> None:
    class FakeCore:
        available_devices = ("CPU", "GPU.0")

        def get_property(self, name, prop):
            if prop == "FULL_DEVICE_NAME":
                return "Local CPU" if name == "CPU" else "Local GPU"
            if prop == "OPTIMIZATION_CAPABILITIES":
                return ["FP32", "INT8"]
            raise RuntimeError(prop)

    class OpenVino:
        Core = FakeCore

    monkeypatch.setattr(
        engine.importlib,
        "import_module",
        lambda name: OpenVino if name == "openvino" else None,
    )

    devices = engine.discover_devices()
    assert [device.name for device in devices] == ["CPU", "GPU.0"]
    assert engine.compatible_device_selectors() == [
        "CPU",
        "GPU.0",
        "GPU",
        "AUTO:CPU,GPU.0",
        "HETERO:CPU,GPU.0",
        "MULTI:CPU,GPU.0",
    ]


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
        def generate(
            self,
            messages,
            max_new_tokens=512,
            temperature=0.7,
            top_p=0.9,
        ):
            return "Hello!"

        def stream(
            self,
            messages,
            max_new_tokens=512,
            temperature=0.7,
            top_p=0.9,
        ):
            yield "Hello!"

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


def test_main_reports_runtime_errors_without_traceback(monkeypatch) -> None:
    from ovutils import cli

    printed: list[str] = []

    class FakeConsole:
        def print(self, *values, **kwargs) -> None:
            printed.extend(str(value) for value in values)

    monkeypatch.setattr(cli, "terminal_console", lambda: FakeConsole())
    monkeypatch.setattr(
        cli,
        "run_chat",
        lambda *args, **kwargs: (_ for _ in ()).throw(
            RuntimeError("OpenVINO device 'GPU' is unavailable")
        ),
    )

    with pytest.raises(SystemExit, match="1"):
        cli.main(["chat", "test/model", "--device", "GPU"])

    assert any("OpenVINO device 'GPU' is unavailable" in value for value in printed)


def test_search_devices_lists_only_discovered_devices(monkeypatch) -> None:
    from ovutils import cli

    printed: list[str] = []

    class FakeConsole:
        def print(self, *values, **kwargs) -> None:
            printed.extend(str(value) for value in values)

    monkeypatch.setattr(cli, "terminal_console", lambda: FakeConsole())
    monkeypatch.setattr(
        cli,
        "discover_devices",
        lambda: [
            engine.DeviceInfo(
                name="CPU",
                full_name="Local CPU",
                optimization_capabilities=("FP32", "INT8"),
            )
        ],
    )

    cli.main(["search-devices"])

    assert any("--device CPU" in value for value in printed)
    assert not any("--device GPU" in value for value in printed)


def test_create_engine_defaults_to_openvino(tmp_path, monkeypatch) -> None:
    captured: list[tuple[str, str]] = []

    class FakeOpenVinoEngine:
        def __init__(self, model_path, device):
            captured.append((str(model_path), device))

    monkeypatch.setattr(engine, "ChatEngine", FakeOpenVinoEngine)

    result = engine.create_engine(tmp_path / "model.xml", "CPU")

    assert isinstance(result, FakeOpenVinoEngine)
    assert captured == [(str(tmp_path / "model.xml"), "CPU")]


def test_create_engine_rejects_unknown_backend(tmp_path) -> None:
    with pytest.raises(
        RuntimeError,
        match=r"Unknown backend 'mlc'. Available backends: openvino, iree.",
    ):
        engine.create_engine(tmp_path / "model.onnx", "Vulkan", backend="mlc")


def test_run_command_accepts_backend(monkeypatch) -> None:
    from ovutils.cli import build_parser

    args = build_parser().parse_args(
        ["run", "Xenova/distilgpt2", "--backend", "iree", "--device", "Vulkan"]
    )

    assert args.backend == "iree"
    assert args.device == "Vulkan"


def test_iree_engine_targets_rx7600() -> None:
    from ovutils.iree_engine import IREEChatEngine

    target = IREEChatEngine.__new__(IREEChatEngine)
    target.device = "rx7600"
    assert target._target() == "gfx1102"

    target.device = "Vulkan"
    assert target._target() == "rdna3"
