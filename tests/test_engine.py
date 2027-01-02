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

def test_engine_stream_yields_callback_tokens_incrementally(tmp_path, monkeypatch) -> None:
    import threading

    release_second = threading.Event()

    class StreamingPipeline(FakePipeline):
        def generate(self, prompt, config, *args):
            streamer = args[0]
            streamer.write("first")
            assert release_second.wait(timeout=1)
            streamer.write("second")
            return "firstsecond"

    monkeypatch.setattr(engine.ov_genai, "LLMPipeline", StreamingPipeline)
    chat_engine = engine.ChatEngine(tmp_path / "model.xml", "CPU")
    stream = iter(chat_engine.stream([{"role": "user", "content": "Hi"}]))

    assert next(stream) == "first"
    release_second.set()
    assert next(stream) == "second"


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


@pytest.mark.parametrize(
    ("host", "loopback"),
    [
        ("127.0.0.1", True),
        ("127.42.0.1", True),
        ("localhost", True),
        ("::1", True),
        ("[::1]", True),
        ("0.0.0.0", False),
        ("192.168.1.10", False),
    ],
)
def test_loopback_host_detection(host, loopback) -> None:
    from ovutils.cli import is_loopback_host

    assert is_loopback_host(host) is loopback


def test_build_parser_exposes_server_safety_options() -> None:
    from ovutils.cli import build_parser

    parser = build_parser()
    args = parser.parse_args(
        [
            "serve",
            "test/model",
            "--host",
            "127.0.0.1",
            "--port",
            "9000",
            "--api-token",
            "secret",
            "--request-timeout",
            "45",
            "--concurrency-limit",
            "2",
        ]
    )

    assert args.host == "127.0.0.1"
    assert args.port == 9000
    assert args.api_token == "secret"
    assert args.request_timeout == 45
    assert args.concurrency_limit == 2


def test_non_loopback_server_requires_api_token(monkeypatch) -> None:
    monkeypatch.delenv("OVUTILS_API_TOKEN", raising=False)
    from ovutils.cli import main

    with pytest.raises(SystemExit, match="1"):
        main(["serve", "test/model", "--host", "0.0.0.0"])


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


def test_validate_backend_dependencies_reports_missing_iree(monkeypatch) -> None:
    monkeypatch.setattr(
        engine.importlib,
        "import_module",
        lambda name: (_ for _ in ()).throw(ImportError(name)),
    )

    with pytest.raises(
        RuntimeError,
        match=r'IREE support is not installed',
    ):
        engine.validate_backend_dependencies("iree")


def test_validate_backend_dependencies_rejects_free_threaded_python(monkeypatch) -> None:
    monkeypatch.setattr(
        engine.sysconfig,
        "get_config_var",
        lambda name: 1,
    )

    with pytest.raises(
        RuntimeError,
        match=r"does not support the free-threaded Python 3.14 runtime",
    ):
        engine.validate_backend_dependencies("iree")


def test_run_command_accepts_backend(monkeypatch) -> None:
    from ovutils.cli import build_parser

    args = build_parser().parse_args(
        ["run", "Xenova/distilgpt2", "--backend", "iree", "--device", "Vulkan"]
    )

    assert args.backend == "iree"
    assert args.device == "Vulkan"


def test_build_parser_defaults_backend_to_auto() -> None:
    from ovutils.cli import build_parser

    args = build_parser().parse_args(["run", "qwen3"])

    assert args.backend == "auto"


def test_build_parser_exposes_diagnose_command() -> None:
    from ovutils.cli import build_parser

    args = build_parser().parse_args(["diagnose"])

    assert args.command == "diagnose"


def test_distilgpt2_profile_matches_iree_vulkan() -> None:
    from ovutils.compatibility import find_profile, inspect_model

    inspection = inspect_model("Xenova/distilgpt2", "/tmp")
    profile = find_profile("Xenova/distilgpt2", inspection)

    assert profile is not None
    assert profile.engine == "iree"
    assert profile.status == "experimental"


def test_qwen3_profile_is_registered_but_experimental(tmp_path) -> None:
    from ovutils.compatibility import find_profile, inspect_model

    model_id = "Qwen/Qwen3-0.6B"
    (tmp_path / "config.json").write_text(
        '{"architectures":["Qwen3ForCausalLM"],"model_type":"qwen3"}',
        encoding="utf-8",
    )
    (tmp_path / "model.onnx").touch()
    inspection = inspect_model(model_id, tmp_path)
    profile = find_profile(model_id, inspection)

    assert profile is not None
    assert profile.format == "onnx"
    assert profile.status == "experimental"


def test_iree_engine_targets_rx7600() -> None:
    from ovutils.iree_engine import IREEChatEngine

    target = IREEChatEngine.__new__(IREEChatEngine)
    target.device = "rx7600"
    assert target._target() == "rdna3"
    assert target._hal_driver() == "vulkan"

    target.device = "Vulkan"
    assert target._target() == "rdna3"


def test_iree_engine_missing_runtime_has_actionable_error(tmp_path, monkeypatch) -> None:
    from ovutils import iree_engine

    onnx_file = tmp_path / "model.onnx"
    onnx_file.touch()

    monkeypatch.setattr(
        iree_engine.importlib,
        "import_module",
        lambda name: (_ for _ in ()).throw(ImportError(name)),
    )

    with pytest.raises(
        RuntimeError,
        match=r"IREE support is not installed",
    ):
        iree_engine.IREEChatEngine(onnx_file)


def test_iree_engine_missing_compiler_tools(tmp_path, monkeypatch) -> None:
    from ovutils import iree_engine

    onnx_file = tmp_path / "model.onnx"
    onnx_file.write_bytes(b"onnx")
    engine_instance = iree_engine.IREEChatEngine.__new__(
        iree_engine.IREEChatEngine
    )
    engine_instance.model_path = str(tmp_path)
    engine_instance.onnx_path = onnx_file
    engine_instance.device = "Vulkan"
    monkeypatch.setenv("OVUTILS_CACHE_DIR", str(tmp_path / "cache"))
    monkeypatch.setattr(iree_engine.shutil, "which", lambda name: None)

    with pytest.raises(
        RuntimeError,
        match=r"IREE compiler tools are unavailable",
    ):
        engine_instance._prepare_model()


def test_iree_engine_uses_chat_template(tmp_path) -> None:
    from ovutils.iree_engine import IREEChatEngine

    engine_instance = IREEChatEngine.__new__(IREEChatEngine)
    engine_instance.tokenizer_config = {
        "chat_template": (
            "{% for message in messages %}"
            "{{ message['role'] }}:{{ message['content'] }}\n"
            "{% endfor %}"
            "{% if add_generation_prompt %}assistant:{% endif %}"
        ),
        "bos_token": None,
        "eos_token": "<|im_end|>",
    }

    prompt = engine_instance.format_messages(
        [{"role": "user", "content": "Hello"}]
    )

    assert prompt == "user:Hello\nassistant:"


def test_iree_engine_uses_model_eos_tokens(tmp_path) -> None:
    from ovutils.iree_engine import IREEChatEngine

    engine_instance = IREEChatEngine.__new__(IREEChatEngine)
    engine_instance.config = {"eos_token_id": [151643, 151645]}
    engine_instance.tokenizer_config = {}
    engine_instance.tokenizer = None

    assert engine_instance._eos_ids() == {50256, 151643, 151645}


def test_iree_engine_reads_grouped_query_attention_config(tmp_path) -> None:
    from ovutils.iree_engine import IREEChatEngine

    (tmp_path / "config.json").write_text(
        '{"hidden_size": 896, "num_attention_heads": 14, '
        '"num_key_value_heads": 2, "num_hidden_layers": 24}',
        encoding="utf-8",
    )
    engine_instance = IREEChatEngine.__new__(IREEChatEngine)
    engine_instance.model_path = str(tmp_path)

    config = engine_instance._load_config()

    assert config["num_key_value_heads"] == 2


def test_iree_engine_selects_single_onnx_model(tmp_path) -> None:
    from ovutils.iree_engine import _onnx_file

    onnx_dir = tmp_path / "onnx"
    onnx_dir.mkdir()
    model = onnx_dir / "model_fp16.onnx"
    model.touch()

    assert _onnx_file(tmp_path) == model.resolve()


def test_iree_engine_prefers_int8_model_on_cpu(tmp_path) -> None:
    from ovutils.iree_engine import _onnx_file

    onnx_dir = tmp_path / "onnx"
    onnx_dir.mkdir()
    fp16 = onnx_dir / "model_fp16.onnx"
    int8 = onnx_dir / "model_int8.onnx"
    fp16.touch()
    int8.touch()

    assert _onnx_file(tmp_path, prefer_quantized=True) == int8.resolve()


def test_iree_engine_rejects_ambiguous_onnx_directory(tmp_path) -> None:
    from ovutils.iree_engine import _onnx_file

    onnx_dir = tmp_path / "onnx"
    onnx_dir.mkdir()
    (onnx_dir / "decoder.onnx").touch()
    (onnx_dir / "encoder.onnx").touch()

    with pytest.raises(
        RuntimeError,
        match=r"could not select a unique ONNX graph",
    ):
        _onnx_file(tmp_path)


def test_iree_engine_fake_one_token_generation() -> None:
    import numpy as np

    from ovutils.iree_engine import IREEChatEngine

    engine_instance = IREEChatEngine.__new__(IREEChatEngine)
    engine_instance.lock = threading.Lock()
    engine_instance.device = "Vulkan"
    engine_instance.n_head = 14
    engine_instance.n_kv_head = 2
    engine_instance.n_layer = 6
    engine_instance.head_dim = 64
    engine_instance.config = {"eos_token_id": 50256}
    engine_instance.tokenizer_config = {}
    engine_instance.tokenizer = None
    engine_instance.onnx_inputs = [
        ("input_ids", 7),
        ("attention_mask", 7),
        ("position_ids", 7),
        *[
            (f"past_key_values.{index}.{kind}", 1)
            for index in range(6)
            for kind in ("key", "value")
        ],
    ]

    captured: list[tuple[np.ndarray, ...]] = []

    def fake_function(*arguments):
        captured.append(arguments)
        logits = np.full((1, 1, 50257), -10.0, dtype=np.float32)
        logits[:, :, 123] = 10.0
        present = [
            np.zeros((1, 2, 2, 64), dtype=np.float32)
            for _ in range(12)
        ]
        return (logits, *present)

    engine_instance.function = fake_function
    answer = engine_instance.generate(
        [{"role": "user", "content": "Hi"}],
        max_new_tokens=1,
        temperature=0.0,
        top_p=1.0,
    )

    assert answer
    assert len(captured) == 1
    arguments = captured[0]
    assert isinstance(arguments[0], np.ndarray)
    assert isinstance(arguments[1], np.ndarray)
    assert isinstance(arguments[2], np.ndarray)
    assert isinstance(arguments[3], np.ndarray)
    assert arguments[1].shape[0] == 1
    assert arguments[1].shape[1] == arguments[0].shape[1] + 1
    assert arguments[2].shape[0] == 1
    assert arguments[2].shape[1] == arguments[0].shape[1]
    assert arguments[3].shape == (1, 2, 1, 64)
    assert isinstance(arguments[14], np.ndarray)
    assert arguments[0].dtype == np.int64
    assert arguments[1].dtype == np.int64
    assert arguments[2].dtype == np.int64
    assert arguments[0].shape[0] == 1
    assert arguments[0].shape[1] >= 1
    assert arguments[1].shape == (
        1,
        arguments[0].shape[1] + 1,
    )
    assert arguments[2].shape == arguments[0].shape
    assert arguments[3].shape == (1, 2, 1, 64)
    assert arguments[14].shape == (1, 2, 1, 64)


def test_iree_engine_supports_no_past_onnx_graph(tmp_path) -> None:
    import numpy as np

    from ovutils.iree_engine import IREEChatEngine

    engine_instance = IREEChatEngine.__new__(IREEChatEngine)
    engine_instance.lock = threading.Lock()
    engine_instance.device = "Vulkan"
    engine_instance.config = {"eos_token_id": 50256}
    engine_instance.tokenizer_config = {}
    engine_instance.tokenizer = None
    engine_instance.onnx_inputs = [
        ("input_ids", 7),
        ("attention_mask", 7),
        ("position_ids", 7),
    ]

    captured: list[tuple[np.ndarray, ...]] = []

    def fake_function(*arguments):
        captured.append(arguments)
        logits = np.full((1, arguments[0].shape[1], 50257), -10.0)
        logits[:, :, 123] = 10.0
        return logits

    engine_instance.function = fake_function
    answer = engine_instance.generate(
        [{"role": "user", "content": "Hi"}],
        max_new_tokens=2,
        temperature=0.0,
        top_p=1.0,
    )

    assert answer == "{{"
    assert len(captured) == 2
    assert captured[0][0].shape[1] < captured[1][0].shape[1]
    assert captured[0][1].shape == captured[0][0].shape
    assert captured[0][2].shape == captured[0][0].shape
