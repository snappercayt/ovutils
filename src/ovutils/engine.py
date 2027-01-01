from __future__ import annotations

import importlib
import os
import sys
import sysconfig
import threading
import warnings
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from queue import Queue
from typing import Any, Protocol

import openvino_genai as ov_genai

warnings.filterwarnings(
    "ignore",
    message=r".*global interpreter lock \(GIL\).*",
    category=RuntimeWarning,
)

@dataclass(frozen=True)
class DeviceInfo:
    name: str
    full_name: str | None = None
    optimization_capabilities: tuple[str, ...] = ()


def discover_devices() -> list[DeviceInfo]:
    try:
        openvino_runtime = importlib.import_module("openvino")
        core = openvino_runtime.Core()
        devices = []
        for name in core.available_devices:
            full_name = None
            capabilities = ()
            try:
                full_name = str(core.get_property(name, "FULL_DEVICE_NAME"))
            except (AttributeError, RuntimeError, TypeError):
                pass
            try:
                values = core.get_property(name, "OPTIMIZATION_CAPABILITIES")
                capabilities = tuple(str(value) for value in values)
            except (AttributeError, RuntimeError, TypeError):
                pass
            devices.append(DeviceInfo(name, full_name, capabilities))
        return devices
    except (AttributeError, ImportError, ModuleNotFoundError, RuntimeError):
        return []


def compatible_device_selectors() -> list[str]:
    devices = discover_devices()
    if not devices:
        return []

    selectors = []
    for device in devices:
        selectors.append(device.name)
        base = device.name.split(".", 1)[0]
        if base not in selectors:
            selectors.append(base)

    names = [device.name for device in devices]
    if len(names) > 1:
        selectors.extend(
            [
                f"AUTO:{','.join(names)}",
                f"HETERO:{','.join(names)}",
                f"MULTI:{','.join(names)}",
            ]
        )
    return selectors


def available_devices() -> list[str]:
    return [device.name for device in discover_devices()]


def validate_device(device: str) -> str:
    requested = device.strip().upper()
    if not requested:
        raise RuntimeError("OpenVINO device cannot be empty")
    if requested.startswith(("AUTO", "HETERO:", "MULTI:")):
        return requested

    devices = available_devices()
    if not devices:
        return requested

    base = requested.split(".", 1)[0]
    if base in devices or any(item.split(".", 1)[0] == base for item in devices):
        return requested

    compatible = compatible_device_selectors()
    compatible_text = (
        f"Compatible local selectors: {', '.join(compatible)}."
        if compatible
        else "No compatible local devices were discovered."
    )
    raise RuntimeError(
        f"OpenVINO device '{device}' is unavailable. "
        f"Available devices: {', '.join(devices)}. "
        f"{compatible_text} "
        "Retry with an available --device selector."
    )


class ChatEngine:
    def __init__(self, model_path: str | Path, device: str = "CPU"):
        self.model_path = str(model_path)
        self.device = validate_device(device)
        cache_dir = Path(
            os.environ.get(
                "OVUTILS_CACHE_DIR",
                Path.home() / ".cache" / "ovutils" / "cl_cache",
            )
        )
        cache_dir.mkdir(parents=True, exist_ok=True)
        os.environ["CACHE_DIR"] = str(cache_dir)
        if self.model_path.lower().endswith(".gguf"):
            os.environ["GGUF_READER"] = "FRONTEND"

        self.lock = threading.Lock()
        try:
            self.pipeline = ov_genai.LLMPipeline(self.model_path, self.device)
        except RuntimeError as error:
            devices = available_devices()
            suffix = (
                f" Available devices: {', '.join(devices)}."
                if devices
                else ""
            )
            compatible = compatible_device_selectors()
            compatible_text = (
                f" Compatible local selectors: {', '.join(compatible)}."
                if compatible
                else " No compatible local devices were discovered."
            )
            raise RuntimeError(
                f"Could not load model on OpenVINO device '{self.device}'.{suffix}"
                f"{compatible_text} "
                "Retry with an available --device selector."
            ) from error
        self.tokenizer = getattr(self.pipeline, "get_tokenizer", lambda: None)()

    def generation_config(
        self,
        max_new_tokens: int = 512,
        temperature: float = 0.7,
        top_p: float = 0.9,
    ) -> Any:
        config = ov_genai.GenerationConfig()
        config.max_new_tokens = max_new_tokens
        config.temperature = temperature
        config.top_p = top_p
        return config

    def format_messages(self, messages: list[dict[str, str]]) -> str:
        if self.tokenizer is not None:
            apply = getattr(self.tokenizer, "apply_chat_template", None)
            if apply is not None:
                try:
                    return apply(messages, add_generation_prompt=True)
                except (TypeError, RuntimeError, ValueError):
                    pass
        parts = []
        for message in messages:
            role = message.get("role", "user")
            content = message.get("content", "")
            parts.append(f"{role.capitalize()}: {content}")
        parts.append("Assistant:")
        return "\n".join(parts)

    def count_tokens(self, text: str) -> int:
        if self.tokenizer is None:
            return len(text.strip().split())
        encode = getattr(self.tokenizer, "encode", None)
        if encode is None:
            return len(text.strip().split())
        try:
            try:
                result = encode(text, add_special_tokens=False)
            except TypeError:
                result = encode(text)
        except (AttributeError, RuntimeError, TypeError, ValueError):
            return len(text.strip().split())
        ids = getattr(result, "ids", None)
        if ids is not None:
            return len(ids)
        if isinstance(result, (list, tuple)):
            return len(result)
        return len(text.strip().split())

    @property
    def token_count_method(self) -> str:
        return "exact" if getattr(self.tokenizer, "encode", None) is not None else "estimated"

    def get_usage(
        self,
        messages: list[dict[str, str]],
        completion: str,
    ) -> dict[str, int | str]:
        prompt_tokens = self.count_tokens(self.format_messages(messages))
        completion_tokens = self.count_tokens(completion)
        return {
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": prompt_tokens + completion_tokens,
            "token_count_method": self.token_count_method,
        }

    def generate(
        self,
        messages: list[dict[str, str]],
        max_new_tokens: int = 512,
        temperature: float = 0.7,
        top_p: float = 0.9,
    ) -> str:
        prompt = self.format_messages(messages)
        config = self.generation_config(max_new_tokens, temperature, top_p)
        with self.lock:
            return str(self.pipeline.generate(prompt, config))

    def stream(
        self,
        messages: list[dict[str, str]],
        max_new_tokens: int = 512,
        temperature: float = 0.7,
        top_p: float = 0.9,
    ) -> Iterator[str]:
        prompt = self.format_messages(messages)
        config = self.generation_config(max_new_tokens, temperature, top_p)
        queue: Queue[str | Exception | None] = Queue()

        class Streamer:
            def write(self, token: str) -> bool:
                queue.put(str(token))
                return False

        def generate() -> None:
            try:
                with self.lock:
                    try:
                        self.pipeline.generate(prompt, config, Streamer())
                    except TypeError:
                        # Compatibility with builds that expect a callable streamer.
                        self.pipeline.generate(prompt, config, Streamer().write)
            except (RuntimeError, TypeError, ValueError, OSError) as error:
                queue.put(error)
            finally:
                queue.put(None)

        worker = threading.Thread(target=generate, name="ovutils-stream", daemon=True)
        worker.start()
        while True:
            item = queue.get()
            if item is None:
                break
            if isinstance(item, BaseException):
                raise item
            yield item


def create_engine(
    model_path: str | Path,
    device: str = "CPU",
    *,
    backend: str = "openvino",
    model_id: str | None = None,
) -> ChatEngineProtocol:
    normalized = backend.strip().lower()
    if normalized == "openvino":
        return ChatEngine(model_path, device)
    if normalized == "iree":
        try:
            from .iree_engine import IREEChatEngine
        except ImportError as error:
            raise RuntimeError(
                'IREE support is not installed. Re-run with: '
                'uvx --python 3.13 --from "ovutils[iree]" ovutils'
            ) from error
        return IREEChatEngine(model_path, device)
    if normalized == "auto":
        if model_id is None:
            raise RuntimeError(
                "Automatic engine selection requires a model identity."
            )
        from .compatibility import select_backend

        selected, inspection, profile = select_backend(
            model_id,
            model_path,
            device,
        )
        if selected == "iree" and profile is not None:
            try:
                from .iree_engine import IREEChatEngine
            except ImportError as error:
                raise RuntimeError(
                    'IREE support is not installed. Re-run with: '
                    'uvx --python 3.13 --from "ovutils[iree]" ovutils'
                ) from error
            return IREEChatEngine(model_path, device)
        if inspection.format == "onnx" and profile is not None:
            raise RuntimeError(
                f"Model '{model_id}' has an experimental IREE profile, "
                f"but device '{device}' is not a verified Vulkan target."
            )
        return ChatEngine(model_path, device)
    raise RuntimeError(
        f"Unknown backend '{backend}'. Available backends: openvino, iree."
    )


def validate_backend_dependencies(backend: str) -> None:
    normalized = backend.strip().lower()
    if normalized != "iree":
        return
    gil_disabled = sysconfig.get_config_var("Py_GIL_DISABLED") == 1
    is_gil_enabled = getattr(sys, "_is_gil_enabled", lambda: True)
    if gil_disabled or (
        sys.version_info >= (3, 14) and not is_gil_enabled()
    ):
        raise RuntimeError(
            "IREE does not support the free-threaded Python 3.14 runtime. "
            "Re-run with standard CPython 3.13: "
            "uvx --python 3.13 --from 'ovutils[iree]' ovutils ..."
        )
    missing = []
    for module_name in ("iree.runtime", "iree.compiler", "tokenizers"):
        try:
            importlib.import_module(module_name)
        except ImportError:
            missing.append(module_name)
    if missing:
        raise RuntimeError(
            'IREE support is not installed. Re-run with: '
            'uvx --python 3.13 --from "ovutils[iree]" ovutils'
        )


class ChatEngineProtocol(Protocol):
    def generate(
        self,
        messages: list[dict[str, str]],
        max_new_tokens: int = 512,
        temperature: float = 0.7,
        top_p: float = 0.9,
    ) -> str: ...

    def stream(
        self,
        messages: list[dict[str, str]],
        max_new_tokens: int = 512,
        temperature: float = 0.7,
        top_p: float = 0.9,
    ) -> Iterator[str]: ...
