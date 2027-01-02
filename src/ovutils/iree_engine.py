from __future__ import annotations

import hashlib
import importlib
import importlib.metadata
import os
import shutil
import subprocess
import threading
import uuid
from collections.abc import Iterator
from pathlib import Path
from typing import Any


def _cache_root() -> Path:
    root = os.environ.get(
        "OVUTILS_CACHE_DIR",
        Path.home() / ".cache" / "ovutils",
    )
    path = Path(root).expanduser()
    path.mkdir(parents=True, exist_ok=True)
    return path


def _onnx_file(model_path: str | Path, prefer_quantized: bool = False) -> Path:
    path = Path(model_path)
    if path.is_file():
        if path.suffix.lower() != ".onnx":
            raise RuntimeError(f"IREE requires an ONNX model, got: {path}")
        return path.resolve()

    quantized = [
        "onnx/model_int8.onnx",
        "onnx/model_quantized.onnx",
        "onnx/model_uint8.onnx",
        "onnx/model_q4.onnx",
        "onnx/model_q4f16.onnx",
    ]
    standard = [
        "onnx/model_fp16.onnx",
        "onnx/model.onnx",
    ]
    preferred = quantized + standard if prefer_quantized else standard + quantized
    for relative in preferred:
        candidate = path / relative
        if candidate.is_file():
            return candidate.resolve()
    candidates = sorted(path.rglob("*.onnx"))
    if len(candidates) == 1:
        return candidates[0].resolve()
    raise RuntimeError(
        "IREE could not select a unique ONNX graph. "
        "Pass a direct .onnx file or a repository containing model_fp16.onnx."
    )


def _onnx_numpy_dtype(elem_type: int) -> Any:
    import numpy as np

    return {
        1: np.float32,
        10: np.float16,
        7: np.int64,
        6: np.int32,
        9: np.bool_,
    }.get(elem_type, np.float32)


class IREEChatEngine:
    def __init__(self, model_path: str | Path, device: str = "Vulkan"):
        self.model_path = str(model_path)
        self.device = device.strip()
        self.lock = threading.Lock()

        try:
            iree_runtime = importlib.import_module("iree.runtime")
        except ImportError as error:
            raise RuntimeError(
                'IREE support is not installed. Re-run with: '
                'uvx --python 3.13 --from "ovutils[iree]" ovutils'
            ) from error

        self.iree_runtime = iree_runtime
        cpu_like = self.device.lower() in {"cpu", "local-task", "llvm"}
        self.onnx_path = _onnx_file(model_path, prefer_quantized=cpu_like)
        self.onnx_inputs = self._onnx_inputs()
        self.mlir_path, self.vmfb_path = self._prepare_model()
        driver = self._hal_driver()

        try:
            self.bound_module = iree_runtime.load_vm_flatbuffer_file(
                str(self.vmfb_path),
                driver=driver,
            )
        except (OSError, RuntimeError, ValueError) as error:
            if driver == "vulkan":
                raise RuntimeError(
                    "Could not load IREE model on Vulkan: the Vulkan HAL "
                    "device was unavailable or incompatible. "
                    "Run `uvx ovutils diagnose`; the RX 7600 smoke profile "
                    "uses the generic RDNA3 Vulkan target."
                ) from error
            raise RuntimeError(
                f"Could not load IREE model on {self.device}: {error}"
            ) from error

        function_names = [
            name
            for name in self.bound_module.vm_module.function_names
            if name not in {"__init"} and not name.endswith("$async")
        ]
        preferred = "main_graph" if "main_graph" in function_names else None
        self.function_name = preferred or (function_names[0] if function_names else None)
        if self.function_name is None:
            raise RuntimeError("IREE compiled module exports no callable function")
        self.function = getattr(self.bound_module, self.function_name)

        self.tokenizer = self._load_tokenizer()
        self.config = self._load_config()
        self.tokenizer_config = self._load_tokenizer_config()
        hidden_size = int(
            self.config.get(
                "hidden_size",
                self.config.get("n_embd", self.config.get("dim", 768)),
            )
        )
        self.n_layer = int(
            self.config.get(
                "n_layer",
                self.config.get("num_hidden_layers", 6),
            )
        )
        self.n_head = int(
            self.config.get(
                "n_head",
                self.config.get("num_attention_heads", 12),
            )
        )
        self.n_kv_head = int(
            self.config.get(
                "n_kv_head",
                self.config.get(
                    "num_key_value_heads",
                    self.n_head,
                ),
            )
        )
        self.head_dim = int(
            self.config.get(
                "head_dim",
                self.config.get("head_size", hidden_size // max(self.n_head, 1)),
            )
        )

    def _onnx_inputs(self) -> list[tuple[str, int]]:
        import onnx

        model = onnx.load(str(self.onnx_path), load_external_data=False)
        return [
            (value.name, value.type.tensor_type.elem_type)
            for value in model.graph.input
        ]

    def _load_config(self) -> dict[str, Any]:
        import json

        root = Path(self.model_path)
        if root.is_file():
            root = root.parent
        config_path = root / "config.json"
        if not config_path.is_file():
            return {}
        try:
            return json.loads(config_path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            return {}

    def _load_tokenizer_config(self) -> dict[str, Any]:
        import json

        root = Path(self.model_path)
        if root.is_file():
            root = root.parent
        config_path = root / "tokenizer_config.json"
        if not config_path.is_file():
            return {}
        try:
            return json.loads(config_path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            return {}

    def _load_tokenizer(self) -> Any:
        root = Path(self.model_path)
        if root.is_file():
            root = root.parent
        tokenizer_path = root / "tokenizer.json"
        if not tokenizer_path.is_file():
            return None
        try:
            tokenizers = importlib.import_module("tokenizers")
            Tokenizer = tokenizers.Tokenizer

            return Tokenizer.from_file(str(tokenizer_path))
        except ImportError:
            return None
        except (AttributeError, OSError, RuntimeError, TypeError, ValueError):
            return None

    def _target(self) -> str:
        normalized = self.device.lower()
        if normalized in {"gfx1102", "rx7600", "7600"}:
            return "rdna3"
        if normalized in {"cpu", "local-task", "llvm"}:
            return "llvm-cpu"
        return "rdna3"

    def _hal_driver(self) -> str:
        if self.device.lower() in {
            "vulkan",
            "gpu",
            "auto",
            "rx7600",
            "7600",
            "gfx1102",
        }:
            return "vulkan"
        return "local-task"

    def _prepare_model(self) -> tuple[Path, Path]:
        digest = hashlib.sha256()
        with self.onnx_path.open("rb") as model_file:
            for chunk in iter(lambda: model_file.read(1024 * 1024), b""):
                digest.update(chunk)
        external_data = sorted(
            path
            for path in self.onnx_path.parent.rglob("*")
            if path.is_file()
            and (
                "onnx_data" in path.name
                or path.name.startswith(f"{self.onnx_path.name}_data")
            )
        )
        for external_path in external_data:
            digest.update(external_path.name.encode("utf-8"))
            with external_path.open("rb") as external_file:
                for chunk in iter(lambda: external_file.read(1024 * 1024), b""):
                    digest.update(chunk)
        model_hash = digest.hexdigest()[:16]
        target = self._target()
        try:
            compiler_version = importlib.metadata.version("iree-base-compiler")
        except importlib.metadata.PackageNotFoundError:
            compiler_version = "unknown"
        cache = _cache_root() / "iree" / (
            f"{model_hash}-{target}-iree{compiler_version}-kv-v5"
        )
        cache.mkdir(parents=True, exist_ok=True)
        mlir_path = cache / "model.mlir"
        vmfb_path = cache / "model.vmfb"
        if vmfb_path.is_file():
            return mlir_path, vmfb_path

        importer = shutil.which("iree-import-onnx")
        compiler = shutil.which("iree-compile")
        if importer is None or compiler is None:
            raise RuntimeError(
                'IREE compiler tools are unavailable. Re-run with: '
                'uvx --python 3.13 --from "ovutils[iree]" ovutils'
            )

        temp_suffix = uuid.uuid4().hex
        temp_mlir_path = cache / f".model-{temp_suffix}.mlir"
        temp_vmfb_path = cache / f".model-{temp_suffix}.vmfb"
        import_command = [
            importer,
            str(self.onnx_path),
            "--opset-version",
            "14",
            "-o",
            str(temp_mlir_path),
        ]
        try:
            subprocess.run(
                import_command,
                check=True,
                timeout=1200,
                capture_output=True,
                text=True,
            )
            temp_mlir_path.replace(mlir_path)
        except subprocess.TimeoutExpired as error:
            temp_mlir_path.unlink(missing_ok=True)
            raise RuntimeError(
                f"IREE ONNX import timed out after 1200 seconds: {self.onnx_path}"
            ) from error
        except subprocess.CalledProcessError as error:
            temp_mlir_path.unlink(missing_ok=True)
            details = (error.stderr or error.stdout or "").strip()
            suffix = f"\n{details[-4000:]}" if details else ""
            raise RuntimeError(
                f"IREE ONNX import failed for {self.onnx_path}.{suffix}"
            ) from error

        compile_command = [
            compiler,
            str(mlir_path),
            "--iree-hal-target-device=vulkan",
            "-o",
            str(temp_vmfb_path),
        ]
        if target == "gfx1102":
            compile_command.insert(
                3,
                "--iree-vulkan-target=gfx1102",
            )
        elif target == "rdna3":
            compile_command.insert(
                3,
                "--iree-vulkan-target=rdna3",
            )
        else:
            compile_command = [
                compiler,
                str(mlir_path),
                "--iree-hal-target-device=local",
                "--iree-hal-local-target-device-backends=llvm-cpu",
                "-o",
                str(temp_vmfb_path),
            ]
        try:
            subprocess.run(
                compile_command,
                check=True,
                timeout=1200,
                capture_output=True,
                text=True,
            )
            temp_vmfb_path.replace(vmfb_path)
        except subprocess.TimeoutExpired as error:
            temp_vmfb_path.unlink(missing_ok=True)
            raise RuntimeError(
                f"IREE Vulkan compile timed out after 1200 seconds: {target}"
            ) from error
        except subprocess.CalledProcessError as error:
            temp_vmfb_path.unlink(missing_ok=True)
            details = (error.stderr or error.stdout or "").strip()
            suffix = f"\n{details[-4000:]}" if details else ""
            raise RuntimeError(
                f"IREE Vulkan compile failed for target '{target}'.{suffix}"
            ) from error
        return mlir_path, vmfb_path

    def format_messages(self, messages: list[dict[str, str]]) -> str:
        chat_template = self.tokenizer_config.get("chat_template")
        if not isinstance(chat_template, str):
            chat_template = None
        if chat_template:
            try:
                from jinja2 import Environment
                from jinja2.exceptions import TemplateError
            except ImportError:
                chat_template = None
            else:
                environment = Environment(trim_blocks=True, lstrip_blocks=True)
                template = environment.from_string(chat_template)
                try:
                    return template.render(
                        messages=messages,
                        add_generation_prompt=True,
                        bos_token=self.tokenizer_config.get("bos_token"),
                        eos_token=self.tokenizer_config.get("eos_token"),
                    )
                except (TemplateError, TypeError, ValueError):
                    chat_template = None
        parts = []
        for message in messages:
            role = message.get("role", "user")
            content = message.get("content", "")
            parts.append(f"{role.capitalize()}: {content}")
        parts.append("Assistant:")
        return "\n".join(parts)

    def _encode(self, text: str) -> list[int]:
        if self.tokenizer is not None:
            return list(self.tokenizer.encode(text, add_special_tokens=False).ids)
        if not text:
            return []
        return [ord(character) % 50257 for character in text]

    def count_tokens(self, text: str) -> int:
        return len(self._encode(text))

    @property
    def token_count_method(self) -> str:
        return "exact" if self.tokenizer is not None else "estimated"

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

    def _decode(self, token_ids: list[int]) -> str:
        if self.tokenizer is not None:
            return self.tokenizer.decode(
                token_ids,
                skip_special_tokens=True,
            )
        return "".join(chr(token_id) for token_id in token_ids if token_id < 256)

    def _sample(self, logits: Any, temperature: float, top_p: float) -> int:
        import numpy as np

        values = np.asarray(logits, dtype=np.float32).reshape(-1)
        if temperature <= 0:
            return int(np.argmax(values))
        values = values / max(temperature, 1e-6)
        values -= np.max(values)
        probabilities = np.exp(values)
        probabilities /= np.sum(probabilities)
        if top_p < 1.0:
            indexes = np.argsort(probabilities)[::-1]
            sorted_probabilities = probabilities[indexes]
            cutoff = np.searchsorted(
                np.cumsum(sorted_probabilities),
                top_p,
                side="right",
            )
            keep = indexes[: max(1, cutoff + 1)]
            filtered = np.zeros_like(probabilities)
            filtered[keep] = probabilities[keep]
            probabilities = filtered / np.sum(filtered)
        return int(np.random.choice(len(probabilities), p=probabilities))

    def _host_value(self, value: Any) -> Any:
        import numpy as np

        if hasattr(value, "to_host"):
            value = value.to_host()
        try:
            return np.asarray(value)
        except (AttributeError, RuntimeError, TypeError, ValueError):
            return value

    def generation_config(
        self,
        max_new_tokens: int = 512,
        temperature: float = 0.7,
        top_p: float = 0.9,
    ) -> dict[str, Any]:
        return {
            "max_new_tokens": max_new_tokens,
            "temperature": temperature,
            "top_p": top_p,
        }

    def _eos_ids(self) -> set[int]:
        eos_ids: set[int] = set()
        eos_value = self.config.get(
            "eos_token_id",
            self.tokenizer_config.get("eos_token_id"),
        )
        if isinstance(eos_value, int):
            eos_ids.add(eos_value)
        elif isinstance(eos_value, list):
            eos_ids.update(int(value) for value in eos_value)
        elif isinstance(eos_value, str) and self.tokenizer is not None:
            eos_ids.update(
                int(token_id)
                for token_id in self.tokenizer.encode(
                    eos_value,
                    add_special_tokens=False,
                ).ids
            )
        eos_ids.add(50256)
        eos_ids.discard(0)
        return eos_ids

    def generate(
        self,
        messages: list[dict[str, str]],
        max_new_tokens: int = 512,
        temperature: float = 0.7,
        top_p: float = 0.9,
    ) -> str:
        return "".join(
            self.stream(
                messages,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                top_p=top_p,
            )
        )

    def stream(
        self,
        messages: list[dict[str, str]],
        max_new_tokens: int = 512,
        temperature: float = 0.7,
        top_p: float = 0.9,
    ) -> Iterator[str]:
        import numpy as np

        prompt = self.format_messages(messages)
        input_ids = self._encode(prompt)
        if not input_ids:
            input_ids = [50256]

        # Exported decoder-with-past graphs reject a zero-length dummy
        # KV buffer on Vulkan. Seed a single dummy past position.
        past_length = 1
        sequence_length = len(input_ids)
        cache_names = [
            name
            for name, _ in self.onnx_inputs
            if "past_key_values" in name
        ]
        if not cache_names:
            with self.lock:
                for _ in range(max_new_tokens):
                    sequence_length = len(input_ids)
                    token_input = np.asarray([input_ids], dtype=np.int64)
                    attention_mask = np.ones(
                        (1, sequence_length),
                        dtype=np.int64,
                    )
                    position_ids = np.arange(
                        sequence_length,
                        dtype=np.int64,
                    ).reshape(1, sequence_length)
                    arguments = []
                    for name, elem_type in self.onnx_inputs:
                        dtype = _onnx_numpy_dtype(elem_type)
                        if name == "input_ids":
                            arguments.append(token_input.astype(dtype, copy=False))
                        elif name == "attention_mask":
                            arguments.append(attention_mask.astype(dtype, copy=False))
                        elif name == "position_ids":
                            arguments.append(position_ids.astype(dtype, copy=False))
                        else:
                            raise RuntimeError(
                                f"IREE ONNX model has unsupported input '{name}'"
                            )

                    try:
                        result = self.function(*arguments)
                    except (OSError, RuntimeError, TypeError, ValueError) as error:
                        raise RuntimeError(
                            f"IREE generation failed on {self.device}: {error}"
                        ) from error

                    if isinstance(result, (tuple, list)):
                        logits = self._host_value(result[0])
                    else:
                        logits = self._host_value(result)
                    next_logits = np.asarray(logits, dtype=np.float32)[:, -1, :]
                    next_token = self._sample(next_logits, temperature, top_p)

                    if next_token in self._eos_ids():
                        break
                    yield self._decode([next_token])
                    input_ids = [*input_ids, next_token]
            return

        cache_types = {
            name: elem_type
            for name, elem_type in self.onnx_inputs
            if name in cache_names
        }
        cache_values = {
            name: np.zeros(
                (1, self.n_kv_head, past_length, self.head_dim),
                dtype=_onnx_numpy_dtype(cache_types[name]),
            )
            for name in cache_names
        }

        generated: list[int] = []
        eos_ids = self._eos_ids()

        with self.lock:
            for step in range(max_new_tokens):
                token_input = np.asarray([input_ids], dtype=np.int64)
                attention_mask = np.ones(
                    (1, past_length + sequence_length),
                    dtype=np.int64,
                )
                position_ids = np.arange(
                    past_length - 1,
                    past_length - 1 + sequence_length,
                    dtype=np.int64,
                ).reshape(1, sequence_length)
                arguments = []
                for name, elem_type in self.onnx_inputs:
                    dtype = _onnx_numpy_dtype(elem_type)
                    if name == "input_ids":
                        arguments.append(token_input.astype(dtype, copy=False))
                    elif name == "attention_mask":
                        arguments.append(attention_mask.astype(dtype, copy=False))
                    elif name == "position_ids":
                        arguments.append(position_ids.astype(dtype, copy=False))
                    elif name in cache_values:
                        arguments.append(cache_values[name])
                    else:
                        raise RuntimeError(
                            f"IREE ONNX model has unsupported input '{name}'"
                        )

                try:
                    result = self.function(*arguments)
                except (OSError, RuntimeError, ValueError) as error:
                    raise RuntimeError(
                        f"IREE generation failed on {self.device}: {error}"
                    ) from error

                if isinstance(result, (tuple, list)):
                    values = list(result)
                else:
                    values = [result]
                logits = self._host_value(values[0])
                next_logits = logits[:, -1, :]
                next_token = self._sample(
                    next_logits,
                    temperature,
                    top_p,
                )

                if next_token in eos_ids:
                    break
                generated.append(next_token)
                yield self._decode([next_token])

                present_values = values[1:]
                if len(present_values) != len(cache_names):
                    raise RuntimeError(
                        "IREE model returned unexpected KV-cache outputs"
                    )
                cache_values = {
                    name: self._host_value(value)
                    for name, value in zip(cache_names, present_values)
                }
                past_length = past_length + sequence_length
                sequence_length = 1
                input_ids = [next_token]
