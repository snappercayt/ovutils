from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path
from typing import Any

import openvino_genai as ov_genai


class ChatEngine:
    def __init__(self, model_path: str | Path, device: str = "CPU"):
        self.model_path = str(model_path)
        self.device = device
        self.pipeline = ov_genai.LLMPipeline(self.model_path, device)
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

    def generate(
        self,
        messages: list[dict[str, str]],
        max_new_tokens: int = 512,
        temperature: float = 0.7,
        top_p: float = 0.9,
    ) -> str:
        prompt = self.format_messages(messages)
        config = self.generation_config(max_new_tokens, temperature, top_p)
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

        class Streamer:
            def __init__(self) -> None:
                self.queue: list[str] = []

            def write(self, token: str) -> bool:
                self.queue.append(str(token))
                return False

        streamer = Streamer()
        try:
            self.pipeline.generate(prompt, config, streamer)
        except TypeError:
            # Compatibility for OpenVINO GenAI builds whose Python API expects
            # a callable streamer rather than a streamer object.
            self.pipeline.generate(prompt, config, streamer.write)
        yield from streamer.queue
