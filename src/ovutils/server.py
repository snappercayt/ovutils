from __future__ import annotations

import json
import time
import uuid
from collections.abc import Iterator
from typing import Literal, Protocol

from fastapi import FastAPI
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from . import __version__


class EngineProtocol(Protocol):
    def generate(
        self,
        messages: list[dict[str, str]],
        max_new_tokens: int,
        temperature: float,
        top_p: float,
    ) -> str: ...

    def stream(
        self,
        messages: list[dict[str, str]],
        max_new_tokens: int,
        temperature: float,
        top_p: float,
    ) -> Iterator[str]: ...


class ChatMessage(BaseModel):
    role: Literal["system", "user", "assistant"] = "user"
    content: str


class ChatRequest(BaseModel):
    model: str | None = None
    messages: list[ChatMessage]
    temperature: float = Field(default=0.7, ge=0, le=2)
    top_p: float = Field(default=0.9, ge=0, le=1)
    max_tokens: int = Field(default=512, ge=1, le=32768)
    stream: bool = False


class CompletionRequest(BaseModel):
    model: str | None = None
    prompt: str
    temperature: float = Field(default=0.7, ge=0, le=2)
    top_p: float = Field(default=0.9, ge=0, le=1)
    max_tokens: int = Field(default=512, ge=1, le=32768)
    stream: bool = False


class OllamaChatRequest(BaseModel):
    model: str | None = None
    messages: list[ChatMessage] = Field(default_factory=list)
    stream: bool = True
    options: dict = Field(default_factory=dict)


class OllamaGenerateRequest(BaseModel):
    model: str | None = None
    prompt: str
    stream: bool = True
    options: dict = Field(default_factory=dict)


class OllamaShowRequest(BaseModel):
    model: str


def create_app(engine: EngineProtocol, model_name: str) -> FastAPI:
    app = FastAPI(title="ovutils", version=__version__)

    def sse(events: Iterator[str], request_id: str) -> Iterator[str]:
        for text in events:
            payload = {
                "id": request_id,
                "object": "chat.completion.chunk",
                "created": int(time.time()),
                "model": model_name,
                "choices": [
                    {"index": 0, "delta": {"content": text}, "finish_reason": None}
                ],
            }
            yield f"data: {json.dumps(payload)}\n\n"
        yield "data: [DONE]\n\n"

    @app.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.get("/v1/models")
    def models() -> dict:
        return {
            "object": "list",
            "data": [{"id": model_name, "object": "model", "owned_by": "ovutils"}],
        }

    @app.get("/api/tags")
    def ollama_tags() -> dict:
        now = "1970-01-01T00:00:00Z"
        return {
            "models": [
                {
                    "name": model_name,
                    "model": model_name,
                    "modified_at": now,
                    "size": 0,
                    "digest": "sha256:",
                    "details": {
                        "format": "openvino",
                        "family": "ovutils",
                        "families": ["ovutils"],
                        "parameter_size": "unknown",
                        "quantization_level": "unknown",
                    },
                }
            ]
        }

    @app.post("/api/show")
    def ollama_show(request: OllamaShowRequest) -> dict:
        return {
            "model_info": {
                "general.architecture": "openvino",
                "general.name": model_name,
            },
            "parameters": "",
            "template": "{{ .Prompt }}",
            "details": {
                "format": "openvino",
                "family": "ovutils",
                "families": ["ovutils"],
                "parameter_size": "unknown",
                "quantization_level": "unknown",
            },
        }

    @app.post("/api/chat")
    def ollama_chat(request: OllamaChatRequest):
        messages = [
            message.model_dump(exclude_none=True) for message in request.messages
        ]
        options = request.options
        max_tokens = int(options.get("num_predict", 512))
        temperature = float(options.get("temperature", 0.7))
        top_p = float(options.get("top_p", 0.9))

        def chunks() -> Iterator[str]:
            if request.stream:
                for text in engine.stream(
                    messages, max_tokens, temperature, top_p
                ):
                    yield json.dumps(
                        {
                            "model": model_name,
                            "created_at": "1970-01-01T00:00:00Z",
                            "message": {"role": "assistant", "content": text},
                            "done": False,
                        }
                    ) + "\n"
                yield json.dumps(
                    {
                        "model": model_name,
                        "created_at": "1970-01-01T00:00:00Z",
                        "message": {"role": "assistant", "content": ""},
                        "done": True,
                        "done_reason": "stop",
                    }
                ) + "\n"
            else:
                text = engine.generate(
                    messages, max_tokens, temperature, top_p
                )
                yield json.dumps(
                    {
                        "model": model_name,
                        "created_at": "1970-01-01T00:00:00Z",
                        "message": {"role": "assistant", "content": text},
                        "done": True,
                        "done_reason": "stop",
                    }
                )

        if request.stream:
            return StreamingResponse(
                chunks(),
                media_type="application/x-ndjson",
                headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
            )
        payload = json.loads(next(iter(chunks())))
        return payload

    @app.post("/api/generate")
    def ollama_generate(request: OllamaGenerateRequest):
        messages = [{"role": "user", "content": request.prompt}]
        options = request.options
        max_tokens = int(options.get("num_predict", 512))
        temperature = float(options.get("temperature", 0.7))
        top_p = float(options.get("top_p", 0.9))

        def chunks() -> Iterator[str]:
            if request.stream:
                for text in engine.stream(
                    messages, max_tokens, temperature, top_p
                ):
                    yield json.dumps(
                        {
                            "model": model_name,
                            "created_at": "1970-01-01T00:00:00Z",
                            "response": text,
                            "done": False,
                        }
                    ) + "\n"
                yield json.dumps(
                    {
                        "model": model_name,
                        "created_at": "1970-01-01T00:00:00Z",
                        "response": "",
                        "done": True,
                        "done_reason": "stop",
                    }
                ) + "\n"
            else:
                text = engine.generate(
                    messages, max_tokens, temperature, top_p
                )
                yield json.dumps(
                    {
                        "model": model_name,
                        "created_at": "1970-01-01T00:00:00Z",
                        "response": text,
                        "done": True,
                        "done_reason": "stop",
                    }
                )

        if request.stream:
            return StreamingResponse(
                chunks(),
                media_type="application/x-ndjson",
                headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
            )
        return json.loads(next(iter(chunks())))

    @app.post("/v1/chat/completions", response_model=None)
    def chat(request: ChatRequest):
        messages = [
            message.model_dump(exclude_none=True) for message in request.messages
        ]
        request_id = f"chatcmpl-{uuid.uuid4().hex}"
        if request.stream:
            events = engine.stream(
                messages, request.max_tokens, request.temperature, request.top_p
            )
            return StreamingResponse(
                sse(events, request_id),
                media_type="text/event-stream",
                headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
            )
        text = engine.generate(
            messages, request.max_tokens, request.temperature, request.top_p
        )
        return {
            "id": request_id,
            "object": "chat.completion",
            "created": int(time.time()),
            "model": model_name,
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": text},
                    "finish_reason": "stop",
                }
            ],
            "usage": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
        }

    @app.post("/v1/completions", response_model=None)
    def completions(request: CompletionRequest):
        messages = [{"role": "user", "content": request.prompt}]
        request_id = f"cmpl-{uuid.uuid4().hex}"
        if request.stream:
            events = engine.stream(
                messages, request.max_tokens, request.temperature, request.top_p
            )

            def text_sse() -> Iterator[str]:
                for text in events:
                    payload = {
                        "id": request_id,
                        "object": "text_completion",
                        "created": int(time.time()),
                        "model": model_name,
                        "choices": [{"index": 0, "text": text, "finish_reason": None}],
                    }
                    yield f"data: {json.dumps(payload)}\n\n"
                yield "data: [DONE]\n\n"

            return StreamingResponse(text_sse(), media_type="text/event-stream")
        text = engine.generate(
            messages, request.max_tokens, request.temperature, request.top_p
        )
        return {
            "id": request_id,
            "object": "text_completion",
            "created": int(time.time()),
            "model": model_name,
            "choices": [{"index": 0, "text": text, "finish_reason": "stop"}],
        }

    return app
