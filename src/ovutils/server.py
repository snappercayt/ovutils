from __future__ import annotations

import asyncio
import json
import logging
import math
import secrets
import time
import uuid
from collections.abc import AsyncIterator, Iterator
from typing import Literal, Protocol

from fastapi import FastAPI, HTTPException
from fastapi.responses import JSONResponse, StreamingResponse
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
    stream_options: dict = Field(default_factory=dict)


class CompletionRequest(BaseModel):
    model: str | None = None
    prompt: str
    temperature: float = Field(default=0.7, ge=0, le=2)
    top_p: float = Field(default=0.9, ge=0, le=1)
    max_tokens: int = Field(default=512, ge=1, le=32768)
    stream: bool = False
    stream_options: dict = Field(default_factory=dict)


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


class RequestTimeoutError(RuntimeError):
    pass


class ConcurrencyPool:
    def __init__(self, limit: int) -> None:
        self.limit = limit
        self.active = 0
        self._lock = asyncio.Lock()

    async def acquire(self) -> bool:
        async with self._lock:
            if self.active >= self.limit:
                return False
            self.active += 1
            return True

    async def release(self) -> None:
        async with self._lock:
            self.active = max(0, self.active - 1)


def create_app(
    engine: EngineProtocol,
    model_name: str,
    *,
    api_token: str | None = None,
    request_timeout: float = 300.0,
    concurrency_limit: int = 1,
) -> FastAPI:
    if not math.isfinite(request_timeout) or request_timeout <= 0:
        raise ValueError("request_timeout must be greater than zero")
    if concurrency_limit <= 0:
        raise ValueError("concurrency_limit must be at least one")
    app = FastAPI(title="ovutils", version=__version__)
    concurrency = ConcurrencyPool(concurrency_limit)
    logger = logging.getLogger("ovutils.server")

    @app.middleware("http")
    async def authenticate(request, call_next):
        request_id = uuid.uuid4().hex
        request.state.request_id = request_id
        request.state.streaming = False
        request.state.concurrency_outcome = "not_requested"
        request.state.error_category = "none"
        started = time.monotonic()
        if api_token and request.url.path != "/health":
            authorization = request.headers.get("Authorization", "")
            expected = f"Bearer {api_token}"
            if not secrets.compare_digest(authorization, expected):
                return JSONResponse(
                    status_code=401,
                    content={"detail": "Unauthorized"},
                    headers={"WWW-Authenticate": "Bearer"},
                )
        try:
            response = await call_next(request)
        except Exception:
            logger.exception(
                "request_failed",
                extra={
                    "request_id": request_id,
                    "endpoint": request.url.path,
                    "model": model_name,
                    "streaming": request.method == "POST",
                    "duration_ms": int((time.monotonic() - started) * 1000),
                    "concurrency_outcome": getattr(
                        request.state,
                        "concurrency_outcome",
                        "not_requested",
                    ),
                    "error_category": "provider_or_internal",
                },
            )
            raise
        if response.status_code == 429:
            request.state.concurrency_outcome = "rejected"
            request.state.error_category = "concurrency"
        elif request.method == "POST":
            request.state.concurrency_outcome = "accepted"
        if response.status_code == 504:
            request.state.error_category = "timeout"
        if response.status_code == 503:
            request.state.error_category = "provider_or_internal"
        duration_ms = int((time.monotonic() - started) * 1000)
        response.headers["X-Request-ID"] = request_id
        logger.info(
            "request_completed",
            extra={
                "request_id": request_id,
                "endpoint": request.url.path,
                "model": model_name,
                "http_status": response.status_code,
                "duration_ms": duration_ms,
                "streaming": getattr(request.state, "streaming", False),
                "concurrency_outcome": getattr(
                    request.state,
                    "concurrency_outcome",
                    "not_requested",
                ),
                "error_category": getattr(
                    request.state,
                    "error_category",
                    "none",
                ),
            },
        )
        return response

    def count_tokens(text: str) -> int:
        counter = getattr(engine, "count_tokens", None)
        if counter is not None:
            try:
                return int(counter(text))
            except (AttributeError, RuntimeError, TypeError, ValueError):
                pass
        return len(text.strip().split())

    def token_count_method() -> str:
        method = getattr(engine, "token_count_method", "estimated")
        if isinstance(method, property):
            method = "estimated"
        return str(method)

    def prompt_text(messages: list[dict[str, str]]) -> str:
        formatter = getattr(engine, "format_messages", None)
        if formatter is not None:
            try:
                return str(formatter(messages))
            except (AttributeError, RuntimeError, TypeError, ValueError):
                pass
        return "\n".join(
            f"{message.get('role', 'user').capitalize()}: {message.get('content', '')}"
            for message in messages
        )

    def usage(
        messages: list[dict[str, str]],
        completion: str,
    ) -> dict[str, int | str]:
        provider_usage = getattr(engine, "get_usage", None)
        if provider_usage is not None:
            try:
                reported = provider_usage(messages, completion)
                if isinstance(reported, dict):
                    prompt_tokens = int(reported.get("prompt_tokens", 0))
                    completion_tokens = int(reported.get("completion_tokens", 0))
                    total_tokens = reported.get(
                        "total_tokens",
                        prompt_tokens + completion_tokens,
                    )
                    return {
                        "prompt_tokens": prompt_tokens,
                        "completion_tokens": completion_tokens,
                        "total_tokens": int(total_tokens),
                        "token_count_method": str(
                            reported.get("token_count_method", "provider")
                        ),
                    }
            except (AttributeError, RuntimeError, TypeError, ValueError):
                pass
        prompt_tokens = count_tokens(prompt_text(messages))
        completion_tokens = count_tokens(completion)
        return {
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": prompt_tokens + completion_tokens,
            "token_count_method": token_count_method(),
        }

    def new_deadline() -> float:
        return time.monotonic() + request_timeout

    def remaining(deadline: float) -> float:
        return max(0.0, deadline - time.monotonic())

    def busy_response() -> JSONResponse:
        return JSONResponse(
            status_code=429,
            content={"detail": "Server is busy; retry later"},
            headers={"Retry-After": "1"},
        )

    async def generate_bounded(
        messages: list[dict[str, str]],
        max_tokens: int,
        temperature: float,
        top_p: float,
        deadline: float,
    ) -> str:
        timeout = remaining(deadline)
        if timeout <= 0:
            raise HTTPException(
                status_code=504,
                detail=f"Generation timed out after {request_timeout:g} seconds",
            )
        try:
            return await asyncio.wait_for(
                asyncio.to_thread(
                    engine.generate,
                    messages,
                    max_tokens,
                    temperature,
                    top_p,
                ),
                timeout=timeout,
            )
        except TimeoutError as error:
            raise HTTPException(
                status_code=504,
                detail=f"Generation timed out after {request_timeout:g} seconds",
            ) from error
        except RuntimeError as error:
            raise HTTPException(status_code=503, detail=str(error)) from error

    async def stream_bounded(
        messages: list[dict[str, str]],
        max_tokens: int,
        temperature: float,
        top_p: float,
        deadline: float,
    ) -> AsyncIterator[str]:
        sentinel = object()
        iterator = iter(
            engine.stream(messages, max_tokens, temperature, top_p)
        )
        while True:
            timeout = remaining(deadline)
            if timeout <= 0:
                raise RequestTimeoutError(
                    f"Streaming generation timed out after {request_timeout:g} seconds"
                )
            try:
                item = await asyncio.wait_for(
                    asyncio.to_thread(next, iterator, sentinel),
                    timeout=timeout,
                )
            except TimeoutError as error:
                raise RequestTimeoutError(
                    f"Streaming generation timed out after {request_timeout:g} seconds"
                ) from error
            except RuntimeError as error:
                raise HTTPException(status_code=503, detail=str(error)) from error
            if item is sentinel:
                break
            yield str(item)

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
    async def ollama_chat(request: OllamaChatRequest):
        if not await concurrency.acquire():
            return busy_response()
        deadline = new_deadline()
        messages = [
            message.model_dump(exclude_none=True) for message in request.messages
        ]
        options = request.options
        max_tokens = int(options.get("num_predict", 512))
        temperature = float(options.get("temperature", 0.7))
        top_p = float(options.get("top_p", 0.9))

        async def chunks() -> AsyncIterator[str]:
            try:
                if request.stream:
                    pieces = []
                    try:
                        async for text in stream_bounded(
                            messages, max_tokens, temperature, top_p, deadline
                        ):
                            pieces.append(text)
                            yield json.dumps(
                                {
                                    "model": model_name,
                                    "created_at": "1970-01-01T00:00:00Z",
                                    "message": {"role": "assistant", "content": text},
                                    "done": False,
                                }
                            ) + "\n"
                    except RequestTimeoutError as error:
                        yield json.dumps(
                            {
                                "model": model_name,
                                "created_at": "1970-01-01T00:00:00Z",
                                "error": str(error),
                                "done": True,
                            }
                        ) + "\n"
                    else:
                        prompt_eval_count = count_tokens(prompt_text(messages))
                        eval_count = count_tokens("".join(pieces))
                        yield json.dumps(
                            {
                                "model": model_name,
                                "created_at": "1970-01-01T00:00:00Z",
                                "message": {"role": "assistant", "content": ""},
                                "done": True,
                                "done_reason": "stop",
                                "prompt_eval_count": prompt_eval_count,
                                "eval_count": eval_count,
                                "prompt_eval_count_exact": token_count_method() == "exact",
                                "eval_count_exact": token_count_method() == "exact",
                            }
                        ) + "\n"
                else:
                    text = await generate_bounded(
                        messages, max_tokens, temperature, top_p, deadline
                    )
                    yield json.dumps(
                        {
                            "model": model_name,
                            "created_at": "1970-01-01T00:00:00Z",
                            "message": {"role": "assistant", "content": text},
                            "done": True,
                            "done_reason": "stop",
                            "prompt_eval_count": count_tokens(prompt_text(messages)),
                            "eval_count": count_tokens(text),
                            "prompt_eval_count_exact": token_count_method() == "exact",
                            "eval_count_exact": token_count_method() == "exact",
                        }
                    )
            finally:
                await concurrency.release()

        if request.stream:
            return StreamingResponse(
                chunks(),
                media_type="application/x-ndjson",
                headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
            )
        payload_text = ""
        async for chunk in chunks():
            payload_text = chunk
        return json.loads(payload_text)

    @app.post("/api/generate")
    async def ollama_generate(request: OllamaGenerateRequest):
        if not await concurrency.acquire():
            return busy_response()
        deadline = new_deadline()
        messages = [{"role": "user", "content": request.prompt}]
        options = request.options
        max_tokens = int(options.get("num_predict", 512))
        temperature = float(options.get("temperature", 0.7))
        top_p = float(options.get("top_p", 0.9))

        async def chunks() -> AsyncIterator[str]:
            try:
                if request.stream:
                    pieces = []
                    try:
                        async for text in stream_bounded(
                            messages, max_tokens, temperature, top_p, deadline
                        ):
                            pieces.append(text)
                            yield json.dumps(
                                {
                                    "model": model_name,
                                    "created_at": "1970-01-01T00:00:00Z",
                                    "response": text,
                                    "done": False,
                                }
                            ) + "\n"
                    except RequestTimeoutError as error:
                        yield json.dumps(
                            {
                                "model": model_name,
                                "created_at": "1970-01-01T00:00:00Z",
                                "error": str(error),
                                "done": True,
                            }
                        ) + "\n"
                    else:
                        yield json.dumps(
                            {
                                "model": model_name,
                                "created_at": "1970-01-01T00:00:00Z",
                                "response": "",
                                "done": True,
                                "done_reason": "stop",
                                "prompt_eval_count": count_tokens(prompt_text(messages)),
                                "eval_count": count_tokens("".join(pieces)),
                                "prompt_eval_count_exact": token_count_method() == "exact",
                                "eval_count_exact": token_count_method() == "exact",
                            }
                        ) + "\n"
                else:
                    text = await generate_bounded(
                        messages, max_tokens, temperature, top_p, deadline
                    )
                    yield json.dumps(
                        {
                            "model": model_name,
                            "created_at": "1970-01-01T00:00:00Z",
                            "response": text,
                            "done": True,
                            "done_reason": "stop",
                            "prompt_eval_count": count_tokens(prompt_text(messages)),
                            "eval_count": count_tokens(text),
                            "prompt_eval_count_exact": token_count_method() == "exact",
                            "eval_count_exact": token_count_method() == "exact",
                        }
                    )
            finally:
                await concurrency.release()

        if request.stream:
            return StreamingResponse(
                chunks(),
                media_type="application/x-ndjson",
                headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
            )
        payload_text = ""
        async for chunk in chunks():
            payload_text = chunk
        return json.loads(payload_text)

    @app.post("/v1/chat/completions", response_model=None)
    async def chat(request: ChatRequest):
        if not await concurrency.acquire():
            return busy_response()
        deadline = new_deadline()
        messages = [
            message.model_dump(exclude_none=True) for message in request.messages
        ]
        request_id = f"chatcmpl-{uuid.uuid4().hex}"
        if request.stream:
            async def chat_sse() -> AsyncIterator[str]:
                pieces = []
                try:
                    try:
                        async for text in stream_bounded(
                            messages,
                            request.max_tokens,
                            request.temperature,
                            request.top_p,
                            deadline,
                        ):
                            pieces.append(text)
                            payload = {
                                "id": request_id,
                                "object": "chat.completion.chunk",
                                "created": int(time.time()),
                                "model": model_name,
                                "choices": [
                                    {
                                        "index": 0,
                                        "delta": {"content": text},
                                        "finish_reason": None,
                                    }
                                ],
                            }
                            yield f"data: {json.dumps(payload)}\n\n"
                    except RequestTimeoutError as error:
                        yield (
                            f"data: {json.dumps({'error': {'message': str(error), 'type': 'timeout'}})}\n\n"
                        )
                        yield "data: [DONE]\n\n"
                    else:
                        if request.stream_options.get("include_usage", False):
                            usage_payload = {
                                "id": request_id,
                                "object": "chat.completion.chunk",
                                "created": int(time.time()),
                                "model": model_name,
                                "choices": [],
                                "usage": usage(messages, "".join(pieces)),
                            }
                            yield f"data: {json.dumps(usage_payload)}\n\n"
                        yield "data: [DONE]\n\n"
                finally:
                    await concurrency.release()

            return StreamingResponse(
                chat_sse(),
                media_type="text/event-stream",
                headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
            )
        try:
            text = await generate_bounded(
                messages,
                request.max_tokens,
                request.temperature,
                request.top_p,
                deadline,
            )
        finally:
            await concurrency.release()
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
            "usage": usage(messages, text),
        }

    @app.post("/v1/completions", response_model=None)
    async def completions(request: CompletionRequest):
        if not await concurrency.acquire():
            return busy_response()
        deadline = new_deadline()
        messages = [{"role": "user", "content": request.prompt}]
        request_id = f"cmpl-{uuid.uuid4().hex}"
        if request.stream:
            async def text_sse() -> AsyncIterator[str]:
                pieces = []
                try:
                    try:
                        async for text in stream_bounded(
                            messages,
                            request.max_tokens,
                            request.temperature,
                            request.top_p,
                            deadline,
                        ):
                            pieces.append(text)
                            payload = {
                                "id": request_id,
                                "object": "text_completion",
                                "created": int(time.time()),
                                "model": model_name,
                                "choices": [
                                    {
                                        "index": 0,
                                        "text": text,
                                        "finish_reason": None,
                                    }
                                ],
                            }
                            yield f"data: {json.dumps(payload)}\n\n"
                    except RequestTimeoutError as error:
                        yield (
                            f"data: {json.dumps({'error': {'message': str(error), 'type': 'timeout'}})}\n\n"
                        )
                        yield "data: [DONE]\n\n"
                    else:
                        if request.stream_options.get("include_usage", False):
                            usage_payload = {
                                "id": request_id,
                                "object": "text_completion",
                                "created": int(time.time()),
                                "model": model_name,
                                "choices": [],
                                "usage": usage(messages, "".join(pieces)),
                            }
                            yield f"data: {json.dumps(usage_payload)}\n\n"
                        yield "data: [DONE]\n\n"
                finally:
                    await concurrency.release()

            return StreamingResponse(text_sse(), media_type="text/event-stream")
        try:
            text = await generate_bounded(
                messages,
                request.max_tokens,
                request.temperature,
                request.top_p,
                deadline,
            )
        finally:
            await concurrency.release()
        return {
            "id": request_id,
            "object": "text_completion",
            "created": int(time.time()),
            "model": model_name,
            "choices": [{"index": 0, "text": text, "finish_reason": "stop"}],
            "usage": usage(messages, text),
        }

    return app
