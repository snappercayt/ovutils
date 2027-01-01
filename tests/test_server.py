from fastapi.testclient import TestClient

from ovutils.server import create_app


class FakeEngine:
    def generate(self, messages, max_new_tokens, temperature, top_p):
        return "hello"

    def stream(self, messages, max_new_tokens, temperature, top_p):
        yield "hel"
        yield "lo"

    def count_tokens(self, text):
        return len(text)


def test_models_endpoint() -> None:
    app = create_app(FakeEngine(), "test/model")
    response = TestClient(app).get("/v1/models")
    assert response.status_code == 200
    assert response.json()["data"][0]["id"] == "test/model"


def test_health_endpoint() -> None:
    response = TestClient(create_app(FakeEngine(), "test/model")).get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_chat_completion() -> None:
    app = create_app(FakeEngine(), "test/model")
    response = TestClient(app).post(
        "/v1/chat/completions",
        json={
            "messages": [{"role": "user", "content": "Hi"}],
        },
    )
    assert response.status_code == 200
    assert response.json()["choices"][0]["message"]["content"] == "hello"


def test_ollama_tags_endpoint() -> None:
    response = TestClient(create_app(FakeEngine(), "test/model")).get("/api/tags")
    assert response.status_code == 200
    assert response.json()["models"][0]["name"] == "test/model"


def test_ollama_show_endpoint() -> None:
    app = create_app(FakeEngine(), "test/model")
    response = TestClient(app).post("/api/show", json={"model": "test/model"})
    assert response.status_code == 200
    assert response.json()["model_info"]["general.name"] == "test/model"


def test_ollama_chat_endpoint() -> None:
    app = create_app(FakeEngine(), "test/model")
    response = TestClient(app).post(
        "/api/chat",
        json={
            "model": "test/model",
            "messages": [{"role": "user", "content": "Hi"}],
            "stream": False,
        },
    )
    assert response.status_code == 200
    assert response.json()["message"]["content"] == "hello"


def test_ollama_generate_endpoint() -> None:
    response = TestClient(create_app(FakeEngine(), "test/model")).post(
        "/api/generate",
        json={"model": "test/model", "prompt": "Hi", "stream": False},
    )
    assert response.status_code == 200
    assert response.json()["response"] == "hello"
    assert response.json()["prompt_eval_count"] >= 1
    assert response.json()["eval_count"] == 5

def test_chat_completion_reports_token_usage() -> None:
    response = TestClient(create_app(FakeEngine(), "test/model")).post(
        "/v1/chat/completions",
        json={"messages": [{"role": "user", "content": "Hi"}]},
    )
    usage = response.json()["usage"]
    assert usage["completion_tokens"] == 5
    assert usage["prompt_tokens"] >= 1
    assert usage["total_tokens"] == usage["prompt_tokens"] + usage["completion_tokens"]

def test_chat_stream_can_include_usage() -> None:
    app = create_app(FakeEngine(), "test/model")
    response = TestClient(app).post(
        "/v1/chat/completions",
        json={
            "messages": [{"role": "user", "content": "Hi"}],
            "stream": True,
            "stream_options": {"include_usage": True},
        },
    )
    assert response.status_code == 200
    assert '"usage"' in response.text

def test_api_bearer_authentication() -> None:
    app = create_app(FakeEngine(), "test/model", api_token="secret")
    client = TestClient(app)
    assert client.get("/health").status_code == 200
    assert client.get("/v1/models").status_code == 401
    response = client.get(
        "/v1/models",
        headers={"Authorization": "Bearer secret"},
    )
    assert response.status_code == 200

def test_api_bearer_authentication_rejects_malformed_header() -> None:
    app = create_app(FakeEngine(), "test/model", api_token="secret")
    client = TestClient(app)
    response = client.get(
        "/v1/models",
        headers={"Authorization": "Token secret"},
    )
    assert response.status_code == 401
    assert response.headers["www-authenticate"] == "Bearer"

def test_text_completion_reports_usage() -> None:
    app = create_app(FakeEngine(), "test/model")
    response = TestClient(app).post(
        "/v1/completions",
        json={"prompt": "Hi"},
    )
    assert response.status_code == 200
    usage = response.json()["usage"]
    assert usage["completion_tokens"] == 5
    assert usage["total_tokens"] == usage["prompt_tokens"] + 5

def test_text_completion_stream_can_include_usage() -> None:
    app = create_app(FakeEngine(), "test/model")
    response = TestClient(app).post(
        "/v1/completions",
        json={
            "prompt": "Hi",
            "stream": True,
            "stream_options": {"include_usage": True},
        },
    )
    assert response.status_code == 200
    assert '"usage"' in response.text

def test_generation_timeout_returns_gateway_timeout() -> None:
    import time

    class SlowEngine(FakeEngine):
        def generate(self, messages, max_new_tokens, temperature, top_p):
            time.sleep(0.05)
            return "late"

    app = create_app(
        SlowEngine(),
        "test/model",
        request_timeout=0.01,
    )
    response = TestClient(app).post(
        "/v1/chat/completions",
        json={"messages": [{"role": "user", "content": "Hi"}]},
    )
    assert response.status_code == 504

def test_concurrency_limit_returns_too_many_requests() -> None:
    import threading

    started = threading.Event()
    release = threading.Event()

    class BlockingEngine(FakeEngine):
        def generate(self, messages, max_new_tokens, temperature, top_p):
            started.set()
            release.wait(timeout=2)
            return "hello"

    app = create_app(
        BlockingEngine(),
        "test/model",
        concurrency_limit=1,
    )
    result = {}

    def first_request() -> None:
        result["first"] = TestClient(app).post(
            "/v1/chat/completions",
            json={"messages": [{"role": "user", "content": "Hi"}]},
        )

    worker = threading.Thread(target=first_request)
    worker.start()
    assert started.wait(timeout=1)
    second = TestClient(app).post(
        "/v1/chat/completions",
        json={"messages": [{"role": "user", "content": "Hi"}]},
    )
    assert second.status_code == 429
    assert second.json()["detail"] == "Server is busy; retry later"
    release.set()
    worker.join(timeout=2)


def test_runtime_error_returns_service_unavailable() -> None:
    class BrokenEngine(FakeEngine):
        def generate(self, messages, max_new_tokens, temperature, top_p):
            raise RuntimeError("model unavailable")

    app = create_app(BrokenEngine(), "test/model")
    response = TestClient(app).post(
        "/v1/chat/completions",
        json={"messages": [{"role": "user", "content": "Hi"}]},
    )
    assert response.status_code == 503
    assert response.json()["detail"] == "model unavailable"
