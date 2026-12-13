from fastapi.testclient import TestClient

from ovutils.server import create_app


class FakeEngine:
    def generate(self, messages, max_new_tokens, temperature, top_p):
        return "hello"

    def stream(self, messages, max_new_tokens, temperature, top_p):
        yield "hel"
        yield "lo"


def test_models_endpoint() -> None:
    app = create_app(FakeEngine(), "test/model")
    response = TestClient(app).get("/v1/models")
    assert response.status_code == 200
    assert response.json()["data"][0]["id"] == "test/model"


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


def test_ollama_generate_endpoint() -> None:
    response = TestClient(create_app(FakeEngine(), "test/model")).post(
        "/api/generate",
        json={"model": "test/model", "prompt": "Hi", "stream": False},
    )
    assert response.status_code == 200
    assert response.json()["response"] == "hello"
