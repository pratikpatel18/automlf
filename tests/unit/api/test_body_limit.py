from fastapi import FastAPI, HTTPException, Request
from fastapi.testclient import TestClient

from automl_forge.api.errors import register_handlers
from automl_forge.api.middleware import BodyLimitMiddleware


def _client(limit: int) -> TestClient:
    app = FastAPI()
    app.add_middleware(BodyLimitMiddleware, max_bytes=lambda: limit)
    register_handlers(app)

    @app.post("/echo")
    async def echo(request: Request) -> dict[str, int]:
        return {"n": len(await request.body())}

    @app.get("/boom")
    def boom() -> None:
        raise HTTPException(418)

    return TestClient(app)


def test_small_body_passes():
    assert _client(100).post("/echo", content=b"x" * 100).json() == {"n": 100}


def test_declared_length_over_limit_is_413_without_reading():
    r = _client(100).post("/echo", content=b"x" * 101)
    assert r.status_code == 413
    assert r.headers["content-type"].startswith("application/problem+json")


def test_chunked_body_without_content_length_is_cut_off():
    def chunks():
        for _ in range(10):
            yield b"x" * 50

    r = _client(100).post("/echo", content=chunks())  # Transfer-Encoding: chunked
    assert r.status_code == 413
    assert r.json()["status"] == 413


def test_get_requests_unaffected():
    assert _client(1).get("/boom").status_code == 418
