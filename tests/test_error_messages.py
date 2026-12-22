"""Failures answer with a fixed message; the detail goes to the log only."""

import logging
import time
from concurrent.futures import ThreadPoolExecutor

import jwt
import pytest
from fastapi.testclient import TestClient

from app.routes import document_routes
from main import app
from tests.test_entities import REQUESTS

DETAIL = "relation private_table at db.internal"
QUERY = "what the person typed"

client = TestClient(app, raise_server_exceptions=False)


@pytest.fixture(autouse=True)
def headers(monkeypatch, tmp_path):
    monkeypatch.setenv("JWT_SECRET", "secret")
    monkeypatch.delenv("RAG_JWT_SECRET", raising=False)
    monkeypatch.setattr(document_routes, "RAG_UPLOAD_DIR", str(tmp_path))
    (tmp_path / "missing.txt").write_text("text")
    token = jwt.encode({"id": "user-1", "exp": time.time() + 60}, "secret", "HS256")
    with ThreadPoolExecutor(max_workers=1) as executor:
        monkeypatch.setattr(app.state, "thread_pool", executor, raising=False)
        yield {"Authorization": f"Bearer {token}"}


def fail(*args, **kwargs):
    raise RuntimeError(DETAIL)


def request(route, headers):
    method, path = route
    options = dict(REQUESTS[route])
    if "query" in options.get("json", {}):
        options["json"] = {**options["json"], "query": QUERY}
    return client.request(
        method, path.replace("{id}", "file-1"), headers=headers, **options
    )


STATUSES = {
    ("GET", "/ids"): 500,
    ("GET", "/documents"): 500,
    ("DELETE", "/documents"): 500,
    ("GET", "/documents/{id}/context"): 400,
    ("POST", "/query"): 500,
    ("POST", "/query_multiple"): 500,
    ("POST", "/local/embed"): 400,
    ("POST", "/embed"): 400,
    ("POST", "/embed-upload"): 400,
    ("POST", "/text"): 400,
}


@pytest.mark.parametrize("route", REQUESTS, ids=" ".join)
def test_no_route_returns_exception_text(route, headers, monkeypatch, caplog):
    class Store:
        def __getattr__(self, name):
            return fail

    monkeypatch.setattr(document_routes, "vector_store", Store())
    monkeypatch.setattr(document_routes, "get_cached_query_embedding", fail)
    monkeypatch.setattr(document_routes, "get_loader", fail)

    with caplog.at_level(logging.INFO):
        response = request(route, headers)

    assert response.status_code == STATUSES[route]
    assert DETAIL not in response.text
    assert DETAIL in caplog.text
    assert QUERY not in caplog.text


def test_embed_keeps_its_shape_when_storing_fails(headers, monkeypatch, caplog):
    class Store:
        def __getattr__(self, name):
            return fail

    monkeypatch.setattr(document_routes, "vector_store", Store())
    response = request(("POST", "/embed"), headers)

    assert response.status_code == 200
    body = response.json()
    assert body["status"] is False
    assert body["message"] == "Failed to process/store the file data."
    assert DETAIL not in response.text
    assert DETAIL in caplog.text


def test_failed_save_returns_a_fixed_message(headers, monkeypatch):
    monkeypatch.setattr(document_routes.aiofiles, "open", fail)
    response = request(("POST", "/embed"), headers)

    assert response.status_code == 500
    assert response.json() == {"detail": "Failed to save the uploaded file."}


def test_health_needs_no_token_so_it_returns_no_detail(monkeypatch, caplog):
    monkeypatch.setattr(document_routes, "is_health_ok", fail)
    response = client.get("/health")

    assert "DOWN" in response.text
    assert DETAIL not in response.text
    assert DETAIL in caplog.text


def test_pandoc_message_is_kept(headers, monkeypatch):
    def no_pandoc(*args, **kwargs):
        raise OSError("No pandoc was found: /srv/private")

    monkeypatch.setattr(document_routes, "get_loader", no_pandoc)
    for route in [("POST", "/text"), ("POST", "/local/embed")]:
        response = request(route, headers)
        assert response.status_code == 400
        assert "Pandoc is not installed" in response.json()["detail"]
        assert "/srv/private" not in response.text
