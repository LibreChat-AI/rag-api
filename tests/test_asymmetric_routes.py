"""The embeddings wrapper relies on every upload reaching embed_documents() and
every search reaching embed_query(). These tests pin that at the HTTP boundary,
where a route refactor would break it without failing the wrapper's own tests."""

import datetime
from concurrent.futures import ThreadPoolExecutor

import jwt
import pytest
from fastapi.testclient import TestClient

from app.routes import document_routes
from app.services.embeddings import AsymmetricEmbeddings
from app.services.vector_store.async_pg_vector import AsyncPgVector
from app.services.vector_store.extended_pg_vector import ExtendedPgVector
from main import app
from tests.services.test_embeddings import RecordingEmbeddings

client = TestClient(app)


@pytest.fixture
def auth_headers(monkeypatch):
    monkeypatch.setenv("JWT_SECRET", "testsecret")
    expires = datetime.datetime.now(datetime.timezone.utc) + datetime.timedelta(hours=1)
    token = jwt.encode(
        {"id": "testuser", "exp": expires}, "testsecret", algorithm="HS256"
    )
    return {"Authorization": f"Bearer {token}"}


@pytest.fixture
def recorder(monkeypatch):
    recording = RecordingEmbeddings("shared")
    monkeypatch.setattr(
        document_routes.vector_store,
        "embedding_function",
        AsymmetricEmbeddings(
            document_embeddings=recording,
            query_embeddings=recording,
            document_prefix="passage: ",
            query_prefix="query: ",
        ),
    )

    stored = []

    # Stands in for the INSERT only: PGVector.add_documents and add_texts, which
    # decide how the text is embedded, run for real.
    def add_embeddings(self, texts, embeddings, metadatas=None, ids=None, **kwargs):
        stored.extend(texts)
        return ids

    async def search(self, embedding, k=4, filter=None, executor=None):
        return []

    monkeypatch.setattr(ExtendedPgVector, "add_embeddings", add_embeddings)
    monkeypatch.setattr(
        AsyncPgVector, "asimilarity_search_with_score_by_vector", search
    )
    recording.stored = stored

    pool = ThreadPoolExecutor(max_workers=2)
    monkeypatch.setattr(app.state, "thread_pool", pool, raising=False)
    document_routes.get_cached_query_embedding.cache_clear()
    yield recording
    document_routes.get_cached_query_embedding.cache_clear()
    pool.shutdown()


@pytest.mark.parametrize("batch_size", [0, 1])
def test_embed_uses_the_document_side(recorder, auth_headers, monkeypatch, batch_size):
    monkeypatch.setattr(document_routes, "EMBEDDING_BATCH_SIZE", batch_size)

    response = client.post(
        "/embed",
        data={"file_id": "file-1"},
        files={"file": ("note.txt", b"stored text", "text/plain")},
        headers=auth_headers,
    )

    assert response.status_code == 200, response.text
    assert recorder.documents_seen == ["passage: stored text"]
    assert recorder.queries_seen == []
    # The prefix shapes the vector only; it must not leak into the chunk text.
    assert recorder.stored == ["stored text"]


@pytest.mark.parametrize(
    "path, target",
    [("/query", {"file_id": "file-1"}), ("/query_multiple", {"file_ids": ["file-1"]})],
)
def test_searches_use_the_query_side(recorder, auth_headers, path, target):
    client.post(path, json={"query": "a question", **target}, headers=auth_headers)

    assert recorder.queries_seen == ["query: a question"]
    assert recorder.documents_seen == []
