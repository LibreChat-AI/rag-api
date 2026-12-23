"""Queries keep their workers while uploads are running."""

import asyncio
import threading
from types import SimpleNamespace

import httpx
import pytest
from fastapi import FastAPI
from langchain_core.documents import Document

import main
from app.config import VectorDBType
from app.routes import document_routes
from app.services.vector_store.async_pg_vector import AsyncPgVector
from app.services.vector_store.extended_pg_vector import ExtendedPgVector


class DummyAsyncPgVector(AsyncPgVector):
    def __init__(self):
        self.embedding_function = SimpleNamespace(embed_query=lambda query: [0.1])
        self._thread_pool = None
        self._bind = None


@pytest.fixture
async def client(monkeypatch):
    """The document routes on the real lifespan, one worker per pool, no database."""
    monkeypatch.setenv("RAG_THREAD_POOL_SIZE", "1")
    monkeypatch.setattr(main, "VECTOR_DB_TYPE", VectorDBType.ATLAS_MONGO)
    monkeypatch.setattr(main, "close_vector_store_connections", lambda store: None)
    monkeypatch.setattr(document_routes, "vector_store", DummyAsyncPgVector())
    document_routes.get_cached_query_embedding.cache_clear()

    app = FastAPI()
    app.include_router(document_routes.router)
    async with main.lifespan(app):
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as c:
            yield c
    document_routes.get_cached_query_embedding.cache_clear()


async def test_query_completes_while_an_upload_is_running(client, monkeypatch):
    loop = asyncio.get_running_loop()
    started, release = asyncio.Event(), threading.Event()

    def blocking_add(self, documents, ids=None, **kwargs):
        loop.call_soon_threadsafe(started.set)
        assert release.wait(timeout=10)
        return ids

    hit = (Document(page_content="hit", metadata={"file_id": "ready"}), 0.1)
    monkeypatch.setattr(ExtendedPgVector, "add_documents", blocking_add)
    monkeypatch.setattr(
        ExtendedPgVector,
        "similarity_search_with_score_by_vector",
        lambda self, *args, **kwargs: [hit],
    )

    upload = asyncio.create_task(
        client.post(
            "/embed",
            data={"file_id": "large"},
            files={"file": ("large.txt", b"content", "text/plain")},
        )
    )
    try:
        await asyncio.wait_for(started.wait(), timeout=5)
        response = await asyncio.wait_for(
            client.post("/query", json={"query": "q", "file_id": "ready"}), timeout=2
        )
        assert response.status_code == 200
        assert response.json()[0][0]["page_content"] == "hit"
        assert not upload.done()
    finally:
        release.set()
    assert (await upload).json()["status"] is True
