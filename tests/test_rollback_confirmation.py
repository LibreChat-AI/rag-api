"""A failed `/embed` says "nothing stored" only when the vector store confirmed it."""

import asyncio
from concurrent.futures import ThreadPoolExecutor

import pytest
from fastapi.testclient import TestClient
from pymongo.errors import AutoReconnect
from sqlalchemy.exc import DBAPIError

from app.routes import document_routes
from app.services.vector_store.async_pg_vector import AsyncPgVector
from main import app

client = TestClient(app)

REFUSED = {"code": "RAG_EMBEDDING_REFUSED", "side_effects": "none"}
ATTEMPT_KEY = document_routes._INGESTION_ATTEMPT_ID_KEY


class PgStore(AsyncPgVector):
    """Keeps rows in memory; the async methods under test stay the seam."""

    def __init__(self, insert_error=None, delete_error=None, fail_on_insert=1):
        self.rows = []
        self.inserts = 0
        self.insert_error = insert_error
        self.delete_error = delete_error
        self.fail_on_insert = fail_on_insert

    async def aadd_documents(self, documents, ids=None, executor=None, **kwargs):
        self.inserts += 1
        if self.insert_error is not None and self.inserts == self.fail_on_insert:
            raise self.insert_error
        self.rows.extend(document.metadata for document in documents)
        return ids

    async def delete_by_metadata(self, metadata_filter, executor=None):
        if self.delete_error is not None:
            raise self.delete_error
        self.rows = [
            row
            for row in self.rows
            if any(row.get(key) != value for key, value in metadata_filter.items())
        ]


class SyncStore:
    """A store without attempt ids, such as Atlas."""

    def __init__(self, insert_error, left_behind=(), read_error=None):
        self.insert_error = insert_error
        self.left_behind = list(left_behind)
        self.read_error = read_error

    def add_documents(self, documents, ids=None):
        raise self.insert_error

    def get_filtered_ids(self, ids, owners):
        if self.read_error is not None:
            raise self.read_error
        return [id for id in ids if (id, owners[0]) in self.left_behind]


def lost_connection():
    return DBAPIError("INSERT", {}, Exception("gone"), connection_invalidated=True)


@pytest.fixture(autouse=True)
def app_state(monkeypatch):
    monkeypatch.delenv("JWT_SECRET", raising=False)
    monkeypatch.delenv("RAG_JWT_SECRET", raising=False)
    pool = ThreadPoolExecutor(max_workers=2)
    monkeypatch.setattr(app.state, "thread_pool", pool, raising=False)
    yield
    pool.shutdown()


def embed(monkeypatch, store, text="some text", batch_size=None):
    monkeypatch.setattr(document_routes, "vector_store", store)
    if batch_size is not None:
        monkeypatch.setattr(document_routes, "EMBEDDING_BATCH_SIZE", batch_size)
    response = client.post(
        "/embed",
        data={"file_id": "file-1", "entity_id": "owner-1"},
        files={"file": ("note.txt", text.encode(), "text/plain")},
    )
    assert response.status_code == 200, response.text
    return response.json()


@pytest.mark.parametrize("batch_size", [0, 500])
def test_failed_insert_reports_nothing_stored(monkeypatch, batch_size):
    store = PgStore(insert_error=ValueError("embedding service is down"))
    body = embed(monkeypatch, store, batch_size=batch_size)

    assert body["status"] is False
    assert body["file_id"] == "file-1"
    assert body["error"] == REFUSED
    assert "embedding service" not in str(body)


def test_rolls_back_only_this_attempt(monkeypatch):
    store = PgStore(insert_error=ValueError("second batch failed"), fail_on_insert=2)
    earlier = {"file_id": "file-1", ATTEMPT_KEY: "earlier"}
    store.rows.append(earlier)
    monkeypatch.setattr(document_routes, "CHUNK_SIZE", 20)
    monkeypatch.setattr(document_routes, "CHUNK_OVERLAP", 0)
    monkeypatch.setattr(document_routes, "PARALLEL_EXECUTION", 1)

    body = embed(monkeypatch, store, text="word " * 40, batch_size=2)

    assert store.inserts == 2
    assert body["error"] == REFUSED
    assert store.rows == [earlier]


@pytest.mark.parametrize(
    "store",
    [
        PgStore(ValueError("insert failed"), delete_error=ValueError("delete failed")),
        PgStore(lost_connection()),
        SyncStore(ValueError("half written"), left_behind=[("file-1", "owner-1")]),
        SyncStore(ValueError("insert failed"), read_error=ValueError("read failed")),
        SyncStore(AutoReconnect("gone")),
    ],
    ids=["rollback-fails", "pg-lost", "rows-left", "read-fails", "mongo-lost"],
)
def test_doubt_is_never_reported_as_nothing_stored(monkeypatch, store):
    body = embed(monkeypatch, store)

    assert body["status"] is False
    assert "error" not in body


@pytest.mark.parametrize("lost_first", [True, False])
def test_lost_connection_in_a_parallel_batch_is_never_hidden(monkeypatch, lost_first):
    """The batch that fails first must not decide alone what is reported."""

    class ParallelStore(PgStore):
        async def aadd_documents(self, documents, ids=None, executor=None, **kwargs):
            self.inserts += 1
            first = self.inserts == 1
            while self.inserts < 2:
                await asyncio.sleep(0)
            if not first:
                await asyncio.sleep(0.05)
            raise lost_connection() if first == lost_first else ValueError("ordinary")

    store = ParallelStore()
    monkeypatch.setattr(document_routes, "CHUNK_SIZE", 20)
    monkeypatch.setattr(document_routes, "CHUNK_OVERLAP", 0)
    monkeypatch.setattr(document_routes, "PARALLEL_EXECUTION", 2)

    body = embed(monkeypatch, store, text="word " * 40, batch_size=2)

    assert store.inserts == 2
    assert body["status"] is False
    assert "error" not in body


def test_sync_store_confirms_when_no_rows_remain(monkeypatch):
    store = SyncStore(ValueError("embedding failed"))
    assert embed(monkeypatch, store)["error"] == REFUSED


def test_success_answer_is_unchanged(monkeypatch):
    body = embed(monkeypatch, PgStore())

    assert body["status"] is True
    assert body["known_type"] is True
    assert "error" not in body


def test_unknown_attempt_is_not_confirmed(monkeypatch):
    monkeypatch.setattr(document_routes, "vector_store", PgStore())
    confirmed = asyncio.run(
        document_routes._confirm_nothing_stored([], "file-1", "owner-1", ValueError())
    )
    assert confirmed is False
