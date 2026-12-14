"""The startup check against a real collection row.

The parts worth testing here are PostgreSQL's: the JSON null LangChain writes for
a new collection, the row lock, and which rows count as this collection's."""

import uuid
from concurrent.futures import ThreadPoolExecutor

import pytest
from sqlalchemy import text

from app.services.vector_store.extended_pg_vector import (
    DOCUMENT_EMBEDDING_KEY,
    ExtendedPgVector,
)

pytestmark = pytest.mark.integration

PASSAGE = {"input_type": {"input_type": "passage"}}
PREFIX = {"prefix": "passage: "}


@pytest.fixture
def make_store(engine, _create_tables):
    names = []

    def _make(name=None):
        # conftest replaces __post_init__ to avoid a database, so the store's
        # models are bound and its collection created here instead.
        from langchain_community.vectorstores.pgvector import (
            _get_embedding_collection_store,
        )

        store = ExtendedPgVector(
            connection_string=engine.url.render_as_string(hide_password=False),
            embedding_function=None,
            collection_name=name or f"mode-{uuid.uuid4()}",
            use_jsonb=True,
        )
        store.EmbeddingStore, store.CollectionStore = _get_embedding_collection_store(
            use_jsonb=True
        )
        store.create_collection()
        names.append(store.collection_name)
        return store

    yield _make

    with engine.begin() as conn:
        conn.execute(
            text("DELETE FROM langchain_pg_collection WHERE name = ANY(:names)"),
            {"names": names},
        )


def add_chunk(store):
    with store._bind.begin() as conn:
        conn.execute(
            text(
                "INSERT INTO langchain_pg_embedding (uuid, collection_id, document) "
                "SELECT gen_random_uuid(), uuid, 'chunk' "
                "FROM langchain_pg_collection WHERE name = :name"
            ),
            {"name": store.collection_name},
        )


def metadata_of(store):
    with store._bind.connect() as conn:
        return conn.execute(
            text("SELECT cmetadata FROM langchain_pg_collection WHERE name = :name"),
            {"name": store.collection_name},
        ).scalar_one()


def set_metadata(store, value):
    with store._bind.begin() as conn:
        conn.execute(
            text(
                "UPDATE langchain_pg_collection SET cmetadata = :value "
                "WHERE name = :name"
            ),
            {"value": value, "name": store.collection_name},
        )


def test_symmetric_start_writes_nothing(make_store):
    store = make_store()
    add_chunk(store)

    # Also covers query-only prefixes, which produce the same empty settings.
    store.ensure_document_embedding({})

    assert metadata_of(store) is None


def test_empty_collection_takes_the_configured_settings(make_store):
    store = make_store()

    store.ensure_document_embedding(PASSAGE)
    add_chunk(store)
    store.ensure_document_embedding(PASSAGE)

    assert metadata_of(store) == {DOCUMENT_EMBEDDING_KEY: PASSAGE}


def test_enabling_over_existing_chunks_is_refused(make_store):
    store = make_store()
    add_chunk(store)

    with pytest.raises(RuntimeError, match="COLLECTION_NAME"):
        store.ensure_document_embedding(PREFIX)

    assert metadata_of(store) is None


@pytest.mark.parametrize("changed", [{}, PREFIX, {**PASSAGE, **PREFIX}])
def test_changing_or_disabling_over_existing_chunks_is_refused(make_store, changed):
    store = make_store()
    store.ensure_document_embedding(PASSAGE)
    add_chunk(store)

    with pytest.raises(RuntimeError, match="holds documents embedded with"):
        store.ensure_document_embedding(changed)

    assert metadata_of(store) == {DOCUMENT_EMBEDDING_KEY: PASSAGE}


def test_other_metadata_survives_recording_and_clearing(make_store):
    store = make_store()
    set_metadata(store, '{"owner": "ops"}')

    store.ensure_document_embedding(PREFIX)
    assert metadata_of(store) == {"owner": "ops", DOCUMENT_EMBEDDING_KEY: PREFIX}

    store.ensure_document_embedding({})
    assert metadata_of(store) == {"owner": "ops"}


def test_chunks_in_another_collection_do_not_count(make_store):
    add_chunk(make_store())
    store = make_store()

    store.ensure_document_embedding(PREFIX)

    assert metadata_of(store) == {DOCUMENT_EMBEDDING_KEY: PREFIX}


def test_check_waits_for_a_concurrent_start_and_sees_its_result(make_store):
    store = make_store()
    name = {"name": store.collection_name}

    with ThreadPoolExecutor(max_workers=1) as pool:
        with store._bind.begin() as other_replica:
            other_replica.execute(
                text(
                    "SELECT 1 FROM langchain_pg_collection WHERE name = :name "
                    "FOR NO KEY UPDATE"
                ),
                name,
            )
            waiting = pool.submit(store.ensure_document_embedding, PASSAGE)
            with pytest.raises(TimeoutError):
                waiting.result(timeout=0.5)
            other_replica.execute(
                text(
                    "UPDATE langchain_pg_collection SET cmetadata = "
                    "jsonb_build_object(CAST(:key AS text), "
                    "CAST(:value AS jsonb)) WHERE name = :name"
                ),
                {**name, "key": DOCUMENT_EMBEDDING_KEY, "value": '{"prefix": "x"}'},
            )
            other_replica.execute(
                text(
                    "INSERT INTO langchain_pg_embedding (uuid, collection_id) "
                    "SELECT gen_random_uuid(), uuid FROM langchain_pg_collection "
                    "WHERE name = :name"
                ),
                name,
            )

        with pytest.raises(RuntimeError, match="'prefix': 'x'"):
            waiting.result(timeout=5)
