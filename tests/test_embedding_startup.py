from types import SimpleNamespace

import pytest

import main
from app.services.embeddings import describe_document_embedding


@pytest.mark.parametrize(
    "asymmetric, prefix, expected",
    [
        (False, "", {}),
        (True, "", {"input_type": {"task": "retrieval.passage"}}),
        (False, "passage: ", {"prefix": "passage: "}),
        (
            True,
            "passage: ",
            {"input_type": {"task": "retrieval.passage"}, "prefix": "passage: "},
        ),
    ],
)
def test_describe_document_embedding(asymmetric, prefix, expected):
    assert (
        describe_document_embedding(asymmetric, "task", "retrieval.passage", prefix)
        == expected
    )


@pytest.fixture
def startup(monkeypatch):
    async def no_op():
        return None

    monkeypatch.setattr(main.PSQLDatabase, "get_pool", no_op)
    monkeypatch.setattr(main.PSQLDatabase, "close_pool", no_op)
    monkeypatch.setattr(main, "ensure_vector_indexes", no_op)
    monkeypatch.setattr(main, "close_vector_store_connections", lambda store: None)

    async def _run():
        # A stand-in app, so the shared one keeps its thread pool.
        async with main.lifespan(SimpleNamespace(state=SimpleNamespace())):
            pass

    return _run


async def test_mismatch_stops_startup(startup, monkeypatch):
    checked = []

    def ensure(settings):
        checked.append(settings)
        raise RuntimeError("mismatch")

    monkeypatch.setattr(main, "DOCUMENT_EMBEDDING", {"prefix": "passage: "})
    monkeypatch.setattr(
        main, "vector_store", SimpleNamespace(ensure_document_embedding=ensure)
    )

    with pytest.raises(RuntimeError, match="mismatch"):
        await startup()

    assert checked == [{"prefix": "passage: "}]


@pytest.mark.parametrize(
    "settings, warns", [({"prefix": "passage: "}, True), ({}, False)]
)
async def test_atlas_warns_that_nothing_is_checked(
    startup, monkeypatch, caplog, settings, warns
):
    monkeypatch.setattr(main, "VECTOR_DB_TYPE", main.VectorDBType.ATLAS_MONGO)
    monkeypatch.setattr(main, "DOCUMENT_EMBEDDING", settings)

    await startup()

    assert ("not checked against existing data" in caplog.text) is warns
