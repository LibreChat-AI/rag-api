"""Which ``entity_id`` a token may name, on every route that takes one."""

import logging
import time
from concurrent.futures import ThreadPoolExecutor

import jwt
import pytest
from fastapi.routing import APIRoute
from fastapi.testclient import TestClient

import main
from app import config
from app.routes import document_routes
from main import app

SESSION_KEY = "session-secret"
RAG_KEY = "rag-secret"
USER = "user-1"
AGENT = "agent-1"

client = TestClient(app, raise_server_exceptions=False)

_FORM = {"file_id": "file-1", "entity_id": AGENT}
_LOCAL = {
    "filepath": "missing.txt",
    "filename": "missing.txt",
    "file_content_type": "text/plain",
    "file_id": "file-1",
}

# One request per route that takes an ``entity_id``, each naming AGENT.
REQUESTS = {
    ("GET", "/ids"): dict(params={"entity_id": AGENT}),
    ("GET", "/documents"): dict(params={"ids": ["file-1"], "entity_id": AGENT}),
    ("DELETE", "/documents"): dict(params={"entity_id": AGENT}, json=["file-1"]),
    ("GET", "/documents/{id}/context"): dict(params={"entity_id": AGENT}),
    ("POST", "/query"): dict(
        json={"query": "q", "file_id": "file-1", "entity_id": AGENT}
    ),
    ("POST", "/query_multiple"): dict(
        json={"query": "q", "file_ids": ["file-1"], "entity_id": AGENT}
    ),
    ("POST", "/local/embed"): dict(params={"entity_id": AGENT}, json=_LOCAL),
    ("POST", "/embed"): dict(data=_FORM, files={"file": ("a.txt", b"text")}),
    ("POST", "/embed-upload"): dict(
        data=_FORM, files={"uploaded_file": ("a.txt", b"text")}
    ),
    ("POST", "/text"): dict(data=_FORM, files={"file": ("a.txt", b"text")}),
}
every_route = pytest.mark.parametrize("route", REQUESTS, ids=" ".join)


@pytest.fixture(autouse=True)
def keys(monkeypatch):
    monkeypatch.setenv("JWT_SECRET", SESSION_KEY)
    monkeypatch.delenv("RAG_JWT_SECRET", raising=False)


@pytest.fixture
def strict(monkeypatch):
    monkeypatch.setenv("RAG_JWT_SECRET", RAG_KEY)


@pytest.fixture(autouse=True)
def pool(monkeypatch):
    with ThreadPoolExecutor(max_workers=1) as executor:
        monkeypatch.setattr(app.state, "thread_pool", executor, raising=False)
        yield


@pytest.fixture(autouse=True)
def reached(monkeypatch, tmp_path):
    """Record the owner each request was let through as, and stop it there.

    A route that is refused never records one, so a refusal is known to come
    before any read, delete or write.
    """
    owners = []

    class Reached(Exception):
        pass

    def stop(owner):
        owners.append(owner)
        raise Reached("stopped by the test")

    class Store:
        def __getattr__(self, name):
            def call(*args, owners=None, filter=None, **kwargs):
                if filter is not None:
                    owners = filter["$and"][-1]["user_id"]["$in"]
                stop(set(owners))

            return call

    monkeypatch.setattr(document_routes, "vector_store", Store())
    monkeypatch.setattr(document_routes, "RAG_UPLOAD_DIR", str(tmp_path))
    monkeypatch.setattr(
        document_routes, "get_cached_query_embedding", lambda query: [0.1]
    )
    monkeypatch.setattr(
        document_routes, "_make_unique_temp_path", lambda owner, name: stop({owner})
    )
    monkeypatch.setattr(
        document_routes, "validate_file_path", lambda base, path: stop({path})
    )
    return owners


def send(route, key=SESSION_KEY, **claims):
    method, path = route
    token = jwt.encode({"id": USER, "exp": time.time() + 60, **claims}, key, "HS256")
    return client.request(
        method,
        path.replace("{id}", "file-1"),
        headers={"Authorization": f"Bearer {token}"},
        **REQUESTS[route],
    )


def assert_refused(response, reached):
    assert response.status_code == 403
    assert response.json() == {"detail": "Not authorized for the requested entity"}
    assert reached == []


def _takes_entity_id(route: APIRoute) -> bool:
    fields = [*route.dependant.query_params, *route.dependant.body_params]
    names = {field.name for field in fields}
    for field in fields:
        model = getattr(field.field_info, "annotation", None)
        names.update(getattr(model, "model_fields", {}))
    return "entity_id" in names


def test_every_route_that_takes_an_entity_id_is_covered_here():
    """A new route with an ``entity_id`` must be added to REQUESTS, and the tests
    below then fail unless it calls ``authorize_entity``."""
    found = {
        (method, route.path)
        for route in document_routes.router.routes
        if isinstance(route, APIRoute) and _takes_entity_id(route)
        for method in route.methods
    }
    assert found == set(REQUESTS)


@every_route
def test_strict_refuses_a_token_without_the_claim(route, strict, reached):
    assert_refused(send(route, RAG_KEY), reached)


@every_route
def test_strict_refuses_an_entity_the_token_does_not_name(route, strict, reached):
    assert_refused(send(route, RAG_KEY, entities=["agent-2"]), reached)


@every_route
def test_strict_accepts_an_entity_the_token_names(route, strict, reached):
    assert send(route, RAG_KEY, entities=[AGENT]).status_code != 403
    assert len(reached) == 1


@every_route
def test_default_accepts_the_short_form_of_older_clients(route, reached):
    """LibreChat 0.8.9 and older sign ``id``, ``iat`` and ``exp``."""
    assert send(route, iat=int(time.time())).status_code != 403
    assert len(reached) == 1


@every_route
def test_default_accepts_the_token_of_current_clients(route, reached):
    """LibreChat 0.9.0 and newer also list the entity the request names."""
    response = send(route, iat=int(time.time()), entities=[AGENT])
    assert response.status_code != 403
    assert len(reached) == 1


@every_route
@pytest.mark.parametrize("claim", ["username", "scope", "sub", "nbf"])
def test_default_needs_the_claim_next_to_any_other(route, claim, reached):
    extra = {claim: 0 if claim == "nbf" else "value", "iat": int(time.time())}
    assert_refused(send(route, **extra), reached)
    assert send(route, **extra, entities=[AGENT]).status_code != 403
    assert len(reached) == 1


@every_route
def test_other_claims_leave_the_callers_own_scope_alone(route, reached):
    response = send(route, id=AGENT, username="value", iat=int(time.time()))
    assert response.status_code != 403
    assert len(reached) == 1


@every_route
@pytest.mark.parametrize("entities", [[], ["agent-2"]])
def test_default_still_refuses_an_entity_the_claim_leaves_out(route, entities, reached):
    assert_refused(send(route, entities=entities), reached)


@pytest.mark.parametrize("key", [SESSION_KEY, RAG_KEY])
@pytest.mark.parametrize("entities", [None, AGENT, {AGENT: True}, [AGENT, 1], 0, ""])
def test_malformed_claim_is_refused_in_both_modes(monkeypatch, reached, key, entities):
    if key == RAG_KEY:
        monkeypatch.setenv("RAG_JWT_SECRET", RAG_KEY)
    for route in REQUESTS:
        assert_refused(send(route, key, entities=entities), reached)


@every_route
def test_strict_accepts_the_callers_own_id(route, strict, reached):
    assert send(route, RAG_KEY, id=AGENT, entities=[]).status_code != 403
    assert len(reached) == 1


def test_an_accepted_entity_widens_the_scope_and_owns_the_upload(strict, reached):
    send(("GET", "/ids"), RAG_KEY, entities=[AGENT])
    send(("POST", "/embed"), RAG_KEY, entities=[AGENT])
    assert reached == [{USER, AGENT}, {AGENT}]


@every_route
def test_dedicated_key_never_falls_back_to_the_session_key(route, strict, reached):
    response = send(route, SESSION_KEY, entities=[AGENT])
    assert response.status_code == 401
    assert response.json() == {"detail": "Invalid token"}
    assert reached == []


def test_dedicated_key_works_without_a_session_key(monkeypatch, strict, reached):
    monkeypatch.delenv("JWT_SECRET")
    assert client.get("/ids").status_code == 401
    assert send(("GET", "/ids"), RAG_KEY, entities=[AGENT]).status_code != 401


@pytest.mark.parametrize("blank", ["", "  "])
def test_blank_dedicated_key_counts_as_unset(monkeypatch, reached, blank):
    monkeypatch.setenv("RAG_JWT_SECRET", blank)
    assert send(("GET", "/ids")).status_code not in (401, 403)
    assert reached == [{USER, AGENT}]


def test_without_any_key_the_entity_is_the_owner(monkeypatch, reached):
    monkeypatch.delenv("JWT_SECRET")
    client.get("/ids", params={"entity_id": AGENT})
    client.get("/ids")
    assert reached == [{AGENT}, {"public"}]


@pytest.fixture
def warnings(monkeypatch, caplog):
    """Startup warnings, read through the real lifespan without a database."""

    async def nothing():
        pass

    monkeypatch.setattr(main.PSQLDatabase, "get_pool", nothing)
    monkeypatch.setattr(main, "ensure_vector_indexes", nothing)
    monkeypatch.setattr(main, "close_vector_store_connections", lambda store: None)

    def start():
        caplog.clear()
        with caplog.at_level(logging.WARNING), TestClient(app):
            pass
        return [r.getMessage() for r in caplog.records if r.levelno == logging.WARNING]

    return start


def test_startup_warns_about_the_default_database_password(monkeypatch, warnings):
    monkeypatch.setattr(config, "POSTGRES_PASSWORD", config.DEFAULT_POSTGRES_PASSWORD)
    [message] = warnings()
    assert "POSTGRES_PASSWORD" in message
    assert config.DEFAULT_POSTGRES_PASSWORD not in message

    monkeypatch.setattr(config, "POSTGRES_PASSWORD", "chosen")
    assert warnings() == []


def test_default_password_is_only_reported_for_pgvector(monkeypatch, caplog):
    monkeypatch.setattr(config, "POSTGRES_PASSWORD", config.DEFAULT_POSTGRES_PASSWORD)
    monkeypatch.setattr(config, "VECTOR_DB_TYPE", config.VectorDBType.ATLAS_MONGO)
    config.warn_insecure_settings()
    assert caplog.records == []


def test_startup_warns_when_both_keys_are_the_same(monkeypatch, warnings):
    monkeypatch.setattr(config, "POSTGRES_PASSWORD", "chosen")
    monkeypatch.setenv("RAG_JWT_SECRET", SESSION_KEY)
    [message] = warnings()
    assert "RAG_JWT_SECRET equals JWT_SECRET" in message
    assert SESSION_KEY not in message

    monkeypatch.setenv("RAG_JWT_SECRET", RAG_KEY)
    assert warnings() == []
