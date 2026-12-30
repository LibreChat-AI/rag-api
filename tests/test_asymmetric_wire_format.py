"""Guards the mechanism this feature rests on: that the extra_body we hand to
OpenAIEmbeddings actually lands at the top level of the /embeddings request
body, which is where NIM and friends read input_type from. Nothing else in the
suite would notice if a langchain-openai or openai upgrade broke that."""

import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

from app import config


class _EmbeddingsHandler(BaseHTTPRequestHandler):
    def do_POST(self):
        length = int(self.headers["Content-Length"])
        body = json.loads(self.rfile.read(length))
        self.server.requests.append(body)

        inputs = body["input"]
        payload = {
            "object": "list",
            "data": [
                {"object": "embedding", "index": i, "embedding": [0.1, 0.2, 0.3]}
                for i in range(len(inputs))
            ],
            "model": body.get("model", "test-model"),
            "usage": {"prompt_tokens": 1, "total_tokens": 1},
        }
        encoded = json.dumps(payload).encode()

        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(encoded)))
        self.end_headers()
        self.wfile.write(encoded)

    def log_message(self, *args):
        pass


@pytest.fixture
def mock_embeddings_server():
    # Port 0 lets the OS pick a free port — a hardcoded one is flaky in CI.
    server = HTTPServer(("127.0.0.1", 0), _EmbeddingsHandler)
    server.requests = []
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield server
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


@pytest.fixture
def embeddings_against(mock_embeddings_server, monkeypatch):
    host, port = mock_embeddings_server.server_address
    monkeypatch.setattr(config, "RAG_OPENAI_BASEURL", f"http://{host}:{port}/v1")
    monkeypatch.setattr(config, "RAG_OPENAI_API_KEY", "test_key")
    monkeypatch.setattr(config, "RAG_OPENAI_PROXY", None)
    # Without this langchain tokenizes with tiktoken and sends token arrays
    # instead of the strings we want to assert on — and it is required for
    # non-OpenAI endpoints anyway.
    monkeypatch.setattr(config, "RAG_CHECK_EMBEDDING_CTX_LENGTH", False)

    def _build(**kwargs):
        return config.build_embeddings(
            config.EmbeddingsProvider("openai"), "nvidia/nv-embedqa-e5-v5", **kwargs
        )

    return _build


def test_input_type_reaches_the_request_body(
    embeddings_against, mock_embeddings_server
):
    embeddings = embeddings_against(asymmetric=True)

    embeddings.embed_documents(["stored chunk"])
    embeddings.embed_query("a question")

    document_request, query_request = mock_embeddings_server.requests
    assert document_request["input_type"] == "passage"
    assert document_request["input"] == ["stored chunk"]
    assert query_request["input_type"] == "query"
    assert query_request["input"] == ["a question"]


def test_custom_field_name_reaches_the_request_body(
    embeddings_against, mock_embeddings_server
):
    embeddings = embeddings_against(
        asymmetric=True,
        input_type_field="task",
        input_type_document="retrieval.passage",
        input_type_query="retrieval.query",
    )

    embeddings.embed_documents(["stored chunk"])
    embeddings.embed_query("a question")

    document_request, query_request = mock_embeddings_server.requests
    assert document_request["task"] == "retrieval.passage"
    assert query_request["task"] == "retrieval.query"
    assert "input_type" not in document_request


def test_no_input_type_sent_when_feature_is_off(
    embeddings_against, mock_embeddings_server
):
    embeddings = embeddings_against()

    embeddings.embed_documents(["stored chunk"])
    embeddings.embed_query("a question")

    for request in mock_embeddings_server.requests:
        assert "input_type" not in request


def test_prefixes_reach_the_request_body(embeddings_against, mock_embeddings_server):
    embeddings = embeddings_against(document_prefix="passage: ", query_prefix="query: ")

    embeddings.embed_documents(["stored chunk"])
    embeddings.embed_query("a question")

    document_request, query_request = mock_embeddings_server.requests
    assert document_request["input"] == ["passage: stored chunk"]
    assert query_request["input"] == ["query: a question"]
    assert "input_type" not in document_request


async def test_async_paths_send_input_type(embeddings_against, mock_embeddings_server):
    # /embed batches go through aadd_documents, so the async client must carry
    # input_type too, not just the sync one.
    embeddings = embeddings_against(asymmetric=True)

    await embeddings.aembed_documents(["stored chunk"])
    await embeddings.aembed_query("a question")

    document_request, query_request = mock_embeddings_server.requests
    assert document_request["input_type"] == "passage"
    assert query_request["input_type"] == "query"
