from unittest.mock import patch

import httpx
import openai
import pytest

from app import config


@pytest.fixture(autouse=True)
def openai_settings(monkeypatch):
    monkeypatch.setattr(config, "RAG_OPENAI_BASEURL", None)
    monkeypatch.setattr(config, "RAG_OPENAI_PROXY", None)
    monkeypatch.setattr(config, "RAG_OPENAI_API_KEY", "test-key")
    monkeypatch.setattr(config, "EMBEDDINGS_CHUNK_SIZE", 200, raising=False)
    for name in ("TIMEOUT", "CONNECT_TIMEOUT", "MAX_RETRIES", "KEEPALIVE_EXPIRY"):
        monkeypatch.delenv(f"RAG_OPENAI_{name}", raising=False)


def test_hosted_openai_keeps_langchain_defaults():
    assert config._openai_embedding_options() == {"openai_proxy": None}


def test_custom_endpoint_bounds_both_clients(monkeypatch):
    monkeypatch.setattr(config, "RAG_OPENAI_BASEURL", "http://localhost:8080/v1")
    embeddings = config.init_embeddings(config.EmbeddingsProvider.OPENAI, "test")
    for resource in (embeddings.client, embeddings.async_client):
        assert resource._client.timeout == httpx.Timeout(30, connect=5)
        assert resource._client.max_retries == 2


def test_embedding_overrides_with_proxy(monkeypatch):
    proxy = "http://localhost:3128"
    monkeypatch.setattr(config, "RAG_OPENAI_PROXY", proxy)
    monkeypatch.setenv("RAG_OPENAI_TIMEOUT", "60")
    monkeypatch.setenv("RAG_OPENAI_CONNECT_TIMEOUT", "1.5")
    monkeypatch.setenv("RAG_OPENAI_MAX_RETRIES", "0")
    monkeypatch.setenv("RAG_OPENAI_KEEPALIVE_EXPIRY", "2")

    with (
        patch.object(
            openai, "DefaultHttpxClient", wraps=openai.DefaultHttpxClient
        ) as sync,
        patch.object(
            openai, "DefaultAsyncHttpxClient", wraps=openai.DefaultAsyncHttpxClient
        ) as async_client,
    ):
        embeddings = config.init_embeddings(config.EmbeddingsProvider.OPENAI, "test")

    for factory in (sync, async_client):
        assert factory.call_args.kwargs["proxy"] == proxy
        assert factory.call_args.kwargs["limits"].keepalive_expiry == 2
    for resource in (embeddings.client, embeddings.async_client):
        assert resource._client.timeout == httpx.Timeout(60, connect=1.5)
        assert resource._client.max_retries == 0


@pytest.mark.parametrize(
    "name,value",
    [
        ("RAG_OPENAI_TIMEOUT", "nan"),
        ("RAG_OPENAI_CONNECT_TIMEOUT", "0"),
        ("RAG_OPENAI_KEEPALIVE_EXPIRY", "-1"),
        ("RAG_OPENAI_MAX_RETRIES", "-1"),
    ],
)
def test_invalid_embedding_settings(monkeypatch, name, value):
    monkeypatch.setenv(name, value)
    with pytest.raises(ValueError, match=name):
        config._openai_embedding_options()
