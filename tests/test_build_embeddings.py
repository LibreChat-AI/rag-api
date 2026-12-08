import pytest
from langchain_openai import AzureOpenAIEmbeddings, OpenAIEmbeddings

# Resolved through the module rather than bound at import: reloading app.config
# (see test_asymmetric_env.py) rebuilds EmbeddingsProvider, and members of the
# old enum class no longer compare equal to those of the new one.
from app import config
from app.services.embeddings import AsymmetricEmbeddings


def provider(name):
    return config.EmbeddingsProvider(name)


def extra_body_of(client):
    return client.model_kwargs.get("extra_body")


def test_no_asymmetry_returns_plain_client():
    result = config.build_embeddings(provider("openai"), "text-embedding-3-small")

    assert isinstance(result, OpenAIEmbeddings)
    assert not isinstance(result, AsymmetricEmbeddings)


def test_asymmetric_flag_wraps_two_clients_with_default_input_types():
    result = config.build_embeddings(
        provider("openai"), "nvidia/nv-embedqa-e5-v5", asymmetric=True
    )

    assert isinstance(result, AsymmetricEmbeddings)
    assert result.document_embeddings is not result.query_embeddings
    assert extra_body_of(result.document_embeddings) == {"input_type": "passage"}
    assert extra_body_of(result.query_embeddings) == {"input_type": "query"}


def test_custom_field_and_values_are_honored():
    result = config.build_embeddings(
        provider("openai"),
        "jina-embeddings-v3",
        asymmetric=True,
        input_type_field="task",
        input_type_document="retrieval.passage",
        input_type_query="retrieval.query",
    )

    assert extra_body_of(result.document_embeddings) == {"task": "retrieval.passage"}
    assert extra_body_of(result.query_embeddings) == {"task": "retrieval.query"}


def test_asymmetric_flag_works_for_azure(monkeypatch):
    # config reads the Azure credentials into module constants at import, so
    # they have to be patched there rather than via the environment.
    monkeypatch.setattr(config, "RAG_AZURE_OPENAI_API_KEY", "test_key")
    monkeypatch.setattr(
        config, "RAG_AZURE_OPENAI_ENDPOINT", "https://example.openai.azure.com"
    )
    monkeypatch.setattr(config, "RAG_AZURE_OPENAI_API_VERSION", "2023-05-15")

    result = config.build_embeddings(
        provider("azure"), "text-embedding-3-small", asymmetric=True
    )

    assert isinstance(result, AsymmetricEmbeddings)
    assert isinstance(result.document_embeddings, AzureOpenAIEmbeddings)
    assert extra_body_of(result.document_embeddings) == {"input_type": "passage"}
    assert extra_body_of(result.query_embeddings) == {"input_type": "query"}


@pytest.mark.parametrize(
    "provider_name",
    [
        "huggingface",
        "huggingfacetei",
        "ollama",
        "bedrock",
        "google_genai",
        "vertexai",
    ],
)
def test_asymmetric_flag_rejects_providers_that_cannot_inject_body_fields(
    provider_name,
):
    with pytest.raises(ValueError, match="EMBEDDINGS_ASYMMETRIC"):
        config.build_embeddings(provider(provider_name), "some-model", asymmetric=True)


def test_provider_validation_precedes_client_construction():
    # The error must name the prefix vars as the way out, so a user on an
    # unsupported provider isn't left guessing.
    with pytest.raises(ValueError, match="EMBEDDINGS_DOCUMENT_PREFIX"):
        config.build_embeddings(provider("ollama"), "nomic-embed-text", asymmetric=True)


def test_prefix_only_shares_a_single_client():
    result = config.build_embeddings(
        provider("openai"),
        "intfloat/e5-large-v2",
        document_prefix="passage: ",
        query_prefix="query: ",
    )

    assert isinstance(result, AsymmetricEmbeddings)
    assert result.document_embeddings is result.query_embeddings
    assert extra_body_of(result.document_embeddings) is None
    assert result.document_prefix == "passage: "
    assert result.query_prefix == "query: "


def test_prefix_only_works_on_a_provider_that_rejects_the_flag():
    result = config.build_embeddings(
        provider("ollama"),
        "nomic-embed-text",
        document_prefix="search_document: ",
        query_prefix="search_query: ",
    )

    assert isinstance(result, AsymmetricEmbeddings)
    assert result.document_embeddings is result.query_embeddings


def test_single_prefix_is_enough_to_wrap():
    result = config.build_embeddings(
        provider("openai"), "text-embedding-3-small", query_prefix="query: "
    )

    assert isinstance(result, AsymmetricEmbeddings)
    assert result.document_prefix == ""
    assert result.query_prefix == "query: "


def test_both_mechanisms_combine():
    result = config.build_embeddings(
        provider("openai"),
        "nvidia/nv-embedqa-e5-v5",
        asymmetric=True,
        document_prefix="passage: ",
        query_prefix="query: ",
    )

    assert result.document_embeddings is not result.query_embeddings
    assert extra_body_of(result.document_embeddings) == {"input_type": "passage"}
    assert result.document_prefix == "passage: "


def test_dimensions_reach_both_clients():
    result = config.build_embeddings(
        provider("openai"),
        "text-embedding-3-small",
        dimensions=512,
        asymmetric=True,
    )

    assert result.document_embeddings.dimensions == 512
    assert result.query_embeddings.dimensions == 512


def test_init_embeddings_rejects_extra_body_for_incapable_provider():
    with pytest.raises(ValueError, match="extra_body"):
        config.init_embeddings(
            provider("ollama"),
            "nomic-embed-text",
            extra_body={"input_type": "passage"},
        )


@pytest.mark.parametrize(
    "provider_name, model, expected",
    [
        ("google_genai", "gemini-embedding-001", True),
        ("vertexai", "gemini-embedding-001", True),
        ("bedrock", "cohere.embed-english-v3", True),
        ("bedrock", "us.cohere.embed-v4:0", True),
        ("bedrock", "amazon.titan-embed-text-v1", False),
        ("openai", "text-embedding-3-small", False),
        ("ollama", "nomic-embed-text", False),
    ],
)
def test_providers_with_a_native_task_type(provider_name, model, expected):
    assert config.sends_native_task_type(provider(provider_name), model) is expected
