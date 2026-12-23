import os
from importlib import reload

import pytest

ASYMMETRIC_ENV_VARS = (
    "EMBEDDINGS_ASYMMETRIC",
    "EMBEDDINGS_INPUT_TYPE_FIELD",
    "EMBEDDINGS_INPUT_TYPE_DOCUMENT",
    "EMBEDDINGS_INPUT_TYPE_QUERY",
    "EMBEDDINGS_DOCUMENT_PREFIX",
    "EMBEDDINGS_QUERY_PREFIX",
)


@pytest.fixture
def reloaded_config():
    """Reload app.config under a given env, then restore the original env
    and reload again so later tests see the unmodified module."""
    originals = {var: os.environ.get(var) for var in ASYMMETRIC_ENV_VARS}
    import app.config as config_module

    def _reload(**env):
        for var in ASYMMETRIC_ENV_VARS:
            os.environ.pop(var, None)
        os.environ.update(env)
        reload(config_module)
        return config_module

    try:
        yield _reload
    finally:
        for var, value in originals.items():
            if value is None:
                os.environ.pop(var, None)
            else:
                os.environ[var] = value
        reload(config_module)


def test_asymmetric_env_vars_default_to_off(reloaded_config):
    config_module = reloaded_config()

    assert config_module.EMBEDDINGS_ASYMMETRIC is False
    assert config_module.EMBEDDINGS_INPUT_TYPE_FIELD == "input_type"
    assert config_module.EMBEDDINGS_INPUT_TYPE_DOCUMENT == "passage"
    assert config_module.EMBEDDINGS_INPUT_TYPE_QUERY == "query"
    assert config_module.EMBEDDINGS_DOCUMENT_PREFIX == ""
    assert config_module.EMBEDDINGS_QUERY_PREFIX == ""


@pytest.mark.parametrize("value", ["true", "True", "TRUE", "1", "yes", "on"])
def test_asymmetric_flag_accepts_truthy_strings(reloaded_config, value):
    # Helm renders ConfigMap values as strings, so 'true' must parse like true.
    config_module = reloaded_config(EMBEDDINGS_ASYMMETRIC=value)

    assert config_module.EMBEDDINGS_ASYMMETRIC is True


@pytest.mark.parametrize("value", ["false", "False", "0", "no", "off", ""])
def test_asymmetric_flag_rejects_falsy_strings(reloaded_config, value):
    config_module = reloaded_config(EMBEDDINGS_ASYMMETRIC=value)

    assert config_module.EMBEDDINGS_ASYMMETRIC is False


def test_asymmetric_env_produces_wrapped_embeddings(reloaded_config):
    config_module = reloaded_config(EMBEDDINGS_ASYMMETRIC="true")

    from app.services.embeddings import AsymmetricEmbeddings

    assert isinstance(config_module.embeddings, AsymmetricEmbeddings)
    assert config_module.embeddings.document_embeddings.model_kwargs["extra_body"] == {
        "input_type": "passage"
    }
    assert config_module.embeddings.query_embeddings.model_kwargs["extra_body"] == {
        "input_type": "query"
    }


def test_custom_input_type_env_vars_are_honored(reloaded_config):
    config_module = reloaded_config(
        EMBEDDINGS_ASYMMETRIC="true",
        EMBEDDINGS_INPUT_TYPE_FIELD="task",
        EMBEDDINGS_INPUT_TYPE_DOCUMENT="retrieval.passage",
        EMBEDDINGS_INPUT_TYPE_QUERY="retrieval.query",
    )

    assert config_module.embeddings.document_embeddings.model_kwargs["extra_body"] == {
        "task": "retrieval.passage"
    }
    assert config_module.embeddings.query_embeddings.model_kwargs["extra_body"] == {
        "task": "retrieval.query"
    }


def test_prefix_env_vars_reach_the_wrapper(reloaded_config):
    config_module = reloaded_config(
        EMBEDDINGS_DOCUMENT_PREFIX="passage: ", EMBEDDINGS_QUERY_PREFIX="query: "
    )

    from app.services.embeddings import AsymmetricEmbeddings

    assert isinstance(config_module.embeddings, AsymmetricEmbeddings)
    assert config_module.embeddings.document_prefix == "passage: "
    assert config_module.embeddings.query_prefix == "query: "


def test_vector_store_receives_the_wrapper(reloaded_config):
    # The wrapper only takes effect if it is what the vector store embeds with.
    config_module = reloaded_config(EMBEDDINGS_ASYMMETRIC="true")

    from app.services.embeddings import AsymmetricEmbeddings

    assert isinstance(
        config_module.vector_store.embedding_function, AsymmetricEmbeddings
    )


def test_defaults_leave_embeddings_unwrapped(reloaded_config):
    config_module = reloaded_config()

    from app.services.embeddings import AsymmetricEmbeddings

    assert not isinstance(config_module.embeddings, AsymmetricEmbeddings)


def test_blank_input_type_vars_fall_back_to_defaults(reloaded_config):
    # Compose passes `VAR: ${VAR}` through as an empty string when unset.
    config_module = reloaded_config(
        EMBEDDINGS_ASYMMETRIC="true",
        EMBEDDINGS_INPUT_TYPE_FIELD="",
        EMBEDDINGS_INPUT_TYPE_DOCUMENT="",
        EMBEDDINGS_INPUT_TYPE_QUERY="",
    )

    assert config_module.embeddings.document_embeddings.model_kwargs["extra_body"] == {
        "input_type": "passage"
    }
    assert config_module.embeddings.query_embeddings.model_kwargs["extra_body"] == {
        "input_type": "query"
    }


def test_prefixes_are_logged_quoted(reloaded_config, caplog):
    with caplog.at_level("INFO"):
        reloaded_config(EMBEDDINGS_DOCUMENT_PREFIX="passage: ")

    assert "document='passage: '" in caplog.text
