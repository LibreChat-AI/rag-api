# app/config.py
import os
import json
import boto3
import logging
import urllib.parse
from enum import Enum
from datetime import datetime
from dotenv import find_dotenv, load_dotenv
from starlette.middleware.base import BaseHTTPMiddleware

from app.services.embeddings import AsymmetricEmbeddings, describe_document_embedding
from app.services.vector_store.factory import get_vector_store

load_dotenv(find_dotenv())


class VectorDBType(Enum):
    PGVECTOR = "pgvector"
    ATLAS_MONGO = "atlas-mongo"


class EmbeddingsProvider(Enum):
    OPENAI = "openai"
    AZURE = "azure"
    HUGGINGFACE = "huggingface"
    HUGGINGFACETEI = "huggingfacetei"
    OLLAMA = "ollama"
    BEDROCK = "bedrock"
    GOOGLE_GENAI = "google_genai"
    GOOGLE_VERTEXAI = "vertexai"


def get_env_variable(
    var_name: str, default_value: str = None, required: bool = False
) -> str:
    value = os.getenv(var_name)
    if value is None:
        if default_value is None and required:
            raise ValueError(f"Environment variable '{var_name}' not found.")
        return default_value
    return value


RAG_HOST = os.getenv("RAG_HOST", "0.0.0.0")
RAG_PORT = int(os.getenv("RAG_PORT", 8000))

RAG_UPLOAD_DIR = get_env_variable("RAG_UPLOAD_DIR", "./uploads/")
if not os.path.exists(RAG_UPLOAD_DIR):
    os.makedirs(RAG_UPLOAD_DIR, exist_ok=True)

VECTOR_DB_TYPE = VectorDBType(
    get_env_variable("VECTOR_DB_TYPE", VectorDBType.PGVECTOR.value)
)
POSTGRES_USE_UNIX_SOCKET = (
    get_env_variable("POSTGRES_USE_UNIX_SOCKET", "False").lower() == "true"
)
POSTGRES_DB = get_env_variable("POSTGRES_DB", "mydatabase")
POSTGRES_USER = get_env_variable("POSTGRES_USER", "myuser")
DEFAULT_POSTGRES_PASSWORD = "mypassword"
POSTGRES_PASSWORD = get_env_variable("POSTGRES_PASSWORD", DEFAULT_POSTGRES_PASSWORD)
DB_HOST = get_env_variable("DB_HOST", "db")
DB_PORT = get_env_variable("DB_PORT", "5432")
PGVECTOR_CREATE_EXTENSION = get_env_variable(
    "PGVECTOR_CREATE_EXTENSION", "True"
).lower() in ("true", "1", "yes", "on")
PG_POOL_PRE_PING = get_env_variable("PG_POOL_PRE_PING", "True").lower() in (
    "true",
    "1",
    "yes",
    "on",
)
PG_POOL_RECYCLE = int(get_env_variable("PG_POOL_RECYCLE", "-1"))
POSTGRES_SCHEMA = get_env_variable("POSTGRES_SCHEMA", None) or None
COLLECTION_NAME = get_env_variable("COLLECTION_NAME", "testcollection")
ATLAS_MONGO_DB_URI = get_env_variable(
    "ATLAS_MONGO_DB_URI", "mongodb://127.0.0.1:27018/LibreChat"
)
ATLAS_SEARCH_INDEX = get_env_variable("ATLAS_SEARCH_INDEX", "vector_index")
MONGO_VECTOR_COLLECTION = get_env_variable(
    "MONGO_VECTOR_COLLECTION", None
)  # Deprecated, backwards compatability
CHUNK_SIZE = int(get_env_variable("CHUNK_SIZE", "1500"))
CHUNK_OVERLAP = int(get_env_variable("CHUNK_OVERLAP", "100"))
PARALLEL_EXECUTION = int(get_env_variable("PARALLEL_EXECUTION", "2"))

# Batch processing configuration for memory-constrained environments.
# When EMBEDDING_BATCH_SIZE > 0, documents are processed in batches to reduce
# peak memory usage. This is useful for Kubernetes pods with memory limits.
#
# Trade-offs:
# - Smaller batch size = lower memory, more DB round trips
# - Larger batch size = higher memory, fewer DB round trips
# - 0 = disable batching, process all at once
#
# Default of 500 is conservative and works well for most embedding providers.
# Increase to 750 for higher throughput at the cost of higher peak memory.
EMBEDDING_BATCH_SIZE = int(get_env_variable("EMBEDDING_BATCH_SIZE", "500"))

# Maximum number of batches to buffer in memory during async processing.
# Higher values allow more parallelism but use more memory.
EMBEDDING_MAX_QUEUE_SIZE = int(get_env_variable("EMBEDDING_MAX_QUEUE_SIZE", "3"))

env_value = get_env_variable("PDF_EXTRACT_IMAGES", "False").lower()
PDF_EXTRACT_IMAGES = True if env_value == "true" else False

if POSTGRES_USE_UNIX_SOCKET:
    connection_suffix = f"{urllib.parse.quote_plus(POSTGRES_USER)}:{urllib.parse.quote_plus(POSTGRES_PASSWORD)}@/{urllib.parse.quote_plus(POSTGRES_DB)}?host={urllib.parse.quote_plus(DB_HOST)}"
else:
    connection_suffix = f"{urllib.parse.quote_plus(POSTGRES_USER)}:{urllib.parse.quote_plus(POSTGRES_PASSWORD)}@{DB_HOST}:{DB_PORT}/{urllib.parse.quote_plus(POSTGRES_DB)}"

CONNECTION_STRING = f"postgresql+psycopg2://{connection_suffix}"
DSN = f"postgresql://{connection_suffix}"

## Logging

HTTP_RES = "http_res"
HTTP_REQ = "http_req"

logger = logging.getLogger()

debug_mode = os.getenv("DEBUG_RAG_API", "False").lower() in (
    "true",
    "1",
    "yes",
    "y",
    "t",
)
console_json = get_env_variable("CONSOLE_JSON", "False").lower() == "true"

if debug_mode:
    logger.setLevel(logging.DEBUG)
else:
    logger.setLevel(logging.INFO)

if console_json:

    class JsonFormatter(logging.Formatter):
        def __init__(self):
            super(JsonFormatter, self).__init__()

        def format(self, record):
            json_record = {}

            json_record["message"] = record.getMessage()

            if HTTP_REQ in record.__dict__:
                json_record[HTTP_REQ] = record.__dict__[HTTP_REQ]

            if HTTP_RES in record.__dict__:
                json_record[HTTP_RES] = record.__dict__[HTTP_RES]

            if record.levelno == logging.ERROR and record.exc_info:
                json_record["exception"] = self.formatException(record.exc_info)

            timestamp = datetime.fromtimestamp(record.created)
            json_record["timestamp"] = timestamp.isoformat()

            # add level
            json_record["level"] = record.levelname
            json_record["filename"] = record.filename
            json_record["lineno"] = record.lineno
            json_record["funcName"] = record.funcName
            json_record["module"] = record.module
            json_record["threadName"] = record.threadName

            return json.dumps(json_record)

    formatter = JsonFormatter()
else:
    formatter = logging.Formatter(
        "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
    )

handler = logging.StreamHandler()  # or logging.FileHandler("app.log")
handler.setFormatter(formatter)
logger.addHandler(handler)


def warn_insecure_settings() -> None:
    """Point out, once at startup, settings that work but give up protection."""
    if (
        VECTOR_DB_TYPE == VectorDBType.PGVECTOR
        and POSTGRES_PASSWORD == DEFAULT_POSTGRES_PASSWORD
    ):
        logger.warning(
            "The default database password is in use. Set POSTGRES_PASSWORD here "
            "and on the database."
        )
    key = os.getenv("RAG_JWT_SECRET")
    if key and key.strip() and key == os.getenv("JWT_SECRET"):
        logger.warning(
            "RAG_JWT_SECRET equals JWT_SECRET, so other tokens signed with "
            "JWT_SECRET are still accepted. Give RAG_JWT_SECRET its own value."
        )


class LogMiddleware(BaseHTTPMiddleware):
    async def dispatch(self, request, call_next):
        response = await call_next(request)

        logger_method = logger.info

        if str(request.url).endswith("/health"):
            logger_method = logger.debug

        logger_method(
            f"Request {request.method} {request.url} - {response.status_code}",
            extra={
                HTTP_REQ: {"method": request.method, "url": str(request.url)},
                HTTP_RES: {"status_code": response.status_code},
            },
        )

        return response


logging.getLogger("uvicorn.access").disabled = True

## Credentials

OPENAI_API_KEY = get_env_variable("OPENAI_API_KEY", "")
RAG_OPENAI_API_KEY = get_env_variable("RAG_OPENAI_API_KEY", OPENAI_API_KEY)
RAG_OPENAI_BASEURL = get_env_variable("RAG_OPENAI_BASEURL", None)
RAG_OPENAI_PROXY = get_env_variable("RAG_OPENAI_PROXY", None)
AZURE_OPENAI_API_KEY = get_env_variable("AZURE_OPENAI_API_KEY", "")
RAG_AZURE_OPENAI_API_VERSION = get_env_variable("RAG_AZURE_OPENAI_API_VERSION", None)
RAG_AZURE_OPENAI_API_KEY = get_env_variable(
    "RAG_AZURE_OPENAI_API_KEY", AZURE_OPENAI_API_KEY
)
AZURE_OPENAI_ENDPOINT = get_env_variable("AZURE_OPENAI_ENDPOINT", "")
RAG_AZURE_OPENAI_ENDPOINT = get_env_variable(
    "RAG_AZURE_OPENAI_ENDPOINT", AZURE_OPENAI_ENDPOINT
).rstrip("/")
HF_TOKEN = get_env_variable("HF_TOKEN", "")
OLLAMA_BASE_URL = get_env_variable("OLLAMA_BASE_URL", "http://ollama:11434")
AWS_ACCESS_KEY_ID = get_env_variable("AWS_ACCESS_KEY_ID", "")
AWS_SECRET_ACCESS_KEY = get_env_variable("AWS_SECRET_ACCESS_KEY", "")
GOOGLE_API_KEY = get_env_variable("GOOGLE_API_KEY", "")
GOOGLE_KEY = get_env_variable("GOOGLE_KEY", GOOGLE_API_KEY)
RAG_GOOGLE_API_KEY = get_env_variable("RAG_GOOGLE_API_KEY", GOOGLE_KEY)
AWS_SESSION_TOKEN = get_env_variable("AWS_SESSION_TOKEN", "")
GOOGLE_APPLICATION_CREDENTIALS = get_env_variable("GOOGLE_APPLICATION_CREDENTIALS", "")
env_value = get_env_variable("RAG_CHECK_EMBEDDING_CTX_LENGTH", "True").lower()
RAG_CHECK_EMBEDDING_CTX_LENGTH = True if env_value == "true" else False

# Only parse RAG_DISTANCE_THRESHOLD when it will actually be applied (pgvector).
# Under atlas-mongo the setting is documented as ignored, so parsing it
# unconditionally would turn a stale/non-numeric value into a hard boot failure
# for an unrelated backend.
RAG_DISTANCE_THRESHOLD = None
if VECTOR_DB_TYPE == VectorDBType.PGVECTOR:
    _distance_threshold_raw = get_env_variable("RAG_DISTANCE_THRESHOLD", None)
    if _distance_threshold_raw not in (None, ""):
        RAG_DISTANCE_THRESHOLD = float(_distance_threshold_raw)

## Embeddings

# Providers whose clients can inject arbitrary fields into the request body,
# which is what body-field asymmetry (input_type / task) requires. Prefix-based
# asymmetry has no such constraint and works with every provider.
ASYMMETRIC_CAPABLE_PROVIDERS = (EmbeddingsProvider.OPENAI, EmbeddingsProvider.AZURE)


def init_embeddings(provider, model, dimensions=None, extra_body=None):
    if extra_body and provider not in ASYMMETRIC_CAPABLE_PROVIDERS:
        raise ValueError(
            f"extra_body is not supported for embeddings provider '{provider.value}'."
        )
    if provider == EmbeddingsProvider.OPENAI:
        from langchain_openai import OpenAIEmbeddings

        kwargs = dict(
            model=model,
            api_key=RAG_OPENAI_API_KEY,
            openai_api_base=RAG_OPENAI_BASEURL,
            openai_proxy=RAG_OPENAI_PROXY,
            chunk_size=EMBEDDINGS_CHUNK_SIZE,
            check_embedding_ctx_length=RAG_CHECK_EMBEDDING_CTX_LENGTH,
        )
        if dimensions is not None:
            kwargs["dimensions"] = dimensions
        if extra_body:
            kwargs.setdefault("model_kwargs", {})["extra_body"] = extra_body
        return OpenAIEmbeddings(**kwargs)
    elif provider == EmbeddingsProvider.AZURE:
        from langchain_openai import AzureOpenAIEmbeddings

        kwargs = dict(
            azure_deployment=model,
            api_key=RAG_AZURE_OPENAI_API_KEY,
            azure_endpoint=RAG_AZURE_OPENAI_ENDPOINT,
            api_version=RAG_AZURE_OPENAI_API_VERSION,
            chunk_size=EMBEDDINGS_CHUNK_SIZE,
            check_embedding_ctx_length=RAG_CHECK_EMBEDDING_CTX_LENGTH,
        )
        if dimensions is not None:
            kwargs["dimensions"] = dimensions
        if extra_body:
            kwargs.setdefault("model_kwargs", {})["extra_body"] = extra_body
        return AzureOpenAIEmbeddings(**kwargs)
    elif provider == EmbeddingsProvider.HUGGINGFACE:
        from langchain_huggingface import HuggingFaceEmbeddings

        return HuggingFaceEmbeddings(
            model_name=model, encode_kwargs={"normalize_embeddings": True}
        )
    elif provider == EmbeddingsProvider.HUGGINGFACETEI:
        from langchain_huggingface import HuggingFaceEndpointEmbeddings

        return HuggingFaceEndpointEmbeddings(model=model)
    elif provider == EmbeddingsProvider.OLLAMA:
        from langchain_ollama import OllamaEmbeddings

        return OllamaEmbeddings(model=model, base_url=OLLAMA_BASE_URL)
    elif provider == EmbeddingsProvider.GOOGLE_GENAI:
        from langchain_google_genai import GoogleGenerativeAIEmbeddings

        return GoogleGenerativeAIEmbeddings(
            model=model,
            google_api_key=RAG_GOOGLE_API_KEY or None,
        )
    elif provider == EmbeddingsProvider.GOOGLE_VERTEXAI:
        from langchain_google_genai import GoogleGenerativeAIEmbeddings

        return GoogleGenerativeAIEmbeddings(
            model=model,
            google_api_key=RAG_GOOGLE_API_KEY or None,
            vertexai=True,
            project=get_env_variable("GOOGLE_CLOUD_PROJECT", None),
            location=get_env_variable("GOOGLE_CLOUD_LOCATION", "us-central1"),
        )
    elif provider == EmbeddingsProvider.BEDROCK:
        from langchain_aws import BedrockEmbeddings

        session_kwargs = {
            "aws_access_key_id": AWS_ACCESS_KEY_ID,
            "aws_secret_access_key": AWS_SECRET_ACCESS_KEY,
            "region_name": AWS_DEFAULT_REGION,
        }

        if AWS_SESSION_TOKEN:
            session_kwargs["aws_session_token"] = AWS_SESSION_TOKEN

        session = boto3.Session(**session_kwargs)
        return BedrockEmbeddings(
            client=session.client("bedrock-runtime"),
            model_id=model,
            region_name=AWS_DEFAULT_REGION,
        )
    else:
        raise ValueError(f"Unsupported embeddings provider: {provider}")


def sends_native_task_type(provider, model):
    """Whether the provider's client already tells documents and queries apart."""
    return provider in (
        EmbeddingsProvider.GOOGLE_GENAI,
        EmbeddingsProvider.GOOGLE_VERTEXAI,
    ) or (provider == EmbeddingsProvider.BEDROCK and "cohere." in model)


def build_embeddings(
    provider,
    model,
    dimensions=None,
    asymmetric=False,
    input_type_field="input_type",
    input_type_document="passage",
    input_type_query="query",
    document_prefix="",
    query_prefix="",
):
    """Build the embeddings object the vector store is given.

    Returns a plain provider client unless asymmetry is configured, in which
    case it returns an AsymmetricEmbeddings wrapper that sends `input_type`
    (body-field mode) and/or a text prefix appropriate to each operation.
    """
    if asymmetric and provider not in ASYMMETRIC_CAPABLE_PROVIDERS:
        raise ValueError(
            f"EMBEDDINGS_ASYMMETRIC=true is not supported for provider "
            f"'{provider.value}'. Use EMBEDDINGS_DOCUMENT_PREFIX / "
            f"EMBEDDINGS_QUERY_PREFIX for prefix-based asymmetric models instead."
        )

    if not (asymmetric or document_prefix or query_prefix):
        return init_embeddings(provider, model, dimensions=dimensions)

    if asymmetric:
        document_embeddings = init_embeddings(
            provider,
            model,
            dimensions=dimensions,
            extra_body={input_type_field: input_type_document},
        )
        query_embeddings = init_embeddings(
            provider,
            model,
            dimensions=dimensions,
            extra_body={input_type_field: input_type_query},
        )
    else:
        # Prefix-only mode: the two clients would be identical, so share one.
        # Building two would load a local model (huggingface) into memory twice.
        document_embeddings = query_embeddings = init_embeddings(
            provider, model, dimensions=dimensions
        )

    return AsymmetricEmbeddings(
        document_embeddings=document_embeddings,
        query_embeddings=query_embeddings,
        document_prefix=document_prefix,
        query_prefix=query_prefix,
    )


EMBEDDINGS_PROVIDER = EmbeddingsProvider(
    get_env_variable("EMBEDDINGS_PROVIDER", EmbeddingsProvider.OPENAI.value).lower()
)

# Only parse EMBEDDINGS_DIMENSIONS for providers that honor it (OpenAI / Azure).
# Parsing unconditionally at import would turn an unrelated stale env var
# (e.g. EMBEDDINGS_DIMENSIONS=foo left over from an OpenAI deployment) into a
# hard boot failure under bedrock / hf / ollama / etc., even though those
# providers silently ignore the value.
EMBEDDINGS_DIMENSIONS = None

if EMBEDDINGS_PROVIDER in (EmbeddingsProvider.OPENAI, EmbeddingsProvider.AZURE):
    _embeddings_dimensions_raw = get_env_variable("EMBEDDINGS_DIMENSIONS", None)
    if _embeddings_dimensions_raw not in (None, ""):
        EMBEDDINGS_DIMENSIONS = int(_embeddings_dimensions_raw)

if EMBEDDINGS_PROVIDER == EmbeddingsProvider.OPENAI:
    EMBEDDINGS_MODEL = get_env_variable("EMBEDDINGS_MODEL", "text-embedding-3-small")
    # 1000 is the default chunk size for OpenAI, but this causes API rate limits to be hit
    EMBEDDINGS_CHUNK_SIZE = get_env_variable("EMBEDDINGS_CHUNK_SIZE", 200)
elif EMBEDDINGS_PROVIDER == EmbeddingsProvider.AZURE:
    EMBEDDINGS_MODEL = get_env_variable("EMBEDDINGS_MODEL", "text-embedding-3-small")
    # 2048 is the default (and maximum) chunk size for Azure, but this often causes unexpected 429 errors
    EMBEDDINGS_CHUNK_SIZE = get_env_variable("EMBEDDINGS_CHUNK_SIZE", 200)
elif EMBEDDINGS_PROVIDER == EmbeddingsProvider.HUGGINGFACE:
    EMBEDDINGS_MODEL = get_env_variable(
        "EMBEDDINGS_MODEL", "sentence-transformers/all-MiniLM-L6-v2"
    )
elif EMBEDDINGS_PROVIDER == EmbeddingsProvider.HUGGINGFACETEI:
    EMBEDDINGS_MODEL = get_env_variable(
        "EMBEDDINGS_MODEL", "http://huggingfacetei:3000"
    )
elif EMBEDDINGS_PROVIDER == EmbeddingsProvider.GOOGLE_VERTEXAI:
    EMBEDDINGS_MODEL = get_env_variable("EMBEDDINGS_MODEL", "gemini-embedding-001")
elif EMBEDDINGS_PROVIDER == EmbeddingsProvider.OLLAMA:
    EMBEDDINGS_MODEL = get_env_variable("EMBEDDINGS_MODEL", "nomic-embed-text")
elif EMBEDDINGS_PROVIDER == EmbeddingsProvider.GOOGLE_GENAI:
    EMBEDDINGS_MODEL = get_env_variable("EMBEDDINGS_MODEL", "gemini-embedding-001")
elif EMBEDDINGS_PROVIDER == EmbeddingsProvider.BEDROCK:
    EMBEDDINGS_MODEL = get_env_variable(
        "EMBEDDINGS_MODEL", "amazon.titan-embed-text-v1"
    )
    AWS_DEFAULT_REGION = get_env_variable("AWS_DEFAULT_REGION", "us-east-1")
else:
    raise ValueError(f"Unsupported embeddings provider: {EMBEDDINGS_PROVIDER}")

# Asymmetric embeddings: models that expect stored passages and search queries
# to be embedded differently, either via a request body field (input_type, or
# `task` for Jina) or via a text prefix (E5 / BGE / nomic).
EMBEDDINGS_ASYMMETRIC = get_env_variable("EMBEDDINGS_ASYMMETRIC", "False").lower() in (
    "true",
    "1",
    "yes",
    "on",
)
# `or` rather than a default: compose passes an unset variable through as "", and
# an empty field name or value is never a valid request.
EMBEDDINGS_INPUT_TYPE_FIELD = (
    get_env_variable("EMBEDDINGS_INPUT_TYPE_FIELD") or "input_type"
)
EMBEDDINGS_INPUT_TYPE_DOCUMENT = (
    get_env_variable("EMBEDDINGS_INPUT_TYPE_DOCUMENT") or "passage"
)
EMBEDDINGS_INPUT_TYPE_QUERY = get_env_variable("EMBEDDINGS_INPUT_TYPE_QUERY") or "query"
EMBEDDINGS_DOCUMENT_PREFIX = get_env_variable("EMBEDDINGS_DOCUMENT_PREFIX", "")
EMBEDDINGS_QUERY_PREFIX = get_env_variable("EMBEDDINGS_QUERY_PREFIX", "")

embeddings = build_embeddings(
    EMBEDDINGS_PROVIDER,
    EMBEDDINGS_MODEL,
    dimensions=EMBEDDINGS_DIMENSIONS,
    asymmetric=EMBEDDINGS_ASYMMETRIC,
    input_type_field=EMBEDDINGS_INPUT_TYPE_FIELD,
    input_type_document=EMBEDDINGS_INPUT_TYPE_DOCUMENT,
    input_type_query=EMBEDDINGS_INPUT_TYPE_QUERY,
    document_prefix=EMBEDDINGS_DOCUMENT_PREFIX,
    query_prefix=EMBEDDINGS_QUERY_PREFIX,
)

DOCUMENT_EMBEDDING = describe_document_embedding(
    asymmetric=EMBEDDINGS_ASYMMETRIC,
    field=EMBEDDINGS_INPUT_TYPE_FIELD,
    value=EMBEDDINGS_INPUT_TYPE_DOCUMENT,
    prefix=EMBEDDINGS_DOCUMENT_PREFIX,
)

logger.info(f"Initialized embeddings of type: {type(embeddings)}")

if EMBEDDINGS_ASYMMETRIC:
    logger.info(
        "Asymmetric embeddings: request field %r, document=%r, query=%r",
        EMBEDDINGS_INPUT_TYPE_FIELD,
        EMBEDDINGS_INPUT_TYPE_DOCUMENT,
        EMBEDDINGS_INPUT_TYPE_QUERY,
    )
if EMBEDDINGS_DOCUMENT_PREFIX or EMBEDDINGS_QUERY_PREFIX:
    # Quoted, so a trailing space lost in .env or YAML is visible.
    logger.info(
        "Embedding prefixes: document=%r, query=%r",
        EMBEDDINGS_DOCUMENT_PREFIX,
        EMBEDDINGS_QUERY_PREFIX,
    )
    if sends_native_task_type(EMBEDDINGS_PROVIDER, EMBEDDINGS_MODEL):
        logger.warning(
            "Provider '%s' already embeds documents and queries differently for "
            "model '%s'; the configured prefixes are applied on top of that. Unset "
            "them unless the model's documentation asks for a text prefix.",
            EMBEDDINGS_PROVIDER.value,
            EMBEDDINGS_MODEL,
        )

# Vector store
if VECTOR_DB_TYPE == VectorDBType.PGVECTOR:
    vector_store = get_vector_store(
        connection_string=CONNECTION_STRING,
        embeddings=embeddings,
        collection_name=COLLECTION_NAME,
        mode="async",
        create_extension=PGVECTOR_CREATE_EXTENSION,
        pool_pre_ping=PG_POOL_PRE_PING,
        pool_recycle=PG_POOL_RECYCLE,
        schema=POSTGRES_SCHEMA,
    )
elif VECTOR_DB_TYPE == VectorDBType.ATLAS_MONGO:
    # Backward compatability check
    if MONGO_VECTOR_COLLECTION:
        logger.info(
            f"DEPRECATED: Please remove env var MONGO_VECTOR_COLLECTION and instead use COLLECTION_NAME and ATLAS_SEARCH_INDEX. You can set both as same, but not neccessary. See README for more information."
        )
        ATLAS_SEARCH_INDEX = MONGO_VECTOR_COLLECTION
        COLLECTION_NAME = MONGO_VECTOR_COLLECTION
    vector_store = get_vector_store(
        connection_string=ATLAS_MONGO_DB_URI,
        embeddings=embeddings,
        collection_name=COLLECTION_NAME,
        mode="atlas-mongo",
        search_index=ATLAS_SEARCH_INDEX,
    )
else:
    raise ValueError(f"Unsupported vector store type: {VECTOR_DB_TYPE}")

retriever = vector_store.as_retriever()

known_source_ext = [
    "go",
    "py",
    "java",
    "sh",
    "bat",
    "ps1",
    "cmd",
    "js",
    "ts",
    "css",
    "cpp",
    "hpp",
    "h",
    "c",
    "cs",
    "sql",
    "log",
    "ini",
    "pl",
    "pm",
    "r",
    "dart",
    "dockerfile",
    "env",
    "php",
    "hs",
    "hsc",
    "lua",
    "nginxconf",
    "conf",
    "m",
    "mm",
    "plsql",
    "perl",
    "rb",
    "rs",
    "db2",
    "scala",
    "bash",
    "swift",
    "vue",
    "svelte",
    "yml",
    "yaml",
    "eml",
    "ex",
    "exs",
    "erl",
    "tsx",
    "jsx",
    "lhs",
]
