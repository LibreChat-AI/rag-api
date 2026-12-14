from typing import Any, Dict, List

from langchain_core.embeddings import Embeddings


class AsymmetricEmbeddings(Embeddings):
    """Routes document embeddings and query embeddings to separately configured
    clients, so asymmetric models (NVIDIA NIM, Cohere, E5, BGE...) receive the
    correct input_type and/or text prefix per operation.

    The two clients may be the same object when only prefixes differentiate
    documents from queries.
    """

    def __init__(
        self,
        document_embeddings: Embeddings,
        query_embeddings: Embeddings,
        document_prefix: str = "",
        query_prefix: str = "",
    ):
        self.document_embeddings = document_embeddings
        self.query_embeddings = query_embeddings
        self.document_prefix = document_prefix
        self.query_prefix = query_prefix

    def _prefix_docs(self, texts: List[str]) -> List[str]:
        if not self.document_prefix:
            return texts
        return [self.document_prefix + t for t in texts]

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        return self.document_embeddings.embed_documents(self._prefix_docs(texts))

    def embed_query(self, text: str) -> List[float]:
        return self.query_embeddings.embed_query(self.query_prefix + text)

    async def aembed_documents(self, texts: List[str]) -> List[List[float]]:
        return await self.document_embeddings.aembed_documents(self._prefix_docs(texts))

    async def aembed_query(self, text: str) -> List[float]:
        return await self.query_embeddings.aembed_query(self.query_prefix + text)


def describe_document_embedding(
    asymmetric: bool, field: str, value: str, prefix: str
) -> Dict[str, Any]:
    """The settings that shape stored vectors, as recorded on the collection.

    Empty means symmetric, which is also how collections that predate the record
    are read. Query-side settings are left out: they never change what is stored.
    """
    settings: Dict[str, Any] = {}
    if asymmetric:
        settings["input_type"] = {field: value}
    if prefix:
        settings["prefix"] = prefix
    return settings
