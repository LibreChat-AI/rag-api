# app/models.py
import hashlib
from enum import Enum
from pydantic import BaseModel, Field
from typing import Optional, List

# Upper bound for `k`, the number of chunks one query may return.
MAX_QUERY_RESULTS = 1000


class DocumentResponse(BaseModel):
    page_content: str
    metadata: dict


class DocumentModel(BaseModel):
    page_content: str
    metadata: Optional[dict] = {}

    def generate_digest(self):
        hash_obj = hashlib.md5(self.page_content.encode())
        return hash_obj.hexdigest()


class StoreDocument(BaseModel):
    filepath: str
    filename: str
    file_content_type: str
    file_id: str


class QueryRequestBody(BaseModel):
    query: str
    file_id: str
    k: int = Field(default=4, ge=1, le=MAX_QUERY_RESULTS)
    entity_id: Optional[str] = None


class CleanupMethod(str, Enum):
    incremental = "incremental"
    full = "full"


class QueryMultipleBody(BaseModel):
    query: str
    file_ids: List[str]
    k: int = Field(default=4, ge=1, le=MAX_QUERY_RESULTS)
    entity_id: Optional[str] = None
