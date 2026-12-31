import hashlib

import pytest
from pydantic import ValidationError

from app.models import DocumentModel, QueryMultipleBody, QueryRequestBody


def test_generate_digest():
    content = "Hello, World!"
    model = DocumentModel(page_content=content)
    expected_digest = hashlib.md5(content.encode()).hexdigest()
    assert model.generate_digest() == expected_digest


@pytest.mark.parametrize(
    "model, target",
    [(QueryRequestBody, {"file_id": "f"}), (QueryMultipleBody, {"file_ids": ["f"]})],
)
def test_query_k_is_bounded(model, target):
    assert model(query="q", **target).k == 4
    for k in (1, 4, 5, 10, 1000):
        assert model(query="q", k=k, **target).k == k
    for k in (-1, 0, 1001):
        with pytest.raises(ValidationError):
            model(query="q", k=k, **target)
