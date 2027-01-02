import base64
import io
import logging
import os
import sys
import zlib
from collections.abc import Iterator
from unittest.mock import MagicMock, patch

import pytest
from PIL import Image, ImageDraw, ImageFont

from app.utils.document_loader import get_loader, clean_text, process_documents
from langchain_community.document_loaders import (
    TextLoader,
    UnstructuredMarkdownLoader,
)
from langchain_core.documents import Document


def test_clean_text():
    text = "Hello\x00World"
    cleaned = clean_text(text)
    assert "\x00" not in cleaned
    assert cleaned == "HelloWorld"


def test_get_loader_text(tmp_path):
    # Create a temporary text file.
    file_path = tmp_path / "test.txt"
    file_path.write_text("Sample text")
    loader, known_type, file_ext = get_loader("test.txt", "text/plain", str(file_path))
    assert known_type is True
    assert file_ext == "txt"
    data = loader.load()
    # Check that data is loaded.
    assert data is not None


def test_process_documents():
    docs = [
        Document(
            page_content="Page 1 content", metadata={"source": "dummy.txt", "page": 1}
        ),
        Document(
            page_content="Page 2 content", metadata={"source": "dummy.txt", "page": 2}
        ),
    ]
    processed = process_documents(docs)
    assert "dummy.txt" in processed
    assert "# PAGE 1" in processed
    assert "# PAGE 2" in processed


def test_safe_pdf_loader_class():
    """Test that SafePyPDFLoader class can be instantiated"""
    from app.utils.document_loader import SafePyPDFLoader

    # Test instantiation
    loader = SafePyPDFLoader("dummy.pdf", extract_images=True)
    assert loader.filepath == "dummy.pdf"
    assert loader.extract_images == True
    assert loader._temp_filepath is None


def test_get_loader_text_lazy_load(tmp_path):
    """Test that lazy_load returns an iterator yielding documents."""
    file_path = tmp_path / "test.txt"
    file_path.write_text("Sample text")
    loader, known_type, file_ext = get_loader("test.txt", "text/plain", str(file_path))
    assert known_type is True
    assert file_ext == "txt"
    data = list(loader.lazy_load())
    assert len(data) > 0
    assert hasattr(data[0], "page_content")


def test_get_loader_pdf(tmp_path):
    """Test get_loader returns SafePyPDFLoader for PDF files"""
    # Create a dummy PDF file path (doesn't need to be real for this test)
    file_path = tmp_path / "test.pdf"
    file_path.write_text("dummy content")  # Not a real PDF, but that's OK for this test

    loader, known_type, file_ext = get_loader(
        "test.pdf", "application/pdf", str(file_path)
    )

    # Check that we get our SafePyPDFLoader
    from app.utils.document_loader import SafePyPDFLoader

    assert isinstance(loader, SafePyPDFLoader)
    assert known_type is True
    assert file_ext == "pdf"


def test_safe_pdf_loader_lazy_load():
    """Test that SafePyPDFLoader.lazy_load() returns an Iterator."""
    from app.utils.document_loader import SafePyPDFLoader

    loader = SafePyPDFLoader("dummy.pdf", extract_images=False)
    assert hasattr(loader, "lazy_load")
    result = loader.lazy_load()
    assert isinstance(result, Iterator)


def test_safe_pdf_loader_fallback_no_duplicate_pages():
    """Fallback after mid-stream KeyError must not duplicate already-yielded pages."""
    from app.utils.document_loader import SafePyPDFLoader

    fallback_docs = [Document(page_content=f"fallback page {i}") for i in range(5)]

    def primary_gen():
        yield Document(page_content="partial page 0")
        yield Document(page_content="partial page 1")
        raise KeyError("/Filter")

    def fallback_gen():
        yield from fallback_docs

    loader = SafePyPDFLoader("dummy.pdf", extract_images=True)

    with patch("app.utils.document_loader.PyPDFLoader") as MockPDF:
        primary_instance = MagicMock()
        primary_instance.lazy_load.side_effect = primary_gen
        fallback_instance = MagicMock()
        fallback_instance.lazy_load.side_effect = fallback_gen
        MockPDF.side_effect = [primary_instance, fallback_instance]

        result = list(loader.lazy_load())

    # Must be exactly the 5 fallback pages, NOT 2 partial + 5 fallback = 7
    assert len(result) == 5
    assert result[0].page_content == "fallback page 0"
    assert result[-1].page_content == "fallback page 4"


def test_safe_pdf_loader_fallback_via_load():
    """load() delegates to lazy_load(), so fallback must also be correct via load()."""
    from app.utils.document_loader import SafePyPDFLoader

    fallback_docs = [Document(page_content=f"fb {i}") for i in range(3)]

    def primary_gen():
        yield Document(page_content="partial 0")
        raise KeyError("/Filter")

    def fallback_gen():
        yield from fallback_docs

    loader = SafePyPDFLoader("dummy.pdf", extract_images=True)

    with patch("app.utils.document_loader.PyPDFLoader") as MockPDF:
        primary_instance = MagicMock()
        primary_instance.lazy_load.side_effect = primary_gen
        fallback_instance = MagicMock()
        fallback_instance.lazy_load.side_effect = fallback_gen
        MockPDF.side_effect = [primary_instance, fallback_instance]

        result = loader.load()

    assert len(result) == 3
    assert result[0].page_content == "fb 0"


def test_safe_pdf_loader_non_filter_error_propagates():
    """KeyError that isn't /Filter should propagate, not silently fallback."""
    from app.utils.document_loader import SafePyPDFLoader

    def bad_gen():
        raise KeyError("SomeOtherKey")

    loader = SafePyPDFLoader("dummy.pdf", extract_images=True)

    with patch("app.utils.document_loader.PyPDFLoader") as MockPDF:
        instance = MagicMock()
        instance.lazy_load.side_effect = bad_gen
        MockPDF.return_value = instance

        with pytest.raises(KeyError, match="SomeOtherKey"):
            list(loader.lazy_load())


MARKDOWN_SAMPLE = (
    "# Heading\n\n"
    "**bold** and *italic* text with a [link](https://example.com).\n\n"
    "- item 1\n"
    "- item 2\n\n"
    "> a blockquote\n"
)


def test_get_loader_markdown_embed_uses_unstructured(tmp_path):
    """Default (embedding) path must keep UnstructuredMarkdownLoader for .md."""
    file_path = tmp_path / "notes.md"
    file_path.write_text(MARKDOWN_SAMPLE, encoding="utf-8")

    loader, known_type, file_ext = get_loader(
        "notes.md", "text/markdown", str(file_path)
    )

    assert isinstance(loader, UnstructuredMarkdownLoader)
    assert known_type is True
    assert file_ext == "md"


@pytest.mark.parametrize(
    "content_type",
    [
        "text/markdown",
        "text/x-markdown",
        "application/markdown",
        "application/x-markdown",
    ],
)
def test_get_loader_markdown_raw_text_uses_text_loader(tmp_path, content_type):
    """/text path (raw_text=True) must load .md verbatim so formatting survives."""
    file_path = tmp_path / "notes.md"
    file_path.write_text(MARKDOWN_SAMPLE, encoding="utf-8")

    loader, known_type, file_ext = get_loader(
        "notes.md", content_type, str(file_path), raw_text=True
    )

    assert isinstance(loader, TextLoader)
    assert known_type is True
    assert file_ext == "md"

    docs = loader.load()
    assert len(docs) == 1
    assert docs[0].page_content == MARKDOWN_SAMPLE


def test_get_loader_markdown_raw_text_by_extension_only(tmp_path):
    """Extension-based detection must still kick in when content type is generic."""
    file_path = tmp_path / "README.md"
    file_path.write_text(MARKDOWN_SAMPLE, encoding="utf-8")

    loader, _, _ = get_loader(
        "README.md", "application/octet-stream", str(file_path), raw_text=True
    )

    assert isinstance(loader, TextLoader)


def test_get_loader_raw_text_leaves_pdf_alone(tmp_path):
    """raw_text must not disturb binary formats — PDF still uses the PDF loader."""
    from app.utils.document_loader import SafePyPDFLoader

    file_path = tmp_path / "doc.pdf"
    file_path.write_text("not a real pdf")

    loader, _, file_ext = get_loader(
        "doc.pdf", "application/pdf", str(file_path), raw_text=True
    )

    assert isinstance(loader, SafePyPDFLoader)
    assert file_ext == "pdf"


@pytest.mark.parametrize(
    "filename, expected_loader_name",
    [
        ("doc.pdf", "SafePyPDFLoader"),
        ("report.docx", "Docx2txtLoader"),
        ("book.epub", "UnstructuredEPubLoader"),
        ("data.xlsx", "UnstructuredExcelLoader"),
        ("slides.pptx", "UnstructuredPowerPointLoader"),
    ],
)
def test_get_loader_raw_text_respects_binary_extensions_over_markdown_mime(
    tmp_path, filename, expected_loader_name
):
    """A markdown Content-Type must not override a known binary extension.

    Some clients send conflicting multipart content types. For an upload named
    `doc.pdf` with Content-Type `text/markdown`, the PDF loader still has to
    win — otherwise a binary file is read as UTF-8 text.
    """
    file_path = tmp_path / filename
    file_path.write_text("placeholder binary content")

    loader, _, _ = get_loader(
        filename, "text/markdown", str(file_path), raw_text=True
    )

    assert type(loader).__name__ == expected_loader_name


def _stream(data: bytes, entries: bytes = b"") -> bytes:
    head = b"<< /Length %d %s >>" % (len(data), entries)
    return head + b"\nstream\n" + data + b"\nendstream"


def _write_pdf(path, content: bytes, image: bytes = None) -> str:
    """Write a one-page PDF from a content stream object and an optional image."""
    resources = b"/Font << /F1 5 0 R >>"
    if image:
        resources += b" /XObject << /Im0 6 0 R >>"
    objects = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Count 1 /Kids [3 0 R] >>",
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
        b"/Resources << %s >> /Contents 4 0 R >>" % resources,
        content,
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
    ]
    if image:
        objects.append(image)

    pdf = bytearray(b"%PDF-1.7\n")
    offsets = []
    for number, body in enumerate(objects, start=1):
        offsets.append(len(pdf))
        pdf += b"%d 0 obj\n" % number + body + b"\nendobj\n"
    xref = len(pdf)
    size = len(objects) + 1
    pdf += b"xref\n0 %d\n0000000000 65535 f \n" % size
    pdf += b"".join(b"%010d 00000 n \n" % offset for offset in offsets)
    pdf += b"trailer\n<< /Size %d /Root 1 0 R >>\n" % size
    pdf += b"startxref\n%d\n%%%%EOF\n" % xref
    path.write_bytes(bytes(pdf))
    return str(path)


PAGE_CONTENT = b"BT /F1 12 Tf 72 720 Td (Quarterly report) Tj ET"


@pytest.mark.parametrize(
    "filters, data",
    [
        (b"/Fl", zlib.compress(PAGE_CONTENT)),
        (b"[/A85 /Fl]", base64.a85encode(zlib.compress(PAGE_CONTENT)) + b"~>"),
    ],
    ids=["Fl", "A85-Fl"],
)
def test_pdf_loader_reads_abbreviated_filter_names(tmp_path, filters, data):
    """pypdf 7 raises on these by default; uploads that loaded before must still load."""
    path = _write_pdf(tmp_path / "short.pdf", _stream(data, b"/Filter " + filters))

    loader, _, _ = get_loader("short.pdf", "application/pdf", path)

    assert [doc.page_content for doc in loader.load()] == ["Quarterly report"]


def _jpeg_image_object(text: str) -> bytes:
    """Build a PDF JPEG image XObject containing clear dark text on white."""
    img = Image.new("RGB", (640, 160), color=(255, 255, 255))
    draw = ImageDraw.Draw(img)
    font = ImageFont.load_default(size=48)
    draw.text((40, 50), text, fill=(0, 0, 0), font=font)
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=95)
    w, h = img.size
    return _stream(
        buf.getvalue(),
        b"/Type /XObject /Subtype /Image /Width %d /Height %d "
        b"/ColorSpace /DeviceRGB /BitsPerComponent 8 /Filter /DCTDecode" % (w, h),
    )


def test_pdf_loader_image_without_filter_falls_back_to_text(tmp_path):
    """The fallback depends on pypdf raising KeyError("/Filter") for such an image."""
    from app.utils.document_loader import SafePyPDFLoader

    image = _stream(
        b"\x00",
        b"/Type /XObject /Subtype /Image /Width 1 /Height 1 "
        b"/ColorSpace /DeviceGray /BitsPerComponent 8",
    )
    path = _write_pdf(tmp_path / "nofilter.pdf", _stream(PAGE_CONTENT), image)

    docs = SafePyPDFLoader(path, extract_images=True).load()

    assert [doc.page_content for doc in docs] == ["Quarterly report"]


def test_pdf_loader_extracts_text_from_embedded_image(tmp_path):
    """With extract_images=True, readable text inside a PDF picture is extracted."""
    from app.utils.document_loader import SafePyPDFLoader

    content = PAGE_CONTENT + b"\nq 320 0 0 80 72 560 cm /Im0 Do Q"
    image = _jpeg_image_object("INVOICE TOTAL 4820")
    path = _write_pdf(tmp_path / "with_image.pdf", _stream(content), image)

    docs = SafePyPDFLoader(path, extract_images=True).load()

    assert len(docs) == 1
    assert "Quarterly report" in docs[0].page_content
    assert "INVOICE" in docs[0].page_content
    assert "4820" in docs[0].page_content


@pytest.mark.parametrize("failure_mode", ["missing-package", "broken-image"])
def test_pdf_loader_falls_back_to_text_when_image_extraction_fails(
    tmp_path, monkeypatch, caplog, failure_mode
):
    """Runtime image extraction failures must still return PDF text with one clean log line."""
    from app.utils.document_loader import SafePyPDFLoader

    if failure_mode == "missing-package":
        image = _jpeg_image_object("INVOICE TOTAL 4820")
        monkeypatch.setitem(sys.modules, "rapidocr", None)
    else:
        image = _stream(
            b"not-a-valid-jpeg",
            b"/Type /XObject /Subtype /Image /Width 10 /Height 10 "
            b"/ColorSpace /DeviceRGB /BitsPerComponent 8 /Filter /DCTDecode",
        )

    filename = "secret-payroll-2027.pdf"
    path = _write_pdf(tmp_path / filename, _stream(PAGE_CONTENT), image)

    with caplog.at_level(logging.WARNING):
        docs = SafePyPDFLoader(path, extract_images=True).load()

    assert [doc.page_content for doc in docs] == ["Quarterly report"]
    warnings = [
        record.getMessage()
        for record in caplog.records
        if record.levelno >= logging.WARNING
    ]
    assert len(warnings) == 1
    assert filename not in warnings[0]
    assert str(tmp_path) not in warnings[0]
    assert "Quarterly report" not in warnings[0]
    assert "not-a-valid-jpeg" not in warnings[0]
