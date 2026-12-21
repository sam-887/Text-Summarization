import pymupdf
import pytest

from document_processing.pdf_reader import extract_pdf_details, extract_text_from_pdf


def _make_pdf_bytes(pages_text: list[str]) -> bytes:
    doc = pymupdf.open()
    for content in pages_text:
        page = doc.new_page()
        if content:
            page.insert_text((72, 72), content)
    data = doc.tobytes()
    doc.close()
    return data


def test_extract_text_from_pdf_reads_selectable_text():
    pdf_bytes = _make_pdf_bytes(["Page one content here.", "Page two content here."])
    details = extract_pdf_details(pdf_bytes)
    assert details["pages"] == 2
    assert "Page one content here." in str(details["text"])
    assert "Page two content here." in str(details["text"])
    assert "Page one content here." in extract_text_from_pdf(pdf_bytes)


def test_extract_text_from_pdf_raises_on_scanned_or_blank_pdf():
    blank_pdf = _make_pdf_bytes([""])
    with pytest.raises(ValueError, match="No selectable text"):
        extract_text_from_pdf(blank_pdf)


def test_extract_text_from_pdf_raises_on_empty_bytes():
    with pytest.raises(ValueError, match="empty"):
        extract_text_from_pdf(b"")
