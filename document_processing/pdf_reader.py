from typing import Union
import pymupdf


def _read_pdf_bytes(uploaded_file) -> bytes:
    """Read raw bytes from a Streamlit UploadedFile, file-like object, or bytes."""
    if isinstance(uploaded_file, (bytes, bytearray)):
        return bytes(uploaded_file)
    if hasattr(uploaded_file, "getvalue"):
        return uploaded_file.getvalue()
    if hasattr(uploaded_file, "read"):
        data = uploaded_file.read()
        if hasattr(uploaded_file, "seek"):
            uploaded_file.seek(0)
        return data
    raise TypeError("Unsupported file input; expected bytes or a file-like object.")


def extract_pdf_details(uploaded_file) -> dict[str, Union[str, int]]:
    """Extract selectable text and page count from an uploaded PDF."""
    data = _read_pdf_bytes(uploaded_file)
    if not data:
        raise ValueError("The uploaded PDF file is empty.")

    try:
        with pymupdf.open(stream=data, filetype="pdf") as document:
            if document.needs_pass:
                raise ValueError("This PDF is password-protected and cannot be read.")
            page_count = len(document)
            pages = [page.get_text("text") for page in document]
    except ValueError:
        raise
    except Exception as exc:
        raise ValueError(f"Could not parse PDF file: {exc}") from exc

    text = "\n".join(pages).strip()
    if not text:
        raise ValueError(
            "No selectable text was found. This PDF may be scanned; OCR is not included yet."
        )
    return {"text": text, "pages": page_count}


def extract_text_from_pdf(uploaded_file) -> str:
    """Extract selectable text from an uploaded PDF."""
    return str(extract_pdf_details(uploaded_file)["text"])
