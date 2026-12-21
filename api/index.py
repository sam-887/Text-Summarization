from pathlib import Path

from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import HTMLResponse, JSONResponse
from starlette.routing import Route

from document_processing.pdf_reader import extract_pdf_details
from document_processing.text_preprocessing import clean_text, split_into_chunks, text_stats
from summarization.abstractive import AVAILABLE_MODELS, DEFAULT_MODEL
from summarization.evaluation import rouge_scores
from summarization.extractive import extractive_summary
from summarization.hf_inference import summarize_long_via_hf_api

PUBLIC_INDEX = Path(__file__).resolve().parent.parent / "public" / "index.html"


async def homepage(request: Request) -> HTMLResponse:
    html = PUBLIC_INDEX.read_text(encoding="utf-8")
    return HTMLResponse(html)


async def health(request: Request) -> JSONResponse:
    return JSONResponse({"status": "ok", "project": "Project 02 - Text Summarization"})


async def list_models(request: Request) -> JSONResponse:
    return JSONResponse({"default": DEFAULT_MODEL, "models": AVAILABLE_MODELS})


async def extract_document(request: Request) -> JSONResponse:
    try:
        form = await request.form()
        upload = form.get("file")
        if upload is None or not hasattr(upload, "read"):
            return JSONResponse({"error": "No file uploaded."}, status_code=400)

        filename = (getattr(upload, "filename", "") or "").lower()
        raw_bytes = await upload.read()
        if not raw_bytes:
            return JSONResponse({"error": "The uploaded file is empty."}, status_code=400)

        pages = None
        if filename.endswith(".pdf"):
            details = extract_pdf_details(raw_bytes)
            text = str(details["text"])
            pages = int(details["pages"])
        elif filename.endswith(".txt"):
            text = raw_bytes.decode("utf-8", errors="ignore")
            if not text.strip():
                return JSONResponse({"error": "The uploaded TXT file is empty."}, status_code=400)
        else:
            return JSONResponse(
                {"error": "Unsupported file type. Upload a .pdf or .txt file."},
                status_code=400,
            )

        cleaned = clean_text(text)
        stats = text_stats(cleaned)
        return JSONResponse(
            {
                "filename": getattr(upload, "filename", "document"),
                "pages": pages,
                "text": cleaned,
                "stats": stats,
            }
        )
    except ValueError as exc:
        return JSONResponse({"error": str(exc)}, status_code=400)
    except Exception as exc:
        return JSONResponse({"error": f"Extraction failed: {exc}"}, status_code=500)


async def summarize(request: Request) -> JSONResponse:
    try:
        body = await request.json()
    except Exception:
        return JSONResponse({"error": "Invalid JSON body."}, status_code=400)

    raw_text = str(body.get("text", ""))
    cleaned = clean_text(raw_text)
    stats = text_stats(cleaned)
    if stats["words"] < 30:
        return JSONResponse(
            {"error": "Please provide at least 30 words for a useful summary."},
            status_code=400,
        )

    method = str(body.get("method", "Extractive"))
    ratio = int(body.get("ratio", 25))
    max_words = int(body.get("max_words", 120))
    chunk_size = int(body.get("chunk_size", 750))
    two_stage = bool(body.get("two_stage", True))
    model_name = str(body.get("model_name", DEFAULT_MODEL))

    try:
        chunks = split_into_chunks(cleaned, max_words=chunk_size)
        if method == "Extractive":
            summary = extractive_summary(cleaned, ratio=ratio)
            engine = "Frequency baseline"
        else:
            summary = summarize_long_via_hf_api(
                cleaned,
                model_name=model_name,
                max_words=max_words,
                chunk_size=chunk_size,
                two_stage=two_stage,
            )
            engine = model_name

        sum_words = len(summary.split())
        reduction = max(0, round((1 - sum_words / stats["words"]) * 100))
        return JSONResponse(
            {
                "summary": summary,
                "method": method,
                "engine": engine,
                "source_words": stats["words"],
                "summary_words": sum_words,
                "reduction_pct": reduction,
                "chunks": len(chunks),
            }
        )
    except Exception as exc:
        return JSONResponse({"error": str(exc)}, status_code=400)


async def evaluate_rouge(request: Request) -> JSONResponse:
    try:
        body = await request.json()
        reference = str(body.get("reference", ""))
        candidate = str(body.get("candidate", ""))
        scores = rouge_scores(reference, candidate)
        return JSONResponse({"scores": scores})
    except ValueError as exc:
        return JSONResponse({"error": str(exc)}, status_code=400)
    except Exception as exc:
        return JSONResponse({"error": f"ROUGE evaluation failed: {exc}"}, status_code=500)


app = Starlette(
    routes=[
        Route("/", homepage, methods=["GET"]),
        Route("/api/health", health, methods=["GET"]),
        Route("/api/models", list_models, methods=["GET"]),
        Route("/api/extract", extract_document, methods=["POST"]),
        Route("/api/summarize", summarize, methods=["POST"]),
        Route("/api/rouge", evaluate_rouge, methods=["POST"]),
    ]
)
