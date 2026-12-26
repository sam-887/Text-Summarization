import json
import os
import urllib.error
import urllib.request
from typing import Optional

from document_processing.text_preprocessing import split_into_chunks


def summarize_via_hf_api(
    text: str,
    model_name: str = "sshleifer/distilbart-cnn-12-6",
    max_words: int = 120,
    api_token: Optional[str] = None,
) -> str:
    """Summarize text using the Hugging Face Inference API (serverless-friendly)."""
    token = api_token or os.environ.get("HF_API_TOKEN", "").strip()
    if not token:
        raise RuntimeError(
            "HF_API_TOKEN is not configured. Add HF_API_TOKEN in Vercel Environment Variables "
            "for Abstractive mode, or use Extractive mode which runs without an API key."
        )

    url = f"https://router.huggingface.co/hf-inference/models/{model_name}"
    prompt = f"summarize: {text}" if "t5" in model_name.lower() else text
    payload = {
        "inputs": prompt,
        "parameters": {
            "max_length": max(40, min(250, int(max_words * 1.5))),
            "min_length": min(25, max(10, int(max_words * 0.35))),
            "do_sample": False,
        },
        "options": {"wait_for_model": True},
    }

    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Authorization": f"Bearer {token}",
            "Content-Type": "application/json",
        },
        method="POST",
    )

    try:
        with urllib.request.urlopen(req, timeout=45) as resp:
            body = json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="ignore")
        raise RuntimeError(f"Hugging Face Inference API error ({exc.code}): {detail}") from exc
    except Exception as exc:
        raise RuntimeError(f"Could not reach Hugging Face Inference API: {exc}") from exc

    if isinstance(body, list) and body and "summary_text" in body[0]:
        return str(body[0]["summary_text"]).strip()
    if isinstance(body, dict) and "error" in body:
        raise RuntimeError(f"Hugging Face Inference API error: {body['error']}")
    raise RuntimeError(f"Unexpected response from Hugging Face Inference API: {body}")


def summarize_long_via_hf_api(
    text: str,
    model_name: str = "sshleifer/distilbart-cnn-12-6",
    max_words: int = 120,
    chunk_size: int = 250,
    two_stage: bool = False,
    api_token: Optional[str] = None,
) -> str:
    """Chunk long documents and summarize via Hugging Face Inference API."""
    chunks = split_into_chunks(text, max_words=chunk_size)
    if not chunks:
        return ""

    parts = [
        summarize_via_hf_api(chunk, model_name=model_name, max_words=max_words, api_token=api_token)
        for chunk in chunks
    ]
    combined = "\n\n".join(p for p in parts if p)

    if two_stage and len(parts) > 1 and len(combined.split()) > max_words:
        refined_chunks = split_into_chunks(combined, max_words=chunk_size)
        refined_parts = [
            summarize_via_hf_api(rc, model_name=model_name, max_words=max_words, api_token=api_token)
            for rc in refined_chunks
        ]
        return "\n\n".join(p for p in refined_parts if p)

    return combined
