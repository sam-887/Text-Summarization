from functools import lru_cache
from pathlib import Path
from typing import Callable, Optional

from document_processing.text_preprocessing import split_into_chunks

DEFAULT_MODEL = "Falconsai/text_summarization"
LOCAL_FINETUNED_DIR = Path("models/summarizer-finetuned")

AVAILABLE_MODELS: dict[str, dict[str, str]] = {
    "Falconsai/text_summarization": {
        "label": "Falconsai T5-Small (Falconsai/text_summarization)",
        "size": "~242 MB",
        "license": "Apache-2.0",
        "notes": "Lightweight safetensors model; fastest on CPU and Streamlit Cloud.",
    },
    "sshleifer/distilbart-cnn-12-6": {
        "label": "DistilBART CNN (sshleifer/distilbart-cnn-12-6)",
        "size": "~1.2 GB",
        "license": "Apache-2.0",
        "notes": "Balanced speed and quality for news and general articles (needs >1.5 GB RAM).",
    },
    "facebook/bart-large-cnn": {
        "label": "BART Large CNN (facebook/bart-large-cnn)",
        "size": "~1.6 GB",
        "license": "MIT",
        "notes": "Higher quality on long-form news, slower on CPU (needs >2 GB RAM).",
    },
    "google/flan-t5-base": {
        "label": "Flan-T5 Base (google/flan-t5-base)",
        "size": "~990 MB",
        "license": "Apache-2.0",
        "notes": "General-purpose instruction-tuned seq2seq model (safetensors).",
    },
}


def has_local_transformers() -> bool:
    """Return True if torch and transformers are installed for local inference."""
    try:
        import torch  # noqa: F401
        import transformers  # noqa: F401
        return True
    except ImportError:
        return False


def get_available_models() -> dict[str, dict[str, str]]:
    """Return pretrained models plus any locally fine-tuned checkpoint if present."""
    models = dict(AVAILABLE_MODELS)
    if LOCAL_FINETUNED_DIR.exists() and (LOCAL_FINETUNED_DIR / "config.json").exists():
        local_key = str(LOCAL_FINETUNED_DIR)
        models = {
            local_key: {
                "label": "Local Fine-Tuned Model (models/summarizer-finetuned)",
                "size": "Local disk",
                "license": "Same as base model",
                "notes": "Fine-tuned checkpoint saved by training.train_summarizer.",
            },
            **models,
        }
    return models


@lru_cache(maxsize=1)
def _load_model(model_name: str):
    """Load and cache the pretrained tokenizer and seq2seq model."""
    import torch
    from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

    try:
        tokenizer = AutoTokenizer.from_pretrained(model_name)
        model = AutoModelForSeq2SeqLM.from_pretrained(model_name)
    except Exception as exc:
        raise RuntimeError(
            f"Could not load model '{model_name}'. Check your internet connection, "
            f"model name, and local Hugging Face cache. Details: {exc}"
        ) from exc

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = model.to(device)
    model.eval()
    return tokenizer, model, device


def abstractive_summary(
    text: str,
    max_words: int = 120,
    model_name: str = DEFAULT_MODEL,
) -> str:
    """Generate a paraphrased summary with a pretrained seq2seq Transformer model."""
    if not isinstance(text, str):
        raise TypeError("Input text must be a string.")
    cleaned = text.strip()
    if not cleaned:
        return ""
    if max_words < 10:
        raise ValueError("max_words must be at least 10.")

    import torch

    tokenizer, model, device = _load_model(model_name)

    max_input_tokens = getattr(tokenizer, "model_max_length", 1024)
    if not isinstance(max_input_tokens, int) or max_input_tokens > 4096:
        max_input_tokens = 1024

    prompt_text = f"summarize: {cleaned}" if "t5" in model_name.lower() else cleaned
    inputs = tokenizer(
        prompt_text,
        return_tensors="pt",
        truncation=True,
        max_length=max_input_tokens,
    ).to(device)

    max_new_tokens = max(40, min(300, int(max_words * 1.5)))
    min_new_tokens = min(25, max(10, int(max_words * 0.35)))

    with torch.no_grad():
        output_ids = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            min_new_tokens=min_new_tokens,
            num_beams=4,
            early_stopping=True,
            no_repeat_ngram_size=3,
        )

    return tokenizer.decode(output_ids[0], skip_special_tokens=True).strip()


def summarize_long_document(
    text: str,
    max_words: int = 120,
    chunk_size: int = 750,
    model_name: str = DEFAULT_MODEL,
    two_stage: bool = False,
    progress_callback: Optional[Callable[[int, int], None]] = None,
    api_token: Optional[str] = None,
) -> str:
    """Summarize a long document by chunking, with optional two-stage refinement."""
    if api_token or not has_local_transformers():
        from summarization.hf_inference import summarize_long_via_hf_api

        if progress_callback is not None:
            progress_callback(1, 2)
        result = summarize_long_via_hf_api(
            text,
            model_name=model_name,
            max_words=max_words,
            chunk_size=chunk_size,
            two_stage=two_stage,
            api_token=api_token,
        )
        if progress_callback is not None:
            progress_callback(2, 2)
        return result

    chunks = split_into_chunks(text, max_words=chunk_size)
    if not chunks:
        return ""

    total_steps = len(chunks) + (1 if two_stage and len(chunks) > 1 else 0)
    parts: list[str] = []
    for idx, chunk in enumerate(chunks, start=1):
        parts.append(abstractive_summary(chunk, max_words=max_words, model_name=model_name))
        if progress_callback is not None:
            progress_callback(idx, total_steps)

    combined = "\n\n".join(part for part in parts if part)
    if two_stage and len(parts) > 1 and len(combined.split()) > max_words:
        refined_chunks = split_into_chunks(combined, max_words=chunk_size)
        refined_parts = [
            abstractive_summary(rc, max_words=max_words, model_name=model_name)
            for rc in refined_chunks
        ]
        if progress_callback is not None:
            progress_callback(total_steps, total_steps)
        return "\n\n".join(p for p in refined_parts if p)

    return combined
