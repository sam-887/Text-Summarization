import math
import re


def clean_text(text: str) -> str:
    """Normalize whitespace and remove common extraction artifacts without deleting meaning."""
    if not isinstance(text, str):
        raise TypeError("Input text must be a string.")
    text = text.replace("\x00", " ").replace("\xa0", " ")
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r" *\n *", "\n", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def _split_long_sentence(sentence: str, max_words: int) -> list[str]:
    """Fallback word-level split for a single sentence exceeding max_words."""
    words = sentence.split()
    return [
        " ".join(words[i : i + max_words])
        for i in range(0, len(words), max_words)
    ]


def split_into_chunks(
    text: str,
    max_words: int = 850,
    overlap_words: int = 0,
) -> list[str]:
    """Split long text on paragraph/sentence boundaries where possible."""
    if max_words <= 0:
        raise ValueError("max_words must be a positive integer.")
    if overlap_words < 0 or overlap_words >= max_words:
        raise ValueError("overlap_words must be >= 0 and less than max_words.")

    cleaned = clean_text(text)
    if not cleaned:
        return []

    paragraphs = [p.strip() for p in re.split(r"\n\s*\n", cleaned) if p.strip()]
    units: list[str] = []
    for paragraph in paragraphs:
        words = paragraph.split()
        if len(words) <= max_words:
            units.append(paragraph)
        else:
            sentences = [
                s.strip()
                for s in re.split(r"(?<=[.!?])\s+", paragraph)
                if s.strip()
            ]
            for sentence in sentences:
                if len(sentence.split()) > max_words:
                    units.extend(_split_long_sentence(sentence, max_words))
                else:
                    units.append(sentence)

    chunks: list[str] = []
    current: list[str] = []
    count = 0

    for unit in units:
        n = len(unit.split())
        if current and count + n > max_words:
            chunk_text = " ".join(current)
            chunks.append(chunk_text)
            if overlap_words > 0:
                tail = chunk_text.split()[-overlap_words:]
                current = [" ".join(tail)]
                count = len(tail)
            else:
                current, count = [], 0

            # If overlap + unit still exceeds max_words, flush overlap so unit fits
            if current and count + n > max_words:
                current, count = [], 0

        current.append(unit)
        count += n

    if current:
        chunks.append(" ".join(current))
    return chunks


def text_stats(text: str) -> dict[str, int]:
    """Return basic word, character, sentence, and reading-time statistics."""
    cleaned = clean_text(text) if text else ""
    if not cleaned:
        return {"words": 0, "characters": 0, "sentences": 0, "reading_time_min": 0}
    words = len(cleaned.split())
    sentences = len([s for s in re.split(r"(?<=[.!?])\s+", cleaned) if s.strip()])
    reading_time_min = max(1, math.ceil(words / 200))
    return {
        "words": words,
        "characters": len(cleaned),
        "sentences": sentences,
        "reading_time_min": reading_time_min,
    }
