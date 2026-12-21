import re
from collections import Counter

STOPWORDS = set("""
a an the and or but if while of at by for with about against between into through
during before after above below to from up down in out on off over under again
further then once is am are was were be been being have has had do does did
this that these those it its as not no nor so than too very can will just
should now we they he she you i them their our your his her who which what when
where why how also such may might must could would
""".split())


def extractive_summary(text: str, ratio: int = 25) -> str:
    """A frequency-based extractive baseline; selects original sentences in order."""
    if not isinstance(text, str):
        raise TypeError("Input text must be a string.")
    if ratio < 1 or ratio > 100:
        raise ValueError("ratio must be between 1 and 100.")

    cleaned = text.strip()
    if not cleaned:
        return ""

    raw_sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+|\n+", cleaned) if s.strip()]
    sentences = [s for s in raw_sentences if len(s.split()) > 4]
    if not sentences:
        sentences = raw_sentences
    if len(sentences) <= 1:
        return " ".join(sentences)

    words = re.findall(r"\b[a-zA-Z']+\b", cleaned.lower())
    frequencies = Counter(w for w in words if w not in STOPWORDS and len(w) > 2)
    if not frequencies:
        count = max(1, round(len(sentences) * ratio / 100))
        return " ".join(sentences[:count])

    max_freq = max(frequencies.values())
    weights = {w: count / max_freq for w, count in frequencies.items()}
    scored = []
    for index, sentence in enumerate(sentences):
        tokens = re.findall(r"\b[a-zA-Z']+\b", sentence.lower())
        score = sum(weights.get(w, 0) for w in tokens) / max(len(tokens), 1)
        scored.append((score, index, sentence))

    count = max(1, round(len(sentences) * ratio / 100))
    chosen = sorted(scored, key=lambda item: (item[0], -item[1]), reverse=True)[:count]
    chosen.sort(key=lambda item: item[1])
    return " ".join(item[2] for item in chosen)
