from unittest.mock import patch

import pytest

from summarization.abstractive import abstractive_summary, summarize_long_document


def test_abstractive_summary_empty_and_validation():
    assert abstractive_summary("   ") == ""
    with pytest.raises(ValueError):
        abstractive_summary("Some text", max_words=5)


def test_summarize_long_document_chunks_and_two_stage():
    long_text = "\n\n".join(" ".join(["sentence"] * 30) + "." for _ in range(4))
    calls = []

    def fake_abstractive(chunk: str, max_words: int = 120, model_name: str = ""):
        calls.append(chunk)
        return " ".join(["summary"] * 10) + "."

    progress_events = []

    with patch("summarization.abstractive.has_local_transformers", return_value=True), \
         patch("summarization.abstractive.abstractive_summary", side_effect=fake_abstractive):
        result = summarize_long_document(
            long_text,
            max_words=30,
            chunk_size=40,
            two_stage=True,
            progress_callback=lambda step, total: progress_events.append((step, total)),
        )

    assert result
    # 4 chunks + 1 refinement pass = 5 calls
    assert len(calls) == 5
    assert progress_events[-1][0] == progress_events[-1][1]
