import pytest

from document_processing.text_preprocessing import clean_text, split_into_chunks, text_stats


def test_clean_text_normalizes_whitespace_and_artifacts():
    raw = "Hello\x00world\xa0here.\r\n\r\n\r\nSecond\t\tline.   "
    assert clean_text(raw) == "Hello world here.\n\nSecond line."


def test_clean_text_rejects_non_string():
    with pytest.raises(TypeError):
        clean_text(123)  # type: ignore[arg-type]


def test_split_into_chunks_empty_returns_empty():
    assert split_into_chunks("   \n\n  ") == []


def test_split_into_chunks_respects_max_words_for_paragraphs():
    p1 = " ".join(["alpha"] * 60)
    p2 = " ".join(["beta"] * 60)
    p3 = " ".join(["gamma"] * 60)
    text = f"{p1}\n\n{p2}\n\n{p3}"
    chunks = split_into_chunks(text, max_words=100)
    assert len(chunks) == 3
    assert all(len(c.split()) <= 100 for c in chunks)


def test_split_into_chunks_splits_long_sentence_by_words():
    long_sentence = " ".join(f"word{i}" for i in range(120))
    chunks = split_into_chunks(long_sentence, max_words=50)
    assert len(chunks) == 3
    assert [len(c.split()) for c in chunks] == [50, 50, 20]


def test_split_into_chunks_with_overlap():
    text = "One two three four five. Six seven eight nine ten. Eleven twelve thirteen."
    chunks = split_into_chunks(text, max_words=8, overlap_words=2)
    assert len(chunks) >= 2
    # Second chunk should start with the last 2 words of the first chunk
    first_tail = chunks[0].split()[-2:]
    assert chunks[1].split()[:2] == first_tail


def test_split_into_chunks_validates_params():
    with pytest.raises(ValueError):
        split_into_chunks("hello world", max_words=0)
    with pytest.raises(ValueError):
        split_into_chunks("hello world", max_words=10, overlap_words=10)


def test_text_stats():
    stats = text_stats("First sentence here. Second sentence here.")
    assert stats["words"] == 6
    assert stats["sentences"] == 2
    assert stats["reading_time_min"] == 1
