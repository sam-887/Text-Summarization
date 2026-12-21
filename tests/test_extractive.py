import pytest

from summarization.extractive import extractive_summary


SAMPLE_TEXT = (
    "Machine learning enables computers to learn patterns from large datasets. "
    "Supervised learning uses labeled examples to train predictive models accurately. "
    "Unsupervised learning discovers hidden structures in unlabeled data automatically. "
    "Deep neural networks have achieved strong results in vision and language tasks. "
    "Evaluating models on held-out test data prevents overfitting and measures generalization. "
    "Clear documentation and reproducible experiments are essential in data science."
)


def test_extractive_summary_preserves_original_sentence_order():
    summary = extractive_summary(SAMPLE_TEXT, ratio=35)
    assert summary
    sentences = [s.strip() for s in summary.split(".") if s.strip()]
    positions = [SAMPLE_TEXT.index(s) for s in sentences]
    assert positions == sorted(positions)


def test_extractive_summary_empty_and_short():
    assert extractive_summary("   ") == ""
    assert extractive_summary("Single short sentence here.") == "Single short sentence here."


def test_extractive_summary_stopwords_only():
    text = "The and or but if. This that these those it. When where why how."
    result = extractive_summary(text, ratio=35)
    assert result == "The and or but if."


def test_extractive_summary_validation():
    with pytest.raises(ValueError):
        extractive_summary(SAMPLE_TEXT, ratio=0)
    with pytest.raises(ValueError):
        extractive_summary(SAMPLE_TEXT, ratio=101)
    with pytest.raises(TypeError):
        extractive_summary(None, ratio=25)  # type: ignore[arg-type]
