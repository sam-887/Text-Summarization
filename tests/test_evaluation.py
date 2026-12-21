import pytest

from summarization.evaluation import rouge_scores


def test_rouge_scores_exact_match():
    text = "Automated summarization condenses long documents into concise overviews."
    scores = rouge_scores(text, text)
    assert set(scores.keys()) == {"rouge1", "rouge2", "rougeL"}
    for metric in scores.values():
        assert metric["precision"] == 1.0
        assert metric["recall"] == 1.0
        assert metric["f1"] == 1.0


def test_rouge_scores_partial_overlap():
    ref = "The cat sat on the mat in the sunny room."
    cand = "The cat sat on a mat."
    scores = rouge_scores(ref, cand)
    assert 0.0 < scores["rouge1"]["f1"] < 1.0
    assert 0.0 < scores["rougeL"]["f1"] < 1.0


def test_rouge_scores_rejects_empty_inputs():
    with pytest.raises(ValueError):
        rouge_scores("", "candidate")
    with pytest.raises(ValueError):
        rouge_scores("reference", "   ")
