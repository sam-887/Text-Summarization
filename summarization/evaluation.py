def rouge_scores(reference: str, candidate: str) -> dict[str, dict[str, float]]:
    """Compute ROUGE-1, ROUGE-2 and ROUGE-L against a human reference summary."""
    if not isinstance(reference, str) or not isinstance(candidate, str):
        raise TypeError("Both reference and candidate summaries must be strings.")
    if not reference.strip():
        raise ValueError("Reference summary cannot be empty.")
    if not candidate.strip():
        raise ValueError("Candidate summary cannot be empty.")

    from rouge_score import rouge_scorer

    scorer = rouge_scorer.RougeScorer(["rouge1", "rouge2", "rougeL"], use_stemmer=True)
    result = scorer.score(reference, candidate)
    return {
        name: {
            "precision": round(score.precision, 4),
            "recall": round(score.recall, 4),
            "f1": round(score.fmeasure, 4),
        }
        for name, score in result.items()
    }
