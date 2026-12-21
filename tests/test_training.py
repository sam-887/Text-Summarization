import pandas as pd
import pytest

from training.dataset_loader import load_local_csv, prepare_dataframe
from training.train_summarizer import evaluate_predictions, run_pipeline


def test_prepare_dataframe_normalizes_cnn_dailymail_columns():
    raw = pd.DataFrame(
        {
            "id": ["1", "2", "3"],
            "article": ["First   article text.", "Second article.", "   "],
            "highlights": ["First summary.", None, "Third summary."],
        }
    )
    cleaned = prepare_dataframe(raw)
    assert list(cleaned.columns) == ["source_text", "summary_text"]
    assert len(cleaned) == 1
    assert cleaned.iloc[0]["source_text"] == "First article text."


def test_prepare_dataframe_rejects_missing_columns():
    bad = pd.DataFrame({"foo": ["a"], "bar": ["b"]})
    with pytest.raises(ValueError, match="Expected article/highlights"):
        prepare_dataframe(bad)


def test_evaluate_predictions_averages_rouge():
    refs = ["Machine learning finds patterns in data."]
    preds = ["Machine learning finds patterns in data."]
    scores = evaluate_predictions(refs, preds)
    assert scores["rouge1"]["f1"] == 1.0
    assert scores["rougeL"]["f1"] == 1.0


def test_run_pipeline_eval_only_with_local_csv(tmp_path):
    csv_file = tmp_path / "sample.csv"
    rows = []
    for i in range(6):
        rows.append(
            {
                "article": (
                    f"Document {i} discusses artificial intelligence and data science. "
                    "Automated summarization condenses long articles into key sentences. "
                    "Researchers evaluate summary quality using ROUGE metrics."
                ),
                "highlights": "Artificial intelligence summarization condenses articles and uses ROUGE.",
            }
        )
    pd.DataFrame(rows).to_csv(csv_file, index=False)

    out_dir = tmp_path / "out"
    report = run_pipeline(
        csv_path=str(csv_file),
        output_dir=str(out_dir),
        max_train_samples=4,
        max_eval_samples=2,
        eval_only=True,
    )
    assert report["eval_samples"] == 2
    assert "extractive_rouge" in report
    assert (out_dir / "training_metrics.json").exists()
