import argparse
import json
from pathlib import Path
from typing import Optional

import torch
from torch.utils.data import DataLoader, Dataset

from summarization.evaluation import rouge_scores
from summarization.extractive import extractive_summary
from training.dataset_loader import (
    KAGGLE_DATASET_ID,
    load_cnn_dailymail_kaggle,
    load_local_csv,
)


class SummarizationDataset(Dataset):
    """PyTorch Dataset that tokenizes source articles and target summaries."""

    def __init__(
        self,
        sources: list[str],
        targets: list[str],
        tokenizer,
        model_name: str,
        max_source_len: int = 512,
        max_target_len: int = 128,
    ):
        self.sources = sources
        self.targets = targets
        self.tokenizer = tokenizer
        self.is_t5 = "t5" in model_name.lower()
        self.max_source_len = max_source_len
        self.max_target_len = max_target_len

    def __len__(self) -> int:
        return len(self.sources)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        src = f"summarize: {self.sources[idx]}" if self.is_t5 else self.sources[idx]
        tgt = self.targets[idx]

        model_inputs = self.tokenizer(
            src,
            max_length=self.max_source_len,
            padding="max_length",
            truncation=True,
            return_tensors="pt",
        )
        labels = self.tokenizer(
            text_target=tgt,
            max_length=self.max_target_len,
            padding="max_length",
            truncation=True,
            return_tensors="pt",
        )["input_ids"].squeeze(0)

        labels = labels.clone()
        labels[labels == self.tokenizer.pad_token_id] = -100

        return {
            "input_ids": model_inputs["input_ids"].squeeze(0),
            "attention_mask": model_inputs["attention_mask"].squeeze(0),
            "labels": labels,
        }


def evaluate_predictions(
    references: list[str],
    predictions: list[str],
) -> dict[str, dict[str, float]]:
    """Compute average ROUGE-1, ROUGE-2, and ROUGE-L scores across examples."""
    totals = {
        "rouge1": {"precision": 0.0, "recall": 0.0, "f1": 0.0},
        "rouge2": {"precision": 0.0, "recall": 0.0, "f1": 0.0},
        "rougeL": {"precision": 0.0, "recall": 0.0, "f1": 0.0},
    }
    count = 0
    for ref, pred in zip(references, predictions):
        if not ref.strip() or not pred.strip():
            continue
        scores = rouge_scores(ref, pred)
        for metric in totals:
            for key in ("precision", "recall", "f1"):
                totals[metric][key] += scores[metric][key]
        count += 1

    if count == 0:
        raise ValueError("No valid reference/prediction pairs to evaluate.")

    return {
        metric: {key: round(val / count, 4) for key, val in stats.items()}
        for metric, stats in totals.items()
    }


def fine_tune_seq2seq(
    train_sources: list[str],
    train_targets: list[str],
    model_name: str = "Falconsai/text_summarization",
    output_dir: str | Path = "models/summarizer-finetuned",
    epochs: int = 1,
    batch_size: int = 4,
    learning_rate: float = 5e-5,
    max_source_len: int = 512,
    max_target_len: int = 128,
) -> dict[str, float]:
    """Fine-tune a pretrained seq2seq summarization model and save it locally."""
    from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSeq2SeqLM.from_pretrained(model_name)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)

    dataset = SummarizationDataset(
        sources=train_sources,
        targets=train_targets,
        tokenizer=tokenizer,
        model_name=model_name,
        max_source_len=max_source_len,
        max_target_len=max_target_len,
    )
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True)
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)

    model.train()
    last_loss = 0.0
    for epoch in range(epochs):
        total_loss = 0.0
        for step, batch in enumerate(loader, start=1):
            optimizer.zero_grad()
            outputs = model(
                input_ids=batch["input_ids"].to(device),
                attention_mask=batch["attention_mask"].to(device),
                labels=batch["labels"].to(device),
            )
            loss = outputs.loss
            loss.backward()
            optimizer.step()
            total_loss += float(loss.item())
            if step % 25 == 0 or step == len(loader):
                print(
                    f"Epoch {epoch + 1}/{epochs} · Step {step}/{len(loader)} · "
                    f"Loss: {total_loss / step:.4f}"
                )
        last_loss = total_loss / max(len(loader), 1)

    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(out_path)
    tokenizer.save_pretrained(out_path)
    return {"final_train_loss": round(last_loss, 4)}


def run_pipeline(
    model_name: str = "Falconsai/text_summarization",
    output_dir: str = "models/summarizer-finetuned",
    max_train_samples: int = 500,
    max_eval_samples: int = 50,
    epochs: int = 1,
    batch_size: int = 4,
    learning_rate: float = 5e-5,
    eval_only: bool = False,
    csv_path: Optional[str] = None,
) -> dict:
    """Load dataset, optionally fine-tune, evaluate with ROUGE, and save metrics."""
    if csv_path:
        df = load_local_csv(csv_path)
        split_idx = max(1, int(len(df) * 0.8))
        train_df = df.iloc[:split_idx].head(max_train_samples)
        test_df = df.iloc[split_idx:].head(max_eval_samples)
        dataset_source = str(csv_path)
    else:
        train_df = load_cnn_dailymail_kaggle(split="train", max_samples=max_train_samples)
        test_df = load_cnn_dailymail_kaggle(split="test", max_samples=max_eval_samples)
        dataset_source = KAGGLE_DATASET_ID

    report: dict = {
        "dataset": dataset_source,
        "base_model": model_name,
        "train_samples": len(train_df),
        "eval_samples": len(test_df),
    }

    if not eval_only:
        train_stats = fine_tune_seq2seq(
            train_df["source_text"].tolist(),
            train_df["summary_text"].tolist(),
            model_name=model_name,
            output_dir=output_dir,
            epochs=epochs,
            batch_size=batch_size,
            learning_rate=learning_rate,
        )
        report["training"] = train_stats

    # Evaluate extractive baseline on the test split
    extractive_preds = [
        extractive_summary(text, ratio=25) for text in test_df["source_text"].tolist()
    ]
    report["extractive_rouge"] = evaluate_predictions(
        test_df["summary_text"].tolist(), extractive_preds
    )

    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    metrics_file = out_path / "training_metrics.json"
    metrics_file.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("Saved report to:", metrics_file)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Fine-tune and evaluate Project 02 summarization models on CNN/DailyMail."
    )
    parser.add_argument("--model-name", default="Falconsai/text_summarization")
    parser.add_argument("--output-dir", default="models/summarizer-finetuned")
    parser.add_argument("--max-train-samples", type=int, default=500)
    parser.add_argument("--max-eval-samples", type=int, default=50)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--lr", type=float, default=5e-5)
    parser.add_argument("--eval-only", action="store_true")
    parser.add_argument("--csv-path", default=None)
    args = parser.parse_args()

    run_pipeline(
        model_name=args.model_name,
        output_dir=args.output_dir,
        max_train_samples=args.max_train_samples,
        max_eval_samples=args.max_eval_samples,
        epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.lr,
        eval_only=args.eval_only,
        csv_path=args.csv_path,
    )


if __name__ == "__main__":
    main()
