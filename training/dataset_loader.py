from pathlib import Path
from typing import Optional

import pandas as pd

from document_processing.text_preprocessing import clean_text

KAGGLE_DATASET_ID = "gowrishankarp/newspaper-text-summarization-cnn-dailymail"


def prepare_dataframe(
    df: pd.DataFrame,
    max_samples: Optional[int] = None,
) -> pd.DataFrame:
    """Normalize column names, drop empty rows, and clean source/summary text."""
    col_map = {}
    lower_cols = {c.lower(): c for c in df.columns}
    if "article" in lower_cols:
        col_map[lower_cols["article"]] = "source_text"
    elif "source_text" in lower_cols:
        col_map[lower_cols["source_text"]] = "source_text"

    if "highlights" in lower_cols:
        col_map[lower_cols["highlights"]] = "summary_text"
    elif "summary_text" in lower_cols:
        col_map[lower_cols["summary_text"]] = "summary_text"
    elif "summary" in lower_cols:
        col_map[lower_cols["summary"]] = "summary_text"

    renamed = df.rename(columns=col_map)
    if "source_text" not in renamed.columns or "summary_text" not in renamed.columns:
        raise ValueError(
            f"Expected article/highlights or source_text/summary_text columns, got: {list(df.columns)}"
        )

    cleaned = renamed[["source_text", "summary_text"]].dropna().copy()
    cleaned["source_text"] = cleaned["source_text"].astype(str).map(clean_text)
    cleaned["summary_text"] = cleaned["summary_text"].astype(str).map(clean_text)
    cleaned = cleaned[
        (cleaned["source_text"].str.len() > 0) & (cleaned["summary_text"].str.len() > 0)
    ].reset_index(drop=True)

    if max_samples is not None and max_samples > 0:
        cleaned = cleaned.head(max_samples).reset_index(drop=True)
    return cleaned


def load_local_csv(csv_path: str | Path, max_samples: Optional[int] = None) -> pd.DataFrame:
    """Load and clean a local summarization CSV file."""
    df = pd.read_csv(csv_path)
    return prepare_dataframe(df, max_samples=max_samples)


def load_cnn_dailymail_kaggle(
    split: str = "train",
    max_samples: Optional[int] = None,
    file_path: Optional[str] = None,
) -> pd.DataFrame:
    """Download/load CNN/DailyMail from Kaggle via kagglehub."""
    try:
        import kagglehub
    except ImportError as exc:
        raise ImportError(
            "kagglehub is required to download the Kaggle dataset. "
            "Install it with: pip install kagglehub[pandas-datasets]"
        ) from exc

    if file_path:
        from kagglehub import KaggleDatasetAdapter

        df = kagglehub.load_dataset(
            KaggleDatasetAdapter.PANDAS,
            KAGGLE_DATASET_ID,
            file_path,
        )
        return prepare_dataframe(df, max_samples=max_samples)

    dataset_dir = Path(kagglehub.dataset_download(KAGGLE_DATASET_ID))
    target_name = f"{split}.csv"
    matches = list(dataset_dir.rglob(target_name))
    if not matches:
        available = [p.name for p in dataset_dir.rglob("*.csv")]
        raise FileNotFoundError(
            f"Could not find '{target_name}' in {dataset_dir}. Available CSVs: {available}"
        )

    return load_local_csv(matches[0], max_samples=max_samples)
