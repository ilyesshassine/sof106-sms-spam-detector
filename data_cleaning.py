"""Text cleaning and dataset loading utilities for SMS spam detection."""

from pathlib import Path

import pandas as pd


def clean_text(message: str) -> str:
    """Lowercase SMS text and normalize whitespace."""
    return " ".join(str(message).lower().split())


def load_data(csv_path: str | Path) -> tuple[pd.Series, pd.Series]:
    """Load deduplicated SMS messages and binary labels (ham=0, spam=1)."""
    data = pd.read_csv(csv_path).dropna(subset=["label", "message"])
    data = data.drop_duplicates(subset=["label", "message"])
    labels = data["label"].str.strip().str.lower().map({"ham": 0, "spam": 1})
    keep = labels.notna()
    return data.loc[keep, "message"].map(clean_text), labels.loc[keep].astype(int)
