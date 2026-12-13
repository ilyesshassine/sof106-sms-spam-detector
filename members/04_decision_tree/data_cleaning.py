"""Text cleaning and dataset loading utilities for SMS spam detection."""

from pathlib import Path
import html
import re

import pandas as pd


def clean_text(message: str) -> str:
    """Normalize raw SMS text by decoding HTML, lowercasing, and removing punctuation."""
    text = html.unescape(str(message)).lower()
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    return " ".join(text.split())


def load_data(csv_path: str | Path) -> tuple[pd.Series, pd.Series]:
    """Load deduplicated SMS messages and binary labels (ham=0, spam=1)."""
    data = pd.read_csv(csv_path).dropna(subset=["label", "message"])
    data = data.drop_duplicates(subset=["label", "message"])
    labels = data["label"].str.strip().str.lower().map({"ham": 0, "spam": 1})
    keep = labels.notna() & data["message"].map(clean_text).ne("")
    return data.loc[keep, "message"], labels.loc[keep].astype(int)
