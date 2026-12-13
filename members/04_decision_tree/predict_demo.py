"""Reusable inference helper for Member 5 (Evaluation) and Member 6 (Streamlit UI)."""

from __future__ import annotations

import sys
from pathlib import Path

import joblib

HERE = Path(__file__).resolve().parent
DEFAULT_MODEL = HERE / "results" / "decision_tree_pipeline.pkl"
LABELS = {0: "ham", 1: "spam"}


def load_decision_tree_model(model_path: str | Path = DEFAULT_MODEL):
    """Load the saved TF-IDF + Decision Tree pipeline with data_cleaning on sys.path."""
    if str(HERE) not in sys.path:
        sys.path.insert(0, str(HERE))
    return joblib.load(model_path)


def predict_sms(message: str, model=None) -> dict[str, object]:
    """Classify a single SMS message and return label plus spam probability."""
    if not message or not message.strip():
        raise ValueError("Input SMS message cannot be empty.")
    pipeline = model if model is not None else load_decision_tree_model()
    pred = int(pipeline.predict([message])[0])
    proba = pipeline.predict_proba([message])[0]
    return {
        "label": LABELS[pred],
        "spam_probability": round(float(proba[1]), 4),
        "ham_probability": round(float(proba[0]), 4),
    }


if __name__ == "__main__":
    loaded_model = load_decision_tree_model()
    for text in [
        "URGENT! You have won a 1000 cash prize. Call now to claim!",
        "Are we still meeting at the library after class?",
    ]:
        print(text, "->", predict_sms(text, loaded_model))
