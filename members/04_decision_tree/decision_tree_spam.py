"""Train, tune, evaluate, and export the Member 4 Decision Tree SMS spam detector."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier, export_text, plot_tree

from data_cleaning import clean_text, load_data

HERE = Path(__file__).resolve().parent
CLASSES = ["ham", "spam"]
DEFAULT_CSV = HERE.parents[1] / "data" / "SMS_Spam_Cleaned.csv"


def build_pipeline(
    criterion: str = "gini",
    max_depth: int | None = None,
    ccp_alpha: float = 0.0,
    class_weight: str | None = None,
) -> Pipeline:
    """Create a TF-IDF + DecisionTreeClassifier scikit-learn pipeline."""
    vectorizer = TfidfVectorizer(stop_words="english", preprocessor=clean_text)
    tree = DecisionTreeClassifier(
        criterion=criterion,
        max_depth=max_depth,
        ccp_alpha=ccp_alpha,
        class_weight=class_weight,
        random_state=42,
    )
    return Pipeline([("tfidf", vectorizer), ("dt", tree)])


def evaluate_config(
    x_train: pd.Series,
    x_test: pd.Series,
    y_train: pd.Series,
    y_test: pd.Series,
    criterion: str,
    max_depth: int | None,
    ccp_alpha: float = 0.0,
    class_weight: str | None = None,
) -> tuple[dict, Pipeline, pd.Series]:
    """Fit one Decision Tree configuration and return its test metrics and predictions."""
    pipeline = build_pipeline(
        criterion=criterion,
        max_depth=max_depth,
        ccp_alpha=ccp_alpha,
        class_weight=class_weight,
    )

    t0 = time.perf_counter()
    pipeline.fit(x_train, y_train)
    train_seconds = time.perf_counter() - t0

    t1 = time.perf_counter()
    predictions = pipeline.predict(x_test)
    inference_seconds = time.perf_counter() - t1

    tree = pipeline.named_steps["dt"]
    metrics = {
        "criterion": criterion,
        "max_depth": "None" if max_depth is None else max_depth,
        "ccp_alpha": ccp_alpha,
        "class_weight": class_weight or "none",
        "tree_depth": int(tree.get_depth()),
        "n_leaves": int(tree.get_n_leaves()),
        "train_seconds": round(train_seconds, 4),
        "inference_seconds": round(inference_seconds, 6),
        "accuracy": round(float(accuracy_score(y_test, predictions)), 4),
        "precision_spam": round(float(precision_score(y_test, predictions, zero_division=0)), 4),
        "recall_spam": round(float(recall_score(y_test, predictions, zero_division=0)), 4),
        "f1_spam": round(float(f1_score(y_test, predictions, zero_division=0)), 4),
        "f1_weighted": round(float(f1_score(y_test, predictions, average="weighted", zero_division=0)), 4),
    }
    return metrics, pipeline, pd.Series(predictions, index=x_test.index)


def save_depth_curve(
    x_train: pd.Series,
    x_test: pd.Series,
    y_train: pd.Series,
    y_test: pd.Series,
    output_dir: Path,
) -> None:
    """Plot Train vs Test Spam F1 across tree depths to illustrate overfitting control."""
    depths = [2, 5, 10, 15, 20, 30, 40, 50, None]
    labels = ["2", "5", "10", "15", "20", "30", "40", "50", "None"]
    train_f1s, test_f1s = [], []

    for depth in depths:
        pipeline = build_pipeline(criterion="gini", max_depth=depth)
        pipeline.fit(x_train, y_train)
        train_f1s.append(f1_score(y_train, pipeline.predict(x_train), zero_division=0))
        test_f1s.append(f1_score(y_test, pipeline.predict(x_test), zero_division=0))

    plt.figure(figsize=(8, 4.5))
    plt.plot(labels, train_f1s, marker="o", label="Train Spam F1")
    plt.plot(labels, test_f1s, marker="s", label="Test Spam F1")
    plt.xlabel("max_depth")
    plt.ylabel("Spam F1-Score")
    plt.title("Decision Tree Depth vs. Spam F1 (Train vs. Test)")
    plt.ylim(0.0, 1.05)
    plt.grid(alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_dir / "depth_overfitting_curve.png", dpi=150)
    plt.close()


def save_error_analysis(
    x_test: pd.Series,
    y_test: pd.Series,
    predictions: pd.Series,
    output_path: Path,
) -> None:
    """Export all misclassified test messages (FP and FN) for report error analysis."""
    errors = pd.DataFrame(
        {
            "true_label": y_test.map({0: "ham", 1: "spam"}),
            "predicted_label": predictions.map({0: "ham", 1: "spam"}),
            "message": x_test,
        }
    )
    errors = errors[errors["true_label"] != errors["predicted_label"]].copy()
    errors["error_type"] = errors["predicted_label"].map(
        {"spam": "False Positive (ham -> spam)", "ham": "False Negative (spam -> ham)"}
    )
    errors.to_csv(output_path, index_label="dataset_row_index")


def save_outputs(
    best_pipeline: Pipeline,
    best_metrics: dict,
    best_preds: pd.Series,
    all_configs: list[dict],
    x_train: pd.Series,
    x_test: pd.Series,
    y_train: pd.Series,
    y_test: pd.Series,
    output_dir: Path,
) -> None:
    """Write model artifacts, metrics, tree rules, plots, and error analysis."""
    output_dir.mkdir(parents=True, exist_ok=True)
    vectorizer = best_pipeline.named_steps["tfidf"]
    tree = best_pipeline.named_steps["dt"]

    joblib.dump(best_pipeline, output_dir / "decision_tree_pipeline.pkl")
    pd.DataFrame(all_configs).to_csv(output_dir / "hyperparameter_comparison.csv", index=False)

    report_text = classification_report(
        y_test, best_preds, target_names=CLASSES, digits=4, zero_division=0
    )
    summary = (
        f"Selected config: criterion={best_metrics['criterion']}, "
        f"max_depth={best_metrics['max_depth']}, "
        f"ccp_alpha={best_metrics['ccp_alpha']}, "
        f"class_weight={best_metrics['class_weight']}\n"
        f"Tree depth: {best_metrics['tree_depth']} | Leaves: {best_metrics['n_leaves']}\n"
        f"Training messages: {len(y_train)} | Test messages: {len(y_test)}\n"
        f"Train time: {best_metrics['train_seconds']}s | "
        f"Inference time: {best_metrics['inference_seconds']}s\n"
        f"Accuracy: {best_metrics['accuracy']:.2%}\n\n"
        f"{report_text}"
    )
    (output_dir / "results.txt").write_text(summary, encoding="utf-8")

    payload = {
        **best_metrics,
        "confusion_matrix": confusion_matrix(y_test, best_preds).tolist(),
        "all_configs": all_configs,
    }
    (output_dir / "metrics.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")

    rules = export_text(tree, feature_names=list(vectorizer.get_feature_names_out()), max_depth=4)
    (output_dir / "decision_tree_rules.txt").write_text(rules, encoding="utf-8")

    plt.figure(figsize=(20, 10))
    plot_tree(
        tree,
        max_depth=3,
        feature_names=vectorizer.get_feature_names_out(),
        class_names=CLASSES,
        filled=True,
        rounded=True,
        fontsize=8,
    )
    plt.tight_layout()
    plt.savefig(output_dir / "decision_tree_structure.png", dpi=150)
    plt.close()

    ConfusionMatrixDisplay.from_predictions(
        y_test, best_preds, display_labels=CLASSES, cmap="Blues"
    )
    plt.tight_layout()
    plt.savefig(output_dir / "confusion_matrix.png", dpi=150)
    plt.close()

    save_depth_curve(x_train, x_test, y_train, y_test, output_dir)
    save_error_analysis(x_test, y_test, best_preds, output_dir / "error_analysis.csv")


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments for reproducible or single-depth runs."""
    parser = argparse.ArgumentParser(description="Train and evaluate Decision Tree SMS spam detector.")
    parser.add_argument("--csv", type=Path, default=DEFAULT_CSV, help="Path to cleaned SMS spam CSV.")
    parser.add_argument(
        "--max-depth",
        type=int,
        default=None,
        help="Optional single max_depth override; omit to run full hyperparameter grid.",
    )
    return parser.parse_args()


def main() -> None:
    """Run training, comparison experiments, and artifact export."""
    args = parse_args()
    messages, labels = load_data(args.csv)
    x_train, x_test, y_train, y_test = train_test_split(
        messages, labels, test_size=0.2, random_state=42, stratify=labels
    )

    if args.max_depth is not None:
        configs = [("gini", args.max_depth, 0.0, None)]
    else:
        configs = [
            ("gini", None, 0.0, None),
            ("gini", 10, 0.0, None),
            ("gini", 20, 0.0, None),
            ("entropy", None, 0.0, None),
            ("entropy", 10, 0.0, None),
            ("entropy", 20, 0.0, None),
            ("gini", None, 0.001, None),
            ("gini", None, 0.002, None),
            ("gini", None, 0.0, "balanced"),
        ]

    all_metrics = []
    best_tuple = None
    for criterion, depth, alpha, weight in configs:
        metrics, pipeline, preds = evaluate_config(
            x_train, x_test, y_train, y_test,
            criterion=criterion,
            max_depth=depth,
            ccp_alpha=alpha,
            class_weight=weight,
        )
        all_metrics.append(metrics)
        if best_tuple is None or metrics["f1_spam"] > best_tuple[0]["f1_spam"]:
            best_tuple = (metrics, pipeline, preds)

    best_metrics, best_pipeline, best_preds = best_tuple
    output_dir = HERE / "results"
    save_outputs(
        best_pipeline=best_pipeline,
        best_metrics=best_metrics,
        best_preds=best_preds,
        all_configs=all_metrics,
        x_train=x_train,
        x_test=x_test,
        y_train=y_train,
        y_test=y_test,
        output_dir=output_dir,
    )

    print((output_dir / "results.txt").read_text(encoding="utf-8"))
    for sample in ["WINNER! Claim your free prize now!", "Hey, meeting at 5pm?"]:
        pred_idx = int(best_pipeline.predict([sample])[0])
        print(f"{CLASSES[pred_idx]}: {sample}")


if __name__ == "__main__":
    main()
