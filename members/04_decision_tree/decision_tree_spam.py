"""Member 4: Decision Tree using Member 1's cleaned SMS dataset."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import joblib
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier, plot_tree, export_text
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, classification_report, confusion_matrix,
                             ConfusionMatrixDisplay)

HERE = Path(__file__).resolve().parent
DATA = HERE.parents[1] / "data" / "SMS_Spam_Cleaned.csv"
RESULTS = HERE / "results"
LABELS = ["ham", "spam"]


def train_model(x_train, y_train, criterion="gini", depth=None,
                alpha=0.0, weight=None):
    # TF-IDF converts Member 1's cleaned text into numerical features.
    model = Pipeline([
        ("tfidf", TfidfVectorizer()),
        ("dt", DecisionTreeClassifier(criterion=criterion, max_depth=depth,
                                      ccp_alpha=alpha, class_weight=weight,
                                      random_state=42)),
    ])
    model.fit(x_train, y_train)
    return model


def main():
    parser = argparse.ArgumentParser(description="Train the SMS decision tree")
    parser.add_argument("--max-depth", type=int, default=None)
    depth_limit = parser.parse_args().max_depth

    # 1. Load Member 1's cleaned dataset. No second cleaning step.
    data = pd.read_csv(DATA)
    messages = data["message"]
    labels = data["label"].map({"ham": 0, "spam": 1})
    x_train, x_test, y_train, y_test = train_test_split(
        messages, labels, test_size=0.2, random_state=42, stratify=labels)
    RESULTS.mkdir(exist_ok=True)

    # 2. Train the main model (Gini, unrestricted depth by default).
    start = perf_counter()
    model = train_model(x_train, y_train, depth=depth_limit)
    train_time = perf_counter() - start
    start = perf_counter()
    predictions = model.predict(x_test)
    test_time = perf_counter() - start
    tree = model.named_steps["dt"]
    features = model.named_steps["tfidf"].get_feature_names_out()

    # 3. Evaluate the main model and save it for prediction.
    accuracy = accuracy_score(y_test, predictions)
    report = classification_report(y_test, predictions, target_names=LABELS,
                                   digits=4, zero_division=0)
    summary = (f"Depth: {tree.get_depth()} | Leaves: {tree.get_n_leaves()}\n"
               f"Train: {len(y_train)} | Test: {len(y_test)}\n"
               f"Accuracy: {accuracy:.2%}\n{report}")
    print(summary)
    (RESULTS / "results.txt").write_text(summary, encoding="utf-8")
    joblib.dump(model, RESULTS / "decision_tree_pipeline.pkl")
    metrics = {"criterion": "gini", "max_depth": depth_limit,
               "tree_depth": int(tree.get_depth()), "n_leaves": int(tree.get_n_leaves()),
               "train_seconds": train_time, "inference_seconds": test_time,
               "accuracy": accuracy,
               "precision_spam": precision_score(y_test, predictions, zero_division=0),
               "recall_spam": recall_score(y_test, predictions, zero_division=0),
               "f1_spam": f1_score(y_test, predictions, zero_division=0),
               "confusion_matrix": confusion_matrix(y_test, predictions).tolist()}

    # 4. Compare depth limits. Test-set comparisons are exploratory only.
    depths = [2, 5, 10, 15, 20, 30, 40, 50, None]
    depth_results = []
    for depth in depths:
        candidate = train_model(x_train, y_train, depth=depth)
        train_pred = candidate.predict(x_train)
        test_pred = candidate.predict(x_test)
        depth_results.append({
            "Depth": str(depth) if depth is not None else "No limit",
            "Accuracy": accuracy_score(y_test, test_pred),
            "Train F1": f1_score(y_train, train_pred, zero_division=0),
            "Test F1": f1_score(y_test, test_pred, zero_division=0),
        })
    depth_table = pd.DataFrame(depth_results)
    depth_table[["Depth", "Accuracy"]].to_csv(RESULTS / "depth_accuracy.csv", index=False)
    print(depth_table[["Depth", "Accuracy"]].to_string(index=False))
    depth_table.plot(x="Depth", y=["Train F1", "Test F1"], marker="o",
                     ylabel="Spam F1-score", title="Depth vs. Spam F1")
    plt.tight_layout()
    plt.savefig(RESULTS / "depth_overfitting_curve.png", dpi=150)
    plt.close()

    # 5. Compare Gini, entropy, pruning and class weights.
    settings = [("gini", None, 0.0, None), ("gini", 10, 0.0, None),
                ("gini", 20, 0.0, None), ("entropy", None, 0.0, None),
                ("entropy", 10, 0.0, None), ("entropy", 20, 0.0, None),
                ("gini", None, 0.001, None), ("gini", None, 0.002, None),
                ("gini", None, 0.0, "balanced")]
    comparison = []
    for criterion, depth, alpha, weight in settings:
        candidate = train_model(x_train, y_train, criterion, depth, alpha, weight)
        pred = candidate.predict(x_test)
        comparison.append({"criterion": criterion, "max_depth": str(depth),
                           "ccp_alpha": alpha, "class_weight": weight or "none",
                           "accuracy": accuracy_score(y_test, pred),
                           "precision_spam": precision_score(y_test, pred, zero_division=0),
                           "recall_spam": recall_score(y_test, pred, zero_division=0),
                           "f1_spam": f1_score(y_test, pred, zero_division=0)})
    pd.DataFrame(comparison).to_csv(RESULTS / "hyperparameter_comparison.csv", index=False)
    metrics["all_configs"] = comparison
    (RESULTS / "metrics.json").write_text(json.dumps(metrics, indent=2))

    # 6. Save the diagrams and misclassified messages.
    ConfusionMatrixDisplay.from_predictions(y_test, predictions,
                                           display_labels=LABELS, cmap="Blues")
    plt.savefig(RESULTS / "confusion_matrix.png", dpi=150)
    plt.close()
    plt.figure(figsize=(20, 10))
    plot_tree(tree, feature_names=features, class_names=LABELS,
              max_depth=3, filled=True, rounded=True, fontsize=8)
    plt.tight_layout()
    plt.savefig(RESULTS / "decision_tree_structure.png", dpi=150)
    plt.close()
    (RESULTS / "decision_tree_rules.txt").write_text(
        export_text(tree, feature_names=list(features), max_depth=4), encoding="utf-8")
    errors = pd.DataFrame({"message": x_test, "true_label": y_test.map({0: "ham", 1: "spam"}),
                           "predicted_label": [LABELS[p] for p in predictions]})
    errors = errors[errors["true_label"] != errors["predicted_label"]].copy()
    errors["error_type"] = errors["predicted_label"].map(
        {"spam": "False Positive", "ham": "False Negative"})
    errors.to_csv(RESULTS / "error_analysis.csv", index_label="dataset_row_index")


if __name__ == "__main__":
    main()
