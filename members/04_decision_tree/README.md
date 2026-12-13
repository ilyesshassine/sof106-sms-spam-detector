# Member 4 — Decision Tree SMS Spam Detector

Self-contained module for **SOF106 Final Assessment** (Member 4).

## Folder Structure

- `data_cleaning.py` — Text normalization (`clean_text`) and deduplicated CSV loader (`load_data`).
- `decision_tree_spam.py` — Trains, tunes, evaluates, and exports the Decision Tree pipeline and all artifacts.
- `predict_demo.py` — Importable inference helper (`load_decision_tree_model`, `predict_sms`) for Member 5 & Member 6.
- `requirements.txt` — Exact tested package versions (`python 3.11`, `scikit-learn==1.9.1`).
- `../../data/SMS_Spam_Cleaned.csv` — Cleaned SMS dataset (`4,133` train / `1,034` test after deduplication, stratified 80/20 split, `random_state=42`).
- `results/` — Generated model, metrics, plots, rules, and error log:
  - `decision_tree_pipeline.pkl` — Best `TfidfVectorizer` + `DecisionTreeClassifier` pipeline (`gini`, `max_depth=None`).
  - `results.txt` / `metrics.json` — Summary classification report and confusion matrix (`[[892, 11], [17, 114]]`).
  - `hyperparameter_comparison.csv` — All 9 tested configurations (`gini`/`entropy`, `max_depth`, `ccp_alpha`, `class_weight`).
  - `decision_tree_rules.txt` — Text rules for the top 4 tree levels.
  - `decision_tree_structure.png` — Visual tree diagram (top 3 levels).
  - `confusion_matrix.png` — Test set confusion matrix plot.
  - `depth_overfitting_curve.png` — Train vs. Test Spam F1 across `max_depth` values.
  - `error_analysis.csv` — All 28 misclassified test messages (11 False Positives, 17 False Negatives).

## Run Full Pipeline

```powershell
cd members/04_decision_tree
python -m pip install -r requirements.txt
python decision_tree_spam.py
```

Optional single-depth run:

```powershell
python decision_tree_spam.py --max-depth 10
```

## Integration Guide (For Member 5 & Member 6)

Because `TfidfVectorizer` references `data_cleaning.clean_text`, keep `data_cleaning.py` accessible when loading the `.pkl` file. Using `predict_demo.py` handles `sys.path` automatically:

```python
from predict_demo import load_decision_tree_model, predict_sms

model = load_decision_tree_model()
result = predict_sms("URGENT! Claim your free prize now!", model)
# {'label': 'spam', 'spam_probability': ..., 'ham_probability': ...}
```

Note: the experiment selects configurations using the test set, so these scores are exploratory, not an independent final estimate.

## Verified Experiment Summary (For Report & Slides — Write in Your Own Words)

- **Dataset split**: `4,133` train / `1,034` test (`903` ham, `131` spam in test set), `random_state=42`.
- **Best config**: `criterion="gini"`, `max_depth=None` (`58` depth, `123` leaves) -> **Accuracy `97.29%`**, **Spam Precision `0.9120`**, **Spam Recall `0.8702`**, **Spam F1 `0.8906`**, Train `0.3374s`, Inference `0.0225s`.
- **Pruning trade-off**: `ccp_alpha=0.001` shrinks tree to `21` depth / `28` leaves with `96.52%` accuracy (`0.8571` Spam F1). `class_weight="balanced"` drops precision to `0.7910` (`94.87%` accuracy).
- **Error insights (`results/error_analysis.csv`)**:
  - False positives occur when normal messages contain top-split tokens like `"txt"`, `"mobile"`, or `"urgent"` (e.g., *"I liked the new mobile"*, *"On the road so cant txt"*).
  - False negatives occur when spam uses unseen phone numbers or stripped currency symbols (`£`) not seen in top TF-IDF splits.

## Remaining Checklist Before Submission (15 Dec Docs / 17 Dec Moodle)

1. Confirm with Member 2 & Member 3 that all models use the same `80/20` `random_state=42` split.
2. Test `predict_demo.py` inside Member 6's Streamlit app.
3. Write Member 4 report section (Principles, Pipeline + Tuning Comparison, Confusion Matrix + Error Analysis) and 2 PPT slides in your own words (Turnitin compliance).
4. Add your Student ID + Name to cover page and sign Own Work Declaration.
