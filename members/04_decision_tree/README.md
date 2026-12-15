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

