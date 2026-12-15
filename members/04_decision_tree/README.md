# Member 4 - Decision Tree SMS Spam Detector

## Data and model

Member 1 prepares and cleans the dataset at `data/SMS_Spam_Cleaned.csv`.
Member 4 loads that CSV directly, without repeating data cleaning. Labels
are encoded as ham=0 and spam=1. TF-IDF converts the text to numerical
features inside the model pipeline and is fitted only on training data.

- Dataset: 5,169 messages (4,516 ham, 653 spam).
- Stratified 80/20 split: 4,135 train / 1,034 test, random_state=42.
- Default decision tree: Gini, no maximum depth, random_state=42.

## Run

From the repository root:

```powershell
python -m pip install -r members/04_decision_tree/requirements.txt
python members/04_decision_tree/decision_tree_spam.py
python members/04_decision_tree/predict_demo.py
```

To try a specific depth:

```powershell
python members/04_decision_tree/decision_tree_spam.py --max-depth 10
```

The script saves the model and its evaluation results to `results/`.
The default configuration is fixed before comparing test scores: comparisons
on the test set are exploratory, not independent model-selection results.

## Verified default model results

| Metric | Result |
|---|---:|
| Accuracy | 96.71% |
| Spam precision | 90.76% |
| Spam recall | 82.44% |
| Spam F1-score | 86.40% |
| Tree depth | 53 |
| Leaves | 103 |

Confusion matrix (rows = actual, columns = predicted):

| | Ham | Spam |
|---|---:|---:|
| Ham | 892 | 11 |
| Spam | 23 | 108 |

The exploratory depth comparison achieved 97.00% at depth 30, but that
setting was not selected using an independent validation set.

## Files

- `decision_tree_spam.py` - training, depth and hyperparameter comparisons, evaluation.
- `predict_demo.py` - loads the saved model and predicts a new SMS.
- `results/depth_accuracy.csv` - depth versus accuracy table (opens in Excel).
- `results/hyperparameter_comparison.csv` - nine exploratory configurations.
- `results/confusion_matrix.png`, `decision_tree_structure.png`, `depth_overfitting_curve.png` - report visuals.
- `results/results.txt`, `metrics.json`, `error_analysis.csv`, `decision_tree_rules.txt` - evaluation artifacts.
- `results/decision_tree_pipeline.pkl` - trained TF-IDF and Decision Tree model, with no custom cleaning dependency.

The repository root's existing deployed app and models were not changed.

## Deployed model (reported in the final report)

The root application uses the Entropy Decision Tree with maximum depth 20.
Its verified accuracy is 96.81%, spam precision 92.98%, spam recall 80.92%,
and spam F1-score 86.53%. Its confusion matrix is [[895, 8], [25, 106]].

- `results/deployed_confusion_matrix.png` is the deployed model's confusion matrix.
- The depth curve and other training outputs above are from the separate Gini experiment.

