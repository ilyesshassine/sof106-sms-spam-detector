# SOF106 - SMS Spam Detector

Principles of AI group project. The root Streamlit app and its existing models remain unchanged.

## Group work

Download [SOF106_Group_Work.zip](SOF106_Group_Work.zip) and extract it for the organised source code, shared cleaned CSV, and decision-tree evaluation results:

- `data/`: cleaned SMS dataset
- `members/01_data_preparation/`: Member 1
- `members/02_naive_bayes/`: Member 2
- `members/03_knn/`: Member 3
- `members/04_decision_tree/`: Member 4 (training, cleaning, prediction demo, metrics, plots)
- `App.py` and `best_model.pkl` in the extracted bundle: original Member 6 submission. The repository root has the newer selectable-classifier app.

Member 5's evaluation submission was not present in the local folder.

## Run the existing app

```sh
python -m pip install -r requirements.txt
python -m streamlit run App.py
```

See the README in the extracted group-work folder for training instructions. Member 4's saved experiment achieved 97.29% accuracy; configuration selection used the test set, so this is an exploratory comparison.

Dataset: [UCI SMS Spam Collection](https://archive.ics.uci.edu/dataset/228/sms+spam+collection).
