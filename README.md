# CardioPredict

CardioPredict trains **two separate heart-disease models on two different
datasets**, compares them on held-out test ROC-AUC, and automatically
promotes whichever generalizes better to the "main" app. Both models are
still available - the one that scored lower becomes the "secondary" app.

## The two models are answering different questions

| | Framingham model | UCI model |
|---|---|---|
| Question | Will this patient develop CHD in the next **10 years**? | Does this patient **currently** have heart disease? |
| Inputs | Risk factors only (age, cholesterol, blood pressure, smoking, diabetes...) | Diagnostic test results (chest pain type, ECG findings, exercise stress test, fluoroscopy vessel count...) |
| Dataset | Framingham Heart Study (~4,200 rows) | UCI Heart Disease / Cleveland (~300 rows) |
| Why it matters | This is a genuinely hard prediction problem - the future isn't fully determined by 14-16 risk factors | This is an easier problem - it's diagnosing a condition using tests that already reflect its presence |

**If the UCI model scores higher, that's expected** - it isn't "the better
model," it's answering an easier question. A higher score here reflects
task difficulty, not model quality. Both apps say this explicitly so
nobody mistakes one for a validation of the other.

## What it does

1. `main_framingham.py` downloads the Framingham dataset (via `kagglehub`),
   engineers 2 additional features (pulse pressure, mean arterial
   pressure), then runs a hyperparameter-searched XGBoost against a
   logistic regression baseline (scored on 5-fold CV ROC-AUC) and keeps
   whichever generalizes better.
2. `main_uci.py` fetches the UCI Heart Disease dataset (via `ucimlrepo`),
   one-hot encodes its true categorical fields (chest pain type, ECG
   result, ST slope, thalassemia result), and runs the same
   XGBoost-vs-logistic-regression comparison.
3. `select_best.py` compares both models' held-out test ROC-AUC and
   copies the winner's files to `models/main_*` (used by `app.py`) and
   the loser's to `models/secondary_*` (used by `app_secondary.py`).
4. `app.py` and `app_secondary.py` read whichever dataset/model landed in
   their role and render the matching UI automatically - you don't have
   to tell them which dataset won.

## A word on "100% accuracy"

Still a red flag, not a goal, on either dataset. Two patients with
identical values across all fields can have different real outcomes due
to factors neither model captures. A perfect score means leaked data, not
a breakthrough. Realistic expectations:
- Framingham: **~0.70-0.78 ROC-AUC** (matches published Framingham risk
  score literature)
- UCI: **~0.80-0.90 ROC-AUC** (matches published Cleveland dataset
  literature) - higher because the task is easier, as above

## Project structure

```
cardiopredict/
- main_framingham.py       (trains the Framingham risk model)
- main_uci.py               (trains the UCI diagnostic model)
- select_best.py            (compares both, promotes the winner to "main")
- app.py                    (Streamlit app - renders whichever dataset won)
- app_secondary.py          (Streamlit app - renders whichever dataset didn't)
- requirements.txt
- models/
  - framingham_model.pkl, framingham_metrics.json, ...
  - uci_model.pkl, uci_preprocessor.pkl, uci_metrics.json, ...
  - main_model.pkl, main_meta.json, ...        (winner, after select_best.py)
  - secondary_model.pkl, secondary_meta.json, ... (loser, after select_best.py)
- results/
  - framingham_confusion_matrix.png, framingham_feature_importance.png
  - uci_confusion_matrix.png, uci_feature_importance.png
- src/
  - data_framingham.py, data_uci.py
  - model.py            (shared XGBoost + logistic regression factories)
  - preprocess.py        (Framingham: median imputation; UCI: + one-hot encoding)
  - ui_framingham.py, ui_uci.py   (shared Streamlit UI, used by both apps)
```

## How to run locally

1. Clone the repository
```
git clone <your-repo-url>
cd cardiopredict
```

2. (Optional) create a virtual environment
```
python -m venv venv
venv\Scripts\activate      # Windows
source venv/bin/activate   # macOS/Linux
```

3. Install dependencies
```
pip install -r requirements.txt
```

4. Train both models, then pick the winner
```
python main_framingham.py
python main_uci.py
python select_best.py
```

5. Run the apps
```
streamlit run app.py
streamlit run app_secondary.py
```

Note: the hyperparameter search in each training script takes a few
minutes (40 search iterations x 5 folds each). `select_best.py` just
compares JSON files and copies a few small files - it's instant.

## Important note

This project is for educational purposes only. Neither model is a
medical diagnostic tool and neither should be used to make real clinical
decisions.

## Author

Machine learning project built for learning and portfolio purposes by Eiko919.
