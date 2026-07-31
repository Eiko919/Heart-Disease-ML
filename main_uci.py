"""Trains the UCI Heart Disease (Cleveland) diagnostic model.

NOTE ON TASK DIFFERENCE: this predicts whether a patient CURRENTLY has
heart disease from diagnostic test results (ECG, exercise stress test,
fluoroscopy). This is a different, generally easier task than the
Framingham model's 10-year FUTURE risk prediction from risk factors
alone. If this model scores higher, that reflects task difficulty, not
necessarily a "better" model - see select_best.py and the README.

Run this, then main_framingham.py, then select_best.py.
"""
from sklearn.model_selection import (
    train_test_split,
    cross_val_score,
    RandomizedSearchCV,
    StratifiedKFold,
)
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    roc_auc_score,
    classification_report,
    confusion_matrix,
)

import joblib
import os
import json
import numpy as np
import matplotlib.pyplot as plt

from src.data_uci import load_data, NUMERIC_COLUMNS, BINARY_COLUMNS, CATEGORICAL_COLUMNS
from src.model import get_model, get_logistic_model
from src.preprocess import preprocess_mixed_data


X, y = load_data()

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y,
)

X_train, X_test, y_train, preprocessor = preprocess_mixed_data(
    X_train, X_test, y_train, NUMERIC_COLUMNS, BINARY_COLUMNS, CATEGORICAL_COLUMNS
)
feature_names = list(X_train.columns)

neg, pos = y_train.value_counts()[0], y_train.value_counts()[1]
scale_pos_weight = neg / pos
print(f"\n[UCI] scale_pos_weight (neg/pos): {scale_pos_weight:.3f}")

# UCI's Cleveland set is small (~300 rows) - use fewer folds so each
# fold still has enough positive cases to be meaningful.
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

print("\n[UCI] Searching XGBoost hyperparameters (ROC-AUC, 5-fold CV)...")
param_distributions = {
    "n_estimators": [100, 200, 300, 400],
    "max_depth": [2, 3, 4, 5],
    "learning_rate": [0.01, 0.03, 0.05, 0.08, 0.1],
    "subsample": [0.6, 0.7, 0.8, 0.9, 1.0],
    "colsample_bytree": [0.6, 0.7, 0.8, 0.9, 1.0],
    "min_child_weight": [1, 3, 5, 7],
    "reg_lambda": [0.5, 1.0, 2.0, 5.0],
}
xgb_search = RandomizedSearchCV(
    estimator=get_model(scale_pos_weight=scale_pos_weight),
    param_distributions=param_distributions,
    n_iter=40, scoring="roc_auc", cv=cv, random_state=42, n_jobs=-1,
)
xgb_search.fit(X_train, y_train)
xgb_best, xgb_cv_auc = xgb_search.best_estimator_, xgb_search.best_score_
print(f"[UCI] Best XGBoost CV ROC-AUC: {xgb_cv_auc:.4f}")
print("[UCI] Best params:", xgb_search.best_params_)

print("\n[UCI] Evaluating logistic regression baseline...")
logreg = get_logistic_model()
logreg_cv_scores = cross_val_score(logreg, X_train, y_train, cv=cv, scoring="roc_auc")
logreg_cv_auc = logreg_cv_scores.mean()
print(f"[UCI] Logistic regression CV ROC-AUC: {logreg_cv_auc:.4f} +/- {logreg_cv_scores.std():.4f}")

if xgb_cv_auc >= logreg_cv_auc:
    print(f"\n[UCI] Selected: tuned XGBoost (CV ROC-AUC {xgb_cv_auc:.4f} vs logistic {logreg_cv_auc:.4f})")
    model, model_type = xgb_best, "xgboost"
else:
    print(f"\n[UCI] Selected: logistic regression (CV ROC-AUC {logreg_cv_auc:.4f} vs XGBoost {xgb_cv_auc:.4f})")
    model, model_type = logreg, "logistic_regression"

model.fit(X_train, y_train)
preds = model.predict(X_test)
proba = model.predict_proba(X_test)[:, 1]

accuracy = accuracy_score(y_test, preds)
f1 = f1_score(y_test, preds)
roc_auc = roc_auc_score(y_test, proba)
cv_auc = max(xgb_cv_auc, logreg_cv_auc)

print(f"\n[UCI] Final model: {model_type}")
print(f"[UCI] Test Accuracy: {accuracy:.4f}")
print(f"[UCI] Test F1: {f1:.4f}")
print(f"[UCI] Test ROC-AUC: {roc_auc:.4f}")
print("[UCI] (This task - diagnosing CURRENT disease from test results - is")
print(" inherently easier than Framingham's future-risk prediction, so a higher")
print(" score here reflects task difficulty, not necessarily a better model.)")

print("\n[UCI] Report:")
print(classification_report(y_test, preds))
print("\n[UCI] Confusion Matrix:")
print(confusion_matrix(y_test, preds))

os.makedirs("models", exist_ok=True)
os.makedirs("results", exist_ok=True)

joblib.dump(model, "models/uci_model.pkl")
joblib.dump(preprocessor, "models/uci_preprocessor.pkl")

if model_type == "xgboost":
    raw_importances = model.feature_importances_
else:
    raw_importances = np.abs(model.named_steps["logreg"].coef_[0])
    raw_importances = raw_importances / raw_importances.sum()

importances = dict(zip(feature_names, raw_importances.tolist()))
with open("models/uci_feature_importances.json", "w") as f:
    json.dump(importances, f, indent=2)

with open("models/uci_model_type.json", "w") as f:
    json.dump({"model_type": model_type}, f, indent=2)

with open("models/uci_metrics.json", "w") as f:
    json.dump({
        "dataset": "uci",
        "task_description": "current heart disease diagnosis from diagnostic test results",
        "model_type": model_type,
        "cv_roc_auc": cv_auc,
        "test_accuracy": accuracy,
        "test_f1": f1,
        "test_roc_auc": roc_auc,
    }, f, indent=2)

sorted_importances = sorted(importances.items(), key=lambda kv: kv[1])
plt.figure(figsize=(8, 6))
plt.barh([k for k, _ in sorted_importances], [v for _, v in sorted_importances])
plt.xlabel("Importance")
plt.title(f"UCI Feature Importance ({model_type})")
plt.tight_layout()
plt.savefig("results/uci_feature_importance.png")
plt.close()

cm = confusion_matrix(y_test, preds)
plt.figure(figsize=(5, 4))
plt.imshow(cm, cmap="Blues")
plt.title("UCI Confusion Matrix")
plt.colorbar()
plt.xticks([0, 1], ["No disease", "Disease"])
plt.yticks([0, 1], ["No disease", "Disease"])
for i in range(2):
    for j in range(2):
        plt.text(j, i, str(cm[i, j]), ha="center", va="center")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.tight_layout()
plt.savefig("results/uci_confusion_matrix.png")
plt.close()

print("\n[UCI] Model saved to models/uci_model.pkl")
print("[UCI] Preprocessor saved to models/uci_preprocessor.pkl")
print("[UCI] Metrics saved to models/uci_metrics.json")
print("[UCI] Training complete.")
