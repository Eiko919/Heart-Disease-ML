from xgboost import XGBClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


def get_model(scale_pos_weight=1.0):
    """Return an XGBoost classifier (used as the base estimator for
    hyperparameter search in main.py).

    scale_pos_weight should be set to (negatives / positives) in the
    training set when the classes are imbalanced (CHD-positive cases are
    a minority in Framingham, typically ~15%).
    """
    return XGBClassifier(
        n_estimators=300,
        max_depth=4,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        min_child_weight=3,
        reg_lambda=1.0,
        scale_pos_weight=scale_pos_weight,
        eval_metric="logloss",
        random_state=42,
    )


def get_logistic_model():
    """Return a logistic regression baseline.

    Framingham-style risk factors have a fairly linear, additive
    relationship with CHD risk (the original Framingham Risk Score is
    itself a logistic regression), so this is a genuine competitor to
    XGBoost on this dataset, not just a sanity check. class_weight=
    "balanced" handles the class imbalance the same way scale_pos_weight
    does for XGBoost. StandardScaler is included because, unlike trees,
    logistic regression is sensitive to feature scale.
    """
    return Pipeline([
        ("scaler", StandardScaler()),
        ("logreg", LogisticRegression(
            class_weight="balanced",
            max_iter=2000,
            random_state=42,
        )),
    ])
