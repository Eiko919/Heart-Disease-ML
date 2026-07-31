import pandas as pd
from ucimlrepo import fetch_ucirepo

# UCI ML Repository ID for the Heart Disease (Cleveland) dataset.
DATASET_ID = 45

# Numeric measurements
NUMERIC_COLUMNS = ["age", "trestbps", "chol", "thalach", "oldpeak", "ca"]
# Already binary (0/1), no encoding needed
BINARY_COLUMNS = ["sex", "fbs", "exang"]
# True categorical codes (no natural ordering) - one-hot encoded in preprocessing
CATEGORICAL_COLUMNS = ["cp", "restecg", "slope", "thal"]

FEATURE_COLUMNS = NUMERIC_COLUMNS + BINARY_COLUMNS + CATEGORICAL_COLUMNS
TARGET_COLUMN = "target"


def load_data():
    """Fetch the UCI Heart Disease (Cleveland) dataset and return (X, y).

    IMPORTANT: this is a genuinely different task from the Framingham
    model. Framingham predicts FUTURE 10-year CHD risk from risk factors
    alone (age, cholesterol, blood pressure). This dataset diagnoses
    CURRENT heart disease using diagnostic test results collected at the
    same time as the diagnosis - chest pain type, ECG findings, exercise
    stress test results, and fluoroscopy vessel counts. That makes this
    the easier of the two problems: diagnosing a condition from tests
    that already show its effects is not the same task as forecasting
    whether a condition will develop years from now. If this model
    scores meaningfully higher than the Framingham model, that
    difference reflects the two tasks' different difficulty - not that
    this model or dataset is simply "better."
    """
    dataset = fetch_ucirepo(id=DATASET_ID)

    X = dataset.data.features.copy()
    y_raw = dataset.data.targets.copy()

    X = X[FEATURE_COLUMNS]

    # The raw target ("num") is disease severity 0-4; binarize to
    # 0 = no disease, 1 = disease present (any severity). This matches
    # how virtually all published work on this dataset treats it.
    target_col = y_raw.columns[0]
    y = (y_raw[target_col] > 0).astype(int)
    y.name = TARGET_COLUMN

    print("\nFinal UCI dataset shape:", X.shape, y.shape)
    print("Class balance:\n", y.value_counts(normalize=True))

    return X, y
