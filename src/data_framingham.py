import os
import pandas as pd
import kagglehub

# NOTE: This project uses the Framingham Heart Study dataset, NOT the UCI
# Heart Disease dataset. Earlier versions of this repo renamed Framingham's
# columns to UCI-style names (sex, trestbps, chol, thalach), which was
# misleading since the README described it as UCI data. We now keep the
# original Framingham column names so the code, README, and actual data
# source all agree.

DATASET_SLUG = "dileep070/heart-disease-prediction-using-logistic-regression"
CSV_NAME = "framingham.csv"

# All Framingham feature columns except `education`, which is a coarse,
# non-clinical categorical field with weak/unclear predictive value and is
# dropped to keep the feature set focused on clinical risk factors.
FEATURE_COLUMNS = [
    "male",            # 1 = male, 0 = female
    "age",
    "currentSmoker",
    "cigsPerDay",
    "BPMeds",
    "prevalentStroke",
    "prevalentHyp",
    "diabetes",
    "totChol",
    "sysBP",
    "diaBP",
    "BMI",
    "heartRate",
    "glucose",
    "pulsePressure",   # engineered: sysBP - diaBP
    "map",             # engineered: mean arterial pressure
]

TARGET_COLUMN = "TenYearCHD"


def load_data():
    """Download the Framingham dataset and return (X, y).

    y = 1 means the patient developed coronary heart disease (CHD) within
    10 years in the original study; this is a genuinely probabilistic
    outcome, not a deterministic label, so don't expect (or engineer for)
    perfect separability.
    """
    path = kagglehub.dataset_download(DATASET_SLUG)
    print("Dataset path:", path)

    csv_path = os.path.join(path, CSV_NAME)
    df = pd.read_csv(csv_path)

    # Check for raw source columns only (pulsePressure/map are computed
    # below, so they won't exist in the CSV itself - checking for them
    # here would always incorrectly fail).
    raw_required_cols = [c for c in FEATURE_COLUMNS if c not in ("pulsePressure", "map")]
    missing_cols = [c for c in raw_required_cols + [TARGET_COLUMN] if c not in df.columns]
    if missing_cols:
        raise ValueError(f"Expected columns missing from dataset: {missing_cols}")

    # Engineered features: pulse pressure and mean arterial pressure carry
    # clinically meaningful signal that sysBP/diaBP alone don't fully
    # capture, and cost nothing extra to collect since they're derived
    # from features we already have.
    df["pulsePressure"] = df["sysBP"] - df["diaBP"]
    df["map"] = df["diaBP"] + (df["sysBP"] - df["diaBP"]) / 3

    df = df[FEATURE_COLUMNS + [TARGET_COLUMN]]

    # Drop rows only where the target itself is missing; missing feature
    # values are handled later by imputation in preprocess.py so we don't
    # throw away usable rows just because one field is NaN.
    df = df.dropna(subset=[TARGET_COLUMN])

    X = df[FEATURE_COLUMNS].copy()
    y = df[TARGET_COLUMN].copy()

    print("\nFinal dataset shape:", X.shape, y.shape)
    print("Class balance:\n", y.value_counts(normalize=True))

    return X, y
