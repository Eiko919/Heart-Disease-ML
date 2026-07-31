from sklearn.impute import SimpleImputer
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
import pandas as pd


def preprocess_data(X_train, X_test, y_train):
    """Impute missing values using medians learned from the TRAINING set only.

    Fitting the imputer on train and only transforming test (never fitting
    on test) avoids leaking test-set information into training - a common
    cause of inflated, unrealistic accuracy numbers.

    Used for the Framingham dataset, where every feature is already
    numeric (no true categorical codes to one-hot encode).
    """
    imputer = SimpleImputer(strategy="median")

    X_train_imputed = pd.DataFrame(
        imputer.fit_transform(X_train),
        columns=X_train.columns,
        index=X_train.index,
    )

    X_test_imputed = pd.DataFrame(
        imputer.transform(X_test),
        columns=X_test.columns,
        index=X_test.index,
    )

    return X_train_imputed, X_test_imputed, y_train


def preprocess_mixed_data(X_train, X_test, y_train, numeric_cols, binary_cols, categorical_cols):
    """Preprocess a dataset with a mix of numeric, already-binary, and true
    categorical (unordered-code) columns. Used for the UCI dataset, where
    fields like chest pain type or thalassemia result are category codes,
    not ordered numbers - one-hot encoding avoids implying a false
    ordering (e.g. that chest pain type "3" is "more" than type "1").

    Fits imputation and encoding on the TRAINING set only, then applies
    the same fitted transform to test - same leakage-avoidance principle
    as preprocess_data(). Returns the fitted ColumnTransformer as well,
    since the deployed app needs it to transform new patient input the
    exact same way before calling the model.
    """
    passthrough_cols = numeric_cols + binary_cols

    preprocessor = ColumnTransformer([
        ("passthrough", SimpleImputer(strategy="median"), passthrough_cols),
        ("categorical", Pipeline([
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]), categorical_cols),
    ])

    X_train_arr = preprocessor.fit_transform(X_train)
    X_test_arr = preprocessor.transform(X_test)

    feature_names = [name.split("__", 1)[-1] for name in preprocessor.get_feature_names_out()]

    X_train_df = pd.DataFrame(X_train_arr, columns=feature_names, index=X_train.index)
    X_test_df = pd.DataFrame(X_test_arr, columns=feature_names, index=X_test.index)

    return X_train_df, X_test_df, y_train, preprocessor
