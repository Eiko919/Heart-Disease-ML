import json
import os

import joblib
import streamlit as st

st.set_page_config(page_title="CardioPredict", page_icon="🫀", layout="centered")

META_PATH = "models/main_meta.json"
MODEL_PATH = "models/main_model.pkl"
IMPORTANCE_PATH = "models/main_feature_importances.json"
PREPROCESSOR_PATH = "models/main_preprocessor.pkl"

if not os.path.exists(META_PATH) or not os.path.exists(MODEL_PATH):
    st.error(
        "No trained 'main' model found. Run main_framingham.py, then "
        "main_uci.py, then select_best.py first."
    )
    st.stop()

with open(META_PATH) as f:
    meta = json.load(f)

model = joblib.load(MODEL_PATH)

feature_importances = {}
if os.path.exists(IMPORTANCE_PATH):
    with open(IMPORTANCE_PATH) as f:
        feature_importances = json.load(f)

dataset = meta["dataset"]
model_type = meta["model_type"]

st.caption(
    f"This is the MAIN app - it uses whichever dataset/model scored "
    f"higher on held-out test ROC-AUC ({meta['test_roc_auc']:.3f}). "
    "See app_secondary.py for the other one."
)

if dataset == "framingham":
    from src.ui_framingham import render
    render(model, feature_importances, model_type)
elif dataset == "uci":
    from src.ui_uci import render
    preprocessor = joblib.load(PREPROCESSOR_PATH)
    render(model, feature_importances, model_type, preprocessor)
else:
    st.error(f"Unknown dataset type in models/main_meta.json: {dataset}")
