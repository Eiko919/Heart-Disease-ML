import pandas as pd
import streamlit as st

from src.data_uci import FEATURE_COLUMNS


def render(model, feature_importances, model_type, preprocessor):
    st.title("🫀 CardioPredict - Diagnostic Model")
    st.caption(
        "AI-assisted CURRENT heart disease diagnosis, trained on the UCI "
        "Heart Disease (Cleveland) dataset (educational tool only)"
    )
    st.caption(
        "This predicts whether disease is CURRENTLY present, based on "
        "diagnostic test results - a different question from a future "
        "10-year risk calculator."
    )

    st.divider()
    st.subheader("Patient Data")

    col1, col2 = st.columns(2)

    with col1:
        age = st.slider("Age", 20, 100, 50)
        sex = st.radio("Sex", ["Male", "Female"], horizontal=True)
        trestbps = st.slider("Resting Blood Pressure (trestbps)", 80, 220, 130)
        chol = st.slider("Serum Cholesterol (chol)", 100, 600, 240)
        thalach = st.slider("Max Heart Rate Achieved (thalach)", 60, 220, 150)
        oldpeak = st.slider("ST Depression (oldpeak)", 0.0, 7.0, 1.0, step=0.1)
        ca = st.selectbox("Major vessels colored by fluoroscopy (ca)", [0, 1, 2, 3])

    with col2:
        cp = st.selectbox(
            "Chest Pain Type (cp)",
            [1, 2, 3, 4],
            format_func=lambda v: {
                1: "1 - Typical angina",
                2: "2 - Atypical angina",
                3: "3 - Non-anginal pain",
                4: "4 - Asymptomatic",
            }[v],
        )
        fbs = st.checkbox("Fasting blood sugar > 120 mg/dl")
        restecg = st.selectbox(
            "Resting ECG result (restecg)",
            [0, 1, 2],
            format_func=lambda v: {
                0: "0 - Normal",
                1: "1 - ST-T wave abnormality",
                2: "2 - Probable/definite LV hypertrophy",
            }[v],
        )
        exang = st.checkbox("Exercise-induced angina")
        slope = st.selectbox(
            "Slope of peak exercise ST segment",
            [1, 2, 3],
            format_func=lambda v: {
                1: "1 - Upsloping", 2: "2 - Flat", 3: "3 - Downsloping"
            }[v],
        )
        thal = st.selectbox(
            "Thalassemia result (thal)",
            [3, 6, 7],
            format_func=lambda v: {
                3: "3 - Normal", 6: "6 - Fixed defect", 7: "7 - Reversible defect"
            }[v],
        )

    raw_row = pd.DataFrame([{
        "age": age,
        "trestbps": trestbps,
        "chol": chol,
        "thalach": thalach,
        "oldpeak": oldpeak,
        "ca": ca,
        "sex": 1 if sex == "Male" else 0,
        "fbs": int(fbs),
        "exang": int(exang),
        "cp": cp,
        "restecg": restecg,
        "slope": slope,
        "thal": thal,
    }])[FEATURE_COLUMNS]

    if st.button("Analyze"):
        transformed = preprocessor.transform(raw_row)
        feature_names = list(model.feature_names_in_)
        input_data = pd.DataFrame(transformed, columns=feature_names)

        proba = model.predict_proba(input_data)[0][1]

        st.divider()
        st.subheader("Diagnostic Assessment")
        st.progress(float(proba))

        if proba < 0.35:
            st.success(f"Lower likelihood of current disease ({proba:.2f})")
        elif proba < 0.65:
            st.warning(f"Uncertain / moderate likelihood ({proba:.2f})")
        else:
            st.error(f"Higher likelihood of current disease ({proba:.2f})")

        st.subheader("Contextual Notes")
        if feature_importances:
            top_features = sorted(
                feature_importances.items(), key=lambda kv: kv[1], reverse=True
            )[:5]
            st.write("**Top features driving this model's predictions overall:**")
            for name, importance in top_features:
                st.write(f"- {name} (importance: {importance:.3f})")

        st.caption(
            "This is an educational tool, not a medical diagnosis. It uses "
            "diagnostic test results collected alongside the diagnosis "
            "itself, not risk factors predicting a future outcome - so it "
            "answers a different question than a future-risk calculator."
        )
        st.caption(f"Model in use: {model_type.replace('_', ' ')}")
