import pandas as pd
import streamlit as st


def render(model, feature_importances, model_type):
    st.title("🫀 CardioPredict - Risk Model")
    st.caption(
        "AI-assisted 10-year CHD risk estimation, trained on the "
        "Framingham Heart Study dataset (educational tool only)"
    )

    st.divider()
    st.subheader("Patient Data")

    feature_names = list(model.feature_names_in_)

    col1, col2 = st.columns(2)

    with col1:
        age = st.slider("Age", 20, 100, 50)
        sex = st.radio("Sex", ["Male", "Female"], horizontal=True)
        sys_bp = st.slider("Systolic Blood Pressure (sysBP)", 80, 250, 120)
        dia_bp = st.slider("Diastolic Blood Pressure (diaBP)", 40, 150, 80)
        tot_chol = st.slider("Total Cholesterol", 100, 600, 200)
        heart_rate = st.slider("Resting Heart Rate", 40, 220, 75)
        glucose = st.slider("Glucose", 40, 400, 90)

    with col2:
        bmi = st.slider("BMI", 12.0, 60.0, 26.0, step=0.1)
        current_smoker = st.checkbox("Current smoker")
        cigs_per_day = st.slider("Cigarettes per day", 0, 60, 0, disabled=not current_smoker)
        bp_meds = st.checkbox("On blood pressure medication")
        prevalent_stroke = st.checkbox("History of stroke")
        prevalent_hyp = st.checkbox("Diagnosed hypertension")
        diabetes = st.checkbox("Diabetes")

    raw_values = {
        "male": 1 if sex == "Male" else 0,
        "age": age,
        "currentSmoker": int(current_smoker),
        "cigsPerDay": cigs_per_day if current_smoker else 0,
        "BPMeds": int(bp_meds),
        "prevalentStroke": int(prevalent_stroke),
        "prevalentHyp": int(prevalent_hyp),
        "diabetes": int(diabetes),
        "totChol": tot_chol,
        "sysBP": sys_bp,
        "diaBP": dia_bp,
        "BMI": bmi,
        "heartRate": heart_rate,
        "glucose": glucose,
        "pulsePressure": sys_bp - dia_bp,
        "map": dia_bp + (sys_bp - dia_bp) / 3,
    }

    missing = [f for f in feature_names if f not in raw_values]
    if missing:
        st.error(f"App inputs are out of sync with the trained model. Missing: {missing}")
        st.stop()

    input_data = pd.DataFrame([[raw_values[f] for f in feature_names]], columns=feature_names)

    if st.button("Analyze Risk"):
        proba = model.predict_proba(input_data)[0][1]

        st.divider()
        st.subheader("Risk Assessment")
        st.progress(float(proba))

        if proba < 0.10:
            st.success(f"Lower estimated risk ({proba:.2f})")
        elif proba < 0.20:
            st.warning(f"Moderate estimated risk ({proba:.2f})")
        else:
            st.error(f"Higher estimated risk ({proba:.2f})")

        st.caption(
            "Note: Framingham 10-year CHD risk is typically a low base-rate "
            "outcome (~15% positive in the training data), so thresholds "
            "here are calibrated to that base rate rather than a 50/50 split."
        )

        st.subheader("Contextual Risk Notes")
        st.write(
            "These notes combine the model's overall feature importances "
            "with standard clinical reference ranges. They describe which "
            "inputs the model relies on most and where this patient's "
            "values sit relative to common clinical cutoffs - they are "
            "**not** a per-patient causal explanation from the model itself."
        )

        if feature_importances:
            top_features = sorted(
                feature_importances.items(), key=lambda kv: kv[1], reverse=True
            )[:5]
            st.write("**Top features driving this model's predictions overall:**")
            for name, importance in top_features:
                st.write(f"- {name} (importance: {importance:.3f})")

        notes = []
        if age > 60:
            notes.append("Age is above 60, a commonly cited risk threshold.")
        if tot_chol > 240:
            notes.append("Total cholesterol is above the commonly used 240 mg/dL cutoff.")
        if sys_bp >= 140 or dia_bp >= 90:
            notes.append("Blood pressure is in a commonly used hypertensive range (>=140/90).")
        if bmi >= 30:
            notes.append("BMI is at or above 30, in the commonly used obesity range.")
        if glucose > 125:
            notes.append("Glucose is above the commonly used 125 mg/dL diabetes-screening cutoff.")
        if current_smoker:
            notes.append("Current smoking is a well-established cardiovascular risk factor.")

        if notes:
            for n in notes:
                st.write(f"- {n}")
        else:
            st.write("- No major values are outside common clinical reference ranges.")

        st.caption(
            "This is an educational tool, not a medical diagnosis. It does "
            "not account for family history, medications not listed above, "
            "or many other factors a clinician would consider."
        )
        st.caption(f"Model in use: {model_type.replace('_', ' ')}")
