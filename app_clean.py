import os
import pickle
import numpy as np
import streamlit as st

st.set_page_config(page_title="Diabetes Predictor", page_icon=":hospital:", layout="wide")

MODEL_PATH = os.path.join(os.path.dirname(__file__), "output", "best_model.pkl")
SCALER_PATH = os.path.join(os.path.dirname(__file__), "output", "scaler.pkl")

@st.cache_resource
def load_artifacts():
    if not os.path.exists(MODEL_PATH) or not os.path.exists(SCALER_PATH):
        return None, None
    with open(MODEL_PATH, "rb") as f:
        model = pickle.load(f)
    with open(SCALER_PATH, "rb") as f:
        scaler = pickle.load(f)
    return model, scaler

model, scaler = load_artifacts()

st.title("Diabetes Risk Predictor")

st.markdown("""
Disclaimer: Educational only - consult doctors.
""")

if model is None or scaler is None:
    st.error("Model not found - run python train_model.py first.")
    st.stop()

st.subheader("Enter Patient Details")
col1, col2 = st.columns(2)

with col1:
    pregnancies = st.number_input("Pregnancies", 0, 20, 1)
    glucose = st.number_input("Glucose", 0, 300, 110)
    blood_pressure = st.number_input("Blood Pressure", 0, 180, 72)
    skin_thickness = st.number_input("Skin Thickness", 0, 100, 20)

with col2:
    insulin = st.number_input("Insulin", 0, 900, 80)
    bmi = st.number_input("BMI", 0.0, 70.0, 25.0)
    dpf = st.number_input("Diabetes Pedigree Function", 0.0, 3.0, 0.5)
    age = st.number_input("Age", 1, 120, 30)

if st.button("Predict", use_container_width=True):
    input_data = np.array([[pregnancies, glucose, blood_pressure, skin_thickness, insulin, bmi, dpf, age]])
    input_scaled = scaler.transform(input_data)
    prediction = model.predict(input_scaled)[0]
    probability = model.predict_proba(input_scaled)[0]

    st.subheader("Prediction Result")
    if prediction == 1:
        st.error(f"High Diabetes Risk. Probability: {probability[1]*100:.1f}%")
    else:
        st.success(f"Low Diabetes Risk. Confidence: {probability[0]*100:.1f}%")

    col_a, col_b = st.columns(2)
    col_a.metric("No Diabetes", f"{probability[0]*100:.1f}%")
    col_b.metric("Diabetes", f"{probability[1]*100:.1f}%")

st.sidebar.title("About")
st.sidebar.markdown("""
Dataset: Pima Indians Diabetes
Launch: streamlit run app_clean.py
""")

