"""
app.py
------
Streamlit web application for Diabetes Prediction.
Loads the pre-trained best model and scaler produced by train_model.py.
"""

import os
import pickle
import numpy as np
import streamlit as st

st.set_page_config(
    page_title="Diabetes Predictor", 
page_icon=":hospital:",
    layout="wide",
    initial_sidebar_state="expanded"
)
st.markdown("""
<style>
  .main {background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);}
  .stButton > button {background: linear-gradient(45deg, #FF6B6B, #4ECDC4); color:white; border-radius: 20px; font-weight:bold;}
  .stMetric > div > div > div {color: #FF6B6B;}
  h1 {color: #FFD700 !important; text-shadow: 2px 2px 4px rgba(0,0,0,0.3);}
  .stProgress > div > div > div {background: linear-gradient(90deg, #FF6B6B, #4ECDC4);}
</style>
""", unsafe_allow_html=True)

MODEL_PATH  = os.path.abspath(os.path.join(os.path.dirname(__file__), "output", "best_model.pkl"))
SCALER_PATH = os.path.abspath(os.path.join(os.path.dirname(__file__), "output", "scaler.pkl"))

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
<div style='background: rgba(255,255,255,0.1); padding: 20px; border-radius: 15px; text-align: center;'>
This app uses a <span style='color: #FFD700;'>**Machine Learning model**</span> trained on the *Pima Indians Diabetes Dataset*
to predict whether a patient is likely to have diabetes. 🌟
</div>
> ⚠️ **Disclaimer:** Educational only — consult doctors!
""", unsafe_allow_html=True)
st.divider()

if model is None or scaler is None:
    st.error("\u26A0\uFE0F  Model not found — run `python train_model.py` first.")
    st.stop()

st.subheader("\U0001F4CB Enter Patient Details")
col1, col2 = st.columns(2)

with col1:
    pregnancies    = st.number_input("Pregnancies",          min_value=0,   max_value=20,  value=1,   step=1)
    glucose        = st.number_input("Glucose (mg/dL)",      min_value=0,   max_value=300, value=110, step=1)
    blood_pressure = st.number_input("Blood Pressure (mmHg)", min_value=0,  max_value=180, value=72,  step=1)
    skin_thickness = st.number_input("Skin Thickness (mm)",  min_value=0,   max_value=100, value=20,  step=1)

with col2:
    insulin = st.number_input("Insulin (\u03BCU/mL)", min_value=0, max_value=900, value=80, step=1)
    bmi     = st.number_input("BMI", min_value=0.0, max_value=70.0, value=25.0, step=0.1, format="%.1f")
    dpf     = st.number_input("Diabetes Pedigree Function", min_value=0.0, max_value=3.0,
                               value=0.5, step=0.01, format="%.3f")
    age     = st.number_input("Age (years)", min_value=1, max_value=120, value=30, step=1)

st.divider()

if st.button("\U0001F50D Predict", use_container_width=True, type="primary"):
    input_data   = np.array([[pregnancies, glucose, blood_pressure, skin_thickness,
                               insulin, bmi, dpf, age]])
    input_scaled = scaler.transform(input_data)
    prediction   = model.predict(input_scaled)[0]
    probability  = model.predict_proba(input_scaled)[0]

    st.subheader("\U0001F4CA Prediction Result")
    if prediction == 1:
        st.error(f"\u26A0\uFE0F  **High Diabetes Risk Detected**\n\nProbability: **{probability[1]*100:.1f}%**")
        st.warning("Please consult a healthcare professional for a thorough evaluation.")
    else:
        st.success(f"\u2705  **Low Diabetes Risk**\n\nConfidence: **{probability[0]*100:.1f}%**")
        st.info("Maintain a healthy lifestyle — regular exercise, balanced diet, and routine check-ups.")

    col_a, col_b = st.columns(2)
    col_a.metric("No Diabetes 🟢", f"{probability[0]*100:.1f}%")
    col_b.metric("Diabetes 🔴", f"{probability[1]*100:.1f}%")
    st.progress(float(probability[1]), text=f"Diabetes probability: {probability[1]*100:.1f}%")

    # Graphs section
    st.divider()
    graph_tab1, graph_tab2 = st.tabs(["📊 EDA Visualizations", "📈 Model Evaluation"])
    
    with graph_tab1:
        output_dir = os.path.dirname(MODEL_PATH)
        col1, col2 = st.columns(2)
        with col1:
            st.image(os.path.join(output_dir, "class_distribution.png"), caption="Class Distribution")
            st.image(os.path.join(output_dir, "correlation_heatmap.png"), caption="Correlation Heatmap")
        with col2:
            st.image(os.path.join(output_dir, "feature_distributions.png"), caption="Feature Distributions")
            st.image(os.path.join(output_dir, "boxplots_by_outcome.png"), caption="Boxplots by Outcome")
    
    with graph_tab2:
        col1, col2 = st.columns(2)
        with col1:
            st.image(os.path.join(output_dir, "model_comparison.png"), caption="Model Accuracy Comparison")
            st.image(os.path.join(output_dir, "feature_importances.png"), caption="Feature Importances")
        with col2:
            st.image(os.path.join(output_dir, "confusion_matrices.png"), caption="Confusion Matrices")

st.sidebar.title("\u2139\uFE0F  About")
st.sidebar.markdown("""
**Dataset:** Pima Indians Diabetes  
**Models trained:**
- Decision Tree  
- SVM (RBF kernel)  
- Random Forest \u2705

**Run training:**  
```bash
python train_model.py
```
**Launch app:**  
```bash
streamlit run app.py
```
""")
st.sidebar.caption("Built for educational purposes only.")
