from pathlib import Path
import joblib
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "models" / "best_model.joblib"
st.set_page_config(page_title="Predictive Maintenance", page_icon="⚙️", layout="centered")
st.title("Industrial Predictive Maintenance")
st.caption("Research prototype using the UCI AI4I 2020 synthetic benchmark. Not for safety-critical decisions.")

if not MODEL_PATH.exists():
    st.error("Model not found. Run `python src/train.py` first.")
    st.stop()

model = joblib.load(MODEL_PATH)
with st.form("machine_inputs"):
    product_type = st.selectbox("Product type", ["L", "M", "H"])
    air = st.number_input("Air temperature [K]", min_value=290.0, max_value=310.0, value=300.0)
    process = st.number_input("Process temperature [K]", min_value=300.0, max_value=320.0, value=310.0)
    rpm = st.number_input("Rotational speed [rpm]", min_value=800, max_value=3000, value=1500)
    torque = st.number_input("Torque [Nm]", min_value=3.0, max_value=80.0, value=40.0)
    wear = st.number_input("Tool wear [min]", min_value=0, max_value=300, value=100)
    submitted = st.form_submit_button("Estimate failure risk")

if submitted:
    row = {
        "Type": product_type,
        "Air temperature [K]": air,
        "Process temperature [K]": process,
        "Rotational speed [rpm]": rpm,
        "Torque [Nm]": torque,
        "Tool wear [min]": wear,
        "Temperature difference [K]": process - air,
        "Mechanical power [W]": torque * rpm * (2 * 3.141592653589793 / 60),
        "Wear torque interaction": wear * torque
    }
    X = pd.DataFrame([row])
    try:
        probability = float(model.predict_proba(X)[0, 1])
        st.metric("Estimated failure probability", f"{probability:.1%}")
        if probability >= 0.8:
            st.warning("High model-estimated risk. Review sensor readings and maintenance procedures.")
        elif probability >= 0.5:
            st.warning("Elevated model-estimated risk. Consider inspection under your maintenance protocol.")
        else:
            st.success("Lower model-estimated risk for this input.")
        st.info("Thresholds are illustrative. Calibrate them on validation data and maintenance costs before any operational use.")
    except Exception as exc:
        st.error(f"Prediction failed: {exc}")
