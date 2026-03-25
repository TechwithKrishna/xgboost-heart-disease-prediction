import streamlit as st
import pandas as pd
import joblib

# -----------------------
# Load Model & Preprocessing Files
# -----------------------

@st.cache_resource
def load_model():
    return joblib.load("xgb_model.pkl")

@st.cache_resource
def load_scalar():
    return joblib.load(r"C:\Users\MAHESH KUMAR\Desktop\Intern projects\Heart Disease Prediction\scalar_model.pkl")

@st.cache_resource
def load_columns():
    return joblib.load("Heart_columns.pkl")


model = load_model()          # or your ETC model
scaler = load_scalar()
expected_columns = load_columns()

# -----------------------
# UI
# -----------------------
st.title("❤️ Heart Disease Prediction by Krishna")
st.markdown("Provide the following details:")

# -----------------------
# User Inputs
# -----------------------
age = st.number_input("Age", min_value=1, max_value=120, value=50)
sex = st.selectbox("Sex", ["Male", "Female"])
cp = st.selectbox("Chest Pain Type", [1,2,3,4])
bp = st.number_input("Resting Blood Pressure (BP)", value=120)
chol = st.number_input("Cholesterol", value=200)
fbs = st.selectbox("Fasting Blood Sugar >120 mg/dl", [0,1])
ekg = st.selectbox("Resting ECG results", [0,1,2])
max_hr = st.number_input("Maximum Heart Rate Achieved", value=150)
ex_ang = st.selectbox("Exercise Induced Angina", [0,1])
st_dep = st.number_input("ST Depression", value=1.0, step=0.1)
slope = st.selectbox("Slope of ST Segment", [1,2,3])
num_vessels = st.selectbox("Number of Major Vessels (Fluoroscopy)", [0,1,2,3])
thal = st.selectbox("Thallium Stress Test", [3,6,7])

# Convert categorical to numeric
sex = 1 if sex == "Male" else 0

# -----------------------
# Prediction
# -----------------------
if st.button("Predict"):
    # Create input dataframe
    input_data = pd.DataFrame([[
    age, sex, cp, bp, chol, fbs, ekg,
    max_hr, ex_ang, st_dep, slope, num_vessels, thal
    ]], columns=scaler.feature_names_in_)
    

    # Apply scaling
    input_scaled = scaler.transform(input_data)

    # Make prediction
    prediction = model.predict(input_scaled)[0]
    proba = model.predict_proba(input_scaled)[0]

    st.markdown("### 🧾 Prediction Result")
    if prediction == 1:
        st.error(f"⚠️ High Risk of Heart Disease ({proba[1]*100:.2f}%)")
    else:
        st.success(f"✅ Low Risk of Heart Disease ({proba[0]*100:.2f}%)")

# Footer
st.markdown("---")
st.markdown("Built with ❤️ using Streamlit")