
import streamlit as st
import pandas as pd
import joblib

# Load the trained model
model = joblib.load("random_forest_insurance_model.pkl")

st.set_page_config(page_title="Insurance Charges Predictor", layout="centered")

st.title("Insurance Charges Predictor")
st.write("Fill in applicant details to predict medical insurance charges.")

# Input fields
age = st.slider("Age", 18, 65, 30)
bmi = st.slider("BMI", 15.0, 50.0, 25.0)
children = st.slider("Number of Children", 0, 5, 0)
sex = st.selectbox("Sex", ["male", "female"])
smoker = st.selectbox("Smoker", ["yes", "no"])
region = st.selectbox("Region", ["northeast", "northwest", "southeast", "southwest"])

if st.button("Predict Charges"):
    # Prepare input data
    new_data = pd.DataFrame([{
        "age": age,
        "sex": sex,
        "bmi": bmi,
        "children": children,
        "smoker": smoker,
        "region": region
    }])
    
    # Make prediction
    prediction = model.predict(new_data)[0]
    st.success(f"Predicted Insurance Charge: ${prediction:,.2f}")
