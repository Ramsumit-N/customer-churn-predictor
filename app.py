"""
Simple web app for churn prediction.

Run:
    streamlit run app.py

(Requires: pip install streamlit)
"""
import streamlit as st
import pandas as pd
import joblib

st.title("Customer Churn Predictor")
st.write("Enter customer details to predict if they will churn.")

model = joblib.load("churn_model.joblib")

col1, col2 = st.columns(2)

with col1:
    tenure = st.slider("Tenure (months)", 0, 72, 12)
    monthly_charges = st.slider("Monthly Charges ($)", 18.0, 120.0, 65.0)
    contract = st.selectbox("Contract", ["Month-to-month", "One year", "Two year"])
    internet = st.selectbox("Internet Service", ["DSL", "Fiber optic", "No"])
    payment = st.selectbox("Payment Method", [
        "Electronic check", "Mailed check", "Bank transfer (automatic)", "Credit card (automatic)"
    ])

with col2:
    partner = st.selectbox("Has Partner", ["Yes", "No"])
    dependents = st.selectbox("Has Dependents", ["Yes", "No"])
    tech_support = st.selectbox("Tech Support", ["Yes", "No", "No internet service"])
    paperless = st.selectbox("Paperless Billing", ["Yes", "No"])
    senior = st.selectbox("Senior Citizen", ["No", "Yes"])

if st.button("Predict"):
    customer = pd.DataFrame([{
        "gender": "Female",
        "SeniorCitizen": 1 if senior == "Yes" else 0,
        "Partner": partner,
        "Dependents": dependents,
        "tenure": tenure,
        "PhoneService": "Yes",
        "MultipleLines": "No",
        "InternetService": internet,
        "OnlineSecurity": "No",
        "OnlineBackup": "No",
        "DeviceProtection": "No",
        "TechSupport": tech_support,
        "StreamingTV": "No",
        "StreamingMovies": "No",
        "Contract": contract,
        "PaperlessBilling": paperless,
        "PaymentMethod": payment,
        "MonthlyCharges": monthly_charges,
        "TotalCharges": monthly_charges * tenure,
    }])

    probability = model.predict_proba(customer)[0][1]

    st.subheader(f"Churn Probability: {probability:.1%}")
    if probability >= 0.5:
        st.error("⚠️ High risk of churn")
    else:
        st.success("✅ Likely to stay")

    st.progress(probability)
