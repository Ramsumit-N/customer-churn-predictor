"""
Predict churn for one customer.

Run:
    python predict.py
"""
import joblib
import pandas as pd

model = joblib.load("churn_model.joblib")

# Example customer - edit these values to test different customers
customer = {
    "gender": "Female",
    "SeniorCitizen": 0,
    "Partner": "Yes",
    "Dependents": "No",
    "tenure": 2,
    "PhoneService": "Yes",
    "MultipleLines": "No",
    "InternetService": "Fiber optic",
    "OnlineSecurity": "No",
    "OnlineBackup": "No",
    "DeviceProtection": "No",
    "TechSupport": "No",
    "StreamingTV": "No",
    "StreamingMovies": "No",
    "Contract": "Month-to-month",
    "PaperlessBilling": "Yes",
    "PaymentMethod": "Electronic check",
    "MonthlyCharges": 85.5,
    "TotalCharges": 171.0,
}

df = pd.DataFrame([customer])
probability = model.predict_proba(df)[0][1]
prediction = "Will Churn" if probability >= 0.5 else "Will Stay"

print(f"Churn probability: {probability:.1%}")
print(f"Prediction: {prediction}")
