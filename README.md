# Customer Churn Predictor

A simple machine learning project that predicts whether a telecom customer
will cancel their subscription (churn), based on their account details.

## What it does

Given details like contract type, tenure, and monthly charges, the model
predicts the probability that a customer will churn — so a retention team
knows who to reach out to.

## Files

- `churn_data.csv` — customer dataset (7,043 customers, 20 features)
- `train.py` — trains a Random Forest model and saves it
- `predict.py` — loads the saved model and predicts churn for one customer
- `app.py` — simple web UI (Streamlit) to try predictions interactively
- `churn_model.joblib` — the trained model (already included, ready to use)

## Setup

```bash
python -m venv .venv
source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Usage

Train the model (optional — a trained model is already included):

```bash
python train.py
```

Predict for a single example customer:

```bash
python predict.py
```

Launch the interactive web app:

```bash
streamlit run app.py
```

## Model performance

On held-out test data:

| Metric    | Score |
|-----------|-------|
| Accuracy  | 71.7% |
| Precision | 68.2% |
| Recall    | 52.0% |
| F1 Score  | 59.0% |

## How it works

1. **Preprocessing** — missing values are filled, numeric features
   (tenure, charges) are scaled, categorical features (contract type,
   payment method, etc.) are one-hot encoded.
2. **Model** — a Random Forest classifier trained on 80% of the data,
   tested on the remaining 20%.
3. **Prediction** — outputs a churn probability from 0–100%.

## Note on the data

This dataset is a synthetic version of the well-known IBM Telco Customer
Churn dataset, generated to match its real statistical patterns (same
size, same ~26% churn rate, same feature relationships) since this
environment has no internet access to download the original file. If you
want the real dataset, download it from:
https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/master/data/Telco-Customer-Churn.csv
and replace `churn_data.csv`.
