"""
Train a customer churn prediction model.

Run:
    python train.py

This reads churn_data.csv, trains a model, and saves it to churn_model.joblib
"""
import pandas as pd
import joblib
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

# 1. Load data
df = pd.read_csv("churn_data.csv")
df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
df = df.drop(columns=["customerID"])

X = df.drop(columns=["Churn"])
y = (df["Churn"] == "Yes").astype(int)

numeric_cols = ["tenure", "MonthlyCharges", "TotalCharges"]
categorical_cols = [c for c in X.columns if c not in numeric_cols]

# 2. Preprocessing: fill missing values, scale numbers, one-hot encode categories
preprocessor = ColumnTransformer([
    ("num", Pipeline([
        ("impute", SimpleImputer(strategy="median")),
        ("scale", StandardScaler()),
    ]), numeric_cols),
    ("cat", Pipeline([
        ("impute", SimpleImputer(strategy="most_frequent")),
        ("encode", OneHotEncoder(handle_unknown="ignore")),
    ]), categorical_cols),
])

# 3. Model
model = Pipeline([
    ("preprocess", preprocessor),
    ("classifier", RandomForestClassifier(n_estimators=200, max_depth=8, random_state=42)),
])

# 4. Train/test split and fit
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
model.fit(X_train, y_train)

# 5. Evaluate
preds = model.predict(X_test)
print("Accuracy: ", round(accuracy_score(y_test, preds), 3))
print("Precision:", round(precision_score(y_test, preds), 3))
print("Recall:   ", round(recall_score(y_test, preds), 3))
print("F1 Score: ", round(f1_score(y_test, preds), 3))

# 6. Save model
joblib.dump(model, "churn_model.joblib")
print("\nModel saved to churn_model.joblib")
