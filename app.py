import joblib
import numpy as np
import pandas as pd

print("🚀 Loading model...")

# Load model and encoder
model = joblib.load("model/credit_model.pkl")
le = joblib.load("model/label_encoder.pkl")

print("✅ Model loaded!\n")

# ===============================
# Take user input (UPDATED)
# ===============================

age = int(input("Enter age: "))
income = float(input("Enter income: "))
loan = float(input("Enter loan amount: "))
delayed = int(input("Delayed payments: "))
util = float(input("Credit utilization (0-1): "))
history = float(input("Credit history (years): "))
accounts = int(input("Number of accounts: "))

# ===============================
# Create dataframe (IMPORTANT)
# ===============================

data = pd.DataFrame([{
    "age": age,
    "income": income,
    "loan_amount": loan,
    "delayed_payments": delayed,
    "credit_utilization": util,
    "credit_history_years": history,
    "num_accounts": accounts
}])

# ===============================
# Predict
# ===============================

pred = model.predict(data)
label = le.inverse_transform(pred)

print("\n🎯 Predicted Credit Score:", label[0])