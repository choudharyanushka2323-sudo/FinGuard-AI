import joblib
import numpy as np

# Load pre-transaction model
saved = joblib.load(
    "models/logistic_regression_pretransaction.joblib"
)

model = saved["model"]

# Feature names in the same order as training
feature_names = [
    "step",
    "amount",
    "oldbalanceOrg",
    "oldbalanceDest",
    "log_amount",
    "type_CASH_IN",
    "type_CASH_OUT",
    "type_DEBIT",
    "type_PAYMENT",
    "type_TRANSFER"
]

# Get model coefficients
coefficients = model.coef_[0]

print("\nLOGISTIC REGRESSION COEFFICIENTS")

for name, coefficient in zip(feature_names, coefficients):
    print(f"{name}: {coefficient:.6f}")