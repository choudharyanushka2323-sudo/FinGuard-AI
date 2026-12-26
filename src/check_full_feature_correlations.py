import numpy as np
import pandas as pd

X = np.load("data/processed/X_train_pre.npy")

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

correlation = pd.DataFrame(
    np.corrcoef(X, rowvar=False),
    index=feature_names,
    columns=feature_names
)

print("\nFULL FEATURE CORRELATION MATRIX")
print(correlation.round(3).to_string())