import numpy as np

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

correlation = np.corrcoef(X, rowvar=False)

print("\nFEATURE CORRELATION WITH AMOUNT")

amount_index = feature_names.index("amount")

for i, name in enumerate(feature_names):
    print(
        f"{name}: {correlation[amount_index, i]:.4f}"
    )