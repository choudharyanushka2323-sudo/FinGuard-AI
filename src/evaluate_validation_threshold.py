
import numpy as np
import joblib
from sklearn.metrics import confusion_matrix

# 1. Load validation data
X_val = np.load("data/processed/X_val.npy")
y_val = np.load("data/processed/y_val.npy")

# 2. Load trained model and scaler
saved_objects = joblib.load(
    "models/logistic_regression_validation.joblib"
)

model = saved_objects["model"]
scaler = saved_objects["scaler"]

# 3. Apply the same preprocessing
X_val[:, :9] = scaler.transform(X_val[:, :9])

# 4. Generate fraud probabilities
y_val_prob = model.predict_proba(X_val)[:, 1]

# 5. Business costs
cost_fn = 1000000
cost_fp = 100

print("\nVALIDATION BUSINESS COST ANALYSIS")

for threshold in [0.35, 0.38, 0.40, 0.42, 0.45]:

    y_pred = (y_val_prob >= threshold).astype(int)

    tn, fp, fn, tp = confusion_matrix(
        y_val, y_pred
    ).ravel()

    total_cost = (
        fn * cost_fn
    ) + (
        fp * cost_fp
    )

    print(f"\nThreshold: {threshold}")
    print("True Positives:", tp)
    print("False Positives:", fp)
    print("True Negatives:", tn)
    print("False Negatives:", fn)
    print("Total Business Cost: ₹", total_cost)
