
import numpy as np
import joblib

from sklearn.metrics import (
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix
)

# 1. Load validation data
X = np.load("data/processed/X_train.npy")
y = np.load("data/processed/y_train.npy")

validation_mask = X[:, 0] >= 476

X_validation = X[validation_mask].copy()
y_validation = y[validation_mask]

# 2. Load validation model and scaler
saved_objects = joblib.load("models/validation_model.joblib")

model = saved_objects["model"]
scaler = saved_objects["scaler"]

# 3. Scale validation numerical features
X_validation[:, :9] = scaler.transform(
    X_validation[:, :9]
)

# 4. Calculate fraud probabilities
y_prob = model.predict_proba(X_validation)[:, 1]

# 5. Compare different thresholds
thresholds = [0.5, 0.6, 0.7, 0.8, 0.9]

print("\nTHRESHOLD COMPARISON")
print("-" * 85)

for threshold in thresholds:

    y_pred = (y_prob >= threshold).astype(int)

    tn, fp, fn, tp = confusion_matrix(
        y_validation,
        y_pred,
        labels=[0, 1]
    ).ravel()

    precision = precision_score(
        y_validation, y_pred, zero_division=0
    )

    recall = recall_score(
        y_validation, y_pred, zero_division=0
    )

    f1 = f1_score(
        y_validation, y_pred, zero_division=0
    )

    print(f"\nThreshold: {threshold}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall:    {recall:.4f}")
    print(f"F1-score:  {f1:.4f}")
    print(f"False Positives: {fp}")
    print(f"False Negatives: {fn}")
