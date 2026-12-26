import numpy as np
import joblib

from sklearn.metrics import (
    precision_score,
    recall_score,
    f1_score,
    average_precision_score
)

# Load pre-transaction dataset
X = np.load("data/processed/X_train_pre.npy")
y = np.load("data/processed/y_train.npy")

# Select validation period
validation_mask = X[:, 0] >= 476

X_validation = X[validation_mask].copy()
y_validation = y[validation_mask]

# Load validation Random Forest
model = joblib.load(
    "models/random_forest_validation.joblib"
)

print("Generating validation predictions...")

# Predict fraud probabilities
y_prob = model.predict_proba(X_validation)[:, 1]

# Compare thresholds
thresholds = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]

print("\nRANDOM FOREST VALIDATION RESULTS")

for threshold in thresholds:

    y_pred = (y_prob >= threshold).astype(int)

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
    print(f"Recall: {recall:.4f}")
    print(f"F1-score: {f1:.4f}")

print("\nPR-AUC:", average_precision_score(y_validation, y_prob))