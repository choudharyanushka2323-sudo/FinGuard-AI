import numpy as np
import joblib

from sklearn.metrics import (
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    average_precision_score
)

# Load validation data
X = np.load("data/processed/X_train_pre.npy")
y = np.load("data/processed/y_train.npy")

validation_mask = X[:, 0] >= 476

X_validation = X[validation_mask]
y_validation = y[validation_mask]

# Load Random Forest V2
model = joblib.load(
    "models/random_forest_validation_v2.joblib"
)

print("Generating V2 validation predictions...")

probabilities = model.predict_proba(X_validation)[:, 1]

# Evaluate at different thresholds
thresholds = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]

for threshold in thresholds:

    predictions = (
        probabilities >= threshold
    ).astype(int)

    precision = precision_score(
        y_validation, predictions, zero_division=0
    )

    recall = recall_score(
        y_validation, predictions, zero_division=0
    )

    f1 = f1_score(
        y_validation, predictions, zero_division=0
    )

    print(f"\nThreshold: {threshold}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall: {recall:.4f}")
    print(f"F1-score: {f1:.4f}")

print("\nPR-AUC:", average_precision_score(
    y_validation, probabilities
))