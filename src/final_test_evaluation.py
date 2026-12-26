
import numpy as np
import joblib

from sklearn.metrics import (
    confusion_matrix,
    precision_score,
    recall_score,
    f1_score,
    average_precision_score
)

# Locked model and threshold
model = joblib.load(
    "models/random_forest_validation.joblib"
)

threshold = 0.66

# Load untouched chronological test data
X_test = np.load("data/processed/X_test_pre.npy")
y_test = np.load("data/processed/y_test.npy")

print("FINAL TEST EVALUATION")
print("Test shape:", X_test.shape)
print("Test fraud cases:", np.sum(y_test == 1))
print("Test legitimate cases:", np.sum(y_test == 0))

# Generate probabilities
probabilities = model.predict_proba(X_test)[:, 1]

# Apply locked threshold
predictions = (
    probabilities >= threshold
).astype(int)

# Confusion matrix
tn, fp, fn, tp = confusion_matrix(
    y_test,
    predictions,
    labels=[0, 1]
).ravel()

# Metrics
precision = precision_score(
    y_test, predictions, zero_division=0
)

recall = recall_score(
    y_test, predictions, zero_division=0
)

f1 = f1_score(
    y_test, predictions, zero_division=0
)

pr_auc = average_precision_score(
    y_test, probabilities
)

# Business cost assumptions
cost_fn = 1_000_000
cost_fp = 100

total_cost = (
    fn * cost_fn
) + (
    fp * cost_fp
)

print("\nLOCKED THRESHOLD:", threshold)
print("\nCONFUSION MATRIX RESULTS")
print("True Positives:", tp)
print("False Positives:", fp)
print("True Negatives:", tn)
print("False Negatives:", fn)

print("\nFINAL METRICS")
print("Precision:", round(precision, 4))
print("Recall:", round(recall, 4))
print("F1-score:", round(f1, 4))
print("PR-AUC:", round(pr_auc, 4))

print("\nBUSINESS COST")
print("False Negative Cost: ₹", fn * cost_fn)
print("False Positive Cost: ₹", fp * cost_fp)
print("Total Business Cost: ₹", total_cost)
