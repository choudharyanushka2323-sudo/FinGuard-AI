import numpy as np
import joblib

from sklearn.metrics import (
    confusion_matrix,
    precision_score,
    recall_score,
    f1_score,
    average_precision_score
)

# Load test data
X_test = np.load("data/processed/X_test_pre.npy")
y_test = np.load("data/processed/y_test.npy")

# Load Random Forest model
model = joblib.load(
    "models/random_forest_pretransaction.joblib"
)

print("Generating predictions...")

# Predict fraud probabilities
y_prob = model.predict_proba(X_test)[:, 1]

# Apply threshold
threshold = 0.5
y_pred = (y_prob >= threshold).astype(int)

# Calculate evaluation metrics
cm = confusion_matrix(y_test, y_pred)

precision = precision_score(y_test, y_pred, zero_division=0)
recall = recall_score(y_test, y_pred, zero_division=0)
f1 = f1_score(y_test, y_pred, zero_division=0)
pr_auc = average_precision_score(y_test, y_prob)

print("\nRANDOM FOREST CONFUSION MATRIX")
print(cm)

print("\nRANDOM FOREST RESULTS")
print("Precision:", precision)
print("Recall:", recall)
print("F1-score:", f1)
print("PR-AUC:", pr_auc)