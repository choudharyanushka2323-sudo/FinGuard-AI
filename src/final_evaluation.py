
import numpy as np
import joblib

from sklearn.metrics import (
    confusion_matrix,
    classification_report,
    precision_score,
    recall_score,
    f1_score,
    average_precision_score
)

# 1. Load untouched test data
X_test = np.load("data/processed/X_test.npy")
y_test = np.load("data/processed/y_test.npy")

# 2. Load the original model and scaler
saved_objects = joblib.load(
    "models/logistic_regression.joblib"
)

model = saved_objects["model"]
scaler = saved_objects["scaler"]

# 3. Scale numerical features
X_test[:, :9] = scaler.transform(
    X_test[:, :9]
)

# 4. Calculate fraud probabilities
y_prob = model.predict_proba(X_test)[:, 1]

# 5. Apply our selected threshold
threshold = 0.9
y_pred = (y_prob >= threshold).astype(int)

# 6. Calculate confusion matrix
cm = confusion_matrix(
    y_test,
    y_pred,
    labels=[0, 1]
)

print("\nFINAL CONFUSION MATRIX")
print(cm)

# 7. Calculate metrics
print("\nFINAL EVALUATION RESULTS")

print(
    "Precision:",
    precision_score(y_test, y_pred, zero_division=0)
)

print(
    "Recall:",
    recall_score(y_test, y_pred, zero_division=0)
)

print(
    "F1-score:",
    f1_score(y_test, y_pred, zero_division=0)
)

print(
    "PR-AUC:",
    average_precision_score(y_test, y_prob)
)

# 8. Detailed classification report
print("\nCLASSIFICATION REPORT")

print(
    classification_report(
        y_test,
        y_pred,
        zero_division=0
    )
)
