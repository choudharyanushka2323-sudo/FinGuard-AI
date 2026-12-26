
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

def calculate_business_cost(fn, fp, cost_fn, cost_fp):
    total_cost = (fn * cost_fn) + (fp * cost_fp)
    return total_cost
# 1. Load test data
X_test = np.load("data/processed/X_test.npy")
y_test = np.load("data/processed/y_test.npy")
# Load validation data
X_val = np.load("data/processed/X_val.npy")
y_val = np.load("data/processed/y_val.npy")

print("Validation shape:", X_val.shape)
print("Validation labels:", y_val.shape)

# 2. Load the saved model and scaler
saved_objects = joblib.load("models/logistic_regression.joblib")

model = saved_objects["model"]
scaler = saved_objects["scaler"]

# 3. Scale test numerical features
X_test[:, :9] = scaler.transform(X_test[:, :9])

# 4. Predict transaction classes
y_pred = model.predict(X_test)

# 5. Predict fraud probabilities
y_prob = model.predict_proba(X_test)[:, 1]
from sklearn.metrics import precision_score, recall_score, f1_score

for threshold in [0.5, 0.4, 0.3, 0.2, 0.1]:
    y_pred_threshold = (y_prob >= threshold).astype(int)

    print(f"\nThreshold: {threshold}")
    print("Precision:", precision_score(y_test, y_pred_threshold))
    print("Recall:", recall_score(y_test, y_pred_threshold))
    print("F1-score:", f1_score(y_test, y_pred_threshold))

from sklearn.metrics import confusion_matrix

for threshold in [0.5, 0.4, 0.3, 0.2, 0.1]:

    y_pred_threshold = (y_prob >= threshold).astype(int)

    tn, fp, fn, tp = confusion_matrix(
        y_test, y_pred_threshold
    ).ravel()

    print(f"\nThreshold: {threshold}")
    print("True Positives:", tp)
    print("False Positives:", fp)
    print("True Negatives:", tn)
    print("False Negatives:", fn)

# 6. Calculate confusion matrix
cm = confusion_matrix(y_test, y_pred)

print("\nConfusion Matrix:")
print(cm)

# 7. Calculate evaluation metrics
print("\nPrecision:", precision_score(y_test, y_pred))
print("Recall:", recall_score(y_test, y_pred))
print("F1-score:", f1_score(y_test, y_pred))

# 8. Calculate Precision-Recall AUC
pr_auc = average_precision_score(y_test, y_prob)
print("PR-AUC:", pr_auc)

# 9. Detailed classification report
print("\nClassification Report:")
print(classification_report(y_test, y_pred))

print("\nBUSINESS COST ANALYSIS")

cost_fn = 1000000  # Cost of missing one fraud
cost_fp = 100      # Cost of one false alert

for threshold in [0.5, 0.4, 0.3, 0.2, 0.1]:

    y_pred_threshold = (y_prob >= threshold).astype(int)

    tn, fp, fn, tp = confusion_matrix(
        y_test, y_pred_threshold
    ).ravel()

    total_cost = calculate_business_cost(
        fn, fp, cost_fn, cost_fp
    )

    print(f"\nThreshold: {threshold}")
    print("False Negatives:", fn)
    print("False Positives:", fp)
    print("Total Business Cost: ₹", total_cost)