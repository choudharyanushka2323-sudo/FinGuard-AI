
import numpy as np
import joblib

from sklearn.metrics import (
    confusion_matrix,
    precision_score,
    recall_score,
    f1_score,
    average_precision_score
)

# 1. Load untouched test data
X_test = np.load("data/processed/X_test.npy")
y_test = np.load("data/processed/y_test.npy")

# 2. Load validation-trained model
saved_objects = joblib.load(
    "models/logistic_regression_validation.joblib"
)

model = saved_objects["model"]
scaler = saved_objects["scaler"]

# 3. Apply training-fitted scaler
X_test[:, :9] = scaler.transform(X_test[:, :9])

# 4. Generate probabilities
y_prob = model.predict_proba(X_test)[:, 1]

# 5. Freeze selected threshold
threshold = 0.40

y_pred = (y_prob >= threshold).astype(int)

# 6. Calculate confusion matrix
tn, fp, fn, tp = confusion_matrix(
    y_test, y_pred
).ravel()

# 7. Calculate evaluation metrics
precision = precision_score(y_test, y_pred)
recall = recall_score(y_test, y_pred)
f1 = f1_score(y_test, y_pred)
pr_auc = average_precision_score(y_test, y_prob)

# 8. Calculate business cost
cost_fn = 1000000
cost_fp = 100

total_cost = (fn * cost_fn) + (fp * cost_fp)

# 9. Display results
print("\nFINAL TEST EVALUATION")
print("Selected threshold:", threshold)

print("True Positives:", tp)
print("False Positives:", fp)
print("True Negatives:", tn)
print("False Negatives:", fn)

print("Precision:", precision)
print("Recall:", recall)
print("F1-score:", f1)
print("PR-AUC:", pr_auc)

print("Total Business Cost: ₹", total_cost)
