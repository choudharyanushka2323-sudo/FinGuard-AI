
import numpy as np
import joblib

from sklearn.metrics import (
    confusion_matrix,
    precision_score,
    recall_score,
    f1_score,
    average_precision_score
)

# ==========================================
# 1. BUSINESS COST ASSUMPTIONS
# ==========================================

FN_COST = 1_000_000
FP_COST = 100

THRESHOLD = 0.0094


# ==========================================
# 2. LOAD TEST DATA
# ==========================================

X_test = np.load("data/processed/X_test_pre.npy")
y_test = np.load("data/processed/y_test.npy")

print("Test data shape:", X_test.shape)
print("Test labels shape:", y_test.shape)


# ==========================================
# 3. LOAD FINAL MODEL
# ==========================================

saved = joblib.load(
    "models/logistic_regression_pretransaction.joblib"
)

model = saved["model"]
scaler = saved["scaler"]


# ==========================================
# 4. SCALE NUMERIC FEATURES
# ==========================================

X_test = X_test.copy()

X_test[:, :5] = scaler.transform(
    X_test[:, :5]
)


# ==========================================
# 5. PREDICT FRAUD PROBABILITIES
# ==========================================

y_prob = model.predict_proba(X_test)[:, 1]

y_pred = (y_prob >= THRESHOLD).astype(int)


# ==========================================
# 6. EVALUATE MODEL
# ==========================================

cm = confusion_matrix(y_test, y_pred)

tn, fp, fn, tp = cm.ravel()

precision = precision_score(
    y_test, y_pred, zero_division=0
)

recall = recall_score(
    y_test, y_pred, zero_division=0
)

f1 = f1_score(
    y_test, y_pred, zero_division=0
)

pr_auc = average_precision_score(
    y_test, y_prob
)


# ==========================================
# 7. CALCULATE BUSINESS COST
# ==========================================

business_cost = (
    fn * FN_COST
    +
    fp * FP_COST
)


# ==========================================
# 8. DISPLAY RESULTS
# ==========================================

print("\nFINAL PRE-TRANSACTION MODEL EVALUATION")
print("--------------------------------------")

print(f"Selected Threshold: {THRESHOLD}")

print("\nCONFUSION MATRIX")
print(cm)

print("\nCLASSIFICATION METRICS")
print(f"Precision: {precision:.4f}")
print(f"Recall: {recall:.4f}")
print(f"F1-score: {f1:.4f}")
print(f"PR-AUC: {pr_auc:.4f}")

print("\nCONFUSION MATRIX DETAILS")
print(f"True Negatives: {tn}")
print(f"False Positives: {fp}")
print(f"False Negatives: {fn}")
print(f"True Positives: {tp}")

print("\nBUSINESS COST")
print(f"False Negative Cost: ₹{fn * FN_COST:,}")
print(f"False Positive Cost: ₹{fp * FP_COST:,}")
print(f"Total Business Cost: ₹{business_cost:,}")

print("\nFINAL MODEL EVALUATION COMPLETED")
