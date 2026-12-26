
import numpy as np
import joblib

from sklearn.metrics import (
    precision_score,
    recall_score,
    f1_score
)

# ==========================================
# 1. BUSINESS COST ASSUMPTIONS
# ==========================================

FN_COST = 1_000_000
FP_COST = 100


# ==========================================
# 2. LOAD PRE-TRANSACTION DATA
# ==========================================

X = np.load("data/processed/X_train_pre.npy")
y = np.load("data/processed/y_train.npy")

# Select chronological validation transactions
validation_mask = X[:, 0] >= 476

X_validation = X[validation_mask].copy()
y_validation = y[validation_mask]

print("Validation data shape:", X_validation.shape)
print("Validation labels shape:", y_validation.shape)


# ==========================================
# 3. LOAD VALIDATION MODEL
# ==========================================

saved = joblib.load(
    "models/pretransaction_validation_model.joblib"
)

model = saved["model"]
scaler = saved["scaler"]


# ==========================================
# 4. SCALE NUMERIC FEATURES
# ==========================================

X_validation[:, :5] = scaler.transform(
    X_validation[:, :5]
)


# ==========================================
# 5. CALCULATE FRAUD PROBABILITIES
# ==========================================

y_prob = model.predict_proba(X_validation)[:, 1]


# ==========================================
# 6. FINE-GRAINED THRESHOLD SEARCH
# ==========================================

# Include threshold 0 and thresholds from
# 0.0001 to 0.0100
thresholds = np.arange(
    0.0090,
    0.00981,
    0.00001
)

results = []

print("\nFINE-GRAINED PRE-TRANSACTION THRESHOLD SEARCH")


for threshold in thresholds:

    y_pred = (y_prob >= threshold).astype(int)

    # Calculate confusion matrix components
    tn = np.sum((y_validation == 0) & (y_pred == 0))
    fp = np.sum((y_validation == 0) & (y_pred == 1))
    fn = np.sum((y_validation == 1) & (y_pred == 0))
    tp = np.sum((y_validation == 1) & (y_pred == 1))

    # Calculate evaluation metrics
    precision = precision_score(
        y_validation, y_pred, zero_division=0
    )

    recall = recall_score(
        y_validation, y_pred, zero_division=0
    )

    f1 = f1_score(
        y_validation, y_pred, zero_division=0
    )

    # Calculate business cost
    total_cost = (
        fn * FN_COST
        +
        fp * FP_COST
    )

    results.append({
        "threshold": float(threshold),
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "tp": tp,
        "cost": total_cost
    })


# ==========================================
# 7. BASELINE COMPARISON
# ==========================================

all_fraud_cost = (
    np.sum(y_validation == 0) * FP_COST
)

all_legitimate_cost = (
    np.sum(y_validation == 1) * FN_COST
)


# ==========================================
# 8. FIND BEST THRESHOLD
# ==========================================

best_result = min(
    results,
    key=lambda result: result["cost"]
)

print("\nBEST VALIDATION THRESHOLD")
print("-------------------------")

print(f"Threshold: {best_result['threshold']:.4f}")
print(f"Precision: {best_result['precision']:.4f}")
print(f"Recall: {best_result['recall']:.4f}")
print(f"F1-score: {best_result['f1']:.4f}")

print(f"True Positives: {best_result['tp']}")
print(f"False Positives: {best_result['fp']}")
print(f"False Negatives: {best_result['fn']}")
print(f"True Negatives: {best_result['tn']}")

print(f"Business Cost: ₹{best_result['cost']:,}")


# ==========================================
# 9. BASELINE RESULTS
# ==========================================

print("\nBASELINE COMPARISON")
print("-------------------")

print(f"All Fraud Cost: ₹{all_fraud_cost:,}")
print(f"All Legitimate Cost: ₹{all_legitimate_cost:,}")

print(f"Model Cost: ₹{best_result['cost']:,}")

best_baseline_cost = min(
    all_fraud_cost,
    all_legitimate_cost
)

if best_result["cost"] < best_baseline_cost:
    print("\nModel beats both baseline strategies.")
else:
    print("\nModel does NOT beat both baseline strategies.")


# ==========================================
# 10. TOP 10 THRESHOLDS
# ==========================================

print("\nTOP 10 THRESHOLDS BY BUSINESS COST")
print("----------------------------------")

top_results = sorted(
    results,
    key=lambda result: result["cost"]
)[:10]

for result in top_results:

    print(
        f"Threshold: {result['threshold']:.4f} | "
        f"Precision: {result['precision']:.4f} | "
        f"Recall: {result['recall']:.4f} | "
        f"F1: {result['f1']:.4f} | "
        f"TP: {result['tp']} | "
        f"FP: {result['fp']} | "
        f"FN: {result['fn']} | "
        f"Cost: ₹{result['cost']:,}"
    )


print("\nTHRESHOLD SEARCH COMPLETED")
