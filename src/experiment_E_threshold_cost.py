
import numpy as np
from pathlib import Path

from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    confusion_matrix,
    precision_score,
    recall_score,
    f1_score,
    average_precision_score
)

# ==========================================
# 1. LOAD DATA
# ==========================================

ROOT = Path(__file__).resolve().parents[1]

X = np.load(ROOT / "data/processed/X_train_pre.npy")
y = np.load(ROOT / "data/processed/y_train.npy")

print("DATA LOADED")
print("Feature matrix:", X.shape)
print("Target:", y.shape)

# ==========================================
# 2. CHRONOLOGICAL SPLIT
# ==========================================

train_mask = X[:, 0] < 476
val_mask = X[:, 0] >= 476

X_train = X[train_mask]
y_train = y[train_mask]

X_val = X[val_mask]
y_val = y[val_mask]

print("\nDATA SPLIT")
print("Training samples:", len(y_train))
print("Validation samples:", len(y_val))
print("Training fraud:", int(y_train.sum()))
print("Validation fraud:", int(y_val.sum()))

# ==========================================
# 3. SELECT FEATURES
# ==========================================

selected_indices = [0, 2, 3, 4, 5, 6, 8, 9]

X_train = X_train[:, selected_indices].copy()
X_val = X_val[:, selected_indices].copy()

# Remove TRANSFER
keep_indices = [0, 1, 2, 3, 4, 5, 7]

X_train = X_train[:, keep_indices]
X_val = X_val[:, keep_indices]

print("\nMODEL FEATURES")
print("Without TRANSFER")
print("Training shape:", X_train.shape)
print("Validation shape:", X_val.shape)

# ==========================================
# 4. SCALE NUMERIC FEATURES
# ==========================================

scaler = StandardScaler()

X_train[:, :4] = scaler.fit_transform(X_train[:, :4])
X_val[:, :4] = scaler.transform(X_val[:, :4])

# ==========================================
# 5. TRAIN MODEL
# ==========================================

model = LogisticRegression(
    solver="saga",
    class_weight="balanced",
    max_iter=100,
    tol=1e-3,
    random_state=42
)

model.fit(X_train, y_train)
print("\nMODEL CONVERGENCE CHECK")
print("Iterations:", model.n_iter_)
print("Maximum iterations:", model.max_iter)
print("Converged:", model.n_iter_[0] < model.max_iter)

print("\nMODEL TRAINED")
print("Iterations:", model.n_iter_[0])

# ==========================================
# 6. GET FRAUD SCORES
# ==========================================

y_prob = model.predict_proba(X_val)[:, 1]

print("\nVALIDATION SCORE INFORMATION")
print("Minimum fraud score:", y_prob[y_val == 1].min())
print("Maximum fraud score:", y_prob[y_val == 1].max())
print(
    "PR-AUC:",
    average_precision_score(y_val, y_prob)
)

# ==========================================
# 7. DEFINE BUSINESS COSTS
# ==========================================

FN_COST = 1_000_000
FP_COST = 100

# ==========================================
# 8. FINE-GRAINED THRESHOLD GRID
# ==========================================

thresholds = np.round(
    np.arange(0.085, 0.096, 0.001),
    3
)

print("\nTHRESHOLDS BEING TESTED:")
print(thresholds)

# ==========================================
# 9. EVALUATE EACH THRESHOLD
# ==========================================

results = []

print("\n" + "=" * 100)
print("EXPERIMENT F: FINE-GRAINED THRESHOLD ANALYSIS")
print("=" * 100)

for threshold in thresholds:

    y_pred = (y_prob >= threshold).astype(int)

    tn, fp, fn, tp = confusion_matrix(
        y_val,
        y_pred,
        labels=[0, 1]
    ).ravel()

    precision = precision_score(
        y_val,
        y_pred,
        zero_division=0
    )

    recall = recall_score(
        y_val,
        y_pred,
        zero_division=0
    )

    f1 = f1_score(
        y_val,
        y_pred,
        zero_division=0
    )

    total_cost = (
        fn * FN_COST +
        fp * FP_COST
    )

    result = {
        "threshold": float(threshold),
        "TP": int(tp),
        "FP": int(fp),
        "TN": int(tn),
        "FN": int(fn),
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "cost": int(total_cost)
    }

    results.append(result)

    print(f"\nTHRESHOLD: {threshold:.3f}")
    print("TP:", tp)
    print("FP:", fp)
    print("TN:", tn)
    print("FN:", fn)
    print("Precision:", round(precision, 6))
    print("Recall:", round(recall, 6))
    print("F1:", round(f1, 6))
    print("Total business cost: ₹", f"{total_cost:,}")

# ==========================================
# 10. FIND LOWEST COST CANDIDATE
# ==========================================

best_result = min(
    results,
    key=lambda result: result["cost"]
)

print("\n" + "=" * 100)
print("BEST FINE-GRAINED THRESHOLD")
print("=" * 100)

for key, value in best_result.items():
    print(f"{key}: {value}")

# ==========================================
# 11. COMPARE WITH PREVIOUS THRESHOLD 0.09
# ==========================================

baseline = next(
    result for result in results
    if result["threshold"] == 0.09
)

print("\n" + "=" * 100)
print("COMPARISON WITH 0.09 BASELINE")
print("=" * 100)

print("Baseline cost: ₹", f"{baseline['cost']:,}")
print("Best cost: ₹", f"{best_result['cost']:,}")
print(
    "Cost difference: ₹",
    f"{baseline['cost'] - best_result['cost']:,}"
)

print("Baseline recall:", round(baseline["recall"], 6))
print("Best recall:", round(best_result["recall"], 6))

print("\nEXPERIMENT F COMPLETED")
# ==========================================
# 12. 100% RECALL INVESTIGATION
# ==========================================

min_fraud_score = y_prob[y_val == 1].min()

recall_threshold = min_fraud_score

y_pred_100 = (
    y_prob >= recall_threshold
).astype(int)

tn, fp, fn, tp = confusion_matrix(
    y_val,
    y_pred_100,
    labels=[0, 1]
).ravel()

precision_100 = precision_score(
    y_val,
    y_pred_100,
    zero_division=0
)

recall_100 = recall_score(
    y_val,
    y_pred_100,
    zero_division=0
)

cost_100 = (
    fn * FN_COST +
    fp * FP_COST
)

print("\n100% RECALL INVESTIGATION")
print("Threshold:", recall_threshold)
print("TP:", tp)
print("FP:", fp)
print("TN:", tn)
print("FN:", fn)
print("Precision:", precision_100)
print("Recall:", recall_100)
print("Business cost: ₹", f"{cost_100:,}")
# ==========================================
# EXPERIMENT G: SCORE DISTRIBUTION ANALYSIS
# ==========================================

fraud_scores = y_prob[y_val == 1]
legitimate_scores = y_prob[y_val == 0]

quantiles = [0, 0.01, 0.05, 0.25, 0.50, 0.75, 0.95, 0.99, 1.0]

print("\nFRAUD SCORE QUANTILES")
for q, score in zip(
    quantiles,
    np.quantile(fraud_scores, quantiles)
):
    print(f"{q * 100:.0f}%: {score:.10f}")

print("\nLEGITIMATE SCORE QUANTILES")
for q, score in zip(
    quantiles,
    np.quantile(legitimate_scores, quantiles)
):
    print(f"{q * 100:.0f}%: {score:.10f}")

# Inspect fraud cases missed at threshold 0.093

missed_fraud_scores = fraud_scores[fraud_scores < 0.093]

print("\nFRAUD CASES MISSED AT 0.093")
print("Count:", len(missed_fraud_scores))
print("Scores:", np.sort(missed_fraud_scores))

print("\nEXPERIMENT G COMPLETED")