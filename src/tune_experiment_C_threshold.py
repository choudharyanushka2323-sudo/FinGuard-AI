
import numpy as np

from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression

from sklearn.metrics import (
    confusion_matrix,
    precision_score,
    recall_score,
    f1_score,
    average_precision_score,
    precision_recall_curve
)

# --------------------------------------------------
# STEP 1: LOAD DATA
# --------------------------------------------------

X = np.load("data/processed/X_train_pre.npy")
y = np.load("data/processed/y_train.npy")

# --------------------------------------------------
# STEP 2: CHRONOLOGICAL SPLIT
# --------------------------------------------------

train_mask = X[:, 0] < 476
val_mask = X[:, 0] >= 476

X_train = X[train_mask]
y_train = y[train_mask]

X_val = X[val_mask]
y_val = y[val_mask]

# --------------------------------------------------
# STEP 3: EXPERIMENT C FEATURES
# Remove amount and type_DEBIT
# Retain log_amount
# --------------------------------------------------

selected_features = [0, 2, 3, 4, 5, 6, 8, 9]

X_train_exp = X_train[:, selected_features].copy()
X_val_exp = X_val[:, selected_features].copy()

# --------------------------------------------------
# STEP 4: SCALE NUMERIC FEATURES
# --------------------------------------------------

scaler = StandardScaler()

X_train_exp[:, :4] = scaler.fit_transform(
    X_train_exp[:, :4]
)

X_val_exp[:, :4] = scaler.transform(
    X_val_exp[:, :4]
)

# --------------------------------------------------
# STEP 5: TRAIN MODEL
# --------------------------------------------------

model = LogisticRegression(
    solver="saga",
    class_weight="balanced",
    max_iter=100,
    tol=1e-3,
    random_state=42
)

model.fit(X_train_exp, y_train)

# --------------------------------------------------
# STEP 6: PREDICT PROBABILITIES
# --------------------------------------------------

y_prob = model.predict_proba(X_val_exp)[:, 1]

pr_auc = average_precision_score(y_val, y_prob)

print("\nEXPERIMENT C VALIDATION PR-AUC:", pr_auc)

# --------------------------------------------------
# STEP 7: FIND THRESHOLDS FOR RECALL TARGETS
# --------------------------------------------------

precision_values, recall_values, thresholds = (
    precision_recall_curve(y_val, y_prob)
)

recall_targets = [0.95, 0.99, 1.00]

print("\nTHRESHOLD TUNING RESULTS")
print("----------------------------------")

for target in recall_targets:

    # Find thresholds that satisfy the recall target
    eligible = np.where(
        recall_values[:-1] >= target
    )[0]

    if len(eligible) == 0:
        print(f"\nNo threshold achieved {target:.0%} recall.")
        continue

    # Highest eligible threshold
    best_index = eligible[-1]
    best_threshold = thresholds[best_index]

    y_pred = (y_prob >= best_threshold).astype(int)

    cm = confusion_matrix(y_val, y_pred)

    precision = precision_score(
        y_val, y_pred, zero_division=0
    )

    recall = recall_score(
        y_val, y_pred, zero_division=0
    )

    f1 = f1_score(
        y_val, y_pred, zero_division=0
    )

    tn, fp, fn, tp = cm.ravel()

    print(f"\nTARGET RECALL: {target:.0%}")
    print("Threshold:", best_threshold)
    print("Precision:", precision)
    print("Recall:", recall)
    print("F1-score:", f1)
    print("TP:", tp)
    print("FP:", fp)
    print("TN:", tn)
    print("FN:", fn)

print("\nModel iterations:", model.n_iter_)
