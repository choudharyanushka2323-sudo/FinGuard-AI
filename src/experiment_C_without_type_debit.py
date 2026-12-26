
import numpy as np

from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression

from sklearn.metrics import (
    confusion_matrix,
    precision_score,
    recall_score,
    f1_score,
    average_precision_score
)

# STEP 1: LOAD DATA
X = np.load("data/processed/X_train_pre.npy")
y = np.load("data/processed/y_train.npy")

# STEP 2: CHRONOLOGICAL SPLIT
train_mask = X[:, 0] < 476
val_mask = X[:, 0] >= 476

X_train = X[train_mask]
y_train = y[train_mask]

X_val = X[val_mask]
y_val = y[val_mask]

# STEP 3: SELECT FEATURES
# Remove amount (index 1)
# Remove type_DEBIT (index 7)
# Retain log_amount (index 4)

selected_features = [0, 2, 3, 4, 5, 6, 8, 9]

X_train_exp = X_train[:, selected_features].copy()
X_val_exp = X_val[:, selected_features].copy()

print("Training shape:", X_train_exp.shape)
print("Validation shape:", X_val_exp.shape)

# STEP 4: SCALE NUMERIC FEATURES
# First four columns are numeric

scaler = StandardScaler()

X_train_exp[:, :4] = scaler.fit_transform(
    X_train_exp[:, :4]
)

X_val_exp[:, :4] = scaler.transform(
    X_val_exp[:, :4]
)

# STEP 5: TRAIN MODEL
model = LogisticRegression(
    solver="saga",
    class_weight="balanced",
    max_iter=100,
    tol=1e-3,
    random_state=42
)

model.fit(X_train_exp, y_train)

# STEP 6: PREDICT PROBABILITIES
y_prob = model.predict_proba(X_val_exp)[:, 1]

threshold = 0.5
y_pred = (y_prob >= threshold).astype(int)

# STEP 7: EVALUATE MODEL
# STEP 7: EVALUATE AT 95% RECALL THRESHOLD

threshold = 0.4940512

y_pred = (y_prob >= threshold).astype(int)

cm = confusion_matrix(y_val, y_pred)

tn, fp, fn, tp = cm.ravel()

print("\nCONFUSION MATRIX AT 95% RECALL")
print("----------------------------------")

print("True Negatives:", tn)
print("False Positives:", fp)
print("False Negatives:", fn)
print("True Positives:", tp)

print("Precision:", precision_score(
    y_val, y_pred, zero_division=0
))

print("Recall:", recall_score(
    y_val, y_pred, zero_division=0
))

print("F1-score:", f1_score(
    y_val, y_pred, zero_division=0
))

print("PR-AUC:", average_precision_score(y_val, y_prob))
import pandas as pd

df = pd.DataFrame(
    X_val_exp,
    columns=[
        "step",
        "oldbalanceOrg",
        "newbalanceOrig",
        "log_amount",
        "type_CASH_IN",
        "type_CASH_OUT",
        "type_PAYMENT",
        "type_TRANSFER"
    ]
)

df["fraud"] = y_val

print("\nFEATURE DISTRIBUTION ANALYSIS")
print(df.groupby("fraud").mean().T)
print("\nLOG AMOUNT DISTRIBUTION")

print(
    df.groupby("fraud")["log_amount"]
    .describe()
)
# STEP 8: INVESTIGATE FALSE POSITIVES

fp_mask = (y_val == 0) & (y_pred == 1)

false_positives = X_val_exp[fp_mask]

fp_df = pd.DataFrame(
    false_positives,
    columns=[
        "step",
        "oldbalanceOrg",
        "newbalanceOrig",
        "log_amount",
        "type_CASH_IN",
        "type_CASH_OUT",
        "type_PAYMENT",
        "type_TRANSFER"
    ]
)

print("\nFALSE POSITIVE FEATURE ANALYSIS")
print(fp_df.describe().T)
# STEP 9: FALSE POSITIVES BY TRANSACTION TYPE

type_columns = [
    "type_CASH_IN",
    "type_CASH_OUT",
    "type_PAYMENT",
    "type_TRANSFER"
]

print("\nFALSE POSITIVES BY TRANSACTION TYPE")

for col in type_columns:
    count = (fp_df[col] == 1).sum()

    print(f"{col}: {count}")

print("\nALL LEGITIMATE TRANSACTIONS BY TYPE")

legitimate_df = df[df["fraud"] == 0]

for col in type_columns:
    count = (legitimate_df[col] == 1).sum()

    print(f"{col}: {count}")

from sklearn.metrics import confusion_matrix

print("\nCONFUSION MATRIX BY TRANSACTION TYPE")

for col in type_columns:

    mask = df[col].to_numpy() == 1

    actual = y_val[mask]
    predicted = y_pred[mask]

    tn, fp, fn, tp = confusion_matrix(
        actual,
        predicted,
        labels=[0, 1]
    ).ravel()

    print(f"\n{col}")
    print("TN:", tn)
    print("FP:", fp)
    print("FN:", fn)
    print("TP:", tp)

    print("Precision:", round(
        tp / (tp + fp), 4
    ) if tp + fp else 0)

    print("Recall:", round(
        tp / (tp + fn), 4
    ) if tp + fn else 0)

print("\nPREDICTED PROBABILITY DISTRIBUTION BY TYPE")

for col in type_columns:

    mask = df[col].to_numpy() == 1

    for label, name in [(0, "Legitimate"), (1, "Fraud")]:

        probabilities = y_prob[mask & (y_val == label)]

        if len(probabilities) > 0:
            print(f"\n{col} - {name}")

            print(
                np.percentile(
                    probabilities,
                    [25, 50, 75, 90, 95, 99]
                )
            )

print("\nTHRESHOLD ANALYSIS BY TRANSACTION TYPE")

thresholds = [0.50, 0.55, 0.60, 0.65, 0.70,
              0.75, 0.80, 0.85, 0.90]

for col in ["type_CASH_OUT", "type_TRANSFER"]:

    mask = df[col].to_numpy() == 1

    actual = y_val[mask]
    probabilities = y_prob[mask]

    print(f"\n{col}")

    for threshold in thresholds:

        predicted = (probabilities >= threshold).astype(int)

        tn, fp, fn, tp = confusion_matrix(
            actual,
            predicted,
            labels=[0, 1]
        ).ravel()

        recall = tp / (tp + fn) if tp + fn else 0
        fpr = fp / (fp + tn) if fp + tn else 0

        print(
            f"Threshold: {threshold:.2f} | "
            f"FP: {fp} | FN: {fn} | "
            f"Recall: {recall:.4f} | "
            f"FPR: {fpr:.4f}"
        )