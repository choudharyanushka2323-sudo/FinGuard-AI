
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

# --------------------------------------------------
# STEP 1: LOAD DATA
# --------------------------------------------------

X = np.load("data/processed/X_train_pre.npy")
y = np.load("data/processed/y_train.npy")

# --------------------------------------------------
# STEP 2: CHRONOLOGICAL TRAIN / VALIDATION SPLIT
# --------------------------------------------------

train_mask = X[:, 0] < 476
val_mask = X[:, 0] >= 476

X_train = X[train_mask]
y_train = y[train_mask]

X_val = X[val_mask]
y_val = y[val_mask]

# --------------------------------------------------
# STEP 3: REMOVE log_amount
# Original index 4 = log_amount
# --------------------------------------------------

selected_features = [0, 1, 2, 3, 5, 6, 7, 8, 9]

X_train_exp = X_train[:, selected_features].copy()
X_val_exp = X_val[:, selected_features].copy()

print("Training shape:", X_train_exp.shape)
print("Validation shape:", X_val_exp.shape)

# --------------------------------------------------
# STEP 4: SCALE NUMERIC FEATURES
# The first four columns are numeric
# --------------------------------------------------

scaler = StandardScaler()

X_train_exp[:, :4] = scaler.fit_transform(
    X_train_exp[:, :4]
)

X_val_exp[:, :4] = scaler.transform(
    X_val_exp[:, :4]
)

# --------------------------------------------------
# STEP 5: TRAIN LOGISTIC REGRESSION
# Keep baseline hyperparameters unchanged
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
# STEP 6: PREDICT FRAUD PROBABILITIES
# --------------------------------------------------

y_prob = model.predict_proba(X_val_exp)[:, 1]

threshold = 0.5
y_pred = (y_prob >= threshold).astype(int)

# --------------------------------------------------
# STEP 7: EVALUATE MODEL
# --------------------------------------------------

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

pr_auc = average_precision_score(y_val, y_prob)

print("\nEXPERIMENT A: WITHOUT log_amount")
print("----------------------------------")

print("Confusion Matrix:")
print(cm)

print("Precision:", precision)
print("Recall:", recall)
print("F1-score:", f1)
print("PR-AUC:", pr_auc)

print("Iterations:", model.n_iter_)
