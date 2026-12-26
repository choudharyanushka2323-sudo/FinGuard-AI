
import numpy as np
import joblib

from sklearn.metrics import (
    confusion_matrix,
    precision_score,
    recall_score,
    f1_score,
    average_precision_score
)

# Load training data
X_train = np.load("data/processed/X_train_pre.npy")
y_train = np.load("data/processed/y_train.npy")

# Chronological validation split
train_mask = X_train[:, 0] < 476
val_mask = X_train[:, 0] >= 476

X_val = X_train[val_mask].copy()
y_val = y_train[val_mask]

# Load validation model
saved = joblib.load("models/pretransaction_validation_model.joblib")

model = saved["model"]
scaler = saved["scaler"]

# Scale numeric features using training-fitted scaler
X_val[:, :5] = scaler.transform(X_val[:, :5])

# Predict fraud probabilities
y_prob = model.predict_proba(X_val)[:, 1]

# Evaluate using threshold 0.5
threshold = 0.5
y_pred = (y_prob >= threshold).astype(int)

# Calculate metrics
cm = confusion_matrix(y_val, y_pred)

print("\nVALIDATION CONFUSION MATRIX")
print(cm)

print("\nVALIDATION BASELINE RESULTS")
print("Precision:", precision_score(y_val, y_pred, zero_division=0))
print("Recall:", recall_score(y_val, y_pred, zero_division=0))
print("F1-score:", f1_score(y_val, y_pred, zero_division=0))
print("PR-AUC:", average_precision_score(y_val, y_prob))
