import numpy as np
import joblib
import os

from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression

# Load pre-transaction training data
X = np.load("data/processed/X_train_pre.npy")
y = np.load("data/processed/y_train.npy")

# Split using transaction time
train_mask = X[:, 0] < 476
validation_mask = X[:, 0] >= 476

X_train = X[train_mask].copy()
y_train = y[train_mask]

X_validation = X[validation_mask].copy()
y_validation = y[validation_mask]

print("Training shape:", X_train.shape)
print("Validation shape:", X_validation.shape)

# Scale numeric features
scaler = StandardScaler()

X_train[:, :5] = scaler.fit_transform(X_train[:, :5])
X_validation[:, :5] = scaler.transform(X_validation[:, :5])

# Train model
model = LogisticRegression(
    solver="saga",
    class_weight="balanced",
    max_iter=100,
    tol=1e-3,
    random_state=42
)

print("Validation model training started...")
model.fit(X_train, y_train)

print("Validation model training completed!")

# Save separately
os.makedirs("models", exist_ok=True)

joblib.dump(
    {"model": model, "scaler": scaler},
    "models/pretransaction_validation_model.joblib"
)

print("Validation model saved successfully!")