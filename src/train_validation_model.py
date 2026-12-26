
import numpy as np
import joblib
import os

from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression

# 1. Load original training data
X = np.load("data/processed/X_train.npy")
y = np.load("data/processed/y_train.npy")

# 2. Create chronological split
train_mask = X[:, 0] < 476
validation_mask = X[:, 0] >= 476

X_train = X[train_mask].copy()
y_train = y[train_mask]

X_validation = X[validation_mask].copy()
y_validation = y[validation_mask]

# 3. Scale numerical features
scaler = StandardScaler()

X_train[:, :9] = scaler.fit_transform(X_train[:, :9])
X_validation[:, :9] = scaler.transform(X_validation[:, :9])

# 4. Create Logistic Regression model
model = LogisticRegression(
    solver="saga",
    class_weight="balanced",
    max_iter=100,
    tol=1e-3,
    random_state=42
)

# 5. Train using only the earlier period
print("Training validation model...")

model.fit(X_train, y_train)

print("Training completed!")
print("Iterations:", model.n_iter_)

# 6. Save model and scaler
os.makedirs("models", exist_ok=True)

joblib.dump(
    {"model": model, "scaler": scaler},
    "models/validation_model.joblib"
)

print("Validation model saved successfully!")
