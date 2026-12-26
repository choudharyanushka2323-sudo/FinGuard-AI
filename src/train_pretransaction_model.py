import numpy as np
import joblib
import os

from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression

# Load pre-transaction datasets
X_train = np.load("data/processed/X_train_pre.npy")
y_train = np.load("data/processed/y_train.npy")

# Load test dataset
X_test = np.load("data/processed/X_test_pre.npy")

print("Training data:", X_train.shape)
print("Training labels:", y_train.shape)
print("Test data:", X_test.shape)

# Scale numeric features
# First 5 columns are numeric
scaler = StandardScaler()

X_train[:, :5] = scaler.fit_transform(X_train[:, :5])
X_test[:, :5] = scaler.transform(X_test[:, :5])

print("Feature scaling completed!")

# Create Logistic Regression model
model = LogisticRegression(
    solver="saga",
    class_weight="balanced",
    max_iter=100,
    tol=1e-3,
    random_state=42
)

print("Training started...")
model.fit(X_train, y_train)

print("Training completed!")

# Save model and scaler separately
os.makedirs("models", exist_ok=True)

joblib.dump(
    {"model": model, "scaler": scaler},
    "models/logistic_regression_pretransaction.joblib"
)

print("Pre-transaction model saved successfully!")