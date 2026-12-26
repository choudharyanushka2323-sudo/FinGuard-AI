
import numpy as np
import joblib
import os

from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression

# 1. Load new training and validation data
X_train = np.load("data/processed/X_train_new.npy")
y_train = np.load("data/processed/y_train_new.npy")

X_val = np.load("data/processed/X_val.npy")
y_val = np.load("data/processed/y_val.npy")

print("Training data:", X_train.shape)
print("Validation data:", X_val.shape)

# 2. Scale numerical features
scaler = StandardScaler()

X_train[:, :9] = scaler.fit_transform(X_train[:, :9])
X_val[:, :9] = scaler.transform(X_val[:, :9])

print("Feature scaling completed!")

# 3. Create Logistic Regression model
model = LogisticRegression(
    solver="saga",
    class_weight="balanced",
    max_iter=100,
    tol=1e-3,
    random_state=42
)

# 4. Train model
print("Training started...")

model.fit(X_train, y_train)

print("Training completed!")

# 5. Generate validation probabilities
y_val_prob = model.predict_proba(X_val)[:, 1]

# 6. Save model and scaler separately
os.makedirs("models", exist_ok=True)

joblib.dump(
    {
        "model": model,
        "scaler": scaler
    },
    "models/logistic_regression_validation.joblib"
)

print("Validation probabilities generated!")
print("Model and scaler saved successfully!")
print("Validation probabilities shape:", y_val_prob.shape)
