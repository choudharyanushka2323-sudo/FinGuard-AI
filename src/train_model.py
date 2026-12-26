
import numpy as np
import joblib
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression

# 1. Load the saved training and testing data
X_train = np.load("data/processed/X_train.npy")
y_train = np.load("data/processed/y_train.npy")

X_test = np.load("data/processed/X_test.npy")
y_test = np.load("data/processed/y_test.npy")

print("Training data:", X_train.shape)
print("Training labels:", y_train.shape)

# 2. Scale the first 9 numerical features
# The last 5 columns are one-hot encoded transaction types.
scaler = StandardScaler()

X_train[:, :9] = scaler.fit_transform(X_train[:, :9])
X_test[:, :9] = scaler.transform(X_test[:, :9])

print("Feature scaling completed!")

# 3. Create the Logistic Regression model
model = LogisticRegression(
    solver="saga",
    class_weight="balanced",
    max_iter=100,
    tol=1e-3,
    random_state=42
)

# 4. Train the model
print("Training started...")

model.fit(X_train, y_train)

print("Training completed!")

# 5. Display basic training information
print("Model classes:", model.classes_)
print("Iterations used:", model.n_iter_)

# 6. Save the trained model and scaler
import os

os.makedirs("models", exist_ok=True)

joblib.dump(
    {"model": model, "scaler": scaler},
    "models/logistic_regression.joblib"
)

print("Model and scaler saved successfully!")
