import numpy as np
import joblib
import os

from sklearn.ensemble import RandomForestClassifier

# Load pre-transaction datasets
X = np.load("data/processed/X_train_pre.npy")
y = np.load("data/processed/y_train.npy")

# Separate fraud and legitimate transactions
fraud_indices = np.where(y == 1)[0]
legitimate_indices = np.where(y == 0)[0]

# Select all fraud and a sample of legitimate transactions
rng = np.random.default_rng(42)

legitimate_sample = rng.choice(
    legitimate_indices,
    size=100000,
    replace=False
)

# Combine selected rows
selected_indices = np.concatenate([
    fraud_indices,
    legitimate_sample
])

rng.shuffle(selected_indices)

X_sample = X[selected_indices]
y_sample = y[selected_indices]

print("Sample training shape:", X_sample.shape)
print("Fraud transactions:", np.sum(y_sample == 1))
print("Legitimate transactions:", np.sum(y_sample == 0))

# Create Random Forest
model = RandomForestClassifier(
    n_estimators=50,
    max_depth=12,
    min_samples_leaf=5,
    class_weight="balanced",
    n_jobs=2,
    random_state=42
)

print("Random Forest training started...")

model.fit(X_sample, y_sample)

print("Random Forest training completed!")

# Save model
os.makedirs("models", exist_ok=True)

joblib.dump(
    model,
    "models/random_forest_pretransaction.joblib"
)

print("Random Forest model saved successfully!")