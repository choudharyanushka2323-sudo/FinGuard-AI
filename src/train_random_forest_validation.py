import numpy as np
import joblib
import os

from sklearn.ensemble import RandomForestClassifier

# Load pre-transaction training data
X = np.load("data/processed/X_train_pre.npy")
y = np.load("data/processed/y_train.npy")

# Chronological split
train_mask = X[:, 0] < 476
validation_mask = X[:, 0] >= 476

X_train = X[train_mask]
y_train = y[train_mask]

X_validation = X[validation_mask]
y_validation = y[validation_mask]

print("Training shape:", X_train.shape)
print("Validation shape:", X_validation.shape)

# Sample training data
fraud_indices = np.where(y_train == 1)[0]
legitimate_indices = np.where(y_train == 0)[0]

rng = np.random.default_rng(42)

legitimate_sample = rng.choice(
    legitimate_indices,
    size=100000,
    replace=False
)

selected_indices = np.concatenate([
    fraud_indices,
    legitimate_sample
])

rng.shuffle(selected_indices)

X_sample = X_train[selected_indices]
y_sample = y_train[selected_indices]

print("Sample training shape:", X_sample.shape)
print("Sample fraud cases:", np.sum(y_sample == 1))

# Train Random Forest
model = RandomForestClassifier(
    n_estimators=50,
    max_depth=12,
    min_samples_leaf=5,
    class_weight="balanced",
    n_jobs=2,
    random_state=42
)

print("Validation Random Forest training started...")
model.fit(X_sample, y_sample)

print("Training completed!")

# Save validation model
os.makedirs("models", exist_ok=True)

joblib.dump(
    model,
    "models/random_forest_validation.joblib"
)

print("Validation Random Forest saved successfully!")