import numpy as np
import joblib
import os

from sklearn.ensemble import RandomForestClassifier

X = np.load("data/processed/X_train_pre.npy")
y = np.load("data/processed/y_train.npy")

train_mask = X[:, 0] < 476

X_train = X[train_mask]
y_train = y[train_mask]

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

model = RandomForestClassifier(
    n_estimators=50,
    max_depth=12,
    min_samples_leaf=5,
    class_weight=None,
    n_jobs=2,
    random_state=42
)

print("Training Random Forest V2...")

model.fit(X_sample, y_sample)

os.makedirs("models", exist_ok=True)

joblib.dump(
    model,
    "models/random_forest_validation_v2.joblib"
)

print("Random Forest V2 saved successfully!")