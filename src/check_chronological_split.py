
import numpy as np

X = np.load("data/processed/X_train_pre.npy")
y = np.load("data/processed/y_train.npy")

train_mask = X[:, 0] < 476
val_mask = X[:, 0] >= 476

X_train = X[train_mask]
y_train = y[train_mask]

X_val = X[val_mask]
y_val = y[val_mask]

print("CHRONOLOGICAL SPLIT AUDIT")

for name, features, labels in [
    ("Training", X_train, y_train),
    ("Validation", X_val, y_val)
]:
    print(f"\n{name}")
    print("Shape:", features.shape)
    print("Step range:", features[:, 0].min(),
          "-", features[:, 0].max())
    print("Fraud:", np.sum(labels == 1))
    print("Legitimate:", np.sum(labels == 0))
    print("Fraud percentage:", labels.mean() * 100)
