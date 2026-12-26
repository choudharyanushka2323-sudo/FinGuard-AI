
import numpy as np

files = [
    "X_train.npy",
    "X_train_pre.npy",
    "X_test.npy",
    "X_test_pre.npy",
    "X_val.npy",
]

for filename in files:
    X = np.load(f"data/processed/{filename}")

    print(f"\n{filename}")
    print("Shape:", X.shape)
    print("Data type:", X.dtype)
    print("First column min:", X[:, 0].min())
    print("First column max:", X[:, 0].max())
    print("First column unique count:", len(np.unique(X[:, 0])))

y_files = [
    "y_train.npy",
    "y_val.npy",
    "y_test.npy",
]

for filename in y_files:
    y = np.load(f"data/processed/{filename}")

    print(f"\n{filename}")
    print("Shape:", y.shape)
    print("Fraud:", np.sum(y == 1))
    print("Legitimate:", np.sum(y == 0))
