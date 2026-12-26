import numpy as np

files = [
    "X_train_pre.npy",
    "X_test_pre.npy",
]

for filename in files:

    X = np.load(f"data/processed/{filename}")

    print("\n" + "=" * 45)
    print("FILE:", filename)
    print("=" * 45)

    print("Shape:", X.shape)
    print("Data type:", X.dtype)

    print("NaN values:", np.isnan(X).sum())
    print("Infinite values:", np.isinf(X).sum())

    print("\nFeature-wise audit:")

    for i in range(X.shape[1]):

        column = X[:, i]

        print(
            f"Feature {i}: "
            f"min={column.min():.4f}, "
            f"max={column.max():.4f}, "
            f"unique={len(np.unique(column))}"
        )

        if np.std(column) == 0:
            print("WARNING: Constant feature detected!")