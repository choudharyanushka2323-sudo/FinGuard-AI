import numpy as np

# Load the original processed datasets
X_train = np.load("data/processed/X_train.npy")
X_test = np.load("data/processed/X_test.npy")

# Keep only pre-transaction candidate features
# Indices: 0, 1, 2, 4, 8, 9, 10, 11, 12, 13
selected_features = [0, 1, 2, 4, 8, 9, 10, 11, 12, 13]

X_train_pre = X_train[:, selected_features]
X_test_pre = X_test[:, selected_features]

print("Pre-transaction feature dataset created!")
print("Training shape:", X_train_pre.shape)
print("Testing shape:", X_test_pre.shape)
print("Number of selected features:", len(selected_features))

# Save the new feature datasets
np.save("data/processed/X_train_pre.npy", X_train_pre)
np.save("data/processed/X_test_pre.npy", X_test_pre)

print("Pre-transaction datasets saved successfully!")