
import numpy as np

# Load the original, unscaled saved arrays
X = np.load("data/processed/X_train.npy")
y = np.load("data/processed/y_train.npy")

# Split chronologically using the transaction step
validation_start_step = 476

train_mask = X[:, 0] < validation_start_step
validation_mask = X[:, 0] >= validation_start_step

print("Training period: steps 1–475")
print("Validation period: steps 476–594")

print("\nTraining transactions:", train_mask.sum())
print("Validation transactions:", validation_mask.sum())

print("\nTraining fraud cases:", (y[train_mask] == 1).sum())
print("Validation fraud cases:", (y[validation_mask] == 1).sum())

print("\nTraining fraud percentage:",
      round(y[train_mask].mean() * 100, 4), "%")

print("Validation fraud percentage:",
      round(y[validation_mask].mean() * 100, 4), "%")
