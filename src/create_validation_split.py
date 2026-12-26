import numpy as np
from sklearn.model_selection import train_test_split

# Load training data
X_train = np.load("data/processed/X_train.npy")
y_train = np.load("data/processed/y_train.npy")

# Split training data
X_train_new, X_val, y_train_new, y_val = train_test_split(
    X_train,
    y_train,
    test_size=0.2,
    random_state=42,
    stratify=y_train
)

# Save new datasets
np.save("data/processed/X_train_new.npy", X_train_new)
np.save("data/processed/X_val.npy", X_val)
np.save("data/processed/y_train_new.npy", y_train_new)
np.save("data/processed/y_val.npy", y_val)

print("Training and validation split completed!")
print("New training shape:", X_train_new.shape)
print("Validation shape:", X_val.shape)
print("New training labels:", y_train_new.shape)
print("Validation labels:", y_val.shape)