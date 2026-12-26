import numpy as np
from feature_engineering import X_train, y_train, X_test, y_test

# Convert features to float32 to reduce memory usage
X_train = X_train.astype(np.float32)
X_test = X_test.astype(np.float32)

# Save prepared datasets
np.save("data/processed/X_train.npy", X_train)
np.save("data/processed/y_train.npy", y_train)
np.save("data/processed/X_test.npy", X_test)
np.save("data/processed/y_test.npy", y_test)

print("Processed data saved successfully!")