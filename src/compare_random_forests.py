import numpy as np
import joblib

from sklearn.metrics import confusion_matrix

X = np.load("data/processed/X_train_pre.npy")
y = np.load("data/processed/y_train.npy")

validation_mask = X[:, 0] >= 476

X_validation = X[validation_mask]
y_validation = y[validation_mask]

models = [
    ("V1 - Balanced", "models/random_forest_validation.joblib", 0.9),
    ("V2 - No class weighting", "models/random_forest_validation_v2.joblib", 0.8)
]

for name, path, threshold in models:

    model = joblib.load(path)

    probabilities = model.predict_proba(X_validation)[:, 1]

    predictions = (probabilities >= threshold).astype(int)

    cm = confusion_matrix(y_validation, predictions)

    tn, fp, fn, tp = cm.ravel()

    print(f"\n{name}")
    print("Threshold:", threshold)
    print("True Negatives:", tn)
    print("False Positives:", fp)
    print("False Negatives:", fn)
    print("True Positives:", tp)