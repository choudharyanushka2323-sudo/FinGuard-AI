
import numpy as np
import joblib

from sklearn.metrics import (
    precision_score,
    recall_score,
    f1_score,
    average_precision_score,
    confusion_matrix
)

# Load chronological validation data
X = np.load("data/processed/X_train_pre.npy")
y = np.load("data/processed/y_train.npy")

validation_mask = X[:, 0] >= 476

X_val = X[validation_mask]
y_val = y[validation_mask]

models = {
    "Random Forest V1": "models/random_forest_validation.joblib",
    "Random Forest V2": "models/random_forest_validation_v2.joblib"
}

thresholds = [0.3, 0.4, 0.5, 0.6, 0.7]

print("CHRONOLOGICAL RANDOM FOREST COMPARISON")
print("Validation shape:", X_val.shape)
print("Validation fraud:", np.sum(y_val == 1))

for name, path in models.items():

    model = joblib.load(path)

    probabilities = model.predict_proba(X_val)[:, 1]

    print(f"\n{'=' * 45}")
    print(name)
    print("PR-AUC:", average_precision_score(y_val, probabilities))

    for threshold in thresholds:

        predictions = (
            probabilities >= threshold
        ).astype(int)

        tn, fp, fn, tp = confusion_matrix(
            y_val, predictions, labels=[0, 1]
        ).ravel()

        precision = precision_score(
            y_val, predictions, zero_division=0
        )

        recall = recall_score(
            y_val, predictions, zero_division=0
        )

        f1 = f1_score(
            y_val, predictions, zero_division=0
        )

        cost = (fn * 1_000_000) + (fp * 100)

        print(f"\nThreshold: {threshold}")
        print("TP:", tp, "FP:", fp)
        print("TN:", tn, "FN:", fn)
        print(f"Precision: {precision:.4f}")
        print(f"Recall: {recall:.4f}")
        print(f"F1: {f1:.4f}")
        print("Business cost: ₹", cost)
