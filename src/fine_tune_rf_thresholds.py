
import numpy as np
import joblib

from sklearn.metrics import confusion_matrix

X = np.load("data/processed/X_train_pre.npy")
y = np.load("data/processed/y_train.npy")

mask = X[:, 0] >= 476
X_val = X[mask]
y_val = y[mask]

models = {
    "RF V1": "models/random_forest_validation.joblib",
    "RF V2": "models/random_forest_validation_v2.joblib"
}

cost_fn = 1_000_000
cost_fp = 100

for name, path in models.items():

    model = joblib.load(path)
    probabilities = model.predict_proba(X_val)[:, 1]

    results = []

    for threshold in np.arange(0.05, 0.951, 0.01):

        predictions = (
            probabilities >= threshold
        ).astype(int)

        tn, fp, fn, tp = confusion_matrix(
            y_val, predictions, labels=[0, 1]
        ).ravel()

        total_cost = fn * cost_fn + fp * cost_fp

        results.append((
            total_cost,
            threshold,
            tp,
            fp,
            fn,
            tn
        ))

    results.sort()

    print(f"\n{name} — TOP 5 THRESHOLDS")

    for cost, threshold, tp, fp, fn, tn in results[:5]:

        print(
            f"Threshold: {threshold:.2f} | "
            f"TP: {tp} | FP: {fp} | "
            f"FN: {fn} | TN: {tn} | "
            f"Cost: ₹{cost:,}"
        )
