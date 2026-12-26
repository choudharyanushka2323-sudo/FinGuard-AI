
import numpy as np

from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    confusion_matrix,
    precision_score,
    recall_score,
    f1_score,
    average_precision_score
)

# ==================================================
# 1. LOAD DATA
# ==================================================

print("\nLOADING FINGUARD AI DATA")

X = np.load("data/processed/X_train_pre.npy")
y = np.load("data/processed/y_train.npy")

print("Feature matrix shape:", X.shape)
print("Target shape:", y.shape)

assert X.shape[0] == y.shape[0], "X and y size mismatch"

# Original feature order in X_train_pre
pre_feature_names = [
    "step",
    "amount",
    "oldbalanceOrg",
    "newbalanceOrig",
    "log_amount",
    "type_CASH_IN",
    "type_CASH_OUT",
    "type_PAYMENT",
    "type_TRANSFER",
    "type_DEBIT"
]

assert X.shape[1] == len(pre_feature_names), (
    "Feature count does not match feature names. "
    "Verify preprocessing."
)

# ==================================================
# 2. CHRONOLOGICAL SPLIT
# ==================================================

print("\nCREATING CHRONOLOGICAL SPLIT")

train_mask = X[:, 0] < 476
val_mask = X[:, 0] >= 476

X_train = X[train_mask]
y_train = y[train_mask]

X_val = X[val_mask]
y_val = y[val_mask]

print("Training samples:", len(X_train))
print("Validation samples:", len(X_val))

print("Training fraud cases:", int(y_train.sum()))
print("Validation fraud cases:", int(y_val.sum()))

# ==================================================
# 3. FEATURE SELECTION
# ==================================================

# Selected original column indices
selected_features = [0, 2, 3, 4, 5, 6, 8, 9]

feature_names = [
    pre_feature_names[i] for i in selected_features
]

X_train_base = X_train[:, selected_features].copy()
X_val_base = X_val[:, selected_features].copy()

print("\nSELECTED FEATURES")

for i, name in enumerate(feature_names):
    print(f"{i}: {name}")

# ==================================================
# 4. ABLATION CONFIGURATIONS
# ==================================================

experiments = {
    "Baseline": [
        0, 1, 2, 3, 4, 5, 6, 7
    ],

    "Without_CASH_OUT": [
        0, 1, 2, 3, 4, 6, 7
    ],

    "Without_TRANSFER": [
        0, 1, 2, 3, 4, 5, 7
    ],

    "Without_Both": [
        0, 1, 2, 3, 4, 7
    ]
}

print("\nVERIFYING ABLATION CONFIGURATIONS")
print("----------------------------------")

for name, indices in experiments.items():

    removed = [
        feature_names[i]
        for i in range(len(feature_names))
        if i not in indices
    ]

    print(f"{name} removes: {removed}")

# ==================================================
# 5. RUN ABLATION EXPERIMENTS
# ==================================================

results = []

for experiment_name, keep_indices in experiments.items():

    print(f"\nRUNNING: {experiment_name}")

    X_train_exp = X_train_base[:, keep_indices].copy()
    X_val_exp = X_val_base[:, keep_indices].copy()

    # Scale numeric features only
    scaler = StandardScaler()

    X_train_exp[:, :4] = scaler.fit_transform(
        X_train_exp[:, :4]
    )

    X_val_exp[:, :4] = scaler.transform(
        X_val_exp[:, :4]
    )

    # Logistic Regression
    model = LogisticRegression(
        solver="saga",
        class_weight="balanced",
        max_iter=100,
        tol=1e-3,
        random_state=42
    )

    model.fit(X_train_exp, y_train)
    print("Iterations used:", model.n_iter_[0])

    # Validation probabilities
    y_prob = model.predict_proba(X_val_exp)[:, 1]

    # Target approximately 95% validation recall
    fraud_probabilities = y_prob[y_val == 1]

    threshold = np.quantile(
        fraud_probabilities,
        0.05
    )

    y_pred = (y_prob >= threshold).astype(int)

    # Confusion matrix
    tn, fp, fn, tp = confusion_matrix(
        y_val,
        y_pred,
        labels=[0, 1]
    ).ravel()

    # Evaluation metrics
    precision = precision_score(
        y_val,
        y_pred,
        zero_division=0
    )

    recall = recall_score(
        y_val,
        y_pred,
        zero_division=0
    )

    f1 = f1_score(
        y_val,
        y_pred,
        zero_division=0
    )

    pr_auc = average_precision_score(
        y_val,
        y_prob
    )

    results.append({
        "Experiment": experiment_name,
        "Threshold": float(threshold),
        "TN": int(tn),
        "FP": int(fp),
        "FN": int(fn),
        "TP": int(tp),
        "Precision": precision,
        "Recall": recall,
        "F1": f1,
        "PR-AUC": pr_auc
    })

    print("\nRESULTS")
    print("Threshold:", threshold)
    print("TN:", tn)
    print("FP:", fp)
    print("FN:", fn)
    print("TP:", tp)
    print("Precision:", precision)
    print("Recall:", recall)
    print("F1:", f1)
    print("PR-AUC:", pr_auc)

# ==================================================
# 6. FINAL ABLATION COMPARISON
# ==================================================

print("\n\nFINAL ABLATION COMPARISON")
print("=" * 65)

for result in results:

    print(f"\n{result['Experiment']}")

    for metric, value in result.items():

        if metric == "Experiment":
            continue

        print(f"{metric}: {value}")

# ==================================================
# 7. FEATURE DISTRIBUTION INVESTIGATION
# ==================================================

print("\n\nFEATURE DISTRIBUTION BY FRAUD CLASS")
print("=" * 65)

for split_name, X_part, y_part in [
    ("TRAIN", X_train, y_train),
    ("VALIDATION", X_val, y_val)
]:

    print(f"\n{split_name} DISTRIBUTION")
    print("-" * 45)

    for class_label in [0, 1]:

        class_data = X_part[y_part == class_label]

        print(
            f"\nFraud class {class_label} "
            f"(samples: {len(class_data)})"
        )

        for i, feature in enumerate(pre_feature_names):

            mean_value = np.mean(class_data[:, i])

            print(
                f"{feature}: {mean_value:.6f}"
            )

print("\nEXPERIMENT C COMPLETED")
