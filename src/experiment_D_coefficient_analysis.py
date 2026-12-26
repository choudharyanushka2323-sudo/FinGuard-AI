
import numpy as np
from pathlib import Path
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression

# ==========================================
# 1. LOAD DATA
# ==========================================

ROOT = Path(__file__).resolve().parents[1]

X = np.load(ROOT / "data/processed/X_train_pre.npy")
y = np.load(ROOT / "data/processed/y_train.npy")

print("DATA LOADED")
print("Feature matrix:", X.shape)
print("Target:", y.shape)

# ==========================================
# 2. CHRONOLOGICAL SPLIT
# ==========================================

train_mask = X[:, 0] < 476
val_mask = X[:, 0] >= 476

X_train = X[train_mask]
y_train = y[train_mask]

X_val = X[val_mask]
y_val = y[val_mask]

print("\nCHRONOLOGICAL SPLIT")
print("Training:", X_train.shape)
print("Validation:", X_val.shape)

# ==========================================
# 3. FEATURE SELECTION
# ==========================================

feature_names = [
    "step",
    "oldbalanceOrg",
    "newbalanceOrig",
    "log_amount",
    "type_CASH_IN",
    "type_CASH_OUT",
    "type_TRANSFER",
    "type_DEBIT"
]

selected_indices = [0, 2, 3, 4, 5, 6, 8, 9]

X_train_selected = X_train[:, selected_indices]
X_val_selected = X_val[:, selected_indices]

# ==========================================
# 4. DEFINE MODELS
# ==========================================

experiments = {
    "Baseline": list(range(8)),
    "Without_TRANSFER": [0, 1, 2, 3, 4, 5, 7]
}

# ==========================================
# 5. TRAIN AND INSPECT COEFFICIENTS
# ==========================================

for experiment_name, indices in experiments.items():

    print("\n" + "=" * 60)
    print("MODEL:", experiment_name)
    print("=" * 60)

    names = [feature_names[i] for i in indices]

    X_tr = X_train_selected[:, indices].copy()
    X_va = X_val_selected[:, indices].copy()

    # Scale numeric features only
    scaler = StandardScaler()

    X_tr[:, :4] = scaler.fit_transform(X_tr[:, :4])
    X_va[:, :4] = scaler.transform(X_va[:, :4])

    # Train Logistic Regression
    model = LogisticRegression(
        solver="saga",
        class_weight="balanced",
        max_iter=100,
        tol=1e-3,
        random_state=42
    )

    model.fit(X_tr, y_train)

    print("Iterations:", model.n_iter_[0])
    print("Intercept:", model.intercept_[0])

    # ======================================
    # 6. EXTRACT COEFFICIENTS
    # ======================================

    coefficients = model.coef_[0]

    print("\nFEATURE COEFFICIENTS")
    print("-" * 60)

    results = sorted(
        zip(names, coefficients),
        key=lambda item: abs(item[1]),
        reverse=True
    )

    for name, coefficient in results:

        odds_ratio = np.exp(np.clip(coefficient, -50, 50))

        if coefficient > 0:
            direction = "INCREASES fraud score"
        elif coefficient < 0:
            direction = "DECREASES fraud score"
        else:
            direction = "NO linear contribution"

        print(
            f"{name:20s} "
            f"Coefficient: {coefficient:10.5f} "
            f"Odds Ratio: {odds_ratio:10.5f} "
            f"{direction}"
        )

    # ======================================
    # 7. VALIDATION PREDICTION DISTRIBUTION
    # ======================================

    probabilities = model.predict_proba(X_va)[:, 1]

    print("\nAVERAGE FRAUD SCORE BY TRANSACTION TYPE")

    # Original validation features:
    # CASH_IN index 5, CASH_OUT index 6,
    # PAYMENT index 7, TRANSFER index 8,
    # DEBIT index 9

    transaction_types = {
        "CASH_IN": 5,
        "CASH_OUT": 6,
        "PAYMENT": 7,
        "TRANSFER": 8,
        "DEBIT": 9
    }

    for transaction, column_index in transaction_types.items():

        mask = X_val[:, column_index] == 1

        if mask.sum() == 0:
            continue

        average_score = probabilities[mask].mean()

        print(
            f"{transaction:12s} "
            f"Average fraud score: {average_score:.6f} "
            f"Transactions: {mask.sum()}"
        )


    print("\nVALIDATION SCORE DISTRIBUTION")
    print("Minimum:", probabilities.min())
    print("Maximum:", probabilities.max())
    print("Mean:", probabilities.mean())
    print("Median:", np.median(probabilities))

print("\nEXPERIMENT D COMPLETED")
