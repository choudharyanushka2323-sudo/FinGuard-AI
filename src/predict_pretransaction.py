
import numpy as np
import joblib

from pathlib import Path
from functools import lru_cache


# ==========================================
# 1. CONFIGURATION
# ==========================================

BASE_DIR = Path(__file__).resolve().parent.parent

MODEL_PATH = (
    BASE_DIR
    / "models"
    / "logistic_regression_pretransaction.joblib"
)

THRESHOLD = 0.0094

TRANSACTION_TYPES = [
    "CASH_IN",
    "CASH_OUT",
    "DEBIT",
    "PAYMENT",
    "TRANSFER"
]


# ==========================================
# 2. LOAD TRAINED MODEL
# ==========================================

@lru_cache(maxsize=1)
def load_model():

    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Model file not found: {MODEL_PATH}"
        )

    saved = joblib.load(MODEL_PATH)

    model = saved["model"]
    scaler = saved["scaler"]

    if model.n_features_in_ != 10:
        raise ValueError(
            "Expected a model trained with 10 features."
        )

    return model, scaler


# ==========================================
# 3. BUILD TRANSACTION FEATURES
# ==========================================

def build_features(
    step,
    amount,
    oldbalance_org,
    oldbalance_dest,
    transaction_type
):

    transaction_type = str(
        transaction_type
    ).strip().upper()

    if transaction_type not in TRANSACTION_TYPES:
        raise ValueError(
            f"Invalid transaction type: {transaction_type}"
        )

    try:
        step = float(step)
        amount = float(amount)
        oldbalance_org = float(oldbalance_org)
        oldbalance_dest = float(oldbalance_dest)

    except (TypeError, ValueError):
        raise ValueError(
            "Transaction values must be numeric."
        )

    values = [
        step,
        amount,
        oldbalance_org,
        oldbalance_dest
    ]

    if not np.all(np.isfinite(values)):
        raise ValueError(
            "Transaction values must be finite."
        )

    if step < 0 or not step.is_integer():
        raise ValueError(
            "Step must be a non-negative integer."
        )

    if amount < 0:
        raise ValueError(
            "Amount cannot be negative."
        )

    if oldbalance_org < 0 or oldbalance_dest < 0:
        raise ValueError(
            "Balances cannot be negative."
        )

    # Feature 1-5:
    # step, amount, oldbalanceOrg,
    # oldbalanceDest, log_amount

    log_amount = np.log1p(amount)

    numeric_features = [
        step,
        amount,
        oldbalance_org,
        oldbalance_dest,
        log_amount
    ]

    # Feature 6-10:
    # One-hot transaction type

    transaction_flags = [
        int(transaction_type == t)
        for t in TRANSACTION_TYPES
    ]

    features = np.array(
        [numeric_features + transaction_flags],
        dtype=float
    )

    return features


# ==========================================
# 4. PREDICT TRANSACTION
# ==========================================

def predict_transaction(
    step,
    amount,
    oldbalance_org,
    oldbalance_dest,
    transaction_type
):

    model, scaler = load_model()

    features = build_features(
        step=step,
        amount=amount,
        oldbalance_org=oldbalance_org,
        oldbalance_dest=oldbalance_dest,
        transaction_type=transaction_type
    )

    # Scale first five numerical features only

    features[:, :5] = scaler.transform(
        features[:, :5]
    )

    # Calculate fraud probability

    fraud_probability = float(
        model.predict_proba(features)[0, 1]
    )

    # Apply selected validation threshold

    prediction = (
        "FRAUD"
        if fraud_probability >= THRESHOLD
        else "LEGITIMATE"
    )

    return {
        "prediction": prediction,
        "fraud_probability": fraud_probability,
        "fraud_probability_percent": round(
            fraud_probability * 100, 2
        ),
        "threshold": THRESHOLD,
        "transaction_type": transaction_type.upper()
    }


# ==========================================
# 5. RUN SAMPLE PREDICTION
# ==========================================

if __name__ == "__main__":

    print("\nFINGUARD AI - PREDICTION PIPELINE")
    print("--------------------------------")

    result = predict_transaction(
        step=100,
        amount=5000,
        oldbalance_org=10000,
        oldbalance_dest=2000,
        transaction_type="TRANSFER"
    )

    print("\nSAMPLE TRANSACTION RESULT")

    for key, value in result.items():
        print(f"{key}: {value}")

    print("\nPREDICTION PIPELINE COMPLETED")
