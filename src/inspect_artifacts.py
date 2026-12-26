
from pathlib import Path
import numpy as np
import joblib

ROOT = Path(__file__).resolve().parent.parent

print("\n========== DATASETS ==========")

data_dir = ROOT / "data" / "processed"

for path in sorted(data_dir.glob("*.npy")):
    arr = np.load(path, mmap_mode="r")
    print(
        f"{path.name}: "
        f"shape={arr.shape}, dtype={arr.dtype}"
    )

print("\n========== SAVED MODELS ==========")

model_dir = ROOT / "models"

for path in sorted(model_dir.glob("*.joblib")):
    model = joblib.load(path)

    print(f"\nModel: {path.name}")
    print("Type:", type(model).__name__)
    print("Features:", getattr(model, "n_features_in_", "Unknown"))
    print("Feature names:", getattr(model, "feature_names_in_", "Not stored"))
    print("Classes:", getattr(model, "classes_", "Unknown"))


print("\n========== LOGISTIC REGRESSION DETAILS ==========")

for filename in [
    "logistic_regression_pretransaction.joblib",
    "pretransaction_validation_model.joblib",
    "logistic_regression_validation.joblib",
]:
    path = model_dir / filename
    artifact = joblib.load(path)

    print(f"\nFile: {filename}")

    if isinstance(artifact, dict):
        for key, value in artifact.items():
            print(f"\nKey: {key}")
            print("Type:", type(value).__name__)

            if hasattr(value, "n_features_in_"):
                print("Features:", value.n_features_in_)

            if hasattr(value, "classes_"):
                print("Classes:", value.classes_)

            if isinstance(value, (int, float, str, bool)):
                print("Value:", value)
            elif isinstance(value, (list, tuple)):
                print("Value:", value[:15])
    else:
        print("Not a dictionary:", type(artifact).__name__)
