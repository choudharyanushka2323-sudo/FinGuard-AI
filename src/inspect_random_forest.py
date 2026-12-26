
import joblib

models = [
    "models/random_forest_validation.joblib",
    "models/random_forest_validation_v2.joblib"
]

for path in models:
    model = joblib.load(path)

    print("\nMODEL:", path)
    print("Trees:", model.n_estimators)
    print("Max depth:", model.max_depth)
    print("Min samples leaf:", model.min_samples_leaf)
    print("Class weight:", model.class_weight)
    print("Features:", model.n_features_in_)
    print("Classes:", model.classes_)
