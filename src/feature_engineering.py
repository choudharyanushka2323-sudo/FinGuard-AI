import pandas as pd
import numpy as np
from pathlib import Path

# Dataset location
file_path = Path("data/raw/PS_20174392719_1491204439457_log.csv")

print("Loading PaySim dataset...")

# Load dataset
df = pd.read_csv(file_path)

print("Dataset loaded successfully!")
print("Original shape:", df.shape)

# Feature 1: Sender balance difference
df["balance_diff_orig"] = (
    df["oldbalanceOrg"]
    - df["amount"]
    - df["newbalanceOrig"]
)

print("\nSender Balance Difference:")
print(df[["oldbalanceOrg", "amount",
          "newbalanceOrig", "balance_diff_orig"]].head())


print("\nBalance Difference Analysis:")

print("Non-zero differences:")
print((df["balance_diff_orig"] != 0).sum())

print("\nBalance difference by fraud status:")

print(
    df.groupby("isFraud")["balance_diff_orig"]
    .agg(["count", "mean", "median", "min", "max"])
)

# Count meaningful balance differences
non_zero_count = (
    ~np.isclose(df["balance_diff_orig"], 0, atol=1e-6)
).sum()

print("\nMeaningful non-zero differences:", non_zero_count)

print(
    "Approximately zero differences:",
    len(df) - non_zero_count
)

# Feature 2: Destination balance difference
df["balance_diff_dest"] = (
    df["oldbalanceDest"]
    + df["amount"]
    - df["newbalanceDest"]
)

print("\nDestination Balance Difference:")

print(
    df[[
        "oldbalanceDest",
        "amount",
        "newbalanceDest",
        "balance_diff_dest"
    ]].head()
)

print("\nDestination Balance Difference Analysis:")

print(
    df.groupby("isFraud")["balance_diff_dest"]
    .agg(["count", "mean", "median", "min", "max"])
)

# Feature 3: Log transformation of transaction amount
df["log_amount"] = np.log1p(df["amount"])

print("\nLog Amount Analysis:")

print(
    df[["amount", "log_amount"]].head()
)

# Feature 4: One-Hot Encoding
df = pd.get_dummies(
    df,
    columns=["type"],
    dtype=int
)

print("\nEncoded Transaction Types:")
print(df.filter(like="type_").head())

print("\nUpdated Dataset Shape:")
print(df.shape)


print("\nTIME ANALYSIS")
print("Minimum step:", df["step"].min())
print("Maximum step:", df["step"].max())
print("Unique time steps:", df["step"].nunique())

# Calculate chronological train-test cutoff
unique_steps = sorted(df["step"].unique())

cutoff_index = int(len(unique_steps) * 0.8)
cutoff_step = unique_steps[cutoff_index]

print("\nTRAIN-TEST CUTOFF")
print("Cutoff step:", cutoff_step)
print("Total unique steps:", len(unique_steps))

# Chronological train-test split

train_df = df[df["step"] < cutoff_step].copy()

test_df = df[df["step"] >= cutoff_step].copy()

print("\nTRAINING DATA")
print("Shape:", train_df.shape)
print("Step range:", train_df["step"].min(),
      "-", train_df["step"].max())

print("\nTESTING DATA")
print("Shape:", test_df.shape)
print("Step range:", test_df["step"].min(),
      "-", test_df["step"].max())

print("\nFRAUD DISTRIBUTION IN TRAINING DATA")
print(train_df["isFraud"].value_counts())

print("\nFRAUD DISTRIBUTION IN TESTING DATA")
print(test_df["isFraud"].value_counts())

print("\nFRAUD PERCENTAGE IN TRAINING DATA")
print(train_df["isFraud"].mean() * 100)

print("\nFRAUD PERCENTAGE IN TESTING DATA")
print(test_df["isFraud"].mean() * 100)      


# Separate features and target

target_column = "isFraud"

drop_columns = [
    "isFraud",
    "isFlaggedFraud",
    "nameOrig",
    "nameDest"
]

X_train = train_df.drop(columns=drop_columns)
y_train = train_df[target_column]

X_test = test_df.drop(columns=drop_columns)
y_test = test_df[target_column]

print("\nFEATURE AND TARGET PREPARATION")
print("X_train shape:", X_train.shape)
print("y_train shape:", y_train.shape)
print("X_test shape:", X_test.shape)
print("y_test shape:", y_test.shape)

print("\nTraining features:")
print(X_train.columns.tolist())

print("\nFEATURE DATA TYPES")
print(X_train.dtypes)

print("\nMISSING VALUES IN TRAINING FEATURES")
print(X_train.isnull().sum().sum())

print("\nMISSING VALUES IN TESTING FEATURES")
print(X_test.isnull().sum().sum())

from preprocessing import preprocessing_pipeline

X_train_processed = preprocessing_pipeline.fit_transform(X_train)
X_test_processed = preprocessing_pipeline.transform(X_test)

print("Training data shape:", X_train_processed.shape)
print("Testing data shape:", X_test_processed.shape)

import pandas as pd

df = pd.read_csv(
    "data/raw/PS_20174392719_1491204439457_log.csv"
)

# Group numerical variables
numerical_cols = df.select_dtypes(
    include=["int64", "float64"]
).columns.tolist()

# Group categorical variables
categorical_cols = df.select_dtypes(
    include=["object", "category"]
).columns.tolist()

print("NUMERICAL VARIABLES:")
print(numerical_cols)

print("\nCATEGORICAL VARIABLES:")
print(categorical_cols)

print("\nGROUP COUNTS:")
print("Numerical:", len(numerical_cols))
print("Categorical:", len(categorical_cols))