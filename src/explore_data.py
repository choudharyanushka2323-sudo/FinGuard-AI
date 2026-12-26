
import pandas as pd
from pathlib import Path

# Dataset location
file_path = Path("data/raw/PS_20174392719_1491204439457_log.csv")

print("Loading PaySim dataset...")

# Load dataset
df = pd.read_csv(file_path)

print("\n1. FIRST 5 ROWS")
print(df.head())

print("\n2. DATASET SHAPE")
print(df.shape)

print("\n3. COLUMN NAMES")
print(df.columns.tolist())

print("\n4. MISSING VALUES")
print(df.isnull().sum())

print("\n5. FRAUD DISTRIBUTION")
print(df["isFraud"].value_counts())



print("\n6. TRANSACTION TYPES")
print(df["type"].value_counts())

print("\n7. FRAUD BY TRANSACTION TYPE")
fraud_analysis = df.groupby("type").agg(
    total_transactions=("isFraud", "count"),
    fraud_transactions=("isFraud", "sum")
)

fraud_analysis["fraud_percentage"] = (
    fraud_analysis["fraud_transactions"]
    / fraud_analysis["total_transactions"] * 100
)

print(fraud_analysis.sort_values(
    by="fraud_percentage",
    ascending=False
))

print("\n8. EXISTING SYSTEM FLAGS")
print(df["isFlaggedFraud"].value_counts())


print("\n9. TRANSACTION AMOUNT ANALYSIS")

amount_analysis = df.groupby("isFraud")["amount"].agg(
    ["count", "mean", "median", "min", "max"]
)

print(amount_analysis)

print("\n10. ACCOUNT BALANCE ANALYSIS")

balance_analysis = df.groupby("isFraud")[
    ["oldbalanceOrg", "newbalanceOrig",
     "oldbalanceDest", "newbalanceDest"]
].mean()

print(balance_analysis)

print("\n11. FRAUD BY FLAG STATUS")

print(pd.crosstab(
    df["isFlaggedFraud"],
    df["isFraud"],
    margins=True
))
