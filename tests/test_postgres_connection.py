import pandas as pd

files = [
    "data/processed/train.csv",
    "data/processed/validation.csv",
    "data/processed/test.csv"
]

df = pd.concat(
    [pd.read_csv(file) for file in files],
    ignore_index=True
)

print("Total rows:", len(df))

print("\nMissing values:")
print(df.isnull().sum().to_string())

print("\nNumeric column ranges:")
numeric_columns = [
    "tenure",
    "MonthlyCharges",
    "TotalCharges",
    "avg_monthly_spend",
    "charge_gap",
    "total_service_count",
    "churn"
]

print(df[numeric_columns].describe().to_string())

print("\nDuplicate customer IDs:", df["customerID"].duplicated().sum())