import pandas as pd

df = pd.concat([
    pd.read_csv("data/processed/train.csv"),
    pd.read_csv("data/processed/validation.csv"),
    pd.read_csv("data/processed/test.csv")
], ignore_index=True)

columns_to_check = [
    "SeniorCitizen",
    "Partner",
    "Dependents",
    "MultipleLines",
    "InternetService",
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
    "Contract",
    "PaperlessBilling",
    "PaymentMethod",
    "tenure_group",
    "churn"
]

for col in columns_to_check:
    print(f"\n{col}:")
    print(df[col].value_counts(dropna=False).to_dict())