import pandas as pd

path = "data/optimization_src/optimized_assignments.csv"
df = pd.read_csv(path)

print("Shape:", df.shape)
print("\nColumns:")
print(df.columns.tolist())

print("\nBudget values:")
print(sorted(df["budget"].unique()))

print("\nOffer counts:")
print(df["offer"].value_counts())

print("\nCampaign selection counts:")
print(
    df.groupby(["budget", "offer"])
      .size()
      .reset_index(name="customers")
      .to_string(index=False)
)

print("\nProposed campaign selections:")
print(
    "d10, budget 50000:",
    len(df[(df["budget"] == 50000) & (df["offer"] == "d10")])
)
print(
    "upg, budget 30000:",
    len(df[(df["budget"] == 30000) & (df["offer"] == "upg")])
)