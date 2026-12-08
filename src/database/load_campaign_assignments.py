
import joblib
import pandas as pd
from pathlib import Path
from sqlalchemy import text

from connection import engine, PROJECT_ROOT


# --------------------------------------------------
# 1. Load existing optimizer output
# --------------------------------------------------

artifact_path = PROJECT_ROOT / "artifacts" / "offer_optimizer.pkl"
optimizer = joblib.load(artifact_path)

discount_df = optimizer["assignments"][50000].copy()
upgrade_df = optimizer["assignments"][30000].copy()


# --------------------------------------------------
# 2. Select customers using existing optimizer logic
# --------------------------------------------------

discount_df = discount_df[
    discount_df["offer"] == "d10"
].copy()

upgrade_df = upgrade_df[
    upgrade_df["offer"] == "upg"
].copy()

# Highest estimated net value first.
# Database UPGRADE cost is Rs 200, not optimizer's Rs 150.
upgrade_df = upgrade_df.sort_values(
    "net_value", ascending=False
).copy()

upgrade_df["database_cost"] = 200
upgrade_df["cumulative_cost"] = upgrade_df["database_cost"].cumsum()

upgrade_df = upgrade_df[
    upgrade_df["cumulative_cost"] <= 30000
].copy()


# --------------------------------------------------
# 3. Read campaigns and offers from PostgreSQL
# --------------------------------------------------

with engine.connect() as conn:
    campaigns = pd.read_sql(
        text("""
            SELECT campaign_id, budget_inr, is_synthetic
            FROM churnshield.campaigns
            WHERE campaign_id IN (1, 2)
        """),
        conn
    )

    offers = pd.read_sql(
        text("""
            SELECT offer_id, offer_code, unit_cost_inr, is_active
            FROM churnshield.offers
            WHERE offer_code IN ('DISC_10', 'UPGRADE')
        """),
        conn
    )

    existing_count = conn.execute(
        text("SELECT COUNT(*) FROM churnshield.campaign_assignments")
    ).scalar_one()

    existing_predictions = pd.read_sql(
        text("""
            SELECT customer_id, churn_probability
            FROM churnshield.churn_predictions
            WHERE model_version = 'xgb_tuned_v1'
        """),
        conn
    )


# --------------------------------------------------
# 4. Validate database records
# --------------------------------------------------

if existing_count > 0:
    raise RuntimeError(
        "campaign_assignments is not empty. "
        "Stopping to avoid duplicate assignments."
    )

if len(campaigns) != 2:
    raise ValueError("Campaign 1 and Campaign 2 were not both found.")

if not campaigns["is_synthetic"].all():
    raise ValueError("Expected both campaigns to be synthetic.")

if len(offers) != 2 or not offers["is_active"].all():
    raise ValueError("Required active offers were not found.")

campaign_budget = dict(
    zip(campaigns["campaign_id"], campaigns["budget_inr"])
)

offer_lookup = offers.set_index("offer_code").to_dict("index")

# Check that optimizer customers exist in the database.
selected_ids = set(discount_df["customerID"]) | set(upgrade_df["customerID"])

with engine.connect() as conn:
    customer_ids = pd.read_sql(
        text("""
            SELECT customer_id
            FROM churnshield.customers
        """),
        conn
    )["customer_id"]

if not selected_ids.issubset(set(customer_ids)):
    raise ValueError("Some optimizer customers are missing from customers table.")

if discount_df["customerID"].duplicated().any():
    raise ValueError("Duplicate customers found in DISC_10 selection.")

if upgrade_df["customerID"].duplicated().any():
    raise ValueError("Duplicate customers found in UPGRADE selection.")

if set(discount_df["customerID"]) & set(upgrade_df["customerID"]):
    raise ValueError("A customer appears in both campaign selections.")


# --------------------------------------------------
# 5. Build assignment records
# --------------------------------------------------

def prepare_assignments(df, campaign_id, offer_code):
    offer = offer_lookup[offer_code]
    offer_id = int(offer["offer_id"])
    database_cost = float(offer["unit_cost_inr"])

    result = pd.DataFrame({
        "campaign_id": campaign_id,
        "is_synthetic": True,
        "customer_id": df["customerID"].values,
        "offer_id": offer_id,
        "estimated_uplift": df["uplift"].values,
        "churn_probability": df["churn_score"].values,
        "clv_inr": df["clv"].values,
        "cost_inr": database_cost,
        "expected_value_inr": df["exp_value"].values,
    })

    # Recalculate net value using the actual database offer cost.
    result["net_value_inr"] = (
        result["expected_value_inr"] - result["cost_inr"]
    )

    return result


discount_assignments = prepare_assignments(
    discount_df, 1, "DISC_10"
)

upgrade_assignments = prepare_assignments(
    upgrade_df, 2, "UPGRADE"
)

assignments = pd.concat(
    [discount_assignments, upgrade_assignments],
    ignore_index=True
)


# --------------------------------------------------
# 6. Final validation
# --------------------------------------------------

if not assignments["churn_probability"].between(0, 1).all():
    raise ValueError("Invalid churn probabilities.")

if not assignments["estimated_uplift"].between(-1, 1).all():
    raise ValueError("Invalid estimated uplift.")

if assignments["clv_inr"].lt(0).any():
    raise ValueError("Invalid CLV values.")

if assignments["customer_id"].duplicated().any():
    raise ValueError("Duplicate customer assignments detected.")

campaign_costs = assignments.groupby("campaign_id")["cost_inr"].sum()

for campaign_id, total_cost in campaign_costs.items():
    if total_cost > float(campaign_budget[campaign_id]):
        raise ValueError(
            f"Campaign {campaign_id} exceeds its budget."
        )

# Check optimizer churn scores against stored test predictions.
prediction_map = existing_predictions.set_index(
    "customer_id"
)["churn_probability"]

test_rows = assignments[
    assignments["customer_id"].isin(prediction_map.index)
]

if len(test_rows):
    differences = (
        test_rows["churn_probability"].values
        - test_rows["customer_id"].map(prediction_map).values
    )

    if not (abs(differences) < 1e-5).all():
        raise ValueError(
            "Optimizer churn scores do not match saved test predictions."
        )


# --------------------------------------------------
# 7. Insert into PostgreSQL
# --------------------------------------------------

with engine.begin() as conn:
    assignments.to_sql(
        "campaign_assignments",
        con=conn,
        schema="churnshield",
        if_exists="append",
        index=False,
        chunksize=500,
        method="multi"
    )


# --------------------------------------------------
# 8. Print results
# --------------------------------------------------

print("\nCAMPAIGN ASSIGNMENTS INSERTED SUCCESSFULLY")
print("Total assignments:", len(assignments))

print("\nCampaign summary:")
print(
    assignments.groupby("campaign_id").agg(
        customers=("customer_id", "count"),
        total_cost=("cost_inr", "sum"),
        avg_uplift=("estimated_uplift", "mean"),
        avg_churn_probability=("churn_probability", "mean")
    ).to_string()
)

print("\nAll assignments marked is_synthetic = TRUE.")
