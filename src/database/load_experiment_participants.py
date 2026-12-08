
import pandas as pd
from sqlalchemy import text

from connection import engine


# --------------------------------------------------
# PATHS AND OFFER MAPPING
# --------------------------------------------------

PILOT_FILE = "data/campaign_simulation/synthetic_campaign_multi_arm.csv"
STRATEGY_FILE = "data/experiments/campaign_experiment_results.csv"

OFFER_IDS = {
    "d10": 7,
    "d20": 8,
    "upg": 11,
}

PILOT_OFFER_IDS = {
    "10% discount": 7,
    "20% discount": 8,
    "service upgrade": 11,
}


# --------------------------------------------------
# LOAD SOURCE DATA
# --------------------------------------------------

pilot = pd.read_csv(PILOT_FILE)
strategy = pd.read_csv(STRATEGY_FILE)

required_pilot = {
    "customerID", "arm", "retained", "churn_score"
}
required_strategy = {
    "customerID", "offer", "cost", "clv",
    "churn_score", "strategy", "budget",
    "treated", "retained"
}

if not required_pilot.issubset(pilot.columns):
    raise ValueError("Pilot CSV is missing required columns.")

if not required_strategy.issubset(strategy.columns):
    raise ValueError("Strategy CSV is missing required columns.")

if len(pilot) != 7043:
    raise ValueError(f"Expected 7043 pilot rows, found {len(pilot)}.")

if len(strategy) != 3508:
    raise ValueError(
        f"Expected 3508 strategy rows, found {len(strategy)}."
    )

if pilot["customerID"].duplicated().any():
    raise ValueError("Duplicate customer IDs in pilot data.")

if strategy.duplicated(["strategy", "budget", "customerID"]).any():
    raise ValueError("Duplicate customer within a strategy/budget.")

if not pilot["retained"].isin([0, 1]).all():
    raise ValueError("Invalid pilot retention values.")

if not strategy["retained"].isin([0, 1]).all():
    raise ValueError("Invalid strategy retention values.")

if not strategy["treated"].isin([0, 1]).all():
    raise ValueError("Invalid treatment values.")

if not strategy["offer"].isin(OFFER_IDS).all():
    raise ValueError("Unknown strategy offer code.")


# --------------------------------------------------
# READ EXPERIMENT DEFINITIONS
# --------------------------------------------------

with engine.connect() as conn:
    experiment_rows = conn.execute(text("""
        SELECT experiment_id, experiment_name,
               experiment_type, strategy, budget_inr
        FROM churnshield.experiments
        ORDER BY experiment_id
    """)).mappings().all()

if len(experiment_rows) != 21:
    raise ValueError(
        f"Expected 21 experiments, found {len(experiment_rows)}."
    )

pilot_experiment = [
    r for r in experiment_rows
    if r["experiment_type"] == "pilot_multi_arm"
]

strategy_experiments = {
    (r["strategy"], int(r["budget_inr"])): r["experiment_id"]
    for r in experiment_rows
    if r["experiment_type"] == "strategy_ab"
}

if len(pilot_experiment) != 1 or len(strategy_experiments) != 20:
    raise ValueError("Experiment definitions do not match expected design.")

pilot_experiment_id = pilot_experiment[0]["experiment_id"]


# --------------------------------------------------
# PREPARE PILOT PARTICIPANTS
# --------------------------------------------------

pilot_rows = []

for row in pilot.itertuples(index=False):
    arm = row.arm

    if arm == "control":
        offer_id = None
        cost = 0.0
        participant_arm = "control"

    elif arm in PILOT_OFFER_IDS:
        offer_id = PILOT_OFFER_IDS[arm]
        participant_arm = "treatment"

        # Simulation costs from the optimizer configuration
        cost = {
            "10% discount": 100.0,
            "20% discount": 200.0,
            "service upgrade": 150.0,
        }[arm]

    else:
        raise ValueError(f"Unknown pilot arm: {arm}")

    pilot_rows.append({
        "experiment_id": pilot_experiment_id,
        "is_synthetic": True,
        "customer_id": str(row.customerID),
        "offer_id": offer_id,
        "arm": participant_arm,
        "retained": bool(row.retained),
        "churn_probability": float(row.churn_score),
        "clv_inr": None,
        "cost_inr": cost,
    })


# --------------------------------------------------
# PREPARE STRATEGY A/B PARTICIPANTS
# --------------------------------------------------

strategy_rows = []

for row in strategy.itertuples(index=False):
    key = (row.strategy, int(row.budget))

    if key not in strategy_experiments:
        raise ValueError(f"Experiment not found: {key}")

    treated = bool(row.treated)

    strategy_rows.append({
        "experiment_id": strategy_experiments[key],
        "is_synthetic": True,
        "customer_id": str(row.customerID),
        # Retain planned offer for both arms because
        # randomization was within planned-offer strata.
        "offer_id": OFFER_IDS[row.offer],
        "arm": "treatment" if treated else "control",
        "retained": bool(row.retained),
        "churn_probability": float(row.churn_score),
        "clv_inr": float(row.clv),
        "cost_inr": float(row.cost) if treated else 0.0,
    })


# --------------------------------------------------
# VALIDATE PREPARED DATA
# --------------------------------------------------

records = pilot_rows + strategy_rows

if len(pilot_rows) != 7043:
    raise ValueError("Incorrect pilot participant count.")

if len(strategy_rows) != 3508:
    raise ValueError("Incorrect strategy participant count.")

prepared = pd.DataFrame(records)

if prepared.duplicated(
    ["experiment_id", "customer_id"]
).any():
    raise ValueError("Duplicate customer within an experiment.")

if not prepared["churn_probability"].between(0, 1).all():
    raise ValueError("Invalid churn probability.")

if not prepared["cost_inr"].ge(0).all():
    raise ValueError("Negative participant cost.")

# Check all customer IDs exist in PostgreSQL
with engine.connect() as conn:
    customer_ids = set(
        conn.execute(text("""
            SELECT customer_id
            FROM churnshield.customers
        """)).scalars().all()
    )

missing_ids = set(prepared["customer_id"]) - customer_ids

if missing_ids:
    raise ValueError(
        f"{len(missing_ids)} participant customers are missing."
    )


# --------------------------------------------------
# INSERT TRANSACTIONALLY
# --------------------------------------------------

insert_sql = text("""
    INSERT INTO churnshield.experiment_participants (
        experiment_id,
        is_synthetic,
        customer_id,
        offer_id,
        arm,
        retained,
        churn_probability,
        clv_inr,
        cost_inr
    )
    VALUES (
        :experiment_id,
        :is_synthetic,
        :customer_id,
        :offer_id,
        :arm,
        :retained,
        :churn_probability,
        :clv_inr,
        :cost_inr
    )
""")

with engine.begin() as conn:
    existing = conn.execute(text("""
        SELECT COUNT(*)
        FROM churnshield.experiment_participants
    """)).scalar_one()

    if existing != 0:
        raise RuntimeError(
            f"Participant table already contains {existing} rows. "
            "No records inserted."
        )

    conn.execute(insert_sql, records)

    total = conn.execute(text("""
        SELECT COUNT(*)
        FROM churnshield.experiment_participants
    """)).scalar_one()

    if total != 10551:
        raise RuntimeError(
            f"Expected 10551 records, found {total}."
        )

print("\nEXPERIMENT PARTICIPANTS INSERTED SUCCESSFULLY")
print("Pilot participants:", len(pilot_rows))
print("Strategy participants:", len(strategy_rows))
print("Total participants:", total)

print("\nPARTICIPANTS BY EXPERIMENT:")
with engine.connect() as conn:
    summary = conn.execute(text("""
        SELECT e.experiment_id,
               e.experiment_name,
               COUNT(p.participant_id) AS participants
        FROM churnshield.experiments e
        LEFT JOIN churnshield.experiment_participants p
          ON p.experiment_id = e.experiment_id
        GROUP BY e.experiment_id, e.experiment_name
        ORDER BY e.experiment_id
    """)).fetchall()

    for row in summary:
        print(row)
