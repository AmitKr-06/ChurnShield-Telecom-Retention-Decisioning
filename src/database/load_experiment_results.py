
import pandas as pd
from sqlalchemy import text

from connection import engine


# --------------------------------------------------
# SOURCE FILES
# --------------------------------------------------

STATS_FILE = "reports/statistical_test_results.csv"
SUMMARY_FILE = "reports/ab_test_summary.csv"
LIFT_FILE = "reports/retention_lift.csv"
HET_FILE = "reports/heterogeneity_tests.csv"

OFFER_IDS = {
    "10% discount": 7,
    "20% discount": 8,
    "service upgrade": 11,
}


# --------------------------------------------------
# HELPERS
# --------------------------------------------------

def clean(value):
    """Convert pandas NaN to SQL NULL and numpy values to Python values."""
    if pd.isna(value):
        return None
    return value.item() if hasattr(value, "item") else value


def get_offer_id(comparison):
    for offer, offer_id in OFFER_IDS.items():
        if comparison.startswith(offer):
            return offer_id
    return None


# --------------------------------------------------
# LOAD REPORTS
# --------------------------------------------------

stats = pd.read_csv(STATS_FILE)
summary = pd.read_csv(SUMMARY_FILE)
lift = pd.read_csv(LIFT_FILE)
heterogeneity = pd.read_csv(HET_FILE)

if len(stats) != 32:
    raise ValueError(f"Expected 32 statistical rows, got {len(stats)}")

if len(summary) != 20:
    raise ValueError(f"Expected 20 summary rows, got {len(summary)}")

if len(lift) != 23:
    raise ValueError(f"Expected 23 retention-lift rows, got {len(lift)}")

if len(heterogeneity) != 3:
    raise ValueError(
        f"Expected 3 heterogeneity rows, got {len(heterogeneity)}"
    )


# --------------------------------------------------
# READ EXPERIMENT DEFINITIONS
# --------------------------------------------------

with engine.connect() as conn:
    experiments = conn.execute(text("""
        SELECT experiment_id, experiment_name,
               experiment_type, strategy, budget_inr
        FROM churnshield.experiments
        ORDER BY experiment_id
    """)).mappings().all()

if len(experiments) != 21:
    raise ValueError("Expected 21 experiment definitions.")

pilot = [
    e for e in experiments
    if e["experiment_type"] == "pilot_multi_arm"
]

if len(pilot) != 1:
    raise ValueError("Could not identify the single pilot experiment.")

pilot_id = pilot[0]["experiment_id"]

strategy_ids = {
    (e["strategy"], int(e["budget_inr"])): e["experiment_id"]
    for e in experiments
    if e["experiment_type"] == "strategy_ab"
}

if len(strategy_ids) != 20:
    raise ValueError("Could not map all 20 strategy experiments.")


# --------------------------------------------------
# MAP STRATEGY SUMMARY ROWS
# --------------------------------------------------

summary_lookup = {}

for row in summary.to_dict("records"):
    key = (row["strategy"], int(row["budget"]))
    if key in summary_lookup:
        raise ValueError(f"Duplicate summary record: {key}")
    summary_lookup[key] = row

lift_lookup = {
    row["comparison"]: row
    for row in lift.to_dict("records")
    if row["experiment"] == "pilot (all customers, randomized arms)"
}


# --------------------------------------------------
# PREPARE STATISTICAL RESULTS
# --------------------------------------------------

records = []

for row in stats.to_dict("records"):

    comparison = str(row["comparison"])
    experiment_label = str(row["experiment"])

    record = {
        "is_synthetic": True,
        "comparison": comparison,
        "offer_id": get_offer_id(comparison),
        "n_treatment": None,
        "n_control": None,
        "retention_treatment": None,
        "retention_control": None,
        "absolute_lift": clean(row["abs_lift"]),
        "relative_lift_pct": None,
        "ci_lower": clean(row["ci_lo"]),
        "ci_upper": clean(row["ci_hi"]),
        "boot_ci_lower": None,
        "boot_ci_upper": None,
        "z_stat": clean(row["z"]),
        "p_value_z": clean(row["p_z"]),
        "p_value_chi2": clean(row["p_chi2"]),
        "p_value_fisher": clean(row["p_fisher"]),
        "p_value_holm": clean(row["p_holm"]),
        "p_value_bh": clean(row["p_bh"]),
        "est_incremental_retained": None,
        "est_incremental_revenue_inr": None,
        "est_incremental_margin_inr": None,
        "campaign_cost_inr": None,
        "est_incremental_profit_inr": None,
        "profit_ci_lower_inr": None,
        "profit_ci_upper_inr": None,
        "roi": None,
        "sim_expected_profit_inr": None,
        "sim_realized_profit_inr": None,
    }

    if experiment_label == "pilot":
        record["experiment_id"] = pilot_id

        # Fill detailed figures for the three overall pilot comparisons.
        if comparison in lift_lookup:
            lr = lift_lookup[comparison]

            record.update({
                "n_treatment": int(lr["n_T"]),
                "n_control": int(lr["n_C"]),
                "retention_treatment": clean(lr["ret_T"]),
                "retention_control": clean(lr["ret_C"]),
                "relative_lift_pct": clean(lr["rel_lift_pct"]),
                "boot_ci_lower": clean(lr["boot_lo"]),
                "boot_ci_upper": clean(lr["boot_hi"]),
            })

    elif experiment_label == "strategy A/B":
        # Find the strategy and budget encoded in the comparison.
        matches = [
            key for key in strategy_ids
            if comparison == f"{key[0]} @ Rs {key[1]:,}"
        ]

        if len(matches) != 1:
            raise ValueError(
                f"Could not uniquely map strategy comparison: {comparison}"
            )

        key = matches[0]
        record["experiment_id"] = strategy_ids[key]

        if key not in summary_lookup:
            raise ValueError(f"Missing summary for {key}")

        sr = summary_lookup[key]

        record.update({
            "n_treatment": int(sr["n_T"]),
            "n_control": int(sr["n_C"]),
            "retention_treatment": clean(sr["ret_T"]),
            "retention_control": clean(sr["ret_C"]),
            "relative_lift_pct": clean(sr["rel_lift_pct"]),
            "boot_ci_lower": clean(sr["boot_lo"]),
            "boot_ci_upper": clean(sr["boot_hi"]),
            "est_incremental_retained": clean(sr["est_inc_retained"]),
            "est_incremental_revenue_inr": clean(sr["est_inc_revenue"]),
            "est_incremental_margin_inr": clean(sr["est_inc_margin"]),
            "campaign_cost_inr": clean(sr["cost_rollout"]),
            "est_incremental_profit_inr": clean(sr["est_profit"]),
            "profit_ci_lower_inr": clean(sr["profit_lo"]),
            "profit_ci_upper_inr": clean(sr["profit_hi"]),
            "roi": clean(sr["est_roi"]),
            "sim_expected_profit_inr": clean(sr["true_exp_profit"]),
            "sim_realized_profit_inr": clean(sr["real_profit"]),
        })

    else:
        raise ValueError(
            f"Unknown statistical experiment label: {experiment_label}"
        )

    records.append(record)


if len(records) != 32:
    raise ValueError("Expected 32 prepared statistical results.")


# --------------------------------------------------
# PREPARE HETEROGENEITY RESULTS
# --------------------------------------------------

for row in heterogeneity.to_dict("records"):
    offer = str(row["offer"])

    if offer not in OFFER_IDS:
        raise ValueError(f"Unknown heterogeneity offer: {offer}")

    records.append({
        "experiment_id": pilot_id,
        "is_synthetic": True,
        "comparison": (
            f"Heterogeneity: {offer} | "
            "fiber, no tech support vs everyone else"
        ),
        "offer_id": OFFER_IDS[offer],
        "n_treatment": None,
        "n_control": None,
        "retention_treatment": None,
        "retention_control": None,
        "absolute_lift": clean(row["difference"]),
        "relative_lift_pct": None,
        "ci_lower": clean(row["ci_lo"]),
        "ci_upper": clean(row["ci_hi"]),
        "boot_ci_lower": None,
        "boot_ci_upper": None,
        "z_stat": clean(row["z"]),
        "p_value_z": clean(row["p"]),
        "p_value_chi2": None,
        "p_value_fisher": None,
        "p_value_holm": clean(row["p_holm"]),
        "p_value_bh": None,
        "est_incremental_retained": None,
        "est_incremental_revenue_inr": None,
        "est_incremental_margin_inr": None,
        "campaign_cost_inr": None,
        "est_incremental_profit_inr": None,
        "profit_ci_lower_inr": None,
        "profit_ci_upper_inr": None,
        "roi": None,
        "sim_expected_profit_inr": None,
        "sim_realized_profit_inr": None,
    })


# --------------------------------------------------
# FINAL VALIDATION
# --------------------------------------------------

if len(records) != 35:
    raise ValueError(f"Expected 35 total results, got {len(records)}")

prepared = pd.DataFrame(records)

if prepared.duplicated(["experiment_id", "comparison"]).any():
    raise ValueError("Duplicate experiment/comparison combination.")

for column in [
    "p_value_z", "p_value_chi2", "p_value_fisher",
    "p_value_holm", "p_value_bh"
]:
    values = prepared[column].dropna()
    if not values.between(0, 1).all():
        raise ValueError(f"Invalid p-value in {column}")

for column in ["retention_treatment", "retention_control"]:
    values = prepared[column].dropna()
    if not values.between(0, 1).all():
        raise ValueError(f"Invalid retention value in {column}")

# Convert all pandas missing values into Python None.
records = [
    {key: clean(value) for key, value in record.items()}
    for record in records
]


# --------------------------------------------------
# INSERT TRANSACTIONALLY
# --------------------------------------------------

columns = [
    "experiment_id", "is_synthetic", "comparison", "offer_id",
    "n_treatment", "n_control",
    "retention_treatment", "retention_control",
    "absolute_lift", "relative_lift_pct",
    "ci_lower", "ci_upper", "boot_ci_lower", "boot_ci_upper",
    "z_stat", "p_value_z", "p_value_chi2", "p_value_fisher",
    "p_value_holm", "p_value_bh",
    "est_incremental_retained",
    "est_incremental_revenue_inr",
    "est_incremental_margin_inr",
    "campaign_cost_inr",
    "est_incremental_profit_inr",
    "profit_ci_lower_inr", "profit_ci_upper_inr",
    "roi", "sim_expected_profit_inr", "sim_realized_profit_inr"
]

column_sql = ", ".join(columns)
value_sql = ", ".join(f":{column}" for column in columns)

insert_sql = text(f"""
    INSERT INTO churnshield.experiment_results ({column_sql})
    VALUES ({value_sql})
""")

with engine.begin() as conn:
    existing = conn.execute(text("""
        SELECT COUNT(*)
        FROM churnshield.experiment_results
    """)).scalar_one()

    if existing != 0:
        raise RuntimeError(
            f"experiment_results already contains {existing} rows. "
            "No records inserted."
        )

    conn.execute(insert_sql, records)

    total = conn.execute(text("""
        SELECT COUNT(*)
        FROM churnshield.experiment_results
    """)).scalar_one()

    if total != 35:
        raise RuntimeError(
            f"Expected 35 inserted records, found {total}"
        )


# --------------------------------------------------
# REPORT
# --------------------------------------------------

print("\nEXPERIMENT RESULTS INSERTED SUCCESSFULLY")
print("Statistical comparisons:", len(stats))
print("Heterogeneity comparisons:", len(heterogeneity))
print("Total results:", total)

with engine.connect() as conn:
    rows = conn.execute(text("""
        SELECT
            e.experiment_id,
            e.experiment_name,
            COUNT(r.result_id) AS result_count
        FROM churnshield.experiments e
        LEFT JOIN churnshield.experiment_results r
          ON r.experiment_id = e.experiment_id
        GROUP BY e.experiment_id, e.experiment_name
        ORDER BY e.experiment_id
    """)).fetchall()

    print("\nRESULTS BY EXPERIMENT:")
    for row in rows:
        print(row)
