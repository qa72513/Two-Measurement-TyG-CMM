from pathlib import Path
import json
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "output"
cohort = pd.read_csv(OUT / "derived" / "charls_two_tyg_disease_free_landmark.csv", dtype={"ID": "string"})

disease_2011 = ["hypertension_2011", "diabetes_2011", "heart_disease_2011", "stroke_2011"]
disease_2015 = ["hypertension_2015", "diabetes_2015", "heart_disease_2015", "stroke_2015"]
checks = {
    "unique_id": bool(cohort["ID"].is_unique),
    "all_id_12_digits": bool(cohort["ID"].str.len().eq(12).all()),
    "all_fasting_2011": bool(cohort["fasting_2011"].eq(1).all()),
    "all_fasting_2015": bool(cohort["fasting_2015"].eq(1).all()),
    "all_age_at_least_45": bool(cohort["age_2011"].ge(45).all()),
    "all_four_diseases_absent_2011": bool(cohort[disease_2011].eq(0).all().all()),
    "all_four_diseases_absent_2015": bool(cohort[disease_2015].eq(0).all().all()),
    "all_tyg_finite": bool(np.isfinite(cohort[["tyg_2011", "tyg_2015", "tyg_mean"]]).all().all()),
}
checks["all_checks_passed"] = all(checks.values())
if not checks["all_checks_passed"]:
    raise AssertionError(checks)

valid = cohort["cmm_event_5y"].notna()
rows = []

def add_row(group, df):
    outcome_known = df["cmm_event_5y"].notna()
    events = int(df.loc[outcome_known, "cmm_event_5y"].eq(1).sum())
    n_valid = int(outcome_known.sum())
    rows.append({
        "group": group,
        "n_landmark": len(df),
        "n_outcome_valid": n_valid,
        "incident_cmm": events,
        "event_percent": 100 * events / n_valid if n_valid else np.nan,
        "median_tyg_mean": df["tyg_mean"].median(),
    })

add_row("Overall", cohort)
for group in ["stable_low", "decreasing", "increasing", "stable_high"]:
    add_row(f"Trajectory: {group}", cohort.loc[cohort["tyg_trajectory"] == group])

quartiles = pd.qcut(cohort["tyg_mean"], 4, labels=["Q1", "Q2", "Q3", "Q4"])
for group in ["Q1", "Q2", "Q3", "Q4"]:
    add_row(f"Two-measurement TyG mean: {group}", cohort.loc[quartiles == group])

rates = pd.DataFrame(rows)
rates.to_csv(OUT / "tables" / "charls_preliminary_event_rates.csv", index=False, encoding="utf-8-sig")
with (OUT / "logs" / "charls_cohort_validation.json").open("w", encoding="utf-8") as f:
    json.dump(checks, f, ensure_ascii=False, indent=2)
print(json.dumps(checks, ensure_ascii=False, indent=2))
print(rates.to_string(index=False, float_format=lambda x: f"{x:.3f}"))
