"""Build an auditable CHARLS two-measurement TyG landmark cohort.

This script uses self-reported doctor-diagnosed disease only. Laboratory- and
medication-enhanced definitions are intentionally left for a later sensitivity
analysis. No target sample size or result is hard-coded.
"""
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "生信20261219" / "CHARLS"
OUT = ROOT / "output"
DERIVED = OUT / "derived"
LOGS = OUT / "logs"
DERIVED.mkdir(parents=True, exist_ok=True)
LOGS.mkdir(parents=True, exist_ok=True)

DISEASES = {"hypertension": 1, "diabetes": 3, "heart_disease": 7, "stroke": 8}
WAVES = {
    2011: "CHARLS 第一波（2011）/health_status_and_functioning.dta",
    2013: "CHARLS 第二波（2013）/Health_Status_and_Functioning.dta",
    2015: "CHARLS 第三波（2015）/Health_Status_and_Functioning.dta",
    2018: "CHARLS 第四波（2018）/Health_Status_and_Functioning.dta",
    2020: "CHARLS 第五波（2020）/Health_Status_and_Functioning.dta",
}


def numeric(series):
    return pd.to_numeric(series, errors="coerce")


def standardize_id(series):
    """Convert wave-1 11-digit IDs to the 12-digit format used from 2013."""
    values = series.astype("string").str.strip()
    converted = values.str[:9] + "0" + values.str[9:]
    return values.mask(values.str.len() == 11, converted)


def disease_wave(year):
    """Return four disease indicators and CMM count for one CHARLS wave."""
    if year in (2011, 2013, 2015):
        current_prefix = "da007"
    elif year == 2018:
        current_prefix = "da007"
    elif year == 2020:
        current_prefix = "da003"
    else:
        raise ValueError(year)

    columns = ["ID"]
    for idx in DISEASES.values():
        columns.append(f"{current_prefix}_{idx}_")
        if year in (2013, 2015):
            columns.append(f"zda007_{idx}_")
            columns.append(f"da007_w2_1_{idx}_")
            columns.append(f"da007_w2_2_{idx}_")
        if year in (2018, 2020):
            columns.append(f"zdisease_{idx}_")
        if year == 2020:
            columns.append(f"da002_{idx}_")

    df = pd.read_stata(DATA / WAVES[year], columns=columns, convert_categoricals=False)
    df["ID"] = standardize_id(df["ID"])
    result = df[["ID"]].copy()
    for disease, idx in DISEASES.items():
        current = numeric(df[f"{current_prefix}_{idx}_"])
        followup_current = (
            numeric(df[f"da007_w2_2_{idx}_"])
            if year in (2013, 2015)
            else pd.Series(np.nan, index=df.index)
        )
        history_verification = (
            numeric(df[f"da007_w2_1_{idx}_"])
            if year in (2013, 2015)
            else pd.Series(np.nan, index=df.index)
        )
        if year in (2013, 2015):
            history = numeric(df[f"zda007_{idx}_"])
        elif year in (2018, 2020):
            history = numeric(df[f"zdisease_{idx}_"])
        else:
            history = pd.Series(np.nan, index=df.index)
        correction = numeric(df[f"da002_{idx}_"]) if year == 2020 else pd.Series(np.nan, index=df.index)

        # A previous diagnosis counts unless explicitly corrected to "never had".
        # A new/current Yes always counts. No requires an explicit current No or
        # correction; missing history alone is never treated as No.
        yes = (
            (current == 1)
            | (followup_current == 1)
            | ((history == 1) & ((history_verification == 1) | history_verification.isna()) & (correction != 99))
            | (history.isna() & (history_verification == 2))
        )
        no = (
            (current == 2)
            | (followup_current == 2)
            | (correction == 99)
            | (history == 2)
            # In 2013/2015, disagreeing with a preloaded prior diagnosis
            # explicitly corrects that history to "no disease".
            | ((history == 1) & (history_verification == 2))
        )
        result[f"{disease}_{year}"] = np.select([yes, no], [1.0, 0.0], default=np.nan)

    disease_cols = [f"{d}_{year}" for d in DISEASES]
    result[f"disease_count_{year}"] = result[disease_cols].sum(axis=1, min_count=1)
    result[f"disease_missing_{year}"] = result[disease_cols].isna().sum(axis=1)
    result[f"disease_all_known_{year}"] = result[disease_cols].notna().all(axis=1).astype(int)
    # CMM is certainly present with >=2 known diagnoses and certainly absent
    # when known + missing diseases cannot reach two. This avoids discarding
    # participants with three explicit "No" answers and one missing item.
    known_count = result[disease_cols].sum(axis=1, min_count=0)
    possible_count = known_count + result[f"disease_missing_{year}"]
    result[f"cmm_{year}"] = np.where(
        known_count >= 2,
        1.0,
        np.where(possible_count < 2, 0.0, np.nan),
    )
    return result


def main():
    blood11 = pd.read_stata(
        DATA / "CHARLS 第一波（2011）/Blood_20140429.dta",
        columns=["ID", "qc1_va003", "newglu", "newtg"],
        convert_categoricals=False,
    ).rename(columns={"qc1_va003": "fasting_2011", "newglu": "fpg_2011", "newtg": "tg_2011"})
    blood15 = pd.read_stata(
        DATA / "CHARLS 第三波（2015）/Blood.dta",
        columns=["ID", "householdID", "communityID", "bl_fasting", "bl_glu", "bl_tg"],
        convert_categoricals=False,
    ).rename(columns={"bl_fasting": "fasting_2015", "bl_glu": "fpg_2015", "bl_tg": "tg_2015"})

    for df in (blood11, blood15):
        df["ID"] = standardize_id(df["ID"])
        assert df["ID"].is_unique
        for col in df.columns:
            if col not in {"ID", "householdID", "communityID"}:
                df[col] = numeric(df[col])

    valid11 = blood11.query("fasting_2011 == 1 and fpg_2011 > 0 and tg_2011 > 0").copy()
    valid15 = blood15.query("fasting_2015 == 1 and fpg_2015 > 0 and tg_2015 > 0").copy()
    cohort = valid11.merge(valid15, on="ID", how="inner", validate="one_to_one")
    flow = [
        ("2011 blood records", len(blood11)),
        ("2011 fasting with positive FPG and TG", len(valid11)),
        ("2015 blood records", len(blood15)),
        ("2015 fasting with positive FPG and TG", len(valid15)),
        ("Both valid fasting TyG measurements", len(cohort)),
    ]

    cohort["tyg_2011"] = np.log(cohort["fpg_2011"] * cohort["tg_2011"] / 2)
    cohort["tyg_2015"] = np.log(cohort["fpg_2015"] * cohort["tg_2015"] / 2)
    cohort["tyg_mean"] = (cohort["tyg_2011"] + cohort["tyg_2015"]) / 2
    cohort["tyg_change"] = cohort["tyg_2015"] - cohort["tyg_2011"]

    dem = pd.read_stata(
        DATA / "CHARLS 第一波（2011）/demographic_background.dta",
        columns=["ID", "ba004", "ba002_1", "rgender", "bd001"],
        convert_categoricals=False,
    ).rename(columns={"ba004": "age_2011", "ba002_1": "birth_year", "rgender": "sex", "bd001": "education"})
    dem["ID"] = standardize_id(dem["ID"])
    cohort = cohort.merge(dem, on="ID", how="left", validate="one_to_one")
    cohort["age_2011"] = numeric(cohort["age_2011"]).fillna(2011 - numeric(cohort["birth_year"]))

    for year in (2011, 2013, 2015, 2018, 2020):
        wave = disease_wave(year)
        cohort = cohort.merge(wave, on="ID", how="left", validate="one_to_one")

    age_eligible = cohort["age_2011"] >= 45
    disease_free_2011 = (cohort[[f"{d}_2011" for d in DISEASES]] == 0).all(axis=1)
    disease_free_2015 = (cohort[[f"{d}_2015" for d in DISEASES]] == 0).all(axis=1)
    flow.append(("Age at least 45 in 2011", int(age_eligible.sum())))
    flow.append(("All four diseases absent and known in 2011", int((age_eligible & disease_free_2011).sum())))
    flow.append(("All four diseases absent and known in 2015", int((age_eligible & disease_free_2011 & disease_free_2015).sum())))
    flow.append(("Sensitivity: same disease-free rules without age restriction", int((disease_free_2011 & disease_free_2015).sum())))
    cohort = cohort.loc[age_eligible & disease_free_2011 & disease_free_2015].copy()

    sample20 = pd.read_stata(
        DATA / "CHARLS 第五波（2020）/Sample_Infor.dta",
        columns=["ID", "died"], convert_categoricals=False,
    )
    sample20["ID"] = standardize_id(sample20["ID"])
    cohort = cohort.merge(sample20, on="ID", how="left", validate="one_to_one")

    # Events known in 2018 remain events even if 2020 is missing. A non-event
    # requires a valid 2020 assessment for the full five-year binary endpoint.
    cohort["cmm_event_5y"] = np.where(
        (cohort["cmm_2018"] == 1) | (cohort["cmm_2020"] == 1),
        1.0,
        np.where(cohort["cmm_2020"] == 0, 0.0, np.nan),
    )
    cohort["followup_years"] = np.select(
        [cohort["cmm_2018"] == 1, cohort["cmm_event_5y"].notna(), cohort["cmm_2018"] == 0],
        [3.0, 5.0, 3.0], default=np.nan,
    )

    cut11, cut15 = cohort["tyg_2011"].median(), cohort["tyg_2015"].median()
    high11 = cohort["tyg_2011"] > cut11
    high15 = cohort["tyg_2015"] > cut15
    cohort["tyg_trajectory"] = np.select(
        [~high11 & ~high15, ~high11 & high15, high11 & ~high15, high11 & high15],
        ["stable_low", "increasing", "decreasing", "stable_high"],
        default="unknown",
    )

    flow.extend([
        ("Valid five-year binary CMM outcome", int(cohort["cmm_event_5y"].notna().sum())),
        ("Incident CMM among valid five-year outcomes", int((cohort["cmm_event_5y"] == 1).sum())),
        ("Death indicator available and died by 2020", int((numeric(cohort["died"]) == 1).sum())),
        ("Communities represented", int(cohort["communityID"].nunique())),
    ])

    cohort.to_csv(DERIVED / "charls_two_tyg_disease_free_landmark.csv", index=False, encoding="utf-8-sig")
    flow_df = pd.DataFrame(flow, columns=["step", "n"])
    flow_df.to_csv(LOGS / "charls_cohort_flow.csv", index=False, encoding="utf-8-sig")

    summary = cohort[["tyg_2011", "tyg_2015", "tyg_mean", "tyg_change", "age_2011"]].describe().T
    summary.to_csv(LOGS / "charls_tyg_summary.csv", encoding="utf-8-sig")
    print(flow_df.to_string(index=False))
    print("\nTyG trajectory counts:")
    print(cohort["tyg_trajectory"].value_counts().to_string())
    print("\nTyG summary:")
    print(summary.to_string())
    print(f"\nSaved {len(cohort):,} disease-free landmark records.")


if __name__ == "__main__":
    main()
