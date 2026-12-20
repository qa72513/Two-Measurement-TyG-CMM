"""Build the five-cycle NHANES TyG/CMM analytic dataset from local XPT files."""
from pathlib import Path
import json
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "生信20261219" / "NHANES"
OUT = ROOT / "output"
DERIVED = OUT / "derived"
LOGS = OUT / "logs"
DERIVED.mkdir(parents=True, exist_ok=True)
LOGS.mkdir(parents=True, exist_ok=True)
CYCLES = {
    "2005-2006": "d",
    "2007-2008": "e",
    "2009-2010": "f",
    "2015-2016": "i",
    "2017-2018": "j",
}
COMPONENTS = {
    "demo": ("Demographics", "demo"),
    "glu": ("Laboratory", "glu"),
    "trigly": ("Laboratory", "trigly"),
    "fastqx": ("Laboratory", "fastqx"),
    "ghb": ("Laboratory", "ghb"),
    "hdl": ("Laboratory", "hdl"),
    "biopro": ("Laboratory", "biopro"),
    "cbc": ("Laboratory", "cbc"),
    "crp": ("Laboratory", "crp"),
    "hscrp": ("Laboratory", "hscrp"),
    "mcq": ("Questionnaire", "mcq"),
    "diq": ("Questionnaire", "diq"),
    "bpq": ("Questionnaire", "bpq"),
    "smq": ("Questionnaire", "smq"),
    "alq": ("Questionnaire", "alq"),
    "bmx": ("Examination", "bmx"),
    "bpx": ("Examination", "bpx"),
}
DESIRED = {
    "demo": ["SEQN", "RIDSTATR", "RIDAGEYR", "RIAGENDR", "RIDRETH1", "DMDEDUC2", "DMDMARTL", "INDFMPIR", "RIDEXPRG", "WTINT2YR", "WTMEC2YR", "SDMVPSU", "SDMVSTRA"],
    "glu": ["SEQN", "LBXGLU", "WTSAF2YR"],
    "trigly": ["SEQN", "LBXTR", "LBDLDL", "WTSAF2YR"],
    "fastqx": ["SEQN", "PHAFSTHR", "PHAFSTMN", "PHDSESN"],
    "ghb": ["SEQN", "LBXGH"],
    "hdl": ["SEQN", "LBDHDD"],
    "biopro": ["SEQN", "LBXSCR", "LBXSUA", "LBXSBU"],
    "cbc": ["SEQN", "LBXWBCSI", "LBXPLTSI", "LBXHGB"],
    "crp": ["SEQN", "LBXCRP"],
    "hscrp": ["SEQN", "LBXHSCRP"],
    "mcq": ["SEQN", "MCQ160B", "MCQ160C", "MCQ160D", "MCQ160E", "MCQ160F", "MCQ220", "MCQ160L"],
    "diq": ["SEQN", "DIQ010", "DIQ050", "DIQ070"],
    "bpq": ["SEQN", "BPQ020", "BPQ040A"],
    "smq": ["SEQN", "SMQ020", "SMQ040"],
    "alq": ["SEQN", "ALQ101", "ALQ111", "ALQ120Q", "ALQ120U", "ALQ121", "ALQ130", "ALQ142", "ALQ151", "ALQ170"],
    "bmx": ["SEQN", "BMXBMI", "BMXWAIST"],
    "bpx": ["SEQN", "BPXPLS"] + [f"BPX{kind}{i}" for kind in ("SY", "DI") for i in range(1, 5)],
}


def numeric(df, cols):
    for col in cols:
        if col in df:
            df[col] = pd.to_numeric(df[col], errors="coerce")
    return df


def recode_yes_no(s, no_values=(2,)):
    s = pd.to_numeric(s, errors="coerce")
    return pd.Series(np.select([s == 1, s.isin(no_values)], [1.0, 0.0], default=np.nan), index=s.index)


def cmm_from_diseases(df, diseases):
    known = df[diseases].sum(axis=1, min_count=0)
    missing = df[diseases].isna().sum(axis=1)
    cmm = pd.Series(np.where(known >= 2, 1.0, np.where(known + missing < 2, 0.0, np.nan)), index=df.index)
    return known, missing, cmm


def read_component(cycle, suffix, name):
    category, stem = COMPONENTS[name]
    path = DATA / cycle / category / f"{stem}_{suffix}.xpt"
    if not path.exists():
        return None, {"cycle": cycle, "component": name, "present": False}
    frame = pd.read_sas(path, format="xport")
    frame.columns = [c.upper() for c in frame.columns]
    keep = [c for c in DESIRED[name] if c in frame.columns]
    missing = [c for c in DESIRED[name] if c not in frame.columns]
    frame = frame[keep].copy()
    assert frame["SEQN"].is_unique, (cycle, name, "duplicate SEQN")
    # Keep both sources of fasting weight for a consistency check.
    if name in ("glu", "trigly") and "WTSAF2YR" in frame:
        frame = frame.rename(columns={"WTSAF2YR": f"WTSAF2YR_{name}"})
    metadata = {
        "cycle": cycle, "component": name, "present": True, "rows": len(frame),
        "columns_retained": keep, "variables_unavailable": missing,
    }
    return frame, metadata


frames = []
inventory = []
for cycle, suffix in CYCLES.items():
    parts = {}
    for name in COMPONENTS:
        frame, meta = read_component(cycle, suffix, name)
        inventory.append(meta)
        if frame is not None:
            parts[name] = frame
    df = parts["demo"].copy()
    for name, frame in parts.items():
        if name != "demo":
            df = df.merge(frame, on="SEQN", how="left", validate="one_to_one")
    df["cycle"] = cycle
    frames.append(df)

df = pd.concat(frames, ignore_index=True, sort=False)
df = numeric(df, [c for c in df.columns if c not in {"SEQN", "cycle"}])
df["fasting_hours"] = df.get("PHAFSTHR") + df.get("PHAFSTMN", 0) / 60
df.loc[df.get("PHAFSTHR").isna(), "fasting_hours"] = np.nan
df["fpg_mg_dl"] = df["LBXGLU"]
df["tg_mg_dl"] = df["LBXTR"]
df["tyg"] = np.log(df["fpg_mg_dl"] * df["tg_mg_dl"] / 2)
df["diabetes"] = recode_yes_no(df["DIQ010"], no_values=(2, 3))
df["hypertension"] = recode_yes_no(df["BPQ020"])
df["coronary_heart_disease"] = recode_yes_no(df["MCQ160C"])
df["stroke"] = recode_yes_no(df["MCQ160F"])
diseases = ["diabetes", "hypertension", "coronary_heart_disease", "stroke"]
df["disease_count_observed"], df["disease_missing"], df["cmm"] = cmm_from_diseases(df, diseases)
df["disease_count_ordinal"] = df["disease_count_observed"].where(df["disease_missing"] == 0)
df["cancer"] = recode_yes_no(df.get("MCQ220", pd.Series(np.nan, index=df.index)))
df["liver_disease"] = recode_yes_no(df.get("MCQ160L", pd.Series(np.nan, index=df.index)))

# Lifestyle and examination variables, with special missing codes left as NaN.
smq020 = df["SMQ020"]
smq040 = df["SMQ040"]
df["smoking_status"] = np.select(
    [(smq020 == 2), (smq020 == 1) & (smq040 == 3), (smq020 == 1) & smq040.isin([1, 2])],
    ["never", "former", "current"], default="unknown",
)
df.loc[df["smoking_status"] == "unknown", "smoking_status"] = np.nan
alcohol = pd.Series(np.nan, index=df.index)
if "ALQ121" in df:
    alcohol = alcohol.mask(df["ALQ121"] == 0, 0.0).mask(df["ALQ121"] > 0, 1.0)
if "ALQ120Q" in df:
    alcohol = alcohol.mask((df["ALQ120Q"] > 0) & df["ALQ120Q"].between(1, 365), 1.0)
if "ALQ101" in df:
    alcohol = alcohol.mask(df["ALQ101"] == 2, 0.0)
if "ALQ111" in df:
    alcohol = alcohol.mask(df["ALQ111"] == 2, 0.0)
df["current_alcohol"] = alcohol

for col in [f"BPX{kind}{i}" for kind in ("SY", "DI") for i in range(1, 5)]:
    if col not in df:
        df[col] = np.nan
sbp_cols = [f"BPXSY{i}" for i in range(1, 5)]
dbp_cols = [f"BPXDI{i}" for i in range(1, 5)]
df[sbp_cols] = df[sbp_cols].mask((df[sbp_cols] < 60) | (df[sbp_cols] > 260))
df[dbp_cols] = df[dbp_cols].mask((df[dbp_cols] < 30) | (df[dbp_cols] > 160))
df["sbp"] = df[sbp_cols].mean(axis=1, skipna=True)
df["dbp"] = df[dbp_cols].mean(axis=1, skipna=True)
df["bmi"] = df["BMXBMI"].where(df["BMXBMI"].between(10, 80))
df["waist_cm"] = df["BMXWAIST"].where(df["BMXWAIST"].between(40, 250))
df["pulse"] = df.get("BPXPLS", pd.Series(np.nan, index=df.index)).where(lambda x: x.between(30, 220))

# Conventional CRP in early cycles is mg/dL; hs-CRP is already mg/L.
crp_standard = df.get("LBXCRP", pd.Series(np.nan, index=df.index)) * 10
crp_hs = df.get("LBXHSCRP", pd.Series(np.nan, index=df.index))
df["crp_mg_l"] = crp_hs.combine_first(crp_standard)
df["crp_source"] = np.select([crp_hs.notna(), crp_standard.notna()], ["hsCRP_mg_L", "CRP_mg_dL_x10"], default="missing")
df["log_crp"] = np.log(df["crp_mg_l"].where(df["crp_mg_l"] > 0))

scr = df.get("LBXSCR", pd.Series(np.nan, index=df.index))
female = df["RIAGENDR"] == 2
k = np.where(female, 0.7, 0.9)
alpha = np.where(female, -0.241, -0.302)
ratio = scr / k
egfr = 142 * np.power(np.minimum(ratio, 1), alpha) * np.power(np.maximum(ratio, 1), -1.200) * np.power(0.9938, df["RIDAGEYR"]) * np.where(female, 1.012, 1.0)
df["egfr_ckd_epi_2021"] = pd.Series(egfr, index=df.index).where(scr > 0)
df["log_bun"] = np.log(df.get("LBXSBU", pd.Series(np.nan, index=df.index)).where(lambda x: x > 0))
df["log_wbc"] = np.log(df.get("LBXWBCSI", pd.Series(np.nan, index=df.index)).where(lambda x: x > 0))
df["log_platelets"] = np.log(df.get("LBXPLTSI", pd.Series(np.nan, index=df.index)).where(lambda x: x > 0))

# Primary fasting weight; a 10-year weight is each 2-year weight divided by 5.
df["fasting_weight_2yr"] = df.get("WTSAF2YR_glu").combine_first(df.get("WTSAF2YR_trigly"))
df["fasting_weight_10yr"] = df["fasting_weight_2yr"] / 5
df["survey_psu"] = df["SDMVPSU"]
df["survey_stratum"] = df["SDMVSTRA"]
df["survey_stratum_cycle"] = df["cycle"] + "_" + df["SDMVSTRA"].astype("Int64").astype("string")

flow_masks = [
    ("Pooled demographics records", pd.Series(True, index=df.index)),
    ("Age at least 20 years", df["RIDAGEYR"] >= 20),
    ("Not pregnant at examination", df["RIDEXPRG"] != 1),
    ("Positive FPG and triglycerides", (df["fpg_mg_dl"] > 0) & (df["tg_mg_dl"] > 0)),
    ("Fasting at least 8 hours", df["fasting_hours"] >= 8),
    ("Positive fasting weight and design variables", (df["fasting_weight_2yr"] > 0) & df["survey_psu"].notna() & df["survey_stratum"].notna()),
    ("CMM status evaluable", df["cmm"].notna()),
]
flow = []
included = pd.Series(True, index=df.index)
for label, condition in flow_masks:
    included &= condition.fillna(False)
    flow.append({"step": label, "n": int(included.sum())})
analysis = df.loc[included].copy()
flow.append({"step": "Incident/prevalent CMM (prevalent in NHANES)", "n": int((analysis["cmm"] == 1).sum())})
flow.append({"step": "Complete four-disease ordinal count", "n": int(analysis["disease_count_ordinal"].notna().sum())})

# Weighted exposure summaries and cut points are frozen within this script.
def weighted_quantile(values, weights, probabilities):
    values = np.asarray(values, dtype=float)
    weights = np.asarray(weights, dtype=float)
    valid = np.isfinite(values) & np.isfinite(weights) & (weights > 0)
    values, weights = values[valid], weights[valid]
    order = np.argsort(values)
    values, weights = values[order], weights[order]
    cumulative = (np.cumsum(weights) - 0.5 * weights) / weights.sum()
    return np.interp(probabilities, cumulative, values)

w = analysis["fasting_weight_10yr"].to_numpy()
x = analysis["tyg"].to_numpy()
weighted_mean = np.average(x, weights=w)
weighted_sd = np.sqrt(np.average((x - weighted_mean) ** 2, weights=w))
cuts = weighted_quantile(x, w, [0.25, 0.5, 0.75])
analysis["tyg_z"] = (analysis["tyg"] - weighted_mean) / weighted_sd
analysis["tyg_quartile"] = pd.cut(analysis["tyg"], [-np.inf, *cuts, np.inf], labels=["Q1", "Q2", "Q3", "Q4"])
analysis["fpg_z"] = (analysis["fpg_mg_dl"] - np.average(analysis["fpg_mg_dl"], weights=w)) / np.sqrt(np.average((analysis["fpg_mg_dl"] - np.average(analysis["fpg_mg_dl"], weights=w)) ** 2, weights=w))

# Renamed analysis-ready fields; raw variables remain available for audit.
analysis = analysis.rename(columns={
    "RIDAGEYR": "age", "RIAGENDR": "sex", "RIDRETH1": "race_ethnicity",
    "DMDEDUC2": "education", "DMDMARTL": "marital_status", "INDFMPIR": "poverty_income_ratio",
    "LBXGH": "hba1c", "LBDHDD": "hdl_mg_dl", "LBDLDL": "ldl_mg_dl",
    "LBXSUA": "uric_acid_mg_dl", "LBXHGB": "hemoglobin_g_dl",
})

analysis.to_csv(DERIVED / "nhanes_five_cycle_tyg_cmm.csv", index=False, encoding="utf-8-sig")
pd.DataFrame(flow).to_csv(LOGS / "nhanes_cohort_flow.csv", index=False, encoding="utf-8-sig")
with open(LOGS / "nhanes_variable_inventory.json", "w", encoding="utf-8") as f:
    json.dump(inventory, f, ensure_ascii=False, indent=2, default=str)
weight_check = df.loc[df["WTSAF2YR_glu"].notna() & df["WTSAF2YR_trigly"].notna(), ["WTSAF2YR_glu", "WTSAF2YR_trigly"]]
validation = {
    "analysis_n": len(analysis),
    "cmm_n": int((analysis["cmm"] == 1).sum()),
    "unique_seqn_within_cycle": not analysis.duplicated(["cycle", "SEQN"]).any(),
    "all_age_at_least_20": bool((analysis["age"] >= 20).all()),
    "all_not_pregnant": bool((analysis["RIDEXPRG"] != 1).all()),
    "all_fasting_at_least_8h": bool((analysis["fasting_hours"] >= 8).all()),
    "all_exposures_positive": bool(((analysis["fpg_mg_dl"] > 0) & (analysis["tg_mg_dl"] > 0)).all()),
    "all_tyg_finite": bool(np.isfinite(analysis["tyg"]).all()),
    "all_weights_positive": bool((analysis["fasting_weight_10yr"] > 0).all()),
    "all_cmm_known": bool(analysis["cmm"].notna().all()),
    "glu_trigly_weight_max_abs_difference": float((weight_check["WTSAF2YR_glu"] - weight_check["WTSAF2YR_trigly"]).abs().max()) if len(weight_check) else None,
    "weighted_tyg_mean": float(weighted_mean),
    "weighted_tyg_sd": float(weighted_sd),
    "weighted_tyg_quartile_cutpoints": cuts.tolist(),
    "cycle_counts": analysis["cycle"].value_counts().sort_index().to_dict(),
    "cycle_cmm_counts": analysis.groupby("cycle")["cmm"].sum().astype(int).to_dict(),
    "stratum_ranges_by_cycle": analysis.groupby("cycle")["survey_stratum"].agg(["min", "max", "nunique"]).to_dict("index"),
    "crp_sources": analysis["crp_source"].value_counts().to_dict(),
}
with open(LOGS / "nhanes_cohort_validation.json", "w", encoding="utf-8") as f:
    json.dump(validation, f, ensure_ascii=False, indent=2)
print(pd.DataFrame(flow).to_string(index=False))
print("\nValidation:")
print(json.dumps(validation, ensure_ascii=False, indent=2))
print(f"\nSaved {len(analysis):,} NHANES records.")
